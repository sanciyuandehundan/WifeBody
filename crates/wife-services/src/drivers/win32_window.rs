use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use wife_core::config::write_text_atomic;
pub use wife_core::config::{
    current_listener_head_pose, shared_listener_head_pose, update_listener_head_pose,
    ListenerHeadPose, SharedListenerHeadPose,
};
use wife_mind::preference_policy::PreferencePolicy;
use windows_sys::Win32::Foundation::{CloseHandle, BOOL, HWND, LPARAM, RECT};
use windows_sys::Win32::Graphics::Gdi::{
    GetMonitorInfoW, MonitorFromWindow, MONITORINFO, MONITOR_DEFAULTTONEAREST,
};
use windows_sys::Win32::System::ProcessStatus::K32EnumProcesses;
use windows_sys::Win32::System::SystemInformation::GetTickCount;
use windows_sys::Win32::System::Threading::{
    OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetLastInputInfo, LASTINPUTINFO};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetClassNameW, GetForegroundWindow, GetWindowRect, GetWindowTextLengthW, GetWindowTextW,
    GetWindowThreadProcessId, IsIconic, IsWindowVisible,
};

pub const DWELL_SECONDS: f64 = 15.0;
pub const DESKTOP_TITLES: &[&str] = &["", "Program Manager"];

/// Active process classifier cache registered by Layer 2a (`senses/desktop_os`).
static ACTIVE_CLASSIFIER: RwLock<Option<Arc<ProcessClassifierCache>>> = RwLock::new(None);

pub fn register_process_classifier(cache: Option<Arc<ProcessClassifierCache>>) {
    *ACTIVE_CLASSIFIER.write() = cache;
}

pub fn active_process_classifier() -> Option<Arc<ProcessClassifierCache>> {
    ACTIVE_CLASSIFIER.read().clone()
}

/// Lookup classification from the active `ProcessClassifierCache` (zero static third-party `.exe` tables).
pub fn cached_process_classification(
    process: &str,
    exe_path: &str,
    title: &str,
) -> Option<ProcessClassification> {
    let cache = ACTIVE_CLASSIFIER.read().clone()?;
    cache.lookup(process, exe_path, title)
}

/// Lookup category from the active `ProcessClassifierCache` (returns `"system"` for OS shell processes).
pub fn cached_process_category(process: &str) -> Option<String> {
    if wife_core::privacy::is_os_shell_process(process) {
        return Some("system".to_string());
    }
    let cache = ACTIVE_CLASSIFIER.read().clone()?;
    cache.lookup_category_by_process(process)
}

fn is_wife_process(process: &str) -> bool {
    matches!(process.to_ascii_lowercase().as_str(), "wife.exe" | "wife-re.exe" | "wife" | "wife-re")
}

/// Without a process classification, trust only engine build markers. Fullscreen, install path, and window title alone never prove gaming.
pub fn has_game_binary_layout(process: &str) -> bool {
    process.to_ascii_lowercase().ends_with("-win64-shipping.exe")
}

// -- Qwen4 intelligent process classifier & persistent cache ------------------

pub const VALID_PROCESS_CATEGORIES: &[&str] = &[
    "game", "work", "media", "browser", "chat", "launcher", "system", "other",
];

const PROCESS_CACHE_VERSION: u32 = 3;

fn process_classifier_system_prompt(her: &wife_i18n::HerLocale<'_>) -> String {
    her.fmt_aux_process_classifier(&VALID_PROCESS_CATEGORIES.join("|"))
        .into_string()
}

fn process_classifier_schema() -> Value {
    json!({
        "type": "object",
        "required": ["is_game", "category", "is_video_or_media", "is_sensitive_privacy"],
        "additionalProperties": false,
        "properties": {
            "is_game": { "type": "boolean" },
            "category": { "type": "string", "enum": VALID_PROCESS_CATEGORIES },
            "is_video_or_media": { "type": "boolean" },
            "is_sensitive_privacy": { "type": "boolean" }
        }
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessClassification {
    pub is_game: bool,
    pub category: String,
    pub is_video_or_media: bool,
    pub is_sensitive_privacy: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ProcessFlags {
    pub is_game: bool,
    pub is_video_or_media: bool,
    pub is_sensitive_privacy: bool,
}

impl ProcessClassification {
    pub fn normalized(is_game: bool, category: &str) -> Option<Self> {
        Self::normalized_full(
            category,
            ProcessFlags {
                is_game,
                is_video_or_media: category.eq_ignore_ascii_case("media"),
                is_sensitive_privacy: false,
            },
        )
    }

    pub fn normalized_full(category: &str, flags: ProcessFlags) -> Option<Self> {
        let cat = category.trim().to_ascii_lowercase();
        if !VALID_PROCESS_CATEGORIES.contains(&cat.as_str()) {
            return None;
        }
        let final_cat = if flags.is_game {
            "game".to_string()
        } else {
            cat
        };
        Some(Self {
            is_game: flags.is_game,
            is_video_or_media: flags.is_video_or_media || final_cat == "media",
            is_sensitive_privacy: flags.is_sensitive_privacy,
            category: final_cat,
        })
    }
}

/// OS-shell-only fast path backed by `resources/system_processes.json` (zero third-party `.exe` tables).
pub fn fast_path_process_classification(process: &str) -> Option<ProcessClassification> {
    if wife_core::privacy::is_os_shell_process(process) {
        ProcessClassification::normalized(false, "system")
    } else {
        None
    }
}

/// All processes are isolated by full title. Only digests persist to disk; async queue and persistent cache share the same key.
pub fn process_classifier_cache_key(process: &str, exe_path: &str, title: &str) -> String {
    let process = process.trim().to_ascii_lowercase();
    let path = exe_path.trim().to_ascii_lowercase();
    wife_mind::memory::sha256_hex(format!("{process}\0{path}\0{title}").as_bytes())
}

/// Hashed secondary key matching `(process, title)` without persisting plaintext window titles.
pub fn process_classifier_proc_title_key(process: &str, title: &str) -> String {
    let process = process.trim().to_ascii_lowercase();
    wife_mind::memory::sha256_hex(format!("{process}\0{title}").as_bytes())
}

/// Hashed secondary key matching `process` alone (category-only; never carries privacy decisions).
pub fn process_classifier_proc_key(process: &str) -> String {
    let process = process.trim().to_ascii_lowercase();
    wife_mind::memory::sha256_hex(process.as_bytes())
}

/// Strict JSON parse for `ProcessClassifier` (free-text brace scraping removed; backend enforces JSON Schema).
pub fn parse_process_classification_json(raw: &str) -> Option<ProcessClassification> {
    let val = wife_mind::protocol::task_object(raw)?;
    if !wife_infer::grammar::validate_against_schema(&val, &process_classifier_schema()) {
        return None;
    }
    let cls: ProcessClassification = serde_json::from_value(val).ok()?;
    ProcessClassification::normalized_full(
        &cls.category,
        ProcessFlags {
            is_game: cls.is_game,
            is_video_or_media: cls.is_video_or_media,
            is_sensitive_privacy: cls.is_sensitive_privacy,
        },
    )
}

pub trait ProcessClassifierBackend: Send + Sync {
    fn classify(&self, process: &str, exe_path: &str, title: &str) -> Option<ProcessClassification>;
}

/// In-process native brain process classifier (Zero-Copy Prefix Branch + strict JSON Schema FSM,
/// `temperature=0.0`, the shared runaway guard, zero HTTP, zero LoRA, zero emotion steering).
pub struct NativeProcessClassifier {
    brain: Arc<dyn wife_mind::brain::BrainClient>,
}

impl NativeProcessClassifier {
    pub fn new(brain: Arc<dyn wife_mind::brain::BrainClient>) -> Self {
        Self { brain }
    }

    pub fn build_turn_request(process: &str, exe_path: &str, title: &str) -> wife_mind::brain::TurnRequest {
        let user_msg = json!({"process": process, "path": exe_path, "title": title}).to_string();
        let her = wife_i18n::global().her();
        wife_mind::brain::TurnRequest {
            cloud_scope: None,
            messages: vec![
                ("system".to_string(), process_classifier_system_prompt(&her)),
                ("user".to_string(), user_msg),
            ],
            schema: Some(process_classifier_schema()),
            max_tokens: wife_mind::brain::production_max_tokens("act"),
            think: false,
            think_budget: None,
            sampling: wife_mind::brain::SamplingParams::for_task("act"),
            adapter: "base".to_string(),
            control_vectors: Vec::new(),
            task_id: "act".to_string(),
            images: Vec::new(),
            epoch_checkpoint_id: None,
            assistant_prefill: None,
        }
    }
}

impl ProcessClassifierBackend for NativeProcessClassifier {
    fn classify(&self, process: &str, exe_path: &str, title: &str) -> Option<ProcessClassification> {
        let req = Self::build_turn_request(process, exe_path, title);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let content = self.brain.base_call(&req, &cancel).ok()?;
        parse_process_classification_json(&content)
    }
}

struct ClassifierJob {
    key: String,
    process: String,
    exe_path: String,
    title: String,
}

#[derive(Default)]
struct CacheStore {
    entries: HashMap<String, ProcessClassification>,
    by_proc_title: HashMap<String, ProcessClassification>,
    by_proc_cat: HashMap<String, String>,
}

/// Thread-safe persistent process classification cache (`data/runtime/process_classifier_cache.json`).
/// Foreground perception lookups are strictly non-blocking; unknown processes are classified once
/// on a single background worker thread and persisted atomically.
pub struct ProcessClassifierCache {
    path: PathBuf,
    store: Arc<RwLock<CacheStore>>,
    in_flight: Arc<Mutex<HashSet<String>>>,
    backend: Arc<RwLock<Option<Arc<dyn ProcessClassifierBackend>>>>,
    worker_tx: Mutex<Option<std::sync::mpsc::SyncSender<ClassifierJob>>>,
}

impl ProcessClassifierCache {
    pub fn open(path: PathBuf) -> Self {
        let loaded = std::fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .filter(|v| v["version"] == PROCESS_CACHE_VERSION)
            .map(|mut v| CacheStore {
                entries: serde_json::from_value(v["entries"].take()).unwrap_or_default(),
                by_proc_title: serde_json::from_value(v["by_proc_title"].take()).unwrap_or_default(),
                by_proc_cat: serde_json::from_value(v["by_proc_cat"].take()).unwrap_or_default(),
            })
            .unwrap_or_default();
        Self {
            path,
            store: Arc::new(RwLock::new(loaded)),
            in_flight: Arc::new(Mutex::new(HashSet::new())),
            backend: Arc::new(RwLock::new(None)),
            worker_tx: Mutex::new(None),
        }
    }

    pub fn with_backend(self, backend: Arc<dyn ProcessClassifierBackend>) -> Self {
        self.set_backend(Some(backend));
        self
    }

    pub fn set_backend(&self, backend: Option<Arc<dyn ProcessClassifierBackend>>) {
        *self.backend.write() = backend;
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn len(&self) -> usize {
        self.store.read().entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.store.read().entries.is_empty()
    }

    fn insert_into_store(
        store: &RwLock<CacheStore>,
        process: &str,
        exe_path: &str,
        title: &str,
        cls: ProcessClassification,
    ) {
        let exact = process_classifier_cache_key(process, exe_path, title);
        let proc_title = process_classifier_proc_title_key(process, title);
        let proc_key = process_classifier_proc_key(process);
        let mut st = store.write();
        st.by_proc_cat.insert(proc_key, cls.category.clone());
        st.by_proc_title.insert(proc_title, cls.clone());
        st.entries.insert(exact, cls);
    }

    /// Category-only lookup keyed strictly by normalized process name (never leaks privacy flags across titles).
    pub fn lookup_category_by_process(&self, process: &str) -> Option<String> {
        if wife_core::privacy::is_os_shell_process(process) {
            return Some("system".to_string());
        }
        let pk = process_classifier_proc_key(process);
        self.store.read().by_proc_cat.get(&pk).cloned()
    }

    /// Non-blocking lookup against fast-path rules and in-memory cache.
    /// Checks exact `(process, exe_path, title)` first; falls back to hashed `(process, title)`
    /// only when `exe_path` is empty (never conflating unrelated titles of the same process).
    pub fn lookup(&self, process: &str, exe_path: &str, title: &str) -> Option<ProcessClassification> {
        let key = process_classifier_cache_key(process, exe_path, title);
        let hit = {
            let st = self.store.read();
            st.entries.get(&key).cloned().or_else(|| {
                if exe_path.trim().is_empty() && !title.is_empty() {
                    let ptk = process_classifier_proc_title_key(process, title);
                    st.by_proc_title.get(&ptk).cloned()
                } else {
                    None
                }
            })
        };
        hit.or_else(|| {
            // Process fast-path only determines app category; it must not make privacy decisions for titled windows.
            if title.is_empty() || self.backend.read().is_none() || is_wife_process(process) {
                fast_path_process_classification(process)
            } else {
                None
            }
        })
    }

    /// Inserts a classification and persists the cache file atomically.
    pub fn insert(&self, process: &str, exe_path: &str, title: &str, cls: ProcessClassification) {
        Self::insert_into_store(&self.store, process, exe_path, title, cls);
        let _ = Self::save_snapshot(&self.path, &self.store);
    }

    fn save_snapshot(path: &Path, store: &RwLock<CacheStore>) -> anyhow::Result<()> {
        let st = store.read();
        let json = serde_json::to_string_pretty(&serde_json::json!({
            "version": PROCESS_CACHE_VERSION,
            "entries": st.entries,
            "by_proc_title": st.by_proc_title,
            "by_proc_cat": st.by_proc_cat,
        }))?;
        drop(st);
        write_text_atomic(path, &json)
    }

    pub fn save(&self) -> anyhow::Result<()> {
        Self::save_snapshot(&self.path, &self.store)
    }

    /// Synchronous classify-or-cache helper (used in tests or explicit classification paths).
    pub fn classify_and_cache(
        &self,
        process: &str,
        exe_path: &str,
        title: &str,
    ) -> Option<ProcessClassification> {
        if let Some(hit) = self.lookup(process, exe_path, title) {
            return Some(hit);
        }
        let backend = self.backend.read().clone()?;
        let cls = backend.classify(process, exe_path, title)?;
        self.insert(process, exe_path, title, cls.clone());
        Some(cls)
    }

    fn ensure_worker(&self) -> std::sync::mpsc::SyncSender<ClassifierJob> {
        let mut guard = self.worker_tx.lock();
        if let Some(ref tx) = *guard {
            return tx.clone();
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<ClassifierJob>(32);
        let store = Arc::clone(&self.store);
        let in_flight = Arc::clone(&self.in_flight);
        let backend_slot = Arc::clone(&self.backend);
        let path = self.path.clone();
        let _ = std::thread::Builder::new()
            .name("process-classifier".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let backend = backend_slot.read().clone();
                    if let Some(be) = backend {
                        if let Some(cls) = be.classify(&job.process, &job.exe_path, &job.title) {
                            Self::insert_into_store(&store, &job.process, &job.exe_path, &job.title, cls);
                            let _ = Self::save_snapshot(&path, &store);
                        }
                    }
                    in_flight.lock().remove(&job.key);
                }
            });
        *guard = Some(tx.clone());
        tx
    }

    /// Strictly non-blocking lookup for the foreground perception loop.
    /// On cache miss with a configured backend, queues a single background classification job
    /// and returns `None` immediately so the perception loop never stalls.
    pub fn lookup_or_schedule_async(
        &self,
        process: &str,
        exe_path: &str,
        title: &str,
    ) -> Option<ProcessClassification> {
        if process.trim().is_empty() {
            return None;
        }
        if let Some(hit) = self.lookup(process, exe_path, title) {
            return Some(hit);
        }
        if self.backend.read().is_none() {
            return None;
        }
        let key = process_classifier_cache_key(process, exe_path, title);
        {
            let mut inflight = self.in_flight.lock();
            if !inflight.insert(key.clone()) {
                return None;
            }
        }
        let tx = self.ensure_worker();
        let job = ClassifierJob {
            key: key.clone(),
            process: process.to_string(),
            exe_path: exe_path.to_string(),
            title: title.to_string(),
        };
        if tx.try_send(job).is_err() {
            self.in_flight.lock().remove(&key);
        }
        None
    }
}

// -- Foreground window, window enumeration & idle time ------------------------

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ForegroundSnapshot {
    pub hwnd: isize,
    pub pid: u32,
    pub process: String,
    pub title: String,
    pub fullscreen: bool,
    pub exe_path: String,
}

impl ForegroundSnapshot {
    pub fn new(process: impl Into<String>, title: impl Into<String>, fullscreen: bool) -> Self {
        Self {
            hwnd: 1,
            pid: 1,
            process: process.into().to_ascii_lowercase(),
            title: title.into(),
            fullscreen,
            exe_path: String::new(),
        }
    }
}

unsafe fn query_process_image(pid: u32) -> (String, String) {
    if pid == 0 {
        return (String::new(), String::new());
    }
    let hproc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
    if hproc.is_null() {
        return (String::new(), String::new());
    }
    let mut pbuf = [0u16; 1024];
    let mut plen = pbuf.len() as u32;
    let ok = QueryFullProcessImageNameW(hproc, 0, pbuf.as_mut_ptr(), &mut plen) != 0;
    CloseHandle(hproc);
    if !ok || plen == 0 {
        return (String::new(), String::new());
    }
    let full = String::from_utf16_lossy(&pbuf[..plen as usize]);
    let name = std::path::Path::new(&full)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    (name, full)
}

unsafe fn is_window_fullscreen(hwnd: HWND) -> bool {
    let mut cls_buf = [0u16; 64];
    let clen = GetClassNameW(hwnd, cls_buf.as_mut_ptr(), cls_buf.len() as i32);
    if clen > 0 {
        let cls = String::from_utf16_lossy(&cls_buf[..clen as usize]);
        if matches!(cls.as_str(), "Progman" | "WorkerW") {
            return false;
        }
    }
    let mut wr = RECT {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    if GetWindowRect(hwnd, &mut wr) == 0 {
        return false;
    }
    let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
    if monitor.is_null() {
        return false;
    }
    let mut mi = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        rcMonitor: RECT {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        },
        rcWork: RECT {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        },
        dwFlags: 0,
    };
    if GetMonitorInfoW(monitor, &mut mi) == 0 {
        return false;
    }
    let m = mi.rcMonitor;
    wr.left <= m.left + 2 && wr.top <= m.top + 2 && wr.right >= m.right - 2 && wr.bottom >= m.bottom - 2
}

unsafe fn snapshot_from_hwnd(hwnd: HWND) -> ForegroundSnapshot {
    if hwnd.is_null() {
        return ForegroundSnapshot::default();
    }
    let mut title_buf = vec![0u16; GetWindowTextLengthW(hwnd) as usize + 2];
    let tlen = GetWindowTextW(hwnd, title_buf.as_mut_ptr(), title_buf.len() as i32);
    let title = if tlen > 0 {
        String::from_utf16_lossy(&title_buf[..tlen as usize])
    } else {
        String::new()
    };
    let mut pid: u32 = 0;
    GetWindowThreadProcessId(hwnd, &mut pid);
    let (process, exe_path) = query_process_image(pid);
    let fullscreen = is_window_fullscreen(hwnd);
    ForegroundSnapshot {
        hwnd: hwnd as isize,
        pid,
        process,
        title,
        fullscreen,
        exe_path,
    }
}

pub fn foreground_window() -> ForegroundSnapshot {
    unsafe { snapshot_from_hwnd(GetForegroundWindow()) }
}

/// Enumerates visible top-level desktop windows with non-empty titles.
pub fn enumerate_visible_windows() -> Vec<ForegroundSnapshot> {
    unsafe extern "system" fn visit(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let out = &mut *(lparam as *mut Vec<ForegroundSnapshot>);
        if IsWindowVisible(hwnd) != 0 && IsIconic(hwnd) == 0 {
            let snap = snapshot_from_hwnd(hwnd);
            if !snap.title.is_empty() && !snap.process.is_empty() {
                out.push(snap);
            }
        }
        1
    }
    let mut out = Vec::new();
    unsafe {
        EnumWindows(Some(visit), &mut out as *mut Vec<ForegroundSnapshot> as LPARAM);
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct WindowRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl WindowRect {
    pub fn width(self) -> i32 {
        (self.right - self.left).max(0)
    }

    pub fn height(self) -> i32 {
        (self.bottom - self.top).max(0)
    }

    pub fn is_valid(self) -> bool {
        self.width() > 0 && self.height() > 0
    }
}

pub fn foreground_window_rect() -> Option<(i32, i32, i32, i32)> {
    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.is_null() {
            return None;
        }
        let mut wr = RECT {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        if GetWindowRect(hwnd, &mut wr) == 0 {
            return None;
        }
        if wr.right <= wr.left || wr.bottom <= wr.top {
            return None;
        }
        Some((wr.left, wr.top, wr.right, wr.bottom))
    }
}

/// Enumerates visible top-level desktop windows along with their screen rectangles.
pub fn enumerate_visible_window_rects() -> Vec<(ForegroundSnapshot, WindowRect)> {
    unsafe extern "system" fn visit(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let out = &mut *(lparam as *mut Vec<(ForegroundSnapshot, WindowRect)>);
        if IsWindowVisible(hwnd) != 0 && IsIconic(hwnd) == 0 {
            let snap = snapshot_from_hwnd(hwnd);
            if !snap.title.is_empty() && !snap.process.is_empty() {
                let mut wr = RECT {
                    left: 0,
                    top: 0,
                    right: 0,
                    bottom: 0,
                };
                if GetWindowRect(hwnd, &mut wr) != 0 {
                    let rect = WindowRect {
                        left: wr.left,
                        top: wr.top,
                        right: wr.right,
                        bottom: wr.bottom,
                    };
                    if rect.is_valid() {
                        out.push((snap, rect));
                    }
                }
            }
        }
        1
    }
    let mut out = Vec::new();
    unsafe {
        EnumWindows(
            Some(visit),
            &mut out as *mut Vec<(ForegroundSnapshot, WindowRect)> as LPARAM,
        );
    }
    out
}

/// Returns whether a process with the given executable name (case-insensitive) is currently running.
pub fn is_process_running(name: &str) -> bool {
    let target = name.to_ascii_lowercase();
    if target.is_empty() {
        return false;
    }
    let mut pids = vec![0u32; 2048];
    let mut needed = 0u32;
    let ok = unsafe {
        K32EnumProcesses(
            pids.as_mut_ptr(),
            (pids.len() * std::mem::size_of::<u32>()) as u32,
            &mut needed,
        )
    };
    if ok == 0 {
        return false;
    }
    let count = (needed as usize / std::mem::size_of::<u32>()).min(pids.len());
    for &pid in &pids[..count] {
        if pid == 0 {
            continue;
        }
        let (proc_name, _) = unsafe { query_process_image(pid) };
        if proc_name == target {
            return true;
        }
    }
    false
}

pub fn idle_seconds() -> f64 {
    unsafe {
        let mut info = LASTINPUTINFO {
            cbSize: std::mem::size_of::<LASTINPUTINFO>() as u32,
            dwTime: 0,
        };
        if GetLastInputInfo(&mut info) == 0 {
            return 0.0;
        }
        let now = GetTickCount();
        now.wrapping_sub(info.dwTime) as f64 / 1000.0
    }
}

pub type WindowAccess = Result<Option<ProcessClassification>, &'static str>;

pub fn window_access(
    policy: &PreferencePolicy,
    snap: &ForegroundSnapshot,
    classifier: Option<&ProcessClassifierCache>,
    password: bool,
) -> WindowAccess {
    if !policy.sees_screen {
        return Err("sees_screen_off");
    }
    if password || policy.blocks_window(&snap.process, &snap.title) {
        return Err("process_blocked");
    }
    if snap.pid == std::process::id() || is_wife_process(&snap.process)
        || snap.title == "WifeSpotlightBar" || snap.process.is_empty()
    {
        return Err("own_process");
    }
    let Some(cache) = classifier else { return Ok(None) };
    match cache.lookup_or_schedule_async(&snap.process, &snap.exe_path, &snap.title) {
        Some(c) if c.is_sensitive_privacy => Err("sensitive_window"),
        // When masking is required, an unready backend must never treat an unknown window as safe.
        None if policy.mask_ocr || cache.backend.read().is_some() => Err("classification_pending"),
        cls => Ok(cls),
    }
}

/// Capture thread independently re-verifies the active window. Tests and headless callers do not access the real desktop.
pub fn capture_window(
    policy: &PreferencePolicy,
    process: &str,
    title: &str,
) -> Result<Option<ForegroundSnapshot>, &'static str> {
    if policy.blocks_window(process, title) {
        return Err("process_blocked");
    }
    let Some(cache) = ACTIVE_CLASSIFIER.read().clone() else {
        return Ok(None);
    };
    let fg = foreground_window();
    if !fg.process.eq_ignore_ascii_case(process) || fg.title != title {
        return Err("window_changed");
    }
    window_access(policy, &fg, Some(&cache), false)?;
    Ok(Some(fg))
}

pub fn apply_window_policy(
    snap: &ForegroundSnapshot,
    policy: &PreferencePolicy,
) -> Option<(String, String, String)> {
    let cache = ACTIVE_CLASSIFIER.read().clone();
    let cls = window_access(policy, snap, cache.as_deref(), false).ok()?;
    let title = policy.redact_window_title(&snap.title);
    let cat = cls
        .map(|c| c.category)
        .or_else(|| wife_core::privacy::is_os_shell_process(&snap.process).then(|| "system".to_string()))
        .unwrap_or_else(|| "other".to_string());
    Some((snap.process.clone(), title, cat))
}
