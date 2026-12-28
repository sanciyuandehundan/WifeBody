//! Native Win32 global hotkeys (`RegisterHotKey`) + right-Ctrl single-tap watcher (`WH_KEYBOARD_LL`).
//!
//! Pure `windows-sys` implementation matching `WifeBody/ui/hotkey_manager.py`:
//! - Standard combinations (`ctrl+shift+r`, `alt+space`, etc.) use `RegisterHotKey` with `MOD_NOREPEAT`.
//! - Standalone right Ctrl (`rctrl`) uses a low-level keyboard hook + `TapWatcher` so single tap
//!   triggers while combinations like `RCtrl+C` remain completely unaffected.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

pub const MOD_ALT: u32 = 0x0001;
pub const MOD_CONTROL: u32 = 0x0002;
pub const MOD_SHIFT: u32 = 0x0004;
pub const MOD_WIN: u32 = 0x0008;
pub const MOD_NOREPEAT: u32 = 0x4000;

pub const VK_RCONTROL: u32 = 0xA3;
/// Default global hotkey combination for toggling the ephemeral Recent Dialogue Light-Recap.
pub const DEFAULT_HOTKEY_TOGGLE_RECAP: &str = "alt+r";

pub type HotkeyCallback = Arc<dyn Fn() + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotkeySpec {
    pub modifiers: u32,
    pub vk: u32,
}

/// Returns whether a hotkey text represents a standalone tap key (e.g. `"rctrl"`).
pub fn is_tap(text: &str) -> bool {
    tap_vk(text).is_some()
}

/// Resolves a standalone tap hotkey name to its Win32 virtual-key code.
pub fn tap_vk(text: &str) -> Option<u32> {
    let norm: String = text
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_ascii_lowercase();
    match norm.as_str() {
        "rctrl" | "rightctrl" | "right_ctrl" | "ctrl_r" => Some(VK_RCONTROL),
        _ => None,
    }
}

/// Parses a human-readable hotkey string such as `"ctrl+shift+r"` or `"alt+space"` into a Win32
/// `RegisterHotKey` specification (always includes `MOD_NOREPEAT`).
/// Returns `None` for empty strings, standalone tap keys, or invalid combinations lacking a main key.
pub fn parse_hotkey(text: &str) -> Option<HotkeySpec> {
    let compact: String = text
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_ascii_lowercase();
    if compact.is_empty() || tap_vk(&compact).is_some() {
        return None;
    }

    let mut mods = MOD_NOREPEAT;
    let mut vk = 0u32;

    for part in compact.split('+') {
        if part.is_empty() {
            continue;
        }
        match part {
            "alt" => mods |= MOD_ALT,
            "ctrl" | "control" => mods |= MOD_CONTROL,
            "shift" => mods |= MOD_SHIFT,
            "win" | "windows" | "meta" | "super" => mods |= MOD_WIN,
            other => {
                let parsed = parse_virtual_key(other)?;
                vk = parsed;
            }
        }
    }

    if vk == 0 {
        None
    } else {
        Some(HotkeySpec { modifiers: mods, vk })
    }
}

/// Parses a Recent Dialogue Light-Recap hotkey string into a Win32 `HotkeySpec`.
pub fn parse_recap_hotkey(text: &str) -> Option<HotkeySpec> {
    parse_hotkey(text)
}

/// Resolves the active Recent Dialogue Light-Recap hotkey:
/// - `None` falls back to `DEFAULT_HOTKEY_TOGGLE_RECAP` (`"alt+r"`).
/// - `Some("")` explicitly disables the recap hotkey.
/// - `Some(custom)` parses the custom key combination.
pub fn resolve_recap_hotkey(configured: Option<&str>) -> Option<HotkeySpec> {
    match configured {
        None => parse_recap_hotkey(DEFAULT_HOTKEY_TOGGLE_RECAP),
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                parse_recap_hotkey(trimmed)
            }
        }
    }
}

fn parse_virtual_key(token: &str) -> Option<u32> {
    let code = match token {
        "space" => 0x20,
        "enter" | "return" => 0x0D,
        "esc" | "escape" => 0x1B,
        "tab" => 0x09,
        "backspace" | "bksp" => 0x08,
        "delete" | "del" => 0x2E,
        "insert" | "ins" => 0x2D,
        "home" => 0x24,
        "end" => 0x23,
        "up" => 0x26,
        "down" => 0x28,
        "left" => 0x25,
        "right" => 0x27,
        "-" | "minus" => 0xBD,
        "=" | "equal" => 0xBB,
        "[" => 0xDB,
        "]" => 0xDD,
        ";" => 0xBA,
        "'" => 0xDE,
        "," => 0xBC,
        "." => 0xBE,
        "/" => 0xBF,
        "`" => 0xC0,
        _ => {
            if let Some(rest) = token.strip_prefix('f') {
                if let Ok(n) = rest.parse::<u32>() {
                    if (1..=12).contains(&n) {
                        return Some(0x6F + n);
                    }
                }
            }
            if token.len() == 1 {
                let b = token.as_bytes()[0];
                if b.is_ascii_alphanumeric() {
                    return Some(b.to_ascii_uppercase() as u32);
                }
            }
            return None;
        }
    };
    Some(code)
}

/// Pure state machine for standalone modifier tap detection (e.g. single tap on right Ctrl).
///
/// Guarantees that pressing any other key while the watched key is held cancels the tap,
/// so shortcuts like `RCtrl+C` continue to work normally without false triggers.
#[derive(Debug, Default)]
pub struct TapWatcher {
    watched_vks: Vec<u32>,
    held: Option<u32>,
    alone: bool,
}

impl TapWatcher {
    pub fn new(watched_vks: Vec<u32>) -> Self {
        Self {
            watched_vks,
            held: None,
            alone: false,
        }
    }

    pub fn press(&mut self, vk: u32) {
        if !self.watched_vks.contains(&vk) {
            self.alone = false;
        } else if self.held != Some(vk) {
            self.held = Some(vk);
            self.alone = true;
        }
    }

    /// Returns `Some(vk)` if `vk` was pressed and released cleanly with no other key in between.
    pub fn release(&mut self, vk: u32) -> Option<u32> {
        if self.held == Some(vk) {
            self.held = None;
            let triggered = self.alone;
            self.alone = false;
            if triggered {
                return Some(vk);
            }
        }
        None
    }

    pub fn reset(&mut self) {
        self.held = None;
        self.alone = false;
    }
}

/// Native Win32 global hotkey manager running on a dedicated hidden message thread.
pub struct HotkeyManager {
    pub(crate) hold: Option<(HotkeySpec, Arc<dyn Fn(bool) + Send + Sync>)>,
    hold_worker: Mutex<Option<JoinHandle<()>>>,
    bindings: Vec<(String, HotkeyCallback)>,
    running: Arc<AtomicBool>,
    queue_ready: Arc<AtomicBool>,
    thread_id: Arc<AtomicU32>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl HotkeyManager {
    pub fn new(bindings: Vec<(String, HotkeyCallback)>) -> Self {
        let filtered = bindings
            .into_iter()
            .filter(|(k, _)| !k.trim().is_empty())
            .collect();
        Self {
            bindings: filtered,
            hold: None,
            hold_worker: Mutex::new(None),
            running: Arc::new(AtomicBool::new(false)),
            queue_ready: Arc::new(AtomicBool::new(false)),
            thread_id: Arc::new(AtomicU32::new(0)),
            worker: Mutex::new(None),
        }
    }

    pub fn bind_hold(&mut self, text: &str, callback: Arc<dyn Fn(bool) + Send + Sync>) {
        self.hold = parse_hotkey(text).or_else(|| tap_vk(text).map(|vk| HotkeySpec { vk, modifiers: 0 }))
            .map(|spec| (spec, callback));
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn start(&self) {
        let mut guard = self.worker.lock();
        if guard.is_some() || (self.bindings.is_empty() && self.hold.is_none()) {
            return;
        }
        self.running.store(true, Ordering::SeqCst);
        self.queue_ready.store(false, Ordering::SeqCst);
        self.thread_id.store(0, Ordering::SeqCst);
        #[cfg(windows)]
        if let Some((spec, cb)) = self.hold.clone() {
            let running = self.running.clone();
            *self.hold_worker.lock() = Some(std::thread::spawn(move || {
                use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
                let pressed = |vk: u32| unsafe { GetAsyncKeyState(vk as i32) < 0 };
                let mut held = false;
                while running.load(Ordering::Acquire) {
                    let down = pressed(spec.vk)
                        && [(MOD_CONTROL, 0x11), (MOD_SHIFT, 0x10), (MOD_ALT, 0x12)]
                            .iter().all(|&(flag, key)| spec.modifiers & flag == 0 || pressed(key))
                        && (spec.modifiers & MOD_WIN == 0 || pressed(0x5b) || pressed(0x5c));
                    if down != held {
                        held = down;
                        cb(down);
                    }
                    std::thread::sleep(std::time::Duration::from_millis(16));
                }
                if held { cb(false); }
            }));
        }
        let bindings = self.bindings.clone();
        let running = Arc::clone(&self.running);
        let queue_ready = Arc::clone(&self.queue_ready);
        let thread_id = Arc::clone(&self.thread_id);

        let handle = std::thread::Builder::new()
            .name("wife-hotkeys".into())
            .spawn(move || {
                #[cfg(windows)]
                win32::run_hotkey_loop(bindings, running, queue_ready, thread_id);
                #[cfg(not(windows))]
                {
                    let _ = (bindings, queue_ready, thread_id);
                    running.store(false, Ordering::SeqCst);
                }
            })
            .ok();
        *guard = handle;
    }

    pub fn stop(&self) {
        self.running.store(false, Ordering::SeqCst);
        #[cfg(windows)]
        let post_quit = || {
            if !self.queue_ready.load(Ordering::Acquire) {
                return false;
            }
            let tid = self.thread_id.load(Ordering::Acquire);
            if tid != 0 {
                unsafe {
                    windows_sys::Win32::UI::WindowsAndMessaging::PostThreadMessageW(
                        tid,
                        windows_sys::Win32::UI::WindowsAndMessaging::WM_QUIT,
                        0,
                        0,
                    ) != 0
                }
            } else {
                false
            }
        };
        #[cfg(windows)]
        let _ = post_quit();

        if let Some(handle) = self.hold_worker.lock().take() {
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
            while !handle.is_finished() && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            if handle.is_finished() {
                let _ = handle.join();
            }
        }
        if let Some(handle) = self.worker.lock().take() {
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
            while !handle.is_finished() && std::time::Instant::now() < deadline {
                #[cfg(windows)]
                let _ = post_quit();
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            if handle.is_finished() {
                let _ = handle.join();
            }
        }
        self.queue_ready.store(false, Ordering::SeqCst);
        self.thread_id.store(0, Ordering::SeqCst);
    }
}

impl Drop for HotkeyManager {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(windows)]
mod win32 {
    use super::*;
    use std::ptr;
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
    use windows_sys::Win32::System::Threading::GetCurrentThreadId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{RegisterHotKey, UnregisterHotKey};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, DispatchMessageW, GetMessageW, PeekMessageW, SetWindowsHookExW,
        TranslateMessage, UnhookWindowsHookEx, HHOOK, KBDLLHOOKSTRUCT, MSG, WH_KEYBOARD_LL,
        WM_HOTKEY, WM_KEYDOWN, WM_KEYUP, WM_SYSKEYDOWN, WM_SYSKEYUP,
    };

    struct HookState {
        watcher: TapWatcher,
        callbacks: HashMap<u32, HotkeyCallback>,
    }

    fn hook_state() -> &'static Mutex<Option<HookState>> {
        static STATE: OnceLock<Mutex<Option<HookState>>> = OnceLock::new();
        STATE.get_or_init(|| Mutex::new(None))
    }

    unsafe extern "system" fn ll_keyboard_proc(
        code: i32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if code >= 0 && lparam != 0 {
            let info = &*(lparam as *const KBDLLHOOKSTRUCT);
            let vk = info.vkCode;
            let msg = wparam as u32;
            let triggered_cb: Option<HotkeyCallback> = {
                let mut guard = hook_state().lock();
                if let Some(st) = guard.as_mut() {
                    match msg {
                        WM_KEYDOWN | WM_SYSKEYDOWN => {
                            st.watcher.press(vk);
                            None
                        }
                        WM_KEYUP | WM_SYSKEYUP => st
                            .watcher
                            .release(vk)
                            .and_then(|fired| st.callbacks.get(&fired).cloned()),
                        _ => None,
                    }
                } else {
                    None
                }
            };
            if let Some(cb) = triggered_cb {
                // Dispatch off the low-level hook callback to avoid blocking Windows input queue
                std::thread::spawn(move || {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb()));
                });
            }
        }
        CallNextHookEx(ptr::null_mut(), code, wparam, lparam)
    }

    pub fn run_hotkey_loop(
        bindings: Vec<(String, HotkeyCallback)>,
        running: Arc<AtomicBool>,
        queue_ready: Arc<AtomicBool>,
        thread_id: Arc<AtomicU32>,
    ) {
        let tid = unsafe { GetCurrentThreadId() };
        // Force-create thread message queue BEFORE advertising readiness so PostThreadMessageW never races.
        let mut msg: MSG = unsafe { std::mem::zeroed() };
        unsafe { PeekMessageW(&mut msg, ptr::null_mut(), 0, 0, 0) };
        thread_id.store(tid, Ordering::Release);
        queue_ready.store(true, Ordering::Release);

        if !running.load(Ordering::Acquire) {
            queue_ready.store(false, Ordering::Release);
            return;
        }

        let mut registered: Vec<(i32, HotkeyCallback)> = Vec::new();
        let mut tap_callbacks: HashMap<u32, HotkeyCallback> = HashMap::new();

        for (idx, (text, cb)) in bindings.into_iter().enumerate() {
            if let Some(vk) = tap_vk(&text) {
                tap_callbacks.insert(vk, cb);
            } else if let Some(spec) = parse_hotkey(&text) {
                let id = (idx + 1) as i32;
                let ok = unsafe { RegisterHotKey(ptr::null_mut(), id, spec.modifiers, spec.vk) };
                if ok != 0 {
                    registered.push((id, cb));
                } else {
                    tracing::warn!("global hotkey registration failed (may be in use): {text}");
                }
            } else {
                tracing::warn!("unrecognized hotkey binding: {text}");
            }
        }

        let mut hook: HHOOK = ptr::null_mut();
        if !tap_callbacks.is_empty() {
            let vks: Vec<u32> = tap_callbacks.keys().copied().collect();
            *hook_state().lock() = Some(HookState {
                watcher: TapWatcher::new(vks),
                callbacks: tap_callbacks,
            });
            hook = unsafe {
                SetWindowsHookExW(WH_KEYBOARD_LL, Some(ll_keyboard_proc), ptr::null_mut(), 0)
            };
            if hook.is_null() {
                tracing::warn!("WH_KEYBOARD_LL registration failed; Right Ctrl tap hotkey unavailable");
                *hook_state().lock() = None;
            }
        }

        while running.load(Ordering::Relaxed) {
            let ret = unsafe { GetMessageW(&mut msg, ptr::null_mut(), 0, 0) };
            if ret <= 0 {
                break;
            }
            if msg.message == WM_HOTKEY {
                let id = msg.wParam as i32;
                if let Some((_, cb)) = registered.iter().find(|(rid, _)| *rid == id) {
                    let cb = Arc::clone(cb);
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb()));
                }
            } else {
                unsafe {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
        }

        if !hook.is_null() {
            unsafe { UnhookWindowsHookEx(hook) };
            *hook_state().lock() = None;
        }
        for (id, _) in registered {
            unsafe { UnregisterHotKey(ptr::null_mut(), id) };
        }
        queue_ready.store(false, Ordering::Release);
        running.store(false, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hotkey_manager_start_stop_never_hangs_on_queue_race() {
        // Unrecognized binding spawns the real message-loop thread without registering any OS hotkey or hook.
        for _ in 0..8 {
            let mgr = HotkeyManager::new(vec![(
                "unrecognized_noop_binding".to_string(),
                Arc::new(|| {}),
            )]);
            let started = std::time::Instant::now();
            mgr.start();
            mgr.stop();
            assert!(
                started.elapsed() < std::time::Duration::from_millis(600),
                "HotkeyManager::stop() must finish promptly without hanging on message-queue startup"
            );
            assert!(!mgr.is_running());
        }
    }

    #[test]
    fn test_parse_hotkey_and_tap_recognition() {
        assert!(is_tap("rctrl"));
        assert!(is_tap(" RCtrl "));
        assert_eq!(tap_vk("rctrl"), Some(VK_RCONTROL));
        assert_eq!(parse_hotkey("rctrl"), None);

        let spec = parse_hotkey("ctrl+shift+r").expect("valid combo");
        assert_eq!(spec.modifiers, MOD_NOREPEAT | MOD_CONTROL | MOD_SHIFT);
        assert_eq!(spec.vk, b'R' as u32);

        let f_spec = parse_hotkey(" Alt + F12 ").expect("valid fn combo");
        assert_eq!(f_spec.modifiers, MOD_NOREPEAT | MOD_ALT);
        assert_eq!(f_spec.vk, 0x7B);

        let sp = parse_hotkey("ctrl+space").expect("space combo");
        assert_eq!(sp.vk, 0x20);

        assert_eq!(parse_hotkey(""), None);
        assert_eq!(parse_hotkey("ctrl+shift"), None);
    }

    #[test]
    fn test_tap_watcher_single_tap_vs_combo() {
        let mut w = TapWatcher::new(vec![VK_RCONTROL]);

        // Clean single tap triggers once
        w.press(VK_RCONTROL);
        assert_eq!(w.release(VK_RCONTROL), Some(VK_RCONTROL));

        // Key-repeat while holding still triggers once on release
        w.press(VK_RCONTROL);
        w.press(VK_RCONTROL);
        w.press(VK_RCONTROL);
        assert_eq!(w.release(VK_RCONTROL), Some(VK_RCONTROL));

        // RCtrl + C must NOT trigger tap
        w.press(VK_RCONTROL);
        w.press(b'C' as u32);
        assert_eq!(w.release(b'C' as u32), None);
        assert_eq!(w.release(VK_RCONTROL), None);

        // Next clean tap works again
        w.press(VK_RCONTROL);
        assert_eq!(w.release(VK_RCONTROL), Some(VK_RCONTROL));
    }

    #[test]
    fn test_recap_hotkey_default_custom_and_disabled() {
        let default_spec = resolve_recap_hotkey(None).expect("default recap hotkey");
        assert_eq!(default_spec.modifiers, MOD_NOREPEAT | MOD_ALT);
        assert_eq!(default_spec.vk, b'R' as u32);

        let custom_spec = resolve_recap_hotkey(Some("ctrl+alt+h")).expect("custom recap hotkey");
        assert_eq!(
            custom_spec.modifiers,
            MOD_NOREPEAT | MOD_CONTROL | MOD_ALT
        );
        assert_eq!(custom_spec.vk, b'H' as u32);

        assert_eq!(resolve_recap_hotkey(Some("")), None);
        assert_eq!(resolve_recap_hotkey(Some("   ")), None);
    }
}
