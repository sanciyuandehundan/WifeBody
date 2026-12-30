use anyhow::{bail, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use wife_mind::policy::{EffectivePolicy, PolicyAuthority, PreferencePolicy};
use windows_sys::Win32::Foundation::{CloseHandle, BOOL, HWND, LPARAM};
use windows_sys::Win32::System::Threading::{
    OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    MapVirtualKeyW, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBDINPUT,
    KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE, MAPVK_VK_TO_VSC,
    MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP,
    MOUSEEVENTF_MOVE, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_WHEEL, MOUSEINPUT,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetForegroundWindow, GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId, IsWindowVisible,
    PostMessageW, SetCursorPos, SetForegroundWindow, SetWindowPos, ShowWindow, SWP_NOACTIVATE,
    SWP_NOSIZE, SWP_NOZORDER, SW_RESTORE, WM_CLOSE,
};

pub const BLOCKED_GAME_COMBOS: &[&str] = &[
    "alt+f4",
    "ctrl+alt+del",
    "ctrl+alt+delete",
    "alt+tab",
    "ctrl+shift+esc",
];

pub const BLOCKED_GAME_SINGLE_KEYS: &[&str] = &["win", "lwin", "rwin", "meta", "super"];

/// One Windows volume key press changes volume by 2%; 5 presses (~10%) per logical step.
pub const VOLUME_KEYS_A_STEP: usize = 5;

/// Process-level privacy check (zero title guessing).
/// Delegates to OS credential prompts (`wife_core::privacy::is_private_process`) and the
/// unified `ProcessClassifierCache` (user deny-lists are checked separately via `PreferencePolicy`).
pub fn is_sensitive_window(title: &str, process: &str) -> bool {
    is_sensitive_window_with_path(title, process, "")
}

pub fn is_sensitive_window_with_path(title: &str, process: &str, exe_path: &str) -> bool {
    if wife_core::privacy::is_private_process(process) {
        return true;
    }
    crate::drivers::win32_window::cached_process_classification(process, exe_path, title)
        .is_some_and(|c| c.is_sensitive_privacy)
}

pub fn media_vk(action: &str) -> Option<u16> {
    match action.trim().to_ascii_lowercase().as_str() {
        "mute" => Some(0xAD),
        "down" => Some(0xAE),
        "up" => Some(0xAF),
        "next" => Some(0xB0),
        "previous" => Some(0xB1),
        "stop" => Some(0xB2),
        "play_pause" | "play" | "pause" => Some(0xB3),
        _ => None,
    }
}

pub fn vk_for_key(name: &str) -> Option<(u16, bool)> {
    let k = name.trim().to_ascii_lowercase();
    if k.len() == 1 {
        let ch = k.chars().next().unwrap();
        if ch.is_ascii_lowercase() {
            return Some(((ch.to_ascii_uppercase()) as u16, false));
        }
        if ch.is_ascii_digit() {
            return Some((ch as u16, false));
        }
    }
    if let Some(rest) = k.strip_prefix('f') {
        if let Ok(n) = rest.parse::<u16>() {
            if (1..=12).contains(&n) {
                return Some((0x6F + n, false));
            }
        }
    }
    match k.as_str() {
        "space" => Some((0x20, false)),
        "enter" | "return" => Some((0x0D, false)),
        "esc" | "escape" => Some((0x1B, false)),
        "tab" => Some((0x09, false)),
        "backspace" => Some((0x08, false)),
        "shift" => Some((0x10, false)),
        "lshift" => Some((0xA0, false)),
        "ctrl" => Some((0x11, false)),
        "lctrl" => Some((0xA2, false)),
        "alt" => Some((0x12, false)),
        "lalt" => Some((0xA4, false)),
        "left" => Some((0x25, true)),
        "up" => Some((0x26, true)),
        "right" => Some((0x27, true)),
        "down" => Some((0x28, true)),
        _ => None,
    }
}

pub fn is_blocked_hotkey(keys: &[&str]) -> bool {
    if keys
        .iter()
        .any(|k| BLOCKED_GAME_SINGLE_KEYS.contains(&k.trim().to_ascii_lowercase().as_str()))
    {
        return true;
    }
    let combo: String = keys
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join("+");
    BLOCKED_GAME_COMBOS.contains(&combo.as_str())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

impl MouseButton {
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "" | "left" => Ok(Self::Left),
            "right" => Ok(Self::Right),
            "middle" => Ok(Self::Middle),
            other => bail!("{}", wife_i18n::his().fmt_error_svc_pc_bad_button(other)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MouseEvent {
    MoveTo { x: i32, y: i32 },
    MoveRel { dx: i32, dy: i32 },
    Click {
        button: MouseButton,
        x: Option<i32>,
        y: Option<i32>,
    },
    ButtonDown { button: MouseButton },
    ButtonUp { button: MouseButton },
    Scroll { delta: i32 },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowInfo {
    pub hwnd: isize,
    pub title: String,
    pub process: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyStroke {
    pub vk: u16,
    pub extended: bool,
    pub key_up: bool,
    pub use_scancode: bool,
}

impl KeyStroke {
    pub const fn press(vk: u16, flags: KeyStrokeFlags) -> Self {
        Self {
            vk,
            extended: flags.extended,
            key_up: false,
            use_scancode: flags.use_scancode,
        }
    }

    pub const fn release(vk: u16, flags: KeyStrokeFlags) -> Self {
        Self {
            vk,
            extended: flags.extended,
            key_up: true,
            use_scancode: flags.use_scancode,
        }
    }

    pub const fn simple_down(vk: u16) -> Self {
        Self {
            vk,
            extended: false,
            key_up: false,
            use_scancode: false,
        }
    }

    pub const fn simple_up(vk: u16) -> Self {
        Self {
            vk,
            extended: false,
            key_up: true,
            use_scancode: false,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct KeyStrokeFlags {
    pub extended: bool,
    pub use_scancode: bool,
}

pub trait InputBackend: Send + Sync {
    fn foreground(&self) -> (isize, String, String);
    fn foreground_snapshot(&self) -> crate::drivers::win32_window::ForegroundSnapshot {
        let (hwnd, process, title) = self.foreground();
        crate::drivers::win32_window::ForegroundSnapshot { hwnd, process, title, ..Default::default() }
    }
    fn send_vk(&self, stroke: KeyStroke) -> Result<()>;

    fn send_mouse(&self, _event: MouseEvent) -> Result<()> {
        Ok(())
    }

    fn enum_windows(&self) -> Vec<WindowInfo> {
        Vec::new()
    }

    fn focus_window(&self, _hwnd: isize) -> Result<()> {
        Ok(())
    }

    fn close_window(&self, _hwnd: isize, _expected_pid: u32) -> Result<bool> {
        Ok(false)
    }

    /// Targeted WinRT SMTC media control (`play`, `pause`, `play_pause`, `next`, `previous`, `stop`).
    /// Returns `Ok(true)` when handled directly by SMTC without global media keystrokes.
    fn smtc_media_control(&self, _action: &str) -> Result<bool> {
        Ok(false)
    }

    fn sleep(&self, dur: Duration) {
        if !dur.is_zero() {
            std::thread::sleep(dur);
        }
    }
}

#[derive(Default)]
pub struct MockInputBackend {
    pub fg_hwnd: Mutex<isize>,
    pub fg_process: Mutex<String>,
    pub fg_title: Mutex<String>,
    pub sent_events: Mutex<Vec<(u16, bool, bool)>>,
    pub mouse_events: Mutex<Vec<MouseEvent>>,
    pub windows: Mutex<Vec<WindowInfo>>,
    pub focused_hwnds: Mutex<Vec<isize>>,
    pub closed_hwnds: Mutex<Vec<isize>>,
    pub slept_ms: Mutex<Vec<u64>>,
}

impl InputBackend for MockInputBackend {
    fn foreground_snapshot(&self) -> crate::drivers::win32_window::ForegroundSnapshot {
        let (hwnd, process, title) = self.foreground();
        crate::drivers::win32_window::ForegroundSnapshot { hwnd, pid: 1, process, title, ..Default::default() }
    }

    fn foreground(&self) -> (isize, String, String) {
        let hwnd = *self.fg_hwnd.lock();
        (
            if hwnd == 0 { 1 } else { hwnd },
            self.fg_process.lock().clone(),
            self.fg_title.lock().clone(),
        )
    }

    fn send_vk(&self, stroke: KeyStroke) -> Result<()> {
        self.sent_events
            .lock()
            .push((stroke.vk, stroke.extended, stroke.key_up));
        Ok(())
    }

    fn send_mouse(&self, event: MouseEvent) -> Result<()> {
        self.mouse_events.lock().push(event);
        Ok(())
    }

    fn enum_windows(&self) -> Vec<WindowInfo> {
        self.windows.lock().clone()
    }

    fn focus_window(&self, hwnd: isize) -> Result<()> {
        self.focused_hwnds.lock().push(hwnd);
        Ok(())
    }

    fn close_window(&self, hwnd: isize, expected_pid: u32) -> Result<bool> {
        if self.foreground().0 != hwnd || expected_pid != 1 { return Ok(false); }
        self.closed_hwnds.lock().push(hwnd);
        Ok(true)
    }

    fn sleep(&self, dur: Duration) {
        self.slept_ms.lock().push(dur.as_millis() as u64);
    }
}

pub struct Win32InputBackend;

impl Win32InputBackend {
    fn send_mouse_input(dx: i32, dy: i32, mouse_data: u32, flags: u32) -> Result<()> {
        unsafe {
            let inp = INPUT {
                r#type: INPUT_MOUSE,
                Anonymous: INPUT_0 {
                    mi: MOUSEINPUT {
                        dx,
                        dy,
                        mouseData: mouse_data,
                        dwFlags: flags,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            };
            if SendInput(1, &inp, std::mem::size_of::<INPUT>() as i32) != 1 {
                bail!("SendInput(mouse) failed");
            }
            Ok(())
        }
    }

    fn button_flags(button: MouseButton) -> (u32, u32) {
        match button {
            MouseButton::Left => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
            MouseButton::Right => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
            MouseButton::Middle => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
        }
    }
}

fn process_name_for_pid(pid: u32) -> String {
    if pid == 0 {
        return String::new();
    }
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return String::new();
        }
        let mut buf = [0u16; 512];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut len);
        CloseHandle(handle);
        if ok == 0 || len == 0 {
            return String::new();
        }
        let full = String::from_utf16_lossy(&buf[..len as usize]);
        std::path::Path::new(&full)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or(full)
    }
}

impl InputBackend for Win32InputBackend {
    fn foreground_snapshot(&self) -> crate::drivers::win32_window::ForegroundSnapshot {
        crate::drivers::win32_window::foreground_window()
    }

    fn foreground(&self) -> (isize, String, String) {
        let s = crate::drivers::win32_window::foreground_window();
        (s.hwnd, s.process, s.title)
    }

    fn send_vk(&self, stroke: KeyStroke) -> Result<()> {
        let KeyStroke {
            vk,
            extended,
            key_up,
            use_scancode,
        } = stroke;
        unsafe {
            let mut flags = 0u32;
            let mut w_vk = vk;
            let mut w_scan = 0u16;
            if use_scancode {
                w_scan = MapVirtualKeyW(vk as u32, MAPVK_VK_TO_VSC) as u16;
                w_vk = 0;
                flags |= KEYEVENTF_SCANCODE;
            }
            if extended {
                flags |= KEYEVENTF_EXTENDEDKEY;
            }
            if key_up {
                flags |= KEYEVENTF_KEYUP;
            }
            let inp = INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: w_vk,
                        wScan: w_scan,
                        dwFlags: flags,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            };
            let sent = SendInput(1, &inp, std::mem::size_of::<INPUT>() as i32);
            if sent != 1 {
                bail!("SendInput failed");
            }
            Ok(())
        }
    }

    fn send_mouse(&self, event: MouseEvent) -> Result<()> {
        match event {
            MouseEvent::MoveTo { x, y } => unsafe {
                if SetCursorPos(x, y) == 0 {
                    bail!("SetCursorPos failed");
                }
                Ok(())
            },
            MouseEvent::MoveRel { dx, dy } => Self::send_mouse_input(dx, dy, 0, MOUSEEVENTF_MOVE),
            MouseEvent::Click { button, x, y } => {
                if let (Some(px), Some(py)) = (x, y) {
                    unsafe {
                        let _ = SetCursorPos(px, py);
                    }
                }
                let (down, up) = Self::button_flags(button);
                Self::send_mouse_input(0, 0, 0, down)?;
                Self::send_mouse_input(0, 0, 0, up)
            }
            MouseEvent::ButtonDown { button } => {
                let (down, _) = Self::button_flags(button);
                Self::send_mouse_input(0, 0, 0, down)
            }
            MouseEvent::ButtonUp { button } => {
                let (_, up) = Self::button_flags(button);
                Self::send_mouse_input(0, 0, 0, up)
            }
            MouseEvent::Scroll { delta } => {
                Self::send_mouse_input(0, 0, delta as u32, MOUSEEVENTF_WHEEL)
            }
        }
    }

    fn enum_windows(&self) -> Vec<WindowInfo> {
        unsafe extern "system" fn visit(hwnd: HWND, lparam: LPARAM) -> BOOL {
            if IsWindowVisible(hwnd) == 0 {
                return 1;
            }
            let len = GetWindowTextLengthW(hwnd);
            if len <= 0 {
                return 1;
            }
            let mut buf = vec![0u16; (len + 1) as usize];
            let copied = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
            let title = String::from_utf16_lossy(&buf[..copied.max(0) as usize])
                .trim()
                .to_string();
            if title.is_empty() {
                return 1;
            }
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, &mut pid);
            let list = &mut *(lparam as *mut Vec<WindowInfo>);
            list.push(WindowInfo {
                hwnd: hwnd as isize,
                title,
                process: process_name_for_pid(pid),
            });
            1
        }
        let mut items = Vec::new();
        unsafe {
            EnumWindows(Some(visit), (&mut items as *mut Vec<WindowInfo>) as LPARAM);
        }
        items
    }

    fn focus_window(&self, hwnd: isize) -> Result<()> {
        if hwnd == 0 {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcPcBadHwnd));
        }
        unsafe {
            let h = hwnd as HWND;
            let _ = ShowWindow(h, SW_RESTORE);
            let _ = SetForegroundWindow(h);
            let _ = SetWindowPos(
                h,
                std::ptr::null_mut(),
                0,
                0,
                0,
                0,
                SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE,
            );
        }
        Ok(())
    }

    fn close_window(&self, hwnd: isize, expected_pid: u32) -> Result<bool> {
        if hwnd == 0 {
            return Ok(false);
        }
        unsafe {
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd as HWND, &mut pid);
            if pid == 0 || pid != expected_pid || pid == std::process::id() || GetForegroundWindow() != hwnd as HWND {
                return Ok(false);
            }
            Ok(PostMessageW(hwnd as HWND, WM_CLOSE, 0, 0) != 0)
        }
    }

    fn smtc_media_control(&self, action: &str) -> Result<bool> {
        crate::drivers::win32_smtc::try_smtc_media_control(action)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct HeldKey {
    vk: u16,
    extended: bool,
    use_scancode: bool,
}

/// Guarded host PC controller covering keyboard, mouse, hold/safe_release, scroll, volume/media,
/// and window focus/close. Enforces `PreferencePolicy::his_pc_control_allowed`, sensitive window
/// exclusions, and blocked high-risk hotkeys.
pub struct PcController {
    backend: Box<dyn InputBackend>,
    policy: Arc<PolicyAuthority>,
    held_keys: Mutex<HashSet<HeldKey>>,
    held_buttons: Mutex<HashSet<MouseButton>>,
    release_gen: AtomicU64,
}

impl PcController {
    /// Primary `PolicyAuthority`-guarded constructor. Reads live `Arc<EffectivePolicy>` on every call.
    pub fn with_policy_authority(
        backend: Box<dyn InputBackend>,
        policy: Arc<PolicyAuthority>,
    ) -> Self {
        Self {
            backend,
            policy,
            held_keys: Mutex::new(HashSet::new()),
            held_buttons: Mutex::new(HashSet::new()),
            release_gen: AtomicU64::new(0),
        }
    }

    /// Active revocation handler invoked whenever `PolicyAuthority` publishes a new policy.
    pub fn on_policy_update(&self, effective: &EffectivePolicy) {
        if !effective.preferences.his_pc_control_allowed {
            self.safe_release();
        }
    }

    pub fn policy(&self) -> PreferencePolicy {
        self.policy.snapshot().preferences.clone()
    }

    fn ensure_policy_allowed(&self) -> Result<PreferencePolicy> {
        let pol = self.policy.snapshot().preferences.clone();
        if !pol.his_pc_control_allowed {
            self.safe_release();
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcPcNotAllowed));
        }
        Ok(pol)
    }

    fn ensure_foreground_safe(&self, pol: &PreferencePolicy) -> Result<(isize, String, String)> {
        let (hwnd, proc_name, title) = self.backend.foreground();
        if is_sensitive_window(&title, &proc_name)
            || pol.is_process_blocked(&proc_name)
            || pol.is_process_blocked(&title)
        {
            self.safe_release();
            bail!("{}", wife_i18n::his().fmt_error_svc_pc_sensitive(&proc_name, &title));
        }
        Ok((hwnd, proc_name, title))
    }

    fn parse_combo_parts(keys: &[&str]) -> Result<Vec<(u16, bool)>> {
        if keys.is_empty() {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcPcEmptyKey));
        }
        if is_blocked_hotkey(keys) {
            bail!("{}", wife_i18n::his().fmt_error_svc_pc_forbidden_hotkey(&keys.join("+")));
        }
        let mut parsed = Vec::with_capacity(keys.len());
        for &k in keys {
            let Some(v) = vk_for_key(k) else {
                bail!("{}", wife_i18n::his().fmt_error_svc_pc_unknown_key(k));
            };
            parsed.push(v);
        }
        Ok(parsed)
    }

    pub fn press_key(&self, key: &str, game_scancode: bool) -> Result<()> {
        let pol = self.ensure_policy_allowed()?;
        self.ensure_foreground_safe(&pol)?;
        let parsed = Self::parse_combo_parts(&[key])?;
        let (vk, ext) = parsed[0];
        let fl = KeyStrokeFlags { extended: ext, use_scancode: game_scancode };
        self.backend.send_vk(KeyStroke::press(vk, fl))?;
        self.backend.send_vk(KeyStroke::release(vk, fl))?;
        Ok(())
    }

    pub fn press_combo(&self, keys: &[&str]) -> Result<()> {
        let pol = self.ensure_policy_allowed()?;
        self.ensure_foreground_safe(&pol)?;
        let parsed = Self::parse_combo_parts(keys)?;
        for &(vk, ext) in &parsed {
            self.backend.send_vk(KeyStroke::press(vk, KeyStrokeFlags { extended: ext, use_scancode: false }))?;
        }
        for &(vk, ext) in parsed.iter().rev() {
            self.backend.send_vk(KeyStroke::release(vk, KeyStrokeFlags { extended: ext, use_scancode: false }))?;
        }
        Ok(())
    }

    /// Press a key down and register it in `held_keys` so [`safe_release`] or `Drop` guarantees release.
    pub fn key_down(&self, key: &str, game_scancode: bool) -> Result<()> {
        let pol = self.ensure_policy_allowed()?;
        self.ensure_foreground_safe(&pol)?;
        let (vk, ext) = Self::parse_combo_parts(&[key])?[0];
        let hk = HeldKey {
            vk,
            extended: ext,
            use_scancode: game_scancode,
        };
        self.held_keys.lock().insert(hk);
        if let Err(err) = self.backend.send_vk(KeyStroke::press(vk, KeyStrokeFlags { extended: ext, use_scancode: game_scancode })) {
            self.held_keys.lock().remove(&hk);
            return Err(err);
        }
        Ok(())
    }

    /// Release a previously pressed key and clear it from `held_keys`.
    pub fn key_up(&self, key: &str, game_scancode: bool) -> Result<()> {
        let (vk, ext) = Self::parse_combo_parts(&[key])?[0];
        self.held_keys.lock().remove(&HeldKey {
            vk,
            extended: ext,
            use_scancode: game_scancode,
        });
        self.backend.send_vk(KeyStroke::release(vk, KeyStrokeFlags { extended: ext, use_scancode: game_scancode }))
    }

    /// Hold a key or `+`-separated combo for `duration_ms` (clamped 20..=2000ms), always releasing
    /// on completion, error, policy revoke, or concurrent [`safe_release`].
    pub fn hold_key(&self, key_expr: &str, duration_ms: u64, game_scancode: bool) -> Result<String> {
        let pol = self.ensure_policy_allowed()?;
        self.ensure_foreground_safe(&pol)?;
        let raw_parts: Vec<&str> = key_expr
            .split('+')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        let parsed = Self::parse_combo_parts(&raw_parts)?;
        let ms = duration_ms.clamp(20, 2000);
        let gen = self.release_gen.load(Ordering::SeqCst);

        let held: Vec<HeldKey> = parsed
            .iter()
            .map(|&(vk, ext)| HeldKey {
                vk,
                extended: ext,
                use_scancode: game_scancode,
            })
            .collect();
        {
            let mut guard = self.held_keys.lock();
            for &hk in &held {
                guard.insert(hk);
            }
        }

        let mut pressed = Vec::with_capacity(held.len());
        let mut send_err: Option<anyhow::Error> = None;
        for &hk in &held {
            match self.backend.send_vk(KeyStroke::press(hk.vk, KeyStrokeFlags { extended: hk.extended, use_scancode: hk.use_scancode })) {
                Ok(()) => pressed.push(hk),
                Err(e) => {
                    send_err = Some(e);
                    break;
                }
            }
        }

        if send_err.is_none() {
            let target = Duration::from_millis(ms);
            let start = Instant::now();
            // Sleep in bounded slices (capped at 100 slices so mock/no-op sleep terminates fast)
            let mut remaining = target;
            for _ in 0..100 {
                if remaining.is_zero() || self.release_gen.load(Ordering::SeqCst) != gen {
                    break;
                }
                let step = remaining.min(Duration::from_millis(20));
                self.backend.sleep(step);
                remaining = remaining.saturating_sub(step);
                if start.elapsed() >= target {
                    break;
                }
            }
        }

        // Always release every key that was pressed down.
        {
            let mut guard = self.held_keys.lock();
            for &hk in &held {
                guard.remove(&hk);
            }
        }
        for hk in pressed.into_iter().rev() {
            let _ = self.backend.send_vk(KeyStroke::release(hk.vk, KeyStrokeFlags { extended: hk.extended, use_scancode: hk.use_scancode }));
        }

        if let Some(e) = send_err {
            return Err(e);
        }
        Ok(wife_i18n::global().her().fmt_pcc_held_key(&raw_parts.join("+"), &ms.to_string()).into_string())
    }

    pub fn move_mouse_to(&self, x: i32, y: i32) -> Result<()> {
        let pol = self.ensure_policy_allowed()?;
        self.ensure_foreground_safe(&pol)?;
        self.backend.send_mouse(MouseEvent::MoveTo { x, y })
    }

    pub fn move_mouse_rel(&self, dx: i32, dy: i32) -> Result<String> {
        let pol = self.ensure_policy_allowed()?;
        self.ensure_foreground_safe(&pol)?;
        let cx = dx.clamp(-2000, 2000);
        let cy = dy.clamp(-2000, 2000);
        self.backend.send_mouse(MouseEvent::MoveRel { dx: cx, dy: cy })?;
        Ok(wife_i18n::global().her().fmt_pcc_moved_mouse(&cx.to_string(), &cy.to_string()).into_string())
    }

    pub fn mouse_click(&self, button: &str, x: Option<i32>, y: Option<i32>) -> Result<String> {
        let pol = self.ensure_policy_allowed()?;
        self.ensure_foreground_safe(&pol)?;
        let btn = MouseButton::parse(button)?;
        self.backend.send_mouse(MouseEvent::Click { button: btn, x, y })?;
        Ok(wife_i18n::global().her().fmt_pcc_clicked_mouse(&button.trim().to_ascii_lowercase()).into_string())
    }

    pub fn mouse_down(&self, button: &str) -> Result<()> {
        let pol = self.ensure_policy_allowed()?;
        self.ensure_foreground_safe(&pol)?;
        let btn = MouseButton::parse(button)?;
        self.held_buttons.lock().insert(btn);
        if let Err(err) = self.backend.send_mouse(MouseEvent::ButtonDown { button: btn }) {
            self.held_buttons.lock().remove(&btn);
            return Err(err);
        }
        Ok(())
    }

    pub fn mouse_up(&self, button: &str) -> Result<()> {
        let btn = MouseButton::parse(button)?;
        self.held_buttons.lock().remove(&btn);
        self.backend.send_mouse(MouseEvent::ButtonUp { button: btn })
    }

    /// Scroll mouse wheel (`delta > 0` scrolls up, `delta < 0` scrolls down; 120 = 1 notch).
    pub fn mouse_scroll(&self, delta: i32) -> Result<String> {
        let pol = self.ensure_policy_allowed()?;
        self.ensure_foreground_safe(&pol)?;
        let clamped = delta.clamp(-2400, 2400);
        self.backend.send_mouse(MouseEvent::Scroll { delta: clamped })?;
        Ok(wife_i18n::global().her().fmt_pcc_scrolled(&clamped.to_string()).into_string())
    }

    pub fn adjust_volume(&self, action: &str, steps: usize) -> Result<String> {
        let _pol = self.ensure_policy_allowed()?;
        let act = action.trim().to_ascii_lowercase();
        let Some(vk) = media_vk(&act).filter(|_| matches!(act.as_str(), "up" | "down" | "mute")) else {
            bail!("{}", wife_i18n::his().fmt_error_svc_pc_bad_vol_action(action));
        };
        if act == "mute" {
            self.backend.send_vk(KeyStroke::simple_down(vk))?;
            self.backend.send_vk(KeyStroke::simple_up(vk))?;
            return Ok(wife_i18n::global().her().text(wife_i18n::PromptKey::PccMuted).into_string());
        }
        let count = steps.clamp(1, 10);
        for _ in 0..(count * VOLUME_KEYS_A_STEP) {
            self.backend.send_vk(KeyStroke::simple_down(vk))?;
            self.backend.send_vk(KeyStroke::simple_up(vk))?;
        }
        let her = wife_i18n::global().her();
        let dir = her.text(if act == "up" { wife_i18n::PromptKey::PccVolUp } else { wife_i18n::PromptKey::PccVolDown });
        Ok(her.fmt_pcc_vol_changed(dir.as_str(), count as u32).into_string())
    }

    pub fn media_control(&self, action: &str) -> Result<String> {
        let _pol = self.ensure_policy_allowed()?;
        let act = action.trim().to_ascii_lowercase();
        let label = match act.as_str() {
            "play_pause" | "play" | "pause" => wife_i18n::global().her().text(wife_i18n::PromptKey::PccMediaPp).into_string(),
            "next" => wife_i18n::global().her().text(wife_i18n::PromptKey::PccMediaNext).into_string(),
            "previous" => wife_i18n::global().her().text(wife_i18n::PromptKey::PccMediaPrev).into_string(),
            "stop" => wife_i18n::global().her().text(wife_i18n::PromptKey::PccMediaStop).into_string(),
            _ => bail!("{}", wife_i18n::his().fmt_error_svc_pc_bad_media_action(action)),
        };
        if self.backend.smtc_media_control(&act).unwrap_or(false) {
            return Ok(label);
        }
        let vk = media_vk(&act).unwrap();
        self.backend.send_vk(KeyStroke::simple_down(vk))?;
        self.backend.send_vk(KeyStroke::simple_up(vk))?;
        Ok(label)
    }

    pub fn list_windows(&self) -> Result<Vec<WindowInfo>> {
        let pol = self.ensure_policy_allowed()?;
        let mut out = Vec::new();
        for w in self.backend.enum_windows() {
            let title = w.title.trim();
            if title.is_empty()
                || is_sensitive_window(title, &w.process)
                || pol.is_process_blocked(&w.process)
                || pol.is_process_blocked(title)
            {
                continue;
            }
            out.push(WindowInfo {
                hwnd: w.hwnd,
                title: title.to_string(),
                process: w.process.trim().to_string(),
            });
            if out.len() >= 20 {
                break;
            }
        }
        Ok(out)
    }

    pub fn focus_window(&self, target: &str) -> Result<WindowInfo> {
        let pol = self.ensure_policy_allowed()?;
        let raw = self.backend.enum_windows();
        let trimmed = target.trim();
        if trimmed.is_empty() {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcPcNoTarget));
        }
        let matched = if let Ok(hwnd) = trimmed.parse::<isize>() {
            raw.into_iter().find(|w| w.hwnd == hwnd)
        } else {
            let needle = trimmed.to_ascii_lowercase();
            raw.into_iter().find(|w| {
                w.title.to_ascii_lowercase().contains(&needle)
                    || w.process.to_ascii_lowercase().contains(&needle)
            })
        };
        let Some(win) = matched else {
            bail!("{}", wife_i18n::his().fmt_error_svc_pc_win_not_found(target));
        };
        if is_sensitive_window(&win.title, &win.process)
            || pol.is_process_blocked(&win.process)
            || pol.is_process_blocked(&win.title)
        {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcPcWinSensitive));
        }
        self.backend.focus_window(win.hwnd)?;
        Ok(win)
    }

    pub fn verify_game(&self, target: &crate::drivers::win32_window::ForegroundSnapshot) -> Result<()> {
        let pol = self.ensure_policy_allowed()?;
        let live = self.backend.foreground_snapshot();
        if !pol.sees_screen || target.hwnd == 0 || target.pid == 0
            || live.hwnd != target.hwnd || live.pid != target.pid
            || !live.process.eq_ignore_ascii_case(&target.process)
            || live.title != target.title || live.process.is_empty()
            || wife_core::privacy::is_os_shell_process(&live.process)
            || (!crate::drivers::win32_window::cached_process_classification(&live.process, &live.exe_path, &live.title)
                .is_some_and(|c| c.is_game)
                && !crate::drivers::win32_window::has_game_binary_layout(&live.process))
            || pol.blocks_window(&live.process, &live.title)
            || is_sensitive_window_with_path(&live.title, &live.process, &live.exe_path)
        {
            self.safe_release();
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcPcFgChanged));
        }
        Ok(())
    }

    pub fn close_game(&self, target: &crate::drivers::win32_window::ForegroundSnapshot, reason: &str) -> Result<String> {
        self.safe_release();
        self.verify_game(target)?;
        if !self.backend.close_window(target.hwnd, target.pid)? {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcPcCloseFailed));
        }
        let why = if reason.trim().is_empty() {
            String::new()
        } else {
            format!("({})", reason.trim())
        };
        let name = if target.title.is_empty() { &target.process } else { &target.title };
        Ok(wife_i18n::global().her().fmt_pcc_win_close_sent(&name, &why).into_string())
    }

    /// Safely release every currently held keyboard key and mouse button.
    pub fn safe_release(&self) -> usize {
        self.release_gen.fetch_add(1, Ordering::SeqCst);
        let keys: Vec<HeldKey> = {
            let mut g = self.held_keys.lock();
            g.drain().collect()
        };
        let buttons: Vec<MouseButton> = {
            let mut g = self.held_buttons.lock();
            g.drain().collect()
        };
        for hk in &keys {
            let _ = self.backend.send_vk(KeyStroke::release(hk.vk, KeyStrokeFlags { extended: hk.extended, use_scancode: hk.use_scancode }));
        }
        for &btn in &buttons {
            let _ = self.backend.send_mouse(MouseEvent::ButtonUp { button: btn });
        }
        keys.len() + buttons.len()
    }

    pub fn held_count(&self) -> usize {
        self.held_keys.lock().len() + self.held_buttons.lock().len()
    }
}

impl Drop for PcController {
    fn drop(&mut self) {
        self.safe_release();
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HerWindowEntry {
    pub window_id: String,
    pub title: String,
    pub visible: bool,
}

struct RegisteredWindow {
    title: String,
    show: Arc<dyn Fn() + Send + Sync>,
    hide: Option<Arc<dyn Fn() + Send + Sync>>,
    visible: bool,
}

/// Registry for her background UI panels so she can list them or bring one forward to show him.
#[derive(Default)]
pub struct HerWindowRegistry {
    windows: Mutex<BTreeMap<String, RegisteredWindow>>,
}

impl HerWindowRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(
        &self,
        window_id: &str,
        title: &str,
        show: Arc<dyn Fn() + Send + Sync>,
        hide: Option<Arc<dyn Fn() + Send + Sync>>,
        visible: bool,
    ) -> Result<()> {
        let wid = window_id.trim();
        if wid.is_empty() {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcPcWidEmpty));
        }
        self.windows.lock().insert(
            wid.to_string(),
            RegisteredWindow {
                title: if title.is_empty() {
                    wid.to_string()
                } else {
                    title.to_string()
                },
                show,
                hide,
                visible,
            },
        );
        Ok(())
    }

    pub fn unregister(&self, window_id: &str) -> bool {
        self.windows.lock().remove(window_id.trim()).is_some()
    }

    pub fn list_background(&self) -> Vec<HerWindowEntry> {
        self.windows
            .lock()
            .iter()
            .map(|(wid, w)| HerWindowEntry {
                window_id: wid.clone(),
                title: w.title.clone(),
                visible: w.visible,
            })
            .collect()
    }

    pub fn show_to_him(&self, window_id: &str) -> Result<HerWindowEntry> {
        let wid = window_id.trim();
        let show = {
            let guard = self.windows.lock();
            let Some(entry) = guard.get(wid) else {
                bail!("{}", wife_i18n::his().fmt_error_svc_pc_wid_unknown(wid));
            };
            entry.show.clone()
        };
        show();
        let mut guard = self.windows.lock();
        let title = if let Some(entry) = guard.get_mut(wid) {
            entry.visible = true;
            entry.title.clone()
        } else {
            wid.to_string()
        };
        Ok(HerWindowEntry {
            window_id: wid.to_string(),
            title,
            visible: true,
        })
    }

    pub fn hide(&self, window_id: &str) -> Result<()> {
        let wid = window_id.trim();
        let hide = {
            let guard = self.windows.lock();
            let Some(entry) = guard.get(wid) else {
                bail!("{}", wife_i18n::his().fmt_error_svc_pc_wid_unknown(wid));
            };
            entry.hide.clone()
        };
        if let Some(h) = hide {
            h();
        }
        if let Some(entry) = self.windows.lock().get_mut(wid) {
            entry.visible = false;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wife_mind::policy::HardwareMasterPolicy;

    struct SharedMock(Arc<MockInputBackend>);

    impl InputBackend for SharedMock {
        fn foreground_snapshot(&self) -> crate::drivers::win32_window::ForegroundSnapshot {
            self.0.foreground_snapshot()
        }
        fn foreground(&self) -> (isize, String, String) {
            self.0.foreground()
        }
        fn send_vk(&self, stroke: KeyStroke) -> Result<()> {
            self.0.send_vk(stroke)
        }
        fn send_mouse(&self, event: MouseEvent) -> Result<()> {
            self.0.send_mouse(event)
        }
        fn enum_windows(&self) -> Vec<WindowInfo> {
            self.0.enum_windows()
        }
        fn focus_window(&self, hwnd: isize) -> Result<()> {
            self.0.focus_window(hwnd)
        }
        fn close_window(&self, hwnd: isize, expected_pid: u32) -> Result<bool> {
            self.0.close_window(hwnd, expected_pid)
        }
        fn sleep(&self, dur: Duration) {
            self.0.sleep(dur)
        }
    }

    fn allowed_authority() -> Arc<PolicyAuthority> {
        let mut hw = HardwareMasterPolicy::default();
        hw.his_pc_control = true;
        Arc::new(PolicyAuthority::new(hw, Default::default()))
    }

    fn authority_with_blocklist(blocked: &[&str]) -> Arc<PolicyAuthority> {
        let auth = allowed_authority();
        let row = wife_mind::policy::PreferenceRow {
            id: 1,
            kind: "preference".into(),
            content: "block".into(),
            her_text: String::new(),
            settings: Some(
                wife_mind::policy::Settings::parse(serde_json::json!({"block_processes": blocked}))
                    .unwrap(),
            ),
            settings_state: wife_mind::policy::SettingsState::Ready,
            proposal: None,
            settings_at: None,
            source_ids: vec![],
            active: true,
            created_at: 1.0,
            source_event_id: None,
        };
        auth.update_overrides(wife_mind::policy::CharacterPolicyOverrides::from_rows(vec![row]));
        auth
    }

    #[test]
    fn test_policy_hard_blocks_everything_when_disabled() {
        let mock = Arc::new(MockInputBackend::default());
        *mock.fg_process.lock() = "notepad.exe".into();
        *mock.fg_title.lock() = "notes.txt".into();
        mock.windows.lock().push(WindowInfo {
            hwnd: 101,
            title: "notes.txt".into(),
            process: "notepad.exe".into(),
        });

        let mut hw = HardwareMasterPolicy::default();
        hw.his_pc_control = false;
        let auth = Arc::new(PolicyAuthority::new(hw, Default::default()));
        let ctrl = PcController::with_policy_authority(Box::new(SharedMock(mock.clone())), auth);
        assert!(ctrl.press_key("w", false).is_err());
        assert!(ctrl.hold_key("w", 100, true).is_err());
        assert!(ctrl.move_mouse_to(10, 20).is_err());
        assert!(ctrl.move_mouse_rel(5, -5).is_err());
        assert!(ctrl.mouse_click("left", None, None).is_err());
        assert!(ctrl.mouse_scroll(120).is_err());
        assert!(ctrl.adjust_volume("up", 1).is_err());
        assert!(ctrl.media_control("play_pause").is_err());
        assert!(ctrl.focus_window("notepad").is_err());
        assert!(ctrl.close_game(&Default::default(), "test").is_err());
        assert!(mock.sent_events.lock().is_empty());
        assert!(mock.mouse_events.lock().is_empty());
    }

    #[test]
    fn game_exit_only_closes_the_original_verified_foreground() {
        let mock = Arc::new(MockInputBackend::default());
        let auth = authority_with_blocklist(&["1password.exe"]);
        let ctrl = PcController::with_policy_authority(Box::new(SharedMock(mock.clone())), auth);
        let game = crate::drivers::win32_window::ForegroundSnapshot::new("sim-win64-shipping.exe", "Game", true);
        *mock.fg_process.lock() = game.process.clone();
        *mock.fg_title.lock() = game.title.clone();
        assert!(ctrl.close_game(&game, "").is_ok());
        *mock.fg_hwnd.lock() = 2;
        assert!(ctrl.close_game(&game, "").is_err());
        *mock.fg_hwnd.lock() = 1;
        let other = crate::drivers::win32_window::ForegroundSnapshot { pid: 2, ..game.clone() };
        assert!(ctrl.close_game(&other, "").is_err());
        *mock.fg_process.lock() = "notepad.exe".into();
        assert!(ctrl.close_game(&game, "").is_err());
        assert!(ctrl.close_game(&crate::drivers::win32_window::ForegroundSnapshot::new("notepad.exe", "Game", false), "").is_err());
        assert_eq!(*mock.closed_hwnds.lock(), vec![1]);
    }

    #[test]
    fn test_hold_and_safe_release_and_drop_cleanup() {
        let mock = Arc::new(MockInputBackend::default());
        *mock.fg_process.lock() = "game.exe".into();
        *mock.fg_title.lock() = "Arena".into();

        {
            let auth = allowed_authority();
            let ctrl = PcController::with_policy_authority(
                Box::new(SharedMock(mock.clone())),
                Arc::clone(&auth),
            );
            let msg = ctrl.hold_key("shift+w", 80, true).unwrap();
            assert!(msg.contains("shift+w"));
            assert_eq!(ctrl.held_count(), 0);
            // Down shift, down w, up w, up shift
            let evs = mock.sent_events.lock().clone();
            assert_eq!(evs.len(), 4);
            assert!(!evs[0].2 && !evs[1].2 && evs[2].2 && evs[3].2);
            assert_eq!(evs[0].0, evs[3].0);
            assert_eq!(evs[1].0, evs[2].0);

            // Manual key_down + mouse_down released automatically on safe_release / policy revoke
            ctrl.key_down("a", true).unwrap();
            ctrl.mouse_down("left").unwrap();
            assert_eq!(ctrl.held_count(), 2);
            let mut hw_off = HardwareMasterPolicy::default();
            hw_off.his_pc_control = false;
            let eff = auth.update_hardware(hw_off);
            ctrl.on_policy_update(&eff); // revoking permission auto-releases!
            assert_eq!(ctrl.held_count(), 0);

            // Re-enable and leave a held key to verify Drop releases it
            let eff_on = auth.update_hardware(HardwareMasterPolicy::default());
            ctrl.on_policy_update(&eff_on);
            ctrl.key_down("d", true).unwrap();
            assert_eq!(ctrl.held_count(), 1);
        }
        // Last key event must be key_up for 'D' (0x44)
        let last = *mock.sent_events.lock().last().unwrap();
        assert_eq!(last, (b'D' as u16, false, true));
    }

    #[test]
    fn test_sensitive_window_blocks_and_mouse_volume_focus() {
        let mock = Arc::new(MockInputBackend::default());
        *mock.fg_process.lock() = "1password.exe".into();
        *mock.fg_title.lock() = "1Password Vault".into();
        mock.windows.lock().extend([
            WindowInfo {
                hwnd: 10,
                title: "1Password Vault".into(),
                process: "1password.exe".into(),
            },
            WindowInfo {
                hwnd: 20,
                title: serde_json::from_str::<serde_json::Value>(include_str!("../../tests/fixtures/pc_control_cjk.json")).unwrap()["bilibili_title"].as_str().unwrap().into(),
                process: "msedge.exe".into(),
            },
        ]);

        let auth = authority_with_blocklist(&["1password.exe"]);
        let ctrl = PcController::with_policy_authority(Box::new(SharedMock(mock.clone())), auth);
        assert!(ctrl.press_key("a", false).is_err());
        assert!(ctrl.mouse_click("left", Some(100), Some(200)).is_err());
        assert!(ctrl.focus_window("1password").is_err());

        // Safe window listing filters sensitive windows
        let listed = ctrl.list_windows().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].hwnd, 20);
        assert_eq!(ctrl.focus_window("bilibili").unwrap().hwnd, 20);
        assert_eq!(*mock.focused_hwnds.lock(), vec![20]);

        // Switch foreground to safe window, verify mouse/scroll/volume/media
        *mock.fg_process.lock() = "msedge.exe".into();
        *mock.fg_title.lock() = "Bilibili".into();
        ctrl.move_mouse_to(300, 400).unwrap();
        ctrl.mouse_scroll(-120).unwrap();
        ctrl.mouse_click("right", None, None).unwrap();
        assert_eq!(mock.mouse_events.lock().len(), 3);

        let her = wife_i18n::global().her();
        let vol = ctrl.adjust_volume("up", 2).unwrap();
        let up = her.text(wife_i18n::PromptKey::PccVolUp);
        assert_eq!(vol, her.fmt_pcc_vol_changed(up.as_str(), 2).into_string());
        // 2 steps * 5 presses * 2 events (down+up) = 20 key events
        assert_eq!(mock.sent_events.lock().len(), 20);
        let med = ctrl.media_control("play_pause").unwrap();
        assert_eq!(med, her.text(wife_i18n::PromptKey::PccMediaPp).into_string());
    }
}
