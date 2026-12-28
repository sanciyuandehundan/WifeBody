//! Native Win32 system tray icon + hidden message window + context menu (`windows-sys`).
//!
//! `TrayMenuModel` is headless-testable and covers full menu state transitions without showing popups.

use parking_lot::Mutex;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;

pub const CMD_WAKE_OR_REST: u32 = 1001;
pub const CMD_CHAT: u32 = 1002;
pub const CMD_VIEW_HER_PC: u32 = 1003;
pub const CMD_OPEN_WINDOW: u32 = 1004;
pub const CMD_AUTO_START: u32 = 1005;
pub const CMD_AUTO_WAKE: u32 = 1006;
pub const CMD_QUIT: u32 = 1007;
pub const CMD_WHAT_SHE_THINKS: u32 = 1008;
pub const CMD_MOUSE_INVISIBLE: u32 = 1009;
pub const CMD_REPOSITION: u32 = 1010;
pub const CMD_RECAP: u32 = 1011;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrayCommand {
    WakeHer,
    RestHer,
    ChatWithHer,
    ToggleRecap,
    ViewWhatSheThinks,
    ViewHerPc,
    OpenMainWindow,
    ToggleMouseInvisible(bool),
    ToggleRepositionMode,
    ToggleAutoStart(bool),
    ToggleAutoWake(bool),
    Quit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrayMenuItem {
    Action {
        id: u32,
        label: String,
        checked: Option<bool>,
    },
    Separator,
}

/// Headless system tray state and menu projection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrayMenuModel {
    pub character_name: String,
    pub awake: bool,
    pub typing_open: bool,
    pub recap_open: bool,
    pub mouse_invisible: bool,
    pub reposition_mode: bool,
    pub auto_start: bool,
    pub auto_wake: bool,
}

impl Default for TrayMenuModel {
    fn default() -> Self {
        Self {
            character_name: "Wife".to_string(),
            awake: false,
            typing_open: false,
            recap_open: false,
            mouse_invisible: true,
            reposition_mode: false,
            auto_start: false,
            auto_wake: false,
        }
    }
}

impl TrayMenuModel {
    pub fn tooltip(&self) -> String {
        let name = if self.character_name.trim().is_empty() {
            "Wife"
        } else {
            self.character_name.trim()
        };
        let his = wife_i18n::his();
        if self.awake {
            his.fmt_tray_tip_awake(name).into_string()
        } else {
            his.fmt_tray_tip_sleeping(name).into_string()
        }
    }

    pub fn items(&self) -> Vec<TrayMenuItem> {
        let his = wife_i18n::his();
        let wake_label = his.text(if self.awake {
            wife_i18n::UiKey::TrayRest
        } else {
            wife_i18n::UiKey::TrayWake
        });
        vec![
            TrayMenuItem::Action {
                id: CMD_WAKE_OR_REST,
                label: wake_label.into_string(),
                checked: None,
            },
            TrayMenuItem::Action {
                id: CMD_CHAT,
                label: his
                    .text(if self.typing_open {
                        wife_i18n::UiKey::TrayCloseTyping
                    } else {
                        wife_i18n::UiKey::TrayOpenTyping
                    })
                    .into_string(),
                checked: None,
            },
            TrayMenuItem::Action {
                id: CMD_RECAP,
                label: his
                    .text(if self.recap_open {
                        wife_i18n::UiKey::TrayCloseRecap
                    } else {
                        wife_i18n::UiKey::TrayOpenRecap
                    })
                    .into_string(),
                checked: None,
            },
            TrayMenuItem::Action {
                id: CMD_WHAT_SHE_THINKS,
                label: his.text(wife_i18n::UiKey::TrayThoughts).into_string(),
                checked: None,
            },
            TrayMenuItem::Action {
                id: CMD_VIEW_HER_PC,
                label: his.text(wife_i18n::UiKey::TrayHerPc).into_string(),
                checked: None,
            },
            TrayMenuItem::Action {
                id: CMD_OPEN_WINDOW,
                label: his.text(wife_i18n::UiKey::TrayOpenWindow).into_string(),
                checked: None,
            },
            TrayMenuItem::Separator,
            TrayMenuItem::Action {
                id: CMD_MOUSE_INVISIBLE,
                label: his.text(wife_i18n::UiKey::TrayMouseInvisible).into_string(),
                checked: Some(self.mouse_invisible),
            },
            TrayMenuItem::Action {
                id: CMD_REPOSITION,
                label: his
                    .text(if self.reposition_mode {
                        wife_i18n::UiKey::TrayRepositionLock
                    } else {
                        wife_i18n::UiKey::TrayRepositionStart
                    })
                    .into_string(),
                checked: None,
            },
            TrayMenuItem::Separator,
            TrayMenuItem::Action {
                id: CMD_AUTO_START,
                label: his.text(wife_i18n::UiKey::TrayAutoStart).into_string(),
                checked: Some(self.auto_start),
            },
            TrayMenuItem::Action {
                id: CMD_AUTO_WAKE,
                label: his.text(wife_i18n::UiKey::TrayAutoWake).into_string(),
                checked: Some(self.auto_wake),
            },
            TrayMenuItem::Separator,
            TrayMenuItem::Action {
                id: CMD_QUIT,
                label: his.text(wife_i18n::UiKey::TrayQuit).into_string(),
                checked: None,
            },
        ]
    }

    pub fn command_for_id(&self, cmd_id: u32) -> Option<TrayCommand> {
        match cmd_id {
            CMD_WAKE_OR_REST => Some(if self.awake {
                TrayCommand::RestHer
            } else {
                TrayCommand::WakeHer
            }),
            CMD_CHAT => Some(TrayCommand::ChatWithHer),
            CMD_RECAP => Some(TrayCommand::ToggleRecap),
            CMD_WHAT_SHE_THINKS => Some(TrayCommand::ViewWhatSheThinks),
            CMD_VIEW_HER_PC => Some(TrayCommand::ViewHerPc),
            CMD_OPEN_WINDOW => Some(TrayCommand::OpenMainWindow),
            CMD_MOUSE_INVISIBLE => Some(TrayCommand::ToggleMouseInvisible(!self.mouse_invisible)),
            CMD_REPOSITION => Some(TrayCommand::ToggleRepositionMode),
            CMD_AUTO_START => Some(TrayCommand::ToggleAutoStart(!self.auto_start)),
            CMD_AUTO_WAKE => Some(TrayCommand::ToggleAutoWake(!self.auto_wake)),
            CMD_QUIT => Some(TrayCommand::Quit),
            _ => None,
        }
    }
}

/// Immediate tray command handler: returns `true` when already consumed instead of queuing for the UI frame.
pub type TrayCommandHandler = Arc<dyn Fn(&TrayCommand) -> bool + Send + Sync>;

fn apply_immediate_model_update(model: &Mutex<TrayMenuModel>, cmd: &TrayCommand) {
    let mut m = model.lock();
    match *cmd {
        TrayCommand::WakeHer => m.awake = true,
        TrayCommand::RestHer => m.awake = false,
        TrayCommand::ChatWithHer => m.typing_open = !m.typing_open,
        TrayCommand::ToggleRecap => m.recap_open = !m.recap_open,
        TrayCommand::ToggleMouseInvisible(enable) => {
            m.mouse_invisible = enable;
            m.reposition_mode = false;
        }
        TrayCommand::ToggleRepositionMode => {
            m.reposition_mode = !m.reposition_mode;
            if m.reposition_mode {
                m.typing_open = false;
                m.recap_open = false;
            }
        }
        TrayCommand::ToggleAutoStart(enable) => m.auto_start = enable,
        TrayCommand::ToggleAutoWake(enable) => m.auto_wake = enable,
        _ => {}
    }
}

fn dispatch_tray_command(
    model: &Mutex<TrayMenuModel>,
    tx: &Sender<TrayCommand>,
    on_command: Option<&TrayCommandHandler>,
    on_wake: Option<&Arc<dyn Fn() + Send + Sync>>,
    cmd: TrayCommand,
) {
    if let Some(handler) = on_command {
        if handler(&cmd) {
            apply_immediate_model_update(model, &cmd);
            return;
        }
    }
    let _ = tx.send(cmd);
    if let Some(wake) = on_wake {
        wake();
    }
}

/// Native Win32 tray controller running on a dedicated hidden message-window thread.
pub struct TrayManager {
    model: Arc<Mutex<TrayMenuModel>>,
    icon_path: Option<PathBuf>,
    dark_theme: Arc<AtomicBool>,
    on_command: Option<TrayCommandHandler>,
    on_wake: Option<Arc<dyn Fn() + Send + Sync>>,
    hwnd_raw: Arc<AtomicIsize>,
    stop_requested: Arc<AtomicBool>,
    rx: Mutex<Receiver<TrayCommand>>,
    tx: Sender<TrayCommand>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl TrayManager {
    pub fn new(initial: TrayMenuModel) -> Self {
        Self::with_icon_and_wake(initial, None, None)
    }

    pub fn with_icon_path(initial: TrayMenuModel, icon_path: Option<PathBuf>) -> Self {
        Self::with_icon_and_wake(initial, icon_path, None)
    }

    pub fn with_icon_and_handler(
        initial: TrayMenuModel,
        icon_path: Option<PathBuf>,
        on_command: Option<TrayCommandHandler>,
    ) -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            model: Arc::new(Mutex::new(initial)),
            icon_path,
            dark_theme: Arc::new(AtomicBool::new(
                crate::theme::detect_system_dark_mode().unwrap_or(true),
            )),
            on_command,
            on_wake: None,
            hwnd_raw: Arc::new(AtomicIsize::new(0)),
            stop_requested: Arc::new(AtomicBool::new(false)),
            rx: Mutex::new(rx),
            tx,
            worker: Mutex::new(None),
        }
    }

    pub fn with_icon_and_wake(
        initial: TrayMenuModel,
        icon_path: Option<PathBuf>,
        on_wake: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Self {
        let mut mgr = Self::with_icon_and_handler(initial, icon_path, None);
        mgr.on_wake = on_wake;
        mgr
    }

    #[cfg(test)]
    pub(crate) fn push_test_command(&self, cmd: TrayCommand) {
        dispatch_tray_command(
            &self.model,
            &self.tx,
            self.on_command.as_ref(),
            self.on_wake.as_ref(),
            cmd,
        );
    }

    pub fn model_snapshot(&self) -> TrayMenuModel {
        self.model.lock().clone()
    }

    pub fn set_dark_theme(&self, dark: bool) {
        let prev = self.dark_theme.swap(dark, Ordering::SeqCst);
        if prev != dark {
            #[cfg(windows)]
            {
                let raw = self.hwnd_raw.load(Ordering::SeqCst);
                if raw != 0 {
                    unsafe {
                        windows_sys::Win32::UI::WindowsAndMessaging::PostMessageW(
                            raw as windows_sys::Win32::Foundation::HWND,
                            win32::WM_TRAY_REFRESH,
                            0,
                            0,
                        );
                    }
                }
            }
        }
    }

    pub fn update_model(&self, next: TrayMenuModel) {
        {
            let mut m = self.model.lock();
            let prev_name = m.character_name.clone();
            *m = next;
            if m.character_name.trim().is_empty() {
                m.character_name = prev_name;
            } else {
                m.character_name = m.character_name.trim().to_string();
            }
        }
        #[cfg(windows)]
        {
            let raw = self.hwnd_raw.load(Ordering::SeqCst);
            if raw != 0 {
                unsafe {
                    windows_sys::Win32::UI::WindowsAndMessaging::PostMessageW(
                        raw as windows_sys::Win32::Foundation::HWND,
                        win32::WM_TRAY_REFRESH,
                        0,
                        0,
                    );
                }
            }
        }
    }

    /// Non-blocking drain of all pending commands triggered from the tray menu.
    pub fn drain_commands(&self) -> Vec<TrayCommand> {
        let rx = self.rx.lock();
        let mut out = Vec::new();
        while let Ok(cmd) = rx.try_recv() {
            out.push(cmd);
        }
        out
    }

    /// Starts the hidden Win32 tray message-loop thread.
    pub fn start(&self) {
        let mut guard = self.worker.lock();
        if guard.is_some() {
            return;
        }
        self.stop_requested.store(false, Ordering::SeqCst);
        let model = Arc::clone(&self.model);
        let icon_path = self.icon_path.clone();
        let dark_theme = Arc::clone(&self.dark_theme);
        let on_command = self.on_command.clone();
        let on_wake = self.on_wake.clone();
        let hwnd_raw = Arc::clone(&self.hwnd_raw);
        let stop_requested = Arc::clone(&self.stop_requested);
        let tx = self.tx.clone();
        let handle = std::thread::Builder::new()
            .name("wife-tray".into())
            .spawn(move || {
                #[cfg(windows)]
                win32::run_tray_thread(
                    model,
                    icon_path,
                    dark_theme,
                    on_command,
                    on_wake,
                    hwnd_raw,
                    stop_requested,
                    tx,
                );
                #[cfg(not(windows))]
                {
                    let _ = (model, icon_path, dark_theme, on_command, on_wake, hwnd_raw, stop_requested, tx);
                }
            })
            .ok();
        *guard = handle;
    }

    pub fn stop(&self) {
        self.stop_requested.store(true, Ordering::SeqCst);
        #[cfg(windows)]
        let post_close = || {
            let raw = self.hwnd_raw.swap(0, Ordering::SeqCst);
            if raw != 0 {
                unsafe {
                    windows_sys::Win32::UI::WindowsAndMessaging::PostMessageW(
                        raw as windows_sys::Win32::Foundation::HWND,
                        windows_sys::Win32::UI::WindowsAndMessaging::WM_CLOSE,
                        0,
                        0,
                    );
                }
                true
            } else {
                false
            }
        };
        #[cfg(windows)]
        let _ = post_close();
        if let Some(h) = self.worker.lock().take() {
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
            while !h.is_finished() && std::time::Instant::now() < deadline {
                #[cfg(windows)]
                let _ = post_close();
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            if h.is_finished() {
                let _ = h.join();
            }
        }
        self.hwnd_raw.store(0, Ordering::SeqCst);
    }
}

impl Drop for TrayManager {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(windows)]
mod win32 {
    use super::*;
    use std::ptr;
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::Shell::{
        Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY,
        NOTIFYICONDATAW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyIcon, DestroyMenu,
        DestroyWindow, DispatchMessageW, GetCursorPos, GetMessageW, GetSystemMetrics,
        GetWindowLongPtrW, LoadIconW, LoadImageW, PostMessageW, PostQuitMessage, RegisterClassExW,
        SetForegroundWindow, SetWindowLongPtrW, TrackPopupMenu, TranslateMessage, CW_USEDEFAULT,
        GWLP_USERDATA, HICON, IDI_APPLICATION, IMAGE_ICON, LR_LOADFROMFILE, MF_CHECKED,
        MF_SEPARATOR, MF_STRING, MF_UNCHECKED, MSG, SM_CXSMICON, SM_CYSMICON, TPM_NONOTIFY,
        TPM_RETURNCMD, TPM_RIGHTBUTTON, WM_CLOSE, WM_CONTEXTMENU, WM_DESTROY, WM_LBUTTONDBLCLK,
        WM_LBUTTONUP, WM_NULL, WM_RBUTTONUP, WM_USER, WNDCLASSEXW,
    };

    pub const WM_TRAY_CALLBACK: u32 = WM_USER + 42;
    pub const WM_TRAY_REFRESH: u32 = WM_USER + 43;
    const TRAY_ICON_ID: u32 = 1;

    struct TrayContext {
        model: Arc<Mutex<TrayMenuModel>>,
        tx: Sender<TrayCommand>,
        on_command: Option<TrayCommandHandler>,
        on_wake: Option<Arc<dyn Fn() + Send + Sync>>,
        icon_path: Option<PathBuf>,
        dark_theme: Arc<AtomicBool>,
        loaded_dark: bool,
        hicon: HICON,
        hicon_owned: bool,
    }

    impl TrayContext {
        fn emit(&self, cmd: TrayCommand) {
            dispatch_tray_command(
                &self.model,
                &self.tx,
                self.on_command.as_ref(),
                self.on_wake.as_ref(),
                cmd,
            );
        }
    }

    impl Drop for TrayContext {
        fn drop(&mut self) {
            if self.hicon_owned && !self.hicon.is_null() {
                unsafe {
                    DestroyIcon(self.hicon);
                }
            }
        }
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn fill_tip(dst: &mut [u16; 128], tip: &str) {
        dst.fill(0);
        for (i, u) in tip.encode_utf16().take(127).enumerate() {
            dst[i] = u;
        }
    }

    fn candidate_ico_paths(explicit: Option<&Path>, dark: bool) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        let (variant_name, embedded_bytes) = if dark {
            ("wife_icon_dark.ico", wife_core::embedded_assets::APP_ICON_DARK_ICO)
        } else {
            ("wife_icon_light.ico", wife_core::embedded_assets::APP_ICON_LIGHT_ICO)
        };
        if let Some(p) = explicit {
            if let Some(root) = p.parent() {
                paths.push(root.join("resources").join("icons").join(variant_name));
            }
            if dark {
                paths.push(p.to_path_buf());
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                paths.push(dir.join("resources").join("icons").join(variant_name));
                if dark {
                    paths.push(dir.join("wife_icon.ico"));
                }
            }
        }
        let cached = std::env::temp_dir().join(format!("wife_embedded_{variant_name}"));
        let _ = std::fs::write(&cached, embedded_bytes);
        paths.push(cached);
        paths
    }

    unsafe fn load_tray_icon(explicit: Option<&Path>, dark: bool) -> (HICON, bool) {
        let cx = GetSystemMetrics(SM_CXSMICON).max(16);
        let cy = GetSystemMetrics(SM_CYSMICON).max(16);

        for path in candidate_ico_paths(explicit, dark) {
            if !path.is_file() {
                continue;
            }
            let wide = to_wide(&path.to_string_lossy());
            let h = LoadImageW(
                ptr::null_mut(),
                wide.as_ptr(),
                IMAGE_ICON,
                cx,
                cy,
                LR_LOADFROMFILE,
            ) as HICON;
            if !h.is_null() {
                return (h, true);
            }
        }

        let hinst = GetModuleHandleW(ptr::null());
        let embedded = LoadIconW(hinst, 1usize as *const u16);
        if !embedded.is_null() {
            return (embedded, false);
        }

        (LoadIconW(ptr::null_mut(), IDI_APPLICATION), false)
    }

    unsafe fn delete_tray_icon(hwnd: HWND) {
        let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
        nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = hwnd;
        nid.uID = TRAY_ICON_ID;
        Shell_NotifyIconW(NIM_DELETE, &nid);
    }

    unsafe fn build_nid(hwnd: HWND, hicon: HICON, tip: &str) -> NOTIFYICONDATAW {
        let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
        nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = hwnd;
        nid.uID = TRAY_ICON_ID;
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        nid.uCallbackMessage = WM_TRAY_CALLBACK;
        nid.hIcon = hicon;
        fill_tip(&mut nid.szTip, tip);
        nid
    }

    unsafe fn show_popup_menu(hwnd: HWND, ctx: &TrayContext) {
        let snapshot = ctx.model.lock().clone();
        let hmenu = CreatePopupMenu();
        if hmenu.is_null() {
            return;
        }
        for item in snapshot.items() {
            match item {
                TrayMenuItem::Separator => {
                    AppendMenuW(hmenu, MF_SEPARATOR, 0, ptr::null());
                }
                TrayMenuItem::Action { id, label, checked } => {
                    let mut flags = MF_STRING;
                    if let Some(is_checked) = checked {
                        flags |= if is_checked { MF_CHECKED } else { MF_UNCHECKED };
                    }
                    let wide = to_wide(&label);
                    AppendMenuW(hmenu, flags, id as usize, wide.as_ptr());
                }
            }
        }
        let mut pt = POINT { x: 0, y: 0 };
        GetCursorPos(&mut pt);
        SetForegroundWindow(hwnd);
        let chosen = TrackPopupMenu(
            hmenu,
            TPM_RETURNCMD | TPM_NONOTIFY | TPM_RIGHTBUTTON,
            pt.x,
            pt.y,
            0,
            hwnd,
            ptr::null(),
        ) as u32;
        PostMessageW(hwnd, WM_NULL, 0, 0);
        DestroyMenu(hmenu);

        if chosen != 0 {
            if let Some(cmd) = snapshot.command_for_id(chosen) {
                let is_quit = cmd == TrayCommand::Quit;
                if is_quit {
                    delete_tray_icon(hwnd);
                    PostMessageW(hwnd, WM_CLOSE, 0, 0);
                }
                ctx.emit(cmd);
                if !is_quit {
                    let tip = ctx.model.lock().tooltip();
                    let nid = build_nid(hwnd, ctx.hicon, &tip);
                    Shell_NotifyIconW(NIM_MODIFY, &nid);
                }
            }
        }
    }

    unsafe extern "system" fn tray_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut TrayContext;
        match msg {
            WM_TRAY_CALLBACK => {
                if !ptr.is_null() {
                    let ctx = &*ptr;
                    let ev = (lparam & 0xFFFF) as u32;
                    if ev == WM_LBUTTONUP || ev == WM_LBUTTONDBLCLK {
                        ctx.emit(TrayCommand::OpenMainWindow);
                    } else if ev == WM_RBUTTONUP || ev == WM_CONTEXTMENU {
                        show_popup_menu(hwnd, ctx);
                    }
                }
                0
            }
            WM_TRAY_REFRESH => {
                if !ptr.is_null() {
                    let ctx = &mut *ptr;
                    let want_dark = ctx.dark_theme.load(Ordering::SeqCst);
                    if want_dark != ctx.loaded_dark {
                        let (next_icon, owned) =
                            load_tray_icon(ctx.icon_path.as_deref(), want_dark);
                        if !next_icon.is_null() {
                            if ctx.hicon_owned && !ctx.hicon.is_null() {
                                DestroyIcon(ctx.hicon);
                            }
                            ctx.hicon = next_icon;
                            ctx.hicon_owned = owned;
                            ctx.loaded_dark = want_dark;
                        }
                    }
                    let tip = ctx.model.lock().tooltip();
                    let nid = build_nid(hwnd, ctx.hicon, &tip);
                    Shell_NotifyIconW(NIM_MODIFY, &nid);
                }
                0
            }
            WM_CLOSE => {
                delete_tray_icon(hwnd);
                DestroyWindow(hwnd);
                0
            }
            WM_DESTROY => {
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    pub fn run_tray_thread(
        model: Arc<Mutex<TrayMenuModel>>,
        icon_path: Option<PathBuf>,
        dark_theme: Arc<AtomicBool>,
        on_command: Option<TrayCommandHandler>,
        on_wake: Option<Arc<dyn Fn() + Send + Sync>>,
        hwnd_raw: Arc<AtomicIsize>,
        stop_requested: Arc<AtomicBool>,
        tx: Sender<TrayCommand>,
    ) {
        if stop_requested.load(Ordering::SeqCst) {
            return;
        }
        unsafe {
            let hinst = GetModuleHandleW(ptr::null());
            let class_name = to_wide("WifeRustTrayHiddenWindow");
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 0,
                lpfnWndProc: Some(tray_wnd_proc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                hIcon: ptr::null_mut(),
                hCursor: ptr::null_mut(),
                hbrBackground: ptr::null_mut(),
                lpszMenuName: ptr::null(),
                lpszClassName: class_name.as_ptr(),
                hIconSm: ptr::null_mut(),
            };
            RegisterClassExW(&wc);

            let title = to_wide("WifeTray");
            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                title.as_ptr(),
                0,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                0,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                hinst,
                ptr::null(),
            );
            if hwnd.is_null() {
                return;
            }

            let initial_dark = dark_theme.load(Ordering::SeqCst);
            let (hicon, hicon_owned) = load_tray_icon(icon_path.as_deref(), initial_dark);
            let ctx = Box::new(TrayContext {
                model: Arc::clone(&model),
                tx,
                on_command,
                on_wake,
                icon_path,
                dark_theme,
                loaded_dark: initial_dark,
                hicon,
                hicon_owned,
            });
            let ctx_ptr = Box::into_raw(ctx);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, ctx_ptr as isize);
            hwnd_raw.store(hwnd as isize, Ordering::SeqCst);

            let tip = model.lock().tooltip();
            let nid = build_nid(hwnd, hicon, &tip);
            Shell_NotifyIconW(NIM_ADD, &nid);

            if stop_requested.load(Ordering::SeqCst) {
                PostMessageW(hwnd, WM_CLOSE, 0, 0);
            }

            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }

            hwnd_raw.store(0, Ordering::SeqCst);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            drop(Box::from_raw(ctx_ptr));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fx(key: &str) -> &'static str {
        static FX: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
        let val = FX.get_or_init(|| {
            serde_json::from_str(include_str!("../tests/fixtures/tray.json"))
                .expect("valid tray fixture json")
        });
        val[key].as_str().expect(key)
    }

    #[test]
    fn test_tray_menu_model_state_transitions() {
        let mut model = TrayMenuModel {
            character_name: fx("char_name").into(),
            awake: false,
            typing_open: false,
            recap_open: false,
            mouse_invisible: true,
            reposition_mode: false,
            auto_start: false,
            auto_wake: true,
        };

        assert_eq!(
            model.tooltip(),
            wife_i18n::his().fmt_tray_tip_sleeping(fx("char_name")).as_str()
        );
        let items = model.items();
        assert_eq!(
            items[0],
            TrayMenuItem::Action {
                id: CMD_WAKE_OR_REST,
                label: wife_i18n::his().text(wife_i18n::UiKey::TrayWake).into_string(),
                checked: None,
            }
        );
        assert_eq!(
            items[1],
            TrayMenuItem::Action {
                id: CMD_CHAT,
                label: wife_i18n::his().text(wife_i18n::UiKey::TrayOpenTyping).into_string(),
                checked: None,
            }
        );
        assert_eq!(
            items[2],
            TrayMenuItem::Action {
                id: CMD_RECAP,
                label: wife_i18n::his().text(wife_i18n::UiKey::TrayOpenRecap).into_string(),
                checked: None,
            }
        );
        assert_eq!(model.command_for_id(CMD_WAKE_OR_REST), Some(TrayCommand::WakeHer));
        assert_eq!(
            model.command_for_id(CMD_AUTO_START),
            Some(TrayCommand::ToggleAutoStart(true))
        );
        assert_eq!(
            model.command_for_id(CMD_AUTO_WAKE),
            Some(TrayCommand::ToggleAutoWake(false))
        );
        assert_eq!(model.command_for_id(CMD_CHAT), Some(TrayCommand::ChatWithHer));
        assert_eq!(model.command_for_id(CMD_RECAP), Some(TrayCommand::ToggleRecap));
        assert_eq!(
            model.command_for_id(CMD_WHAT_SHE_THINKS),
            Some(TrayCommand::ViewWhatSheThinks)
        );
        assert_eq!(model.command_for_id(CMD_VIEW_HER_PC), Some(TrayCommand::ViewHerPc));
        assert_eq!(model.command_for_id(CMD_OPEN_WINDOW), Some(TrayCommand::OpenMainWindow));
        assert_eq!(
            model.command_for_id(CMD_MOUSE_INVISIBLE),
            Some(TrayCommand::ToggleMouseInvisible(false))
        );
        assert_eq!(
            model.command_for_id(CMD_REPOSITION),
            Some(TrayCommand::ToggleRepositionMode)
        );
        assert_eq!(model.command_for_id(CMD_QUIT), Some(TrayCommand::Quit));

        model.awake = true;
        model.typing_open = true;
        model.recap_open = true;
        model.reposition_mode = true;
        model.auto_start = true;
        assert_eq!(model.tooltip(), wife_i18n::his().fmt_tray_tip_awake(fx("char_name")).as_str());
        let awake_items = model.items();
        assert_eq!(
            awake_items[0],
            TrayMenuItem::Action {
                id: CMD_WAKE_OR_REST,
                label: wife_i18n::his().text(wife_i18n::UiKey::TrayRest).into_string(),
                checked: None,
            }
        );
        assert_eq!(
            awake_items[1],
            TrayMenuItem::Action {
                id: CMD_CHAT,
                label: wife_i18n::his().text(wife_i18n::UiKey::TrayCloseTyping).into_string(),
                checked: None,
            }
        );
        assert_eq!(
            awake_items[2],
            TrayMenuItem::Action {
                id: CMD_RECAP,
                label: wife_i18n::his().text(wife_i18n::UiKey::TrayCloseRecap).into_string(),
                checked: None,
            }
        );
        // Reposition item uses dynamic verb ("Lock Position") without contradictory checkmark.
        assert!(awake_items.iter().any(|it| matches!(
            it,
            TrayMenuItem::Action {
                id,
                checked: None,
                ..
            } if *id == CMD_REPOSITION
        )));
        assert_eq!(model.command_for_id(CMD_WAKE_OR_REST), Some(TrayCommand::RestHer));
        assert_eq!(
            model.command_for_id(CMD_AUTO_START),
            Some(TrayCommand::ToggleAutoStart(false))
        );
    }

    #[test]
    fn test_tray_command_handler_consumes_or_queues() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_cb = Arc::clone(&seen);
        let mgr = TrayManager::with_icon_and_handler(
            TrayMenuModel::default(),
            None,
            Some(Arc::new(move |cmd| {
                seen_cb.lock().push(cmd.clone());
                matches!(cmd, TrayCommand::ToggleAutoWake(_) | TrayCommand::WakeHer)
            })),
        );

        mgr.push_test_command(TrayCommand::ToggleAutoWake(true));
        mgr.push_test_command(TrayCommand::WakeHer);
        mgr.push_test_command(TrayCommand::OpenMainWindow);

        assert_eq!(
            *seen.lock(),
            vec![
                TrayCommand::ToggleAutoWake(true),
                TrayCommand::WakeHer,
                TrayCommand::OpenMainWindow,
            ]
        );
        let snap = mgr.model_snapshot();
        assert!(snap.auto_wake);
        assert!(snap.awake);
        // Commands returning true are not queued; only those returning false stay in the queue.
        assert_eq!(mgr.drain_commands(), vec![TrayCommand::OpenMainWindow]);
    }
}
