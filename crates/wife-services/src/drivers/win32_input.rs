//! Layer 1 (`drivers/win32_input`): Win32 Raw Input, CPU/GPU PDH counters, XInput gamepad,
//! Focus Assist, power/battery, call-in-use, cursor, and idle-time leaf driver.
//! Strictly Layer 1: ZERO imports of `senses/`, `outputs/`, `mind_loop/`, or `bootstrap`.

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[cfg(windows)]
pub use windows_sys::Win32::Foundation::HWND;
#[cfg(windows)]
use windows_sys::Win32::Foundation::{BOOL, LPARAM, RECT};
#[cfg(windows)]
use windows_sys::Win32::UI::WindowsAndMessaging::{GetClassNameW, GetWindowThreadProcessId};
#[cfg(not(windows))]
pub type HWND = *mut c_void;

#[cfg(windows)]
use crate::drivers::win32_smtc::{ComPtr, Guid};
use crate::drivers::win32_window::idle_seconds;

/// Layer-1 callback sink implemented by Layer 2a (`senses/desktop_os`) so Raw Input never imports `senses/`.
pub trait RawInputSink: Send + Sync {
    fn on_raw_key(&self, cat: KeyCategory, now: f64);
    fn on_raw_mouse_click(&self, x: i32, y: i32, now: f64);
    fn on_raw_wheel(&self, delta: i32, now: f64);
    fn on_display_power_state(&self, state: u32, now: f64);
}

/// Win32 implementation of `wife_mind::thinking::IdleTimeSource`.
#[derive(Debug, Default, Clone, Copy)]
pub struct Win32IdleSource;

impl wife_mind::thinking::IdleTimeSource for Win32IdleSource {
    fn idle_seconds(&self) -> f64 {
        idle_seconds()
    }
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UserNotificationState {
    NotPresent,
    Busy,
    RunningD3dFullScreen,
    PresentationMode,
    #[default]
    AcceptsNotifications,
    QuietTime,
    App,
    Unknown,
}

impl UserNotificationState {
    pub fn from_win32(code: i32) -> Self {
        match code {
            1 => Self::NotPresent,
            2 => Self::Busy,
            3 => Self::RunningD3dFullScreen,
            4 => Self::PresentationMode,
            5 => Self::AcceptsNotifications,
            6 => Self::QuietTime,
            7 => Self::App,
            _ => Self::Unknown,
        }
    }

    pub fn is_locked_or_absent(self) -> bool {
        self == Self::NotPresent
    }

    pub fn is_dnd_or_busy(self) -> bool {
        matches!(
            self,
            Self::QuietTime | Self::Busy | Self::PresentationMode | Self::RunningD3dFullScreen
        )
    }

    pub fn is_presenting(self) -> bool {
        self == Self::PresentationMode
    }

    pub fn is_d3d_fullscreen(self) -> bool {
        self == Self::RunningD3dFullScreen
    }
}

/// Host AC/battery/display/sleep lifecycle telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PowerBatteryState {
    #[serde(default)]
    pub on_ac_power: Option<bool>,
    #[serde(default)]
    pub battery_pct: Option<u8>,
    #[serde(default)]
    pub battery_saver: bool,
    #[serde(default = "default_true")]
    pub display_on: bool,
    #[serde(default)]
    pub system_suspended: bool,
}

fn default_true() -> bool {
    true
}

impl Default for PowerBatteryState {
    fn default() -> Self {
        Self {
            on_ac_power: None,
            battery_pct: None,
            battery_saver: false,
            display_on: true,
            system_suspended: false,
        }
    }
}

/// Host voice/video call-in-use state derived from `CapabilityAccessManager` + WASAPI `IAudioSessionManager2`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallInUseState {
    #[serde(default)]
    pub mic_in_use: bool,
    #[serde(default)]
    pub camera_in_use: bool,
    #[serde(default)]
    pub active_audio_sessions: usize,
    #[serde(default)]
    pub call_in_use: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyCategory {
    Text,
    Wasd,
    GameNav,
    Backspace,
    Enter,
    SelectAll,
    Other,
}

/// Maps a Win32 virtual key code to a coarse non-reversible `KeyCategory` (zero plaintext).
pub fn classify_vk(vkey: u16, ctrl_down: bool) -> KeyCategory {
    match vkey {
        0x08 => KeyCategory::Backspace,
        0x0D => KeyCategory::Enter,
        0x41 if ctrl_down => KeyCategory::SelectAll,
        0x57 | 0x41 | 0x53 | 0x44 => KeyCategory::Wasd,
        0x20 | 0x10 | 0xA0 | 0xA1 | 0x25..=0x28 => KeyCategory::GameNav,
        0x30..=0x39 | 0x42..=0x5A | 0xBA..=0xDF => KeyCategory::Text,
        _ => KeyCategory::Other,
    }
}

// -- Inline Win32 FFI for Raw Input, Cursor, Clipboard Seq, Lock State, CPU Times & XInput --

#[cfg(windows)]
mod win32_micro {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FileTime {
        dw_low_date_time: u32,
        dw_high_date_time: u32,
    }

    impl FileTime {
        fn to_u64(self) -> u64 {
            ((self.dw_high_date_time as u64) << 32) | (self.dw_low_date_time as u64)
        }
    }

    #[repr(C)]
    struct GuiThreadInfo {
        cb_size: u32,
        flags: u32,
        hwnd_active: HWND,
        hwnd_focus: HWND,
        hwnd_capture: HWND,
        hwnd_menu_owner: HWND,
        hwnd_move_size: HWND,
        hwnd_caret: HWND,
        rc_caret: RECT,
    }

    #[repr(C)]
    struct RawInputDevice {
        us_usage_page: u16,
        us_usage: u16,
        dw_flags: u32,
        hwnd_target: HWND,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RawInputHeader {
        dw_type: u32,
        dw_size: u32,
        h_device: isize,
        w_param: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RawMouse {
        us_flags: u16,
        _pad: u16,
        us_button_flags: u16,
        us_button_data: i16,
        ul_raw_buttons: u32,
        l_last_x: i32,
        l_last_y: i32,
        ul_extra_information: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RawKeyboard {
        make_code: u16,
        flags: u16,
        reserved: u16,
        v_key: u16,
        message: u32,
        extra_information: u32,
    }

    #[repr(C)]
    struct WndClassExW {
        cb_size: u32,
        style: u32,
        lpfn_wnd_proc: Option<unsafe extern "system" fn(HWND, u32, usize, LPARAM) -> isize>,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: *mut c_void,
        h_icon: *mut c_void,
        h_cursor: *mut c_void,
        hbr_background: *mut c_void,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: *mut c_void,
    }

    #[repr(C)]
    struct Msg {
        hwnd: HWND,
        message: u32,
        w_param: usize,
        l_param: LPARAM,
        time: u32,
        pt: Point,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct XInputGamepad {
        w_buttons: u16,
        b_left_trigger: u8,
        b_right_trigger: u8,
        s_thumb_lx: i16,
        s_thumb_ly: i16,
        s_thumb_rx: i16,
        s_thumb_ry: i16,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct XInputState {
        dw_packet_number: u32,
        gamepad: XInputGamepad,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct SystemPowerStatus {
        ac_line_status: u8,
        battery_flag: u8,
        battery_life_percent: u8,
        system_status_flag: u8,
        battery_life_time: u32,
        battery_full_life_time: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PowerBroadcastSetting {
        power_setting: Guid,
        data_length: u32,
        data: [u8; 4],
    }

    const GUID_CONSOLE_DISPLAY_STATE: Guid = Guid {
        data1: 0x6FE6_9556,
        data2: 0x704A,
        data3: 0x47A0,
        data4: [0x8F, 0x24, 0xC2, 0x8D, 0x93, 0x6F, 0xDA, 0x47],
    };

    static DISPLAY_ON: AtomicBool = AtomicBool::new(true);
    static SYSTEM_SUSPENDED: AtomicBool = AtomicBool::new(false);

    #[link(name = "user32")]
    extern "system" {
        fn GetCursorPos(lp_point: *mut Point) -> BOOL;
        fn GetClipboardSequenceNumber() -> u32;
        fn GetGUIThreadInfo(id_thread: u32, pgui: *mut GuiThreadInfo) -> BOOL;
        fn GetWindowLongW(hwnd: HWND, n_index: i32) -> i32;
        fn GetSystemMetrics(n_index: i32) -> i32;
        fn GetAsyncKeyState(v_key: i32) -> i16;
        fn RegisterRawInputDevices(
            p_raw_input_devices: *const RawInputDevice,
            ui_num_devices: u32,
            cb_size: u32,
        ) -> BOOL;
        fn GetRawInputData(
            h_raw_input: LPARAM,
            ui_command: u32,
            p_data: *mut c_void,
            pcb_size: *mut u32,
            cb_size_header: u32,
        ) -> u32;
        fn RegisterClassExW(lpwcx: *const WndClassExW) -> u16;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            h_wnd_parent: HWND,
            h_menu: *mut c_void,
            h_instance: *mut c_void,
            lp_param: *mut c_void,
        ) -> HWND;
        fn DefWindowProcW(hwnd: HWND, msg: u32, wparam: usize, lparam: LPARAM) -> isize;
        fn PeekMessageW(
            lp_msg: *mut Msg,
            hwnd: HWND,
            w_msg_filter_min: u32,
            w_msg_filter_max: u32,
            w_remove_msg: u32,
        ) -> BOOL;
        fn TranslateMessage(lp_msg: *const Msg) -> BOOL;
        fn DispatchMessageW(lp_msg: *const Msg) -> isize;
        fn DestroyWindow(hwnd: HWND) -> BOOL;
        fn RegisterPowerSettingNotification(
            h_recipient: HWND,
            power_setting_guid: *const Guid,
            flags: u32,
        ) -> *mut c_void;
        fn UnregisterPowerSettingNotification(handle: *mut c_void) -> BOOL;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn SHQueryUserNotificationState(pquns: *mut i32) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetSystemTimes(
            lp_idle_time: *mut FileTime,
            lp_kernel_time: *mut FileTime,
            lp_user_time: *mut FileTime,
        ) -> BOOL;
        fn GetSystemPowerStatus(lp_system_power_status: *mut SystemPowerStatus) -> BOOL;
        fn GetModuleHandleW(lp_module_name: *const u16) -> *mut c_void;
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(
            hkey: isize,
            lp_sub_key: *const u16,
            ul_options: u32,
            sam_desired: u32,
            phk_result: *mut isize,
        ) -> i32;
        fn RegEnumKeyExW(
            hkey: isize,
            dw_index: u32,
            lp_name: *mut u16,
            lpcch_name: *mut u32,
            lp_reserved: *mut u32,
            lp_class: *mut u16,
            lpcch_class: *mut u32,
            lpft_last_write_time: *mut FileTime,
        ) -> i32;
        fn RegQueryValueExW(
            hkey: isize,
            lp_value_name: *const u16,
            lp_reserved: *mut u32,
            lp_type: *mut u32,
            lp_data: *mut u8,
            lpcb_data: *mut u32,
        ) -> i32;
        fn RegCloseKey(hkey: isize) -> i32;
    }

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(pv_reserved: *mut c_void, dw_co_init: u32) -> i32;
        fn CoCreateInstance(
            rclsid: *const Guid,
            p_unk_outer: *mut c_void,
            dw_cls_context: u32,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> i32;
    }

    pub fn cursor_position() -> Option<(i32, i32)> {
        let mut pt = Point::default();
        unsafe { (GetCursorPos(&mut pt) != 0).then_some((pt.x, pt.y)) }
    }

    pub fn primary_screen_size() -> Option<(i32, i32)> {
        unsafe {
            let w = GetSystemMetrics(0);
            let h = GetSystemMetrics(1);
            (w > 0 && h > 0).then_some((w, h))
        }
    }

    pub fn clipboard_sequence_number() -> u32 {
        unsafe { GetClipboardSequenceNumber() }
    }

    pub fn query_user_notification_state() -> UserNotificationState {
        let mut state: i32 = 0;
        if unsafe { SHQueryUserNotificationState(&mut state) } >= 0 {
            UserNotificationState::from_win32(state)
        } else {
            UserNotificationState::Unknown
        }
    }

    pub fn is_workstation_locked() -> bool {
        query_user_notification_state().is_locked_or_absent()
    }

    pub fn query_power_battery_state() -> PowerBatteryState {
        let mut s = SystemPowerStatus::default();
        let ok = unsafe { GetSystemPowerStatus(&mut s) } != 0;
        PowerBatteryState {
            on_ac_power: ok.then(|| match s.ac_line_status {
                0 => Some(false),
                1 => Some(true),
                _ => None,
            }).flatten(),
            battery_pct: (ok && s.battery_life_percent <= 100).then_some(s.battery_life_percent),
            battery_saver: ok && (s.system_status_flag & 1) != 0,
            display_on: DISPLAY_ON.load(Ordering::Relaxed),
            system_suspended: SYSTEM_SUSPENDED.load(Ordering::Relaxed),
        }
    }

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(Some(0)).collect()
    }

    unsafe fn reg_read_qword(hkey: isize, value_name: &str) -> Option<u64> {
        let name_w = wide_z(value_name);
        let mut ty: u32 = 0;
        let mut val: u64 = 0;
        let mut size = std::mem::size_of::<u64>() as u32;
        if RegQueryValueExW(
            hkey,
            name_w.as_ptr(),
            std::ptr::null_mut(),
            &mut ty,
            (&mut val as *mut u64).cast::<u8>(),
            &mut size,
        ) == 0
            && size == 8
        {
            Some(val)
        } else {
            None
        }
    }

    unsafe fn scan_consent_store_in_use(subkey_path: &str, self_exe_lower: &str) -> bool {
        const HKEY_CURRENT_USER: isize = -2147483647;
        const KEY_READ: u32 = 0x20019;
        let path_w = wide_z(subkey_path);
        let mut root: isize = 0;
        if RegOpenKeyExW(HKEY_CURRENT_USER, path_w.as_ptr(), 0, KEY_READ, &mut root) != 0 {
            return false;
        }
        let mut in_use = false;
        let mut idx: u32 = 0;
        loop {
            let mut name_buf = [0u16; 260];
            let mut name_len = name_buf.len() as u32;
            let rc = RegEnumKeyExW(
                root,
                idx,
                name_buf.as_mut_ptr(),
                &mut name_len,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            if rc != 0 {
                break;
            }
            idx += 1;
            let child_name = String::from_utf16_lossy(&name_buf[..name_len as usize]);
            if child_name.eq_ignore_ascii_case("NonPackaged") {
                let nested = format!("{subkey_path}\\NonPackaged");
                if scan_consent_store_in_use(&nested, self_exe_lower) {
                    in_use = true;
                    break;
                }
                continue;
            }
            let lower = child_name.to_ascii_lowercase();
            if !self_exe_lower.is_empty() && lower.contains(self_exe_lower) {
                continue;
            }
            let child_w = wide_z(&child_name);
            let mut child_key: isize = 0;
            if RegOpenKeyExW(root, child_w.as_ptr(), 0, KEY_READ, &mut child_key) == 0 {
                let start = reg_read_qword(child_key, "LastUsedTimeStart").unwrap_or(0);
                let stop = reg_read_qword(child_key, "LastUsedTimeStop").unwrap_or(1);
                RegCloseKey(child_key);
                if start > 0 && stop == 0 {
                    in_use = true;
                    break;
                }
            }
        }
        RegCloseKey(root);
        in_use
    }

    pub fn count_active_audio_sessions_excluding_self() -> usize {
        const CLSID_MMDEVICE_ENUMERATOR: Guid = Guid {
            data1: 0xBCDE_0395,
            data2: 0xE52F,
            data3: 0x467C,
            data4: [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
        };
        const IID_IMMDEVICE_ENUMERATOR: Guid = Guid {
            data1: 0xA956_64D2,
            data2: 0x9614,
            data3: 0x4F35,
            data4: [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
        };
        const IID_IAUDIO_SESSION_MANAGER2: Guid = Guid {
            data1: 0x77AA_99A0,
            data2: 0x1BD6,
            data3: 0x484F,
            data4: [0x8B, 0xC7, 0x2C, 0x65, 0x4C, 0x9A, 0x9B, 0x6F],
        };
        const IID_IAUDIO_SESSION_CONTROL2: Guid = Guid {
            data1: 0xBFB7_FF88,
            data2: 0x7239,
            data3: 0x4FC9,
            data4: [0x8F, 0xA2, 0x07, 0xC9, 0x50, 0xBE, 0x9C, 0x6D],
        };
        const CLSCTX_ALL: u32 = 23;
        const E_RENDER: u32 = 0;
        const E_CONSOLE: u32 = 0;
        const AUDIO_SESSION_STATE_ACTIVE: i32 = 1;
        let own_pid = std::process::id();
        unsafe {
            let _ = CoInitializeEx(std::ptr::null_mut(), 0);
            let mut enum_ptr = std::ptr::null_mut();
            if CoCreateInstance(
                &CLSID_MMDEVICE_ENUMERATOR,
                std::ptr::null_mut(),
                CLSCTX_ALL,
                &IID_IMMDEVICE_ENUMERATOR,
                &mut enum_ptr,
            ) < 0
                || enum_ptr.is_null()
            {
                return 0;
            }
            let dev_enum = ComPtr(enum_ptr);
            let get_default: extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32 =
                dev_enum.vtable_slot(4);
            let mut dev_ptr = std::ptr::null_mut();
            if get_default(dev_enum.0, E_RENDER, E_CONSOLE, &mut dev_ptr) < 0 || dev_ptr.is_null() {
                return 0;
            }
            let dev = ComPtr(dev_ptr);
            let activate: extern "system" fn(
                *mut c_void,
                *const Guid,
                u32,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32 = dev.vtable_slot(3);
            let mut mgr_ptr = std::ptr::null_mut();
            if activate(
                dev.0,
                &IID_IAUDIO_SESSION_MANAGER2,
                CLSCTX_ALL,
                std::ptr::null_mut(),
                &mut mgr_ptr,
            ) < 0
                || mgr_ptr.is_null()
            {
                return 0;
            }
            let mgr = ComPtr(mgr_ptr);
            let get_sess_enum: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                mgr.vtable_slot(5);
            let mut se_ptr = std::ptr::null_mut();
            if get_sess_enum(mgr.0, &mut se_ptr) < 0 || se_ptr.is_null() {
                return 0;
            }
            let se = ComPtr(se_ptr);
            let get_count: extern "system" fn(*mut c_void, *mut i32) -> i32 = se.vtable_slot(3);
            let get_session: extern "system" fn(*mut c_void, i32, *mut *mut c_void) -> i32 =
                se.vtable_slot(4);
            let mut count = 0i32;
            if get_count(se.0, &mut count) < 0 || count <= 0 {
                return 0;
            }
            let mut active = 0usize;
            for i in 0..count {
                let mut ctl_ptr = std::ptr::null_mut();
                if get_session(se.0, i, &mut ctl_ptr) < 0 || ctl_ptr.is_null() {
                    continue;
                }
                let ctl = ComPtr(ctl_ptr);
                let get_state: extern "system" fn(*mut c_void, *mut i32) -> i32 =
                    ctl.vtable_slot(3);
                let mut state = 0i32;
                if get_state(ctl.0, &mut state) >= 0 && state == AUDIO_SESSION_STATE_ACTIVE {
                    let is_self = ctl
                        .query_interface(&IID_IAUDIO_SESSION_CONTROL2)
                        .map(|ctl2| {
                            let get_pid: extern "system" fn(*mut c_void, *mut u32) -> i32 =
                                ctl2.vtable_slot(14);
                            let mut pid = 0u32;
                            get_pid(ctl2.0, &mut pid) >= 0 && pid == own_pid
                        })
                        .unwrap_or(false);
                    if !is_self {
                        active += 1;
                    }
                }
            }
            active
        }
    }

    pub fn query_call_in_use_state() -> CallInUseState {
        let self_exe = std::env::current_exe()
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
            .unwrap_or_default();
        let mic_in_use = unsafe {
            scan_consent_store_in_use(
                r"SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone",
                &self_exe,
            )
        };
        let camera_in_use = unsafe {
            scan_consent_store_in_use(
                r"SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam",
                &self_exe,
            )
        };
        let active_audio_sessions = count_active_audio_sessions_excluding_self();
        let call_in_use = camera_in_use || (mic_in_use && active_audio_sessions > 0);
        CallInUseState {
            mic_in_use,
            camera_in_use,
            active_audio_sessions,
            call_in_use,
        }
    }

    /// Persistent PDH `\GPU Engine(*)\Utilization Percentage` sampler (matching `gpu_mem.rs` PDH API).
    pub struct GpuUtilizationSampler {
        query: isize,
        counter: isize,
        primed: bool,
    }

    impl Default for GpuUtilizationSampler {
        fn default() -> Self {
            use windows_sys::Win32::System::Performance::{
                PdhAddEnglishCounterW, PdhCloseQuery, PdhOpenQueryW,
            };
            unsafe {
                let mut query = 0isize;
                if PdhOpenQueryW(std::ptr::null(), 0, &mut query) != 0 {
                    return Self {
                        query: 0,
                        counter: 0,
                        primed: false,
                    };
                }
                let path = wide_z(r"\GPU Engine(*)\Utilization Percentage");
                let mut counter = 0isize;
                if PdhAddEnglishCounterW(query, path.as_ptr(), 0, &mut counter) != 0 {
                    PdhCloseQuery(query);
                    return Self {
                        query: 0,
                        counter: 0,
                        primed: false,
                    };
                }
                Self {
                    query,
                    counter,
                    primed: false,
                }
            }
        }
    }

    impl Drop for GpuUtilizationSampler {
        fn drop(&mut self) {
            if self.query != 0 {
                unsafe {
                    windows_sys::Win32::System::Performance::PdhCloseQuery(self.query);
                }
            }
        }
    }

    impl GpuUtilizationSampler {
        pub fn sample_gpu_pct(&mut self) -> Option<f64> {
            use windows_sys::Win32::System::Performance::{
                PdhCollectQueryData, PdhGetFormattedCounterArrayW, PDH_FMT_COUNTERVALUE_ITEM_W,
                PDH_FMT_DOUBLE, PDH_MORE_DATA,
            };
            if self.query == 0 || self.counter == 0 {
                return None;
            }
            unsafe {
                if PdhCollectQueryData(self.query) != 0 {
                    return None;
                }
                if !self.primed {
                    self.primed = true;
                    return None;
                }
                let (mut size, mut count) = (0u32, 0u32);
                let status = PdhGetFormattedCounterArrayW(
                    self.counter,
                    PDH_FMT_DOUBLE,
                    &mut size,
                    &mut count,
                    std::ptr::null_mut(),
                );
                if status != PDH_MORE_DATA || size == 0 {
                    return None;
                }
                let mut buf = vec![0u64; (size as usize).div_ceil(8)];
                let items = buf.as_mut_ptr() as *mut PDH_FMT_COUNTERVALUE_ITEM_W;
                if PdhGetFormattedCounterArrayW(
                    self.counter,
                    PDH_FMT_DOUBLE,
                    &mut size,
                    &mut count,
                    items,
                ) != 0
                {
                    return None;
                }
                let mut max_engine = 0.0f64;
                let mut sum_3d = 0.0f64;
                for i in 0..count as usize {
                    let item = &*items.add(i);
                    if item.szName.is_null() || !matches!(item.FmtValue.CStatus, 0 | 1) {
                        continue;
                    }
                    let val = item.FmtValue.Anonymous.doubleValue;
                    if !val.is_finite() || val < 0.0 {
                        continue;
                    }
                    let mut len = 0usize;
                    while *item.szName.add(len) != 0 {
                        len += 1;
                    }
                    let name = String::from_utf16_lossy(std::slice::from_raw_parts(item.szName, len));
                    if name.to_ascii_lowercase().contains("engtype_3d") {
                        sum_3d += val;
                    } else if val > max_engine {
                        max_engine = val;
                    }
                }
                Some(sum_3d.max(max_engine).clamp(0.0, 100.0))
            }
        }
    }

    pub fn query_focused_control_info(fg_hwnd: HWND) -> (String, bool) {
        if fg_hwnd.is_null() {
            return (String::new(), false);
        }
        unsafe {
            let mut pid = 0u32;
            let tid = GetWindowThreadProcessId(fg_hwnd, &mut pid);
            let mut gti = GuiThreadInfo {
                cb_size: std::mem::size_of::<GuiThreadInfo>() as u32,
                flags: 0,
                hwnd_active: std::ptr::null_mut(),
                hwnd_focus: std::ptr::null_mut(),
                hwnd_capture: std::ptr::null_mut(),
                hwnd_menu_owner: std::ptr::null_mut(),
                hwnd_move_size: std::ptr::null_mut(),
                hwnd_caret: std::ptr::null_mut(),
                rc_caret: RECT {
                    left: 0,
                    top: 0,
                    right: 0,
                    bottom: 0,
                },
            };
            if GetGUIThreadInfo(tid, &mut gti) == 0 || gti.hwnd_focus.is_null() {
                return (String::new(), false);
            }
            let mut cls_buf = [0u16; 64];
            let clen = GetClassNameW(gti.hwnd_focus, cls_buf.as_mut_ptr(), cls_buf.len() as i32);
            let cls = if clen > 0 {
                String::from_utf16_lossy(&cls_buf[..clen as usize])
            } else {
                String::new()
            };
            const GWL_STYLE: i32 = -16;
            const ES_PASSWORD: i32 = 0x0020;
            let style = GetWindowLongW(gti.hwnd_focus, GWL_STYLE);
            let is_pwd = cls.eq_ignore_ascii_case("edit") && (style & ES_PASSWORD) != 0;
            (cls, is_pwd)
        }
    }

    #[derive(Default)]
    pub struct CpuTimesSampler {
        prev: Option<(u64, u64, u64)>,
    }

    impl CpuTimesSampler {
        pub fn sample_cpu_pct(&mut self) -> Option<f64> {
            let mut idle = FileTime::default();
            let mut kernel = FileTime::default();
            let mut user = FileTime::default();
            if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
                return None;
            }
            let cur = (idle.to_u64(), kernel.to_u64(), user.to_u64());
            let prev = self.prev.replace(cur)?;
            let d_idle = cur.0.saturating_sub(prev.0);
            let d_kernel = cur.1.saturating_sub(prev.1);
            let d_user = cur.2.saturating_sub(prev.2);
            let total = d_kernel.saturating_add(d_user);
            if total == 0 {
                return Some(0.0);
            }
            let busy = total.saturating_sub(d_idle);
            Some(((busy as f64) * 100.0 / (total as f64)).clamp(0.0, 100.0))
        }
    }

    type XInputGetStateFn = unsafe extern "system" fn(u32, *mut XInputState) -> u32;

    fn load_xinput_get_state() -> Option<XInputGetStateFn> {
        static FN: OnceLock<Option<XInputGetStateFn>> = OnceLock::new();
        *FN.get_or_init(|| unsafe {
            for dll in ["xinput1_4.dll\0", "xinput9_1_0.dll\0"] {
                let wide: Vec<u16> = dll.encode_utf16().collect();
                let h = LoadLibraryW(wide.as_ptr());
                if !h.is_null() {
                    let sym = GetProcAddress(h, b"XInputGetState\0".as_ptr());
                    if !sym.is_null() {
                        let f: XInputGetStateFn = std::mem::transmute(sym);
                        return Some(f);
                    }
                }
            }
            None
        })
    }

    #[derive(Default)]
    pub struct XInputPoller {
        last_packets: [u32; 4],
    }

    impl XInputPoller {
        pub fn poll_active(&mut self) -> bool {
            let Some(get_state) = load_xinput_get_state() else {
                return false;
            };
            let mut active = false;
            for idx in 0..4u32 {
                let mut st = XInputState::default();
                let res = unsafe { get_state(idx, &mut st) };
                if res == 0 {
                    let changed = st.dw_packet_number != self.last_packets[idx as usize];
                    self.last_packets[idx as usize] = st.dw_packet_number;
                    let g = st.gamepad;
                    let engaged = g.w_buttons != 0
                        || g.b_left_trigger > 30
                        || g.b_right_trigger > 30
                        || g.s_thumb_lx.saturating_abs() > 8000
                        || g.s_thumb_ly.saturating_abs() > 8000
                        || g.s_thumb_rx.saturating_abs() > 8000
                        || g.s_thumb_ry.saturating_abs() > 8000;
                    if changed || engaged {
                        active = true;
                    }
                }
            }
            active
        }
    }

    static RAW_INPUT_TARGET: OnceLock<Mutex<Option<Weak<dyn RawInputSink>>>> = OnceLock::new();

    unsafe extern "system" fn raw_input_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: usize,
        lparam: LPARAM,
    ) -> isize {
        const WM_INPUT: u32 = 0x00FF;
        const WM_POWERBROADCAST: u32 = 0x0218;
        const PBT_APMSUSPEND: usize = 0x0004;
        const PBT_APMRESUMESUSPEND: usize = 0x0007;
        const PBT_APMRESUMEAUTOMATIC: usize = 0x0012;
        const PBT_POWERSETTINGCHANGE: usize = 0x8013;
        const RID_INPUT: u32 = 0x1000_0003;
        const RIM_TYPEMOUSE: u32 = 0;
        const RIM_TYPEKEYBOARD: u32 = 1;
        const RI_KEY_BREAK: u16 = 0x0001;
        const RI_MOUSE_LEFT_DOWN: u16 = 0x0001;
        const RI_MOUSE_RIGHT_DOWN: u16 = 0x0004;
        const RI_MOUSE_WHEEL: u16 = 0x0400;

        if msg == WM_POWERBROADCAST {
            match wparam {
                PBT_APMSUSPEND => {
                    SYSTEM_SUSPENDED.store(true, Ordering::Relaxed);
                }
                PBT_APMRESUMESUSPEND | PBT_APMRESUMEAUTOMATIC => {
                    SYSTEM_SUSPENDED.store(false, Ordering::Relaxed);
                }
                PBT_POWERSETTINGCHANGE if lparam != 0 => {
                    let pbs = &*(lparam as *const PowerBroadcastSetting);
                    if pbs.data_length >= 4 {
                        let val = u32::from_ne_bytes(pbs.data);
                        DISPLAY_ON.store(val != 0, Ordering::Relaxed);
                    }
                }
                _ => {}
            }
            return 1;
        }

        if msg == WM_INPUT {
            let mut buf = [0u64; 16];
            let mut size = std::mem::size_of_val(&buf) as u32;
            let got = GetRawInputData(
                lparam,
                RID_INPUT,
                buf.as_mut_ptr() as *mut c_void,
                &mut size,
                std::mem::size_of::<RawInputHeader>() as u32,
            );
            if got != u32::MAX && (got as usize) >= std::mem::size_of::<RawInputHeader>() {
                let base = buf.as_ptr() as *const u8;
                let hdr = std::ptr::read_unaligned(base as *const RawInputHeader);
                let watcher = RAW_INPUT_TARGET
                    .get_or_init(|| Mutex::new(None))
                    .lock()
                    .as_ref()
                    .and_then(|w| w.upgrade());
                if let Some(w) = watcher {
                    let now = unix_now();
                    if hdr.dw_type == RIM_TYPEKEYBOARD
                        && (got as usize)
                            >= std::mem::size_of::<RawInputHeader>()
                                + std::mem::size_of::<RawKeyboard>()
                    {
                        let kb = std::ptr::read_unaligned(
                            base.add(std::mem::size_of::<RawInputHeader>()) as *const RawKeyboard,
                        );
                        if (kb.flags & RI_KEY_BREAK) == 0 {
                            let ctrl_down = (GetAsyncKeyState(0x11) as u16 & 0x8000) != 0;
                            let cat = classify_vk(kb.v_key, ctrl_down);
                            w.on_raw_key(cat, now);
                        }
                    } else if hdr.dw_type == RIM_TYPEMOUSE
                        && (got as usize)
                            >= std::mem::size_of::<RawInputHeader>()
                                + std::mem::size_of::<RawMouse>()
                    {
                        let ms = std::ptr::read_unaligned(
                            base.add(std::mem::size_of::<RawInputHeader>()) as *const RawMouse,
                        );
                        if (ms.us_button_flags & (RI_MOUSE_LEFT_DOWN | RI_MOUSE_RIGHT_DOWN)) != 0 {
                            if let Some((x, y)) = cursor_position() {
                                w.on_raw_mouse_click(x, y, now);
                            }
                        }
                        if (ms.us_button_flags & RI_MOUSE_WHEEL) != 0 && ms.us_button_data != 0 {
                            w.on_raw_wheel(ms.us_button_data as i32, now);
                        }
                    }
                }
            }
            return 0;
        }
        DefWindowProcW(hwnd, msg, wparam, lparam)
    }

    pub fn spawn_raw_input_thread(
        sink: Arc<dyn RawInputSink>,
        stop: Arc<AtomicBool>,
    ) -> Option<std::thread::JoinHandle<()>> {
        *RAW_INPUT_TARGET.get_or_init(|| Mutex::new(None)).lock() = Some(Arc::downgrade(&sink));
        std::thread::Builder::new()
            .name("perception-raw-input".into())
            .spawn(move || unsafe {
                let hinst = GetModuleHandleW(std::ptr::null());
                let cls_name: Vec<u16> = "WifeRawInputSinkWindow\0".encode_utf16().collect();
                let wc = WndClassExW {
                    cb_size: std::mem::size_of::<WndClassExW>() as u32,
                    style: 0,
                    lpfn_wnd_proc: Some(raw_input_wnd_proc),
                    cb_cls_extra: 0,
                    cb_wnd_extra: 0,
                    h_instance: hinst,
                    h_icon: std::ptr::null_mut(),
                    h_cursor: std::ptr::null_mut(),
                    hbr_background: std::ptr::null_mut(),
                    lpsz_menu_name: std::ptr::null(),
                    lpsz_class_name: cls_name.as_ptr(),
                    h_icon_sm: std::ptr::null_mut(),
                };
                let _ = RegisterClassExW(&wc);
                let hwnd_message = (-3isize) as HWND;
                let hwnd = CreateWindowExW(
                    0,
                    cls_name.as_ptr(),
                    cls_name.as_ptr(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    hwnd_message,
                    std::ptr::null_mut(),
                    hinst,
                    std::ptr::null_mut(),
                );
                if hwnd.is_null() {
                    return;
                }
                const RIDEV_INPUTSINK: u32 = 0x0000_0100;
                let devices = [
                    RawInputDevice {
                        us_usage_page: 0x01,
                        us_usage: 0x06, // Keyboard
                        dw_flags: RIDEV_INPUTSINK,
                        hwnd_target: hwnd,
                    },
                    RawInputDevice {
                        us_usage_page: 0x01,
                        us_usage: 0x02, // Mouse
                        dw_flags: RIDEV_INPUTSINK,
                        hwnd_target: hwnd,
                    },
                ];
                let _ = RegisterRawInputDevices(
                    devices.as_ptr(),
                    devices.len() as u32,
                    std::mem::size_of::<RawInputDevice>() as u32,
                );
                let power_notify = RegisterPowerSettingNotification(
                    hwnd,
                    &GUID_CONSOLE_DISPLAY_STATE,
                    0,
                );
                let mut msg = std::mem::zeroed::<Msg>();
                while !stop.load(Ordering::Relaxed) {
                    while PeekMessageW(&mut msg, hwnd, 0, 0, 1) != 0 {
                        TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
                if !power_notify.is_null() {
                    let _ = UnregisterPowerSettingNotification(power_notify);
                }
                DestroyWindow(hwnd);
            })
            .ok()
    }
}

#[cfg(not(windows))]
mod win32_micro {
    use super::*;

    pub fn cursor_position() -> Option<(i32, i32)> {
        None
    }
    pub fn primary_screen_size() -> Option<(i32, i32)> {
        None
    }
    pub fn clipboard_sequence_number() -> u32 {
        0
    }
    pub fn query_user_notification_state() -> UserNotificationState {
        UserNotificationState::Unknown
    }
    pub fn is_workstation_locked() -> bool {
        false
    }
    pub fn query_power_battery_state() -> PowerBatteryState {
        PowerBatteryState::default()
    }
    pub fn query_call_in_use_state() -> CallInUseState {
        CallInUseState::default()
    }
    pub fn query_focused_control_info(_fg_hwnd: HWND) -> (String, bool) {
        (String::new(), false)
    }
    #[derive(Default)]
    pub struct CpuTimesSampler;
    impl CpuTimesSampler {
        pub fn sample_cpu_pct(&mut self) -> Option<f64> {
            None
        }
    }
    #[derive(Default)]
    pub struct GpuUtilizationSampler;
    impl GpuUtilizationSampler {
        pub fn sample_gpu_pct(&mut self) -> Option<f64> {
            None
        }
    }
    #[derive(Default)]
    pub struct XInputPoller;
    impl XInputPoller {
        pub fn poll_active(&mut self) -> bool {
            false
        }
    }
    pub fn spawn_raw_input_thread(
        _sink: Arc<dyn RawInputSink>,
        _stop: Arc<AtomicBool>,
    ) -> Option<std::thread::JoinHandle<()>> {
        None
    }
}

pub fn cursor_position() -> Option<(i32, i32)> {
    win32_micro::cursor_position()
}

pub fn primary_screen_size() -> Option<(i32, i32)> {
    win32_micro::primary_screen_size()
}

pub fn clipboard_sequence_number() -> u32 {
    win32_micro::clipboard_sequence_number()
}

pub fn user_notification_state() -> UserNotificationState {
    win32_micro::query_user_notification_state()
}

pub fn power_battery_state() -> PowerBatteryState {
    win32_micro::query_power_battery_state()
}

pub fn call_in_use_state() -> CallInUseState {
    win32_micro::query_call_in_use_state()
}

pub fn is_workstation_locked() -> bool {
    win32_micro::is_workstation_locked()
}

// -- Background watcher publishing sanitized perception events to Bus ---------


pub fn query_focused_control_info(fg_hwnd: HWND) -> (String, bool) {
    win32_micro::query_focused_control_info(fg_hwnd)
}

pub use win32_micro::{
    spawn_raw_input_thread, CpuTimesSampler, GpuUtilizationSampler, XInputPoller,
};
