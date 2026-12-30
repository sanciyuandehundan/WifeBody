//! Native Win32/OS window host operations, monitor topology/DPI projection,
//! child WebView2 focus guards, OS click-through styles, clipboard, and verified `SetWindowPos`.

use crate::spotlight::{Point2, Rect2};
#[cfg(not(windows))]
use tao::dpi::LogicalSize;
use tao::dpi::LogicalPosition;
use tao::window::Window;

#[cfg(windows)]
use std::time::Duration;
#[cfg(windows)]
use tao::platform::windows::WindowExtWindows;

#[cfg(windows)]
pub(super) fn focus_native_window(window: &Window) {
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::UI::WindowsAndMessaging::{SetForegroundWindow, ShowWindow, SW_SHOW};
    let hwnd = window.hwnd() as HWND;
    if !hwnd.is_null() {
        unsafe {
            ShowWindow(hwnd, SW_SHOW);
            SetForegroundWindow(hwnd);
        }
    }
    window.set_focus();
}

#[cfg(not(windows))]
pub(super) fn focus_native_window(window: &Window) {
    window.set_focus();
}

/// Typed guard inputs deciding whether a previously captured foreground HWND may be restored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ForegroundRestoreGuard {
    pub(super) prev_hwnd: isize,
    pub(super) self_hwnd: isize,
    pub(super) is_valid_window: bool,
    pub(super) is_child_of_self: bool,
}

/// Returns `true` only when `prev_hwnd` is a valid, non-null, external window distinct from `self_hwnd`.
pub(super) const fn should_restore_foreground_hwnd(guard: ForegroundRestoreGuard) -> bool {
    guard.prev_hwnd != 0
        && guard.prev_hwnd != guard.self_hwnd
        && guard.is_valid_window
        && !guard.is_child_of_self
}

/// Captures the current OS foreground HWND before focusing `self_window`, returning `None`
/// if foreground focus is already on `self_window` or one of its child HWNDs.
#[cfg(windows)]
pub(super) fn capture_external_foreground_hwnd(self_window: &Window) -> Option<isize> {
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, IsChild, IsWindow};

    let self_hwnd = self_window.hwnd() as HWND;
    let fg = unsafe { GetForegroundWindow() };
    let guard = ForegroundRestoreGuard {
        prev_hwnd: fg as isize,
        self_hwnd: self_hwnd as isize,
        is_valid_window: !fg.is_null() && unsafe { IsWindow(fg) } != 0,
        is_child_of_self: !self_hwnd.is_null() && !fg.is_null() && unsafe { IsChild(self_hwnd, fg) } != 0,
    };
    should_restore_foreground_hwnd(guard).then_some(fg as isize)
}

#[cfg(not(windows))]
pub(super) fn capture_external_foreground_hwnd(_self_window: &Window) -> Option<isize> {
    None
}

/// Restores OS foreground focus to `prev_hwnd` if it is still a valid external window.
#[cfg(windows)]
pub(super) fn restore_foreground_hwnd(prev_hwnd: isize, self_window: &Window) -> bool {
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::UI::WindowsAndMessaging::{IsChild, IsWindow, SetForegroundWindow};

    let self_hwnd = self_window.hwnd() as HWND;
    let target = prev_hwnd as HWND;
    let guard = ForegroundRestoreGuard {
        prev_hwnd,
        self_hwnd: self_hwnd as isize,
        is_valid_window: !target.is_null() && unsafe { IsWindow(target) } != 0,
        is_child_of_self: !self_hwnd.is_null()
            && !target.is_null()
            && unsafe { IsChild(self_hwnd, target) } != 0,
    };
    if !should_restore_foreground_hwnd(guard) {
        return false;
    }
    unsafe { SetForegroundWindow(target) != 0 }
}

#[cfg(not(windows))]
pub(super) fn restore_foreground_hwnd(_prev_hwnd: isize, _self_window: &Window) -> bool {
    false
}

/// Snapshot of OS foreground/focus ownership relative to a top-level host window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WindowFocusSnapshot {
    pub(super) host_is_foreground: bool,
    pub(super) focus_is_host_or_child: bool,
}

/// Returns `true` when focus still belongs to the host window or one of its child HWNDs
/// (such as WebView2 `Chrome_WidgetWin_*`), meaning `WM_KILLFOCUS` -> `WindowEvent::Focused(false)`
/// is an internal child-focus transfer rather than real focus loss.
pub(super) const fn is_host_or_child_still_focused(snap: WindowFocusSnapshot) -> bool {
    snap.host_is_foreground || snap.focus_is_host_or_child
}

#[cfg(windows)]
pub(super) fn is_window_or_child_focused(window: &Window) -> bool {
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetFocus;
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, IsChild};

    let hwnd = window.hwnd() as HWND;
    if hwnd.is_null() {
        return false;
    }
    unsafe {
        let fg = GetForegroundWindow();
        let focus = GetFocus();
        is_host_or_child_still_focused(WindowFocusSnapshot {
            host_is_foreground: fg == hwnd || (!fg.is_null() && IsChild(hwnd, fg) != 0),
            focus_is_host_or_child: !focus.is_null()
                && (focus == hwnd || IsChild(hwnd, focus) != 0),
        })
    }
}

#[cfg(not(windows))]
pub(super) fn is_window_or_child_focused(_window: &Window) -> bool {
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ClickThroughInputs {
    pub(super) ghost: bool,
    pub(super) cursor_in_hitbox: bool,
    pub(super) force_interactive: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CapsuleClickThroughMode {
    /// Cursor is inside the compact interactive hitbox (or focus is being acquired).
    Interactive,
    /// Interactive mode is enabled, but cursor is in the transparent feathering margin outside
    /// the compact hitbox: passes clicks through to underlying windows without disturbing focus.
    MarginPassthrough,
    /// Full Ghost Mode (`mouse_invisible`): OS-level click-through and never activates.
    Ghost,
}

pub(super) fn resolve_click_through_mode(inputs: ClickThroughInputs) -> CapsuleClickThroughMode {
    if inputs.ghost {
        CapsuleClickThroughMode::Ghost
    } else if inputs.force_interactive || inputs.cursor_in_hitbox {
        CapsuleClickThroughMode::Interactive
    } else {
        CapsuleClickThroughMode::MarginPassthrough
    }
}

/// Computes the next Win32 `GWL_EXSTYLE` for the transparent WebView2 floating companion window.
///
/// Invariant (verified empirically on Windows DWM + WebView2 DirectComposition):
/// - `WS_EX_LAYERED` is ALWAYS preserved once set (never stripped), paired with a one-time
///   `SetLayeredWindowAttributes(hwnd, 0, 255, LWA_ALPHA)`.
/// - Only `WS_EX_TRANSPARENT` and `WS_EX_NOACTIVATE` are toggled on the host top-level HWND.
/// - Child WebView2 HWNDs (`WRY_WEBVIEW`, `Chrome_WidgetWin_*`, `Chrome_RenderWidgetHostHWND`,
///   `Intermediate D3D Window`) are NEVER mutated, because clearing `WS_EX_TRANSPARENT` on
///   Chromium child HWNDs blanks the DirectComposition visual surface while setting
///   `WS_EX_LAYERED | WS_EX_TRANSPARENT` on the top-level host HWND already routes OS hit-testing
///   100% through the entire window tree.
#[cfg(windows)]
pub(super) fn compute_capsule_ex_style_for_mode(
    current_ex: isize,
    mode: CapsuleClickThroughMode,
) -> isize {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TRANSPARENT,
    };
    let with_layered = current_ex | (WS_EX_LAYERED as isize);
    match mode {
        CapsuleClickThroughMode::Interactive => {
            with_layered & !((WS_EX_TRANSPARENT | WS_EX_NOACTIVATE) as isize)
        }
        CapsuleClickThroughMode::MarginPassthrough => {
            (with_layered | (WS_EX_TRANSPARENT as isize)) & !(WS_EX_NOACTIVATE as isize)
        }
        CapsuleClickThroughMode::Ghost => {
            with_layered | ((WS_EX_TRANSPARENT | WS_EX_NOACTIVATE) as isize)
        }
    }
}

/// Applies true OS-level click-through mode to the host floating companion HWND
/// without disturbing WebView2 DirectComposition transparency or child HWND surfaces.
#[cfg(windows)]
pub(super) fn apply_capsule_click_through_mode(window: &Window, mode: CapsuleClickThroughMode) {
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetWindowLongPtrW, SetLayeredWindowAttributes, SetWindowLongPtrW, SetWindowPos,
        GWL_EXSTYLE, LWA_ALPHA, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
        SWP_NOZORDER, WS_EX_LAYERED,
    };

    let hwnd = window.hwnd() as HWND;
    if !hwnd.is_null() {
        unsafe {
            let ex = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
            let had_layered = (ex & (WS_EX_LAYERED as isize)) != 0;
            let next = compute_capsule_ex_style_for_mode(ex, mode);
            if next != ex {
                SetWindowLongPtrW(hwnd, GWL_EXSTYLE, next);
            }
            if !had_layered {
                SetLayeredWindowAttributes(hwnd, 0, 255, LWA_ALPHA);
            }
            if next != ex {
                SetWindowPos(
                    hwnd,
                    std::ptr::null_mut(),
                    0,
                    0,
                    0,
                    0,
                    SWP_NOZORDER | SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
                );
            }
        }
    }
}

#[cfg(not(windows))]
pub(super) fn apply_capsule_click_through_mode(window: &Window, mode: CapsuleClickThroughMode) {
    let ignore = !matches!(mode, CapsuleClickThroughMode::Interactive);
    let _ = window.set_ignore_cursor_events(ignore);
}

#[cfg(any(windows, test))]
pub(super) fn encode_clipboard_utf16_nul(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

pub(super) fn copy_text_to_clipboard(text: &str) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{BOOL, HANDLE, HGLOBAL, HWND};

        const GMEM_MOVEABLE: u32 = 0x0002;
        const CF_UNICODETEXT: u32 = 13;

        #[link(name = "user32")]
        extern "system" {
            fn OpenClipboard(hwnd_new_owner: HWND) -> BOOL;
            fn EmptyClipboard() -> BOOL;
            fn SetClipboardData(u_format: u32, h_mem: HANDLE) -> HANDLE;
            fn CloseClipboard() -> BOOL;
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalAlloc(u_flags: u32, dw_bytes: usize) -> HGLOBAL;
            fn GlobalLock(h_mem: HGLOBAL) -> *mut std::ffi::c_void;
            fn GlobalUnlock(h_mem: HGLOBAL) -> BOOL;
            fn GlobalFree(h_mem: HGLOBAL) -> HGLOBAL;
        }

        let wide = encode_clipboard_utf16_nul(text);
        let Some(byte_len) = wide.len().checked_mul(std::mem::size_of::<u16>()) else {
            tracing::warn!("clipboard text byte length overflow");
            return;
        };

        unsafe {
            let hmem = GlobalAlloc(GMEM_MOVEABLE, byte_len);
            if hmem.is_null() {
                tracing::warn!("GlobalAlloc failed for clipboard copy");
                return;
            }
            let dst = GlobalLock(hmem) as *mut u16;
            if dst.is_null() {
                GlobalFree(hmem);
                tracing::warn!("GlobalLock failed for clipboard copy");
                return;
            }
            std::ptr::copy_nonoverlapping(wide.as_ptr(), dst, wide.len());
            GlobalUnlock(hmem);

            let mut opened = false;
            for attempt in 0..5 {
                if OpenClipboard(std::ptr::null_mut()) != 0 {
                    opened = true;
                    break;
                }
                if attempt + 1 < 5 {
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
            if !opened {
                GlobalFree(hmem);
                tracing::warn!("OpenClipboard failed after retries");
                return;
            }

            if EmptyClipboard() == 0 {
                CloseClipboard();
                GlobalFree(hmem);
                tracing::warn!("EmptyClipboard failed");
                return;
            }

            let placed = SetClipboardData(CF_UNICODETEXT, hmem as HANDLE);
            CloseClipboard();
            if placed.is_null() {
                GlobalFree(hmem);
                tracing::warn!("SetClipboardData(CF_UNICODETEXT) failed");
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = text;
    }
}

/// Physical virtual-screen monitor work area (`rcWork` in device pixels) paired with its scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonitorWorkArea {
    pub phys: Rect2,
    pub scale: f64,
}

impl MonitorWorkArea {
    /// Projects this monitor's physical work area into logical coordinates at `target_scale`.
    /// Projecting all monitors at a single uniform `target_scale` preserves strict disjointness
    /// across mixed-DPI multi-monitor layouts.
    pub fn logical_at_scale(self, target_scale: f64) -> Rect2 {
        let s = if target_scale.is_finite() {
            target_scale.max(0.5)
        } else {
            1.0
        };
        Rect2::new(
            (self.phys.x as f64 / s) as f32,
            (self.phys.y as f64 / s) as f32,
            (self.phys.w as f64 / s) as f32,
            (self.phys.h as f64 / s) as f32,
        )
    }
}

fn monitor_work_area_phys(mon: &tao::monitor::MonitorHandle) -> MonitorWorkArea {
    let scale = mon.scale_factor().max(0.5);
    #[cfg(windows)]
    {
        use tao::platform::windows::MonitorHandleExtWindows;
        use windows_sys::Win32::Graphics::Gdi::{GetMonitorInfoW, HMONITOR, MONITORINFO};
        let hmon = mon.hmonitor() as HMONITOR;
        if !hmon.is_null() {
            let mut info: MONITORINFO = unsafe { std::mem::zeroed() };
            info.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
            if unsafe { GetMonitorInfoW(hmon, &mut info) } != 0 {
                let rc = info.rcWork;
                let w = (rc.right - rc.left).max(1) as f32;
                let h = (rc.bottom - rc.top).max(1) as f32;
                return MonitorWorkArea {
                    phys: Rect2::new(rc.left as f32, rc.top as f32, w, h),
                    scale,
                };
            }
        }
    }
    let pos = mon.position();
    let sz = mon.size();
    MonitorWorkArea {
        phys: Rect2::new(
            pos.x as f32,
            pos.y as f32,
            sz.width.max(1) as f32,
            sz.height.max(1) as f32,
        ),
        scale,
    }
}

fn monitor_work_area_logical(mon: &tao::monitor::MonitorHandle) -> Rect2 {
    let m = monitor_work_area_phys(mon);
    m.logical_at_scale(m.scale)
}

pub(super) fn available_monitor_work_areas_phys(window: &Window) -> Vec<MonitorWorkArea> {
    let mut areas: Vec<MonitorWorkArea> = window
        .available_monitors()
        .map(|m| monitor_work_area_phys(&m))
        .collect();
    if areas.is_empty() {
        if let Some(m) = window.current_monitor().or_else(|| window.primary_monitor()) {
            areas.push(monitor_work_area_phys(&m));
        }
    }
    areas
}

pub(super) fn available_monitor_work_areas_at_scale(window: &Window, target_scale: f64) -> Vec<Rect2> {
    available_monitor_work_areas_phys(window)
        .into_iter()
        .map(|m| m.logical_at_scale(target_scale))
        .collect()
}

pub(super) fn monitor_logical_bounds(window: &Window) -> Option<Rect2> {
    let mon = window.current_monitor().or_else(|| window.primary_monitor())?;
    Some(monitor_work_area_logical(&mon))
}

pub(super) fn monitor_logical_bounds_at_scale(window: &Window, target_scale: f64) -> Option<Rect2> {
    let mon = window.current_monitor().or_else(|| window.primary_monitor())?;
    Some(monitor_work_area_phys(&mon).logical_at_scale(target_scale))
}

/// Resolves the target monitor work area for `logical_rect` (expressed in `target_scale`
/// logical coordinates) by hit-testing its physical center against disjoint physical monitor
/// `rcWork` rects, then projecting the matched monitor into `target_scale` logical space.
pub fn resolve_monitor_logical_for_rect(
    logical_rect: Rect2,
    target_scale: f64,
    monitors: &[MonitorWorkArea],
) -> Option<Rect2> {
    let s = if target_scale.is_finite() {
        target_scale.max(0.5)
    } else {
        1.0
    };
    let phys_monitors: Vec<Rect2> = monitors.iter().map(|m| m.phys).collect();
    let center = logical_rect.center();
    let phys_pt = Point2::new((center.x as f64 * s) as f32, (center.y as f64 * s) as f32);
    let matched_phys = monitor_containing_point(phys_pt, &phys_monitors)?;
    Some(
        MonitorWorkArea {
            phys: matched_phys,
            scale: s,
        }
        .logical_at_scale(s),
    )
}

/// Selects the monitor work-area rect in `monitors` containing `point` (or the nearest valid
/// monitor if `point` lies on a boundary), preventing stale `current_monitor()` pull-back during
/// monitor disconnect or cross-monitor jumps.
pub fn monitor_containing_point(point: Point2, monitors: &[Rect2]) -> Option<Rect2> {
    let valid: Vec<Rect2> = monitors
        .iter()
        .copied()
        .filter(|m| {
            m.x.is_finite()
                && m.y.is_finite()
                && m.w.is_finite()
                && m.h.is_finite()
                && m.w > 0.0
                && m.h > 0.0
        })
        .collect();
    if valid.is_empty() {
        return None;
    }
    if !point.x.is_finite() || !point.y.is_finite() {
        return Some(valid[0]);
    }
    if let Some(exact) = valid.iter().copied().find(|m| {
        point.x >= m.x && point.x < m.x + m.w && point.y >= m.y && point.y < m.y + m.h
    }) {
        return Some(exact);
    }
    let mut best = valid[0];
    let mut best_dist_sq = f32::INFINITY;
    for m in valid {
        let dx = if point.x < m.x {
            m.x - point.x
        } else if point.x > m.x + m.w {
            point.x - (m.x + m.w)
        } else {
            0.0
        };
        let dy = if point.y < m.y {
            m.y - point.y
        } else if point.y > m.y + m.h {
            point.y - (m.y + m.h)
        } else {
            0.0
        };
        let dist_sq = dx * dx + dy * dy;
        if dist_sq < best_dist_sq {
            best = m;
            best_dist_sq = dist_sq;
        }
    }
    Some(best)
}

/// Physical screen-pixel window bounds used to diff native `SetWindowPos` updates across DPI changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PhysicalWindowBounds {
    pub(super) x: i32,
    pub(super) y: i32,
    pub(super) w: i32,
    pub(super) h: i32,
}

pub(super) fn compute_physical_window_bounds(logical: Rect2, scale: f64) -> PhysicalWindowBounds {
    let s = if scale.is_finite() {
        scale.max(0.5)
    } else {
        1.0
    };
    PhysicalWindowBounds {
        x: (logical.x as f64 * s).round() as i32,
        y: (logical.y as f64 * s).round() as i32,
        w: (logical.w as f64 * s).round().max(1.0) as i32,
        h: (logical.h as f64 * s).round().max(1.0) as i32,
    }
}

#[cfg(windows)]
unsafe fn read_window_phys_bounds(
    hwnd: windows_sys::Win32::Foundation::HWND,
) -> Option<PhysicalWindowBounds> {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::UI::WindowsAndMessaging::GetWindowRect;

    let mut rc = RECT {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    if GetWindowRect(hwnd, &mut rc) != 0 {
        Some(PhysicalWindowBounds {
            x: rc.left,
            y: rc.top,
            w: (rc.right - rc.left).max(1),
            h: (rc.bottom - rc.top).max(1),
        })
    } else {
        None
    }
}

pub(super) fn set_native_window_bounds(
    window: &Window,
    next: Rect2,
    target_scale: f64,
    prev_phys: &mut Option<PhysicalWindowBounds>,
) -> bool {
    let next_phys = compute_physical_window_bounds(next, target_scale);
    let (pos_changed, size_changed) = match *prev_phys {
        Some(old) => (
            old.x != next_phys.x || old.y != next_phys.y,
            old.w != next_phys.w || old.h != next_phys.h,
        ),
        None => (true, true),
    };
    if !size_changed && !pos_changed {
        return false;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::HWND;
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            SetWindowPos, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER,
        };
        let hwnd = window.hwnd() as HWND;
        if !hwnd.is_null() {
            let mut flags = SWP_NOZORDER | SWP_NOACTIVATE;
            if !pos_changed {
                flags |= SWP_NOMOVE;
            }
            if !size_changed {
                flags |= SWP_NOSIZE;
            }
            unsafe {
                SetWindowPos(
                    hwnd,
                    std::ptr::null_mut(),
                    next_phys.x,
                    next_phys.y,
                    next_phys.w,
                    next_phys.h,
                    flags,
                );
                // If crossing a mixed-DPI monitor seam fired synchronous WM_DPICHANGED and
                // tao overwrote the HWND with Windows's suggested_rect, immediately issue one
                // corrective SetWindowPos on the target monitor and cache the true GetWindowRect.
                let actual = read_window_phys_bounds(hwnd);
                if actual.is_some_and(|a| a != next_phys) {
                    SetWindowPos(
                        hwnd,
                        std::ptr::null_mut(),
                        next_phys.x,
                        next_phys.y,
                        next_phys.w,
                        next_phys.h,
                        SWP_NOZORDER | SWP_NOACTIVATE,
                    );
                    *prev_phys = read_window_phys_bounds(hwnd);
                } else {
                    *prev_phys = actual.or(Some(next_phys));
                }
            }
        } else {
            *prev_phys = None;
        }
    }
    #[cfg(not(windows))]
    {
        if size_changed {
            window.set_inner_size(LogicalSize::new(next.w as f64, next.h as f64));
        }
        if pos_changed {
            window.set_outer_position(LogicalPosition::new(next.x as f64, next.y as f64));
        }
        *prev_phys = Some(next_phys);
    }
    true
}

pub(super) fn center_modal_on_monitor(modal_window: &Window, modal_w: f64, modal_h: f64) {
    if let Some(m) = monitor_logical_bounds(modal_window) {
        let x = m.x as f64 + ((m.w as f64 - modal_w).max(0.0) * 0.5);
        let y = m.y as f64 + ((m.h as f64 - modal_h).max(0.0) * 0.5);
        modal_window.set_outer_position(LogicalPosition::new(x, y));
    }
}
