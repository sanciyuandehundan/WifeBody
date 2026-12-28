//! Layer 1 (`drivers/win32_screen`): Win32 GDI screen capture, capture-exclusion, and cursor ROI leaf driver.
//! Strictly Layer 1: imports ONLY Layer 0 (`engines/`) and Layer 1 siblings (`drivers/win32_window`).

use anyhow::{bail, Result};
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::ptr;
#[cfg(windows)]
use windows_sys::Win32::Foundation::{BOOL, HWND, LPARAM, RECT};
#[cfg(windows)]
use windows_sys::Win32::Graphics::Gdi::{
    BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC, GetDIBits,
    ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, CAPTUREBLT, DIB_RGB_COLORS,
    SRCCOPY,
};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::GetCurrentProcessId;
#[cfg(windows)]
use windows_sys::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetForegroundWindow, GetSystemMetrics, GetWindowDisplayAffinity, GetWindowRect,
    GetWindowThreadProcessId, IsIconic, IsWindowVisible, SetWindowDisplayAffinity, SM_CXSCREEN,
    SM_CYSCREEN,
};
#[cfg(windows)]
const WDA_EXCLUDEFROMCAPTURE: u32 = 0x0000_0011;
#[cfg(windows)]
extern "system" {
    fn GetCursorPos(lp_point: *mut PointI32) -> BOOL;
}

use crate::drivers::win32_window::cached_process_category;
use crate::engines::rgb_frame::{
    PointI32, RgbFrame, ScreenRect, DEFAULT_CURSOR_ROI_H, DEFAULT_CURSOR_ROI_W,
};

fn own_executable_name() -> &'static str {
    static NAME: OnceLock<String> = OnceLock::new();
    NAME.get_or_init(|| {
        std::env::current_exe()
            .ok()
            .and_then(|p| p.file_name().map(|s| s.to_string_lossy().to_ascii_lowercase()))
            .unwrap_or_default()
    })
    .as_str()
}

fn active_child_processes() -> &'static Mutex<HashMap<u32, Option<String>>> {
    static CHILDREN: OnceLock<Mutex<HashMap<u32, Option<String>>>> = OnceLock::new();
    CHILDREN.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Register a spawned Wife child PID (and optional executable filename) so vision capture ignores
/// only Wife's own host and active child processes without hardcoding legacy interpreter names.
pub fn register_child_pid(pid: u32, exe_name: Option<&str>) {
    active_child_processes()
        .lock()
        .insert(pid, exe_name.map(|s| s.to_ascii_lowercase()));
}

/// Unregister an exited Wife child PID.
pub fn unregister_child_pid(pid: u32) {
    active_child_processes().lock().remove(&pid);
}

/// Returns `true` when `pid` belongs to this process (`GetCurrentProcessId`) or a registered child.
pub fn is_own_pid(pid: u32) -> bool {
    let self_pid = unsafe { GetCurrentProcessId() };
    pid == self_pid || active_child_processes().lock().contains_key(&pid)
}

/// Dynamic own-process check against `std::env::current_exe()` and registered active child
/// executables (never hardcodes `"python.exe"` or `"pythonw.exe"`, which blinded vision whenever
/// the user ran Python!).
pub fn is_own_process(process: &str) -> bool {
    let lower = process.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    let current = own_executable_name();
    if !current.is_empty() && lower == current {
        return true;
    }
    active_child_processes()
        .lock()
        .values()
        .any(|name| name.as_deref() == Some(lower.as_str()))
}

pub fn is_browser_process(process: &str) -> bool {
    let lower = process.to_ascii_lowercase();
    cached_process_category(&lower).as_deref() == Some("browser")
}

// -- Screen rectangle & RGB frame ---------------------------------------------

/// Excludes one of Wife's own floating windows from OS screen capture (`WDA_EXCLUDEFROMCAPTURE`).
pub fn exclude_window_from_capture(hwnd: isize) -> bool {
    if hwnd == 0 {
        return false;
    }
    unsafe { SetWindowDisplayAffinity(hwnd as HWND, WDA_EXCLUDEFROMCAPTURE) != 0 }
}

/// Returns rectangles of visible windows belonging to the current process that are NOT marked
/// `WDA_EXCLUDEFROMCAPTURE`, used as a black-out fallback mask after GDI capture.
pub fn own_unexcluded_window_rects() -> Vec<ScreenRect> {
    struct EnumCtx {
        own_pid: u32,
        rects: Vec<ScreenRect>,
    }

    unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let ctx = &mut *(lparam as *mut EnumCtx);
        if IsWindowVisible(hwnd) != 0 {
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, &mut pid);
            if pid == ctx.own_pid {
                let mut affinity = 0u32;
                let ok = GetWindowDisplayAffinity(hwnd, &mut affinity) != 0;
                if !ok || affinity != WDA_EXCLUDEFROMCAPTURE {
                    let mut r = RECT {
                        left: 0,
                        top: 0,
                        right: 0,
                        bottom: 0,
                    };
                    if GetWindowRect(hwnd, &mut r) != 0 {
                        ctx.rects.push(ScreenRect {
                            left: r.left,
                            top: r.top,
                            right: r.right,
                            bottom: r.bottom,
                        });
                    }
                }
            }
        }
        1
    }

    let mut ctx = EnumCtx {
        own_pid: unsafe { GetCurrentProcessId() },
        rects: Vec::new(),
    };
    unsafe {
        EnumWindows(Some(enum_proc), &mut ctx as *mut EnumCtx as LPARAM);
    }
    ctx.rects
}

pub fn foreground_window_rect() -> Option<ScreenRect> {
    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.is_null() || IsIconic(hwnd) != 0 {
            return None;
        }
        let mut r = RECT {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        if GetWindowRect(hwnd, &mut r) == 0 {
            return None;
        }
        let rect = ScreenRect {
            left: r.left,
            top: r.top,
            right: r.right,
            bottom: r.bottom,
        };
        rect.is_capturable().then_some(rect)
    }
}

/// Reads the current OS mouse cursor coordinates in screen space (no hooks, no extra crates).
pub fn cursor_screen_pos() -> Option<(i32, i32)> {
    #[cfg(windows)]
    {
        let mut pt = PointI32::default();
        let ok = unsafe { GetCursorPos(&mut pt as *mut PointI32) };
        if ok != 0 {
            Some((pt.x, pt.y))
        } else {
            None
        }
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Converts screen-space cursor coordinates into pixel coordinates relative to `window_rect`.
/// Returns `None` if the cursor lies outside `window_rect` or the rect is empty.
pub fn cursor_relative_to_rect(
    cursor_screen: (i32, i32),
    window_rect: ScreenRect,
) -> Option<(i32, i32)> {
    let w = window_rect.width() as i32;
    let h = window_rect.height() as i32;
    if w <= 0 || h <= 0 {
        return None;
    }
    let rx = cursor_screen.0 - window_rect.left;
    let ry = cursor_screen.1 - window_rect.top;
    if rx >= 0 && rx < w && ry >= 0 && ry < h {
        Some((rx, ry))
    } else {
        None
    }
}

/// Returns the mouse cursor position relative to the current foreground window (if inside it).
pub fn foreground_cursor_pos() -> Option<(i32, i32)> {
    let rect = foreground_window_rect()?;
    let pos = cursor_screen_pos()?;
    cursor_relative_to_rect(pos, rect)
}

/// Crops a 1:1 native-pixel region of interest around `(cursor_x, cursor_y)` without resizing or
/// blurring. Defaults to `768x512` when `roi_w`/`roi_h` is `0`, and shifts/clamps the crop window
/// cleanly inside `frame` boundaries.
pub fn crop_cursor_roi_1to1(
    frame: &RgbFrame,
    cursor_x: i32,
    cursor_y: i32,
    roi_w: u32,
    roi_h: u32,
) -> Option<RgbFrame> {
    if frame.width == 0 || frame.height == 0 {
        return None;
    }
    let target_w = if roi_w == 0 {
        DEFAULT_CURSOR_ROI_W
    } else {
        roi_w
    }
    .min(frame.width);
    let target_h = if roi_h == 0 {
        DEFAULT_CURSOR_ROI_H
    } else {
        roi_h
    }
    .min(frame.height);
    if target_w == 0 || target_h == 0 {
        return None;
    }
    let max_x0 = (frame.width - target_w) as i32;
    let max_y0 = (frame.height - target_h) as i32;
    let half_w = (target_w / 2) as i32;
    let half_h = (target_h / 2) as i32;
    let x0 = (cursor_x - half_w).clamp(0, max_x0) as u32;
    let y0 = (cursor_y - half_h).clamp(0, max_y0) as u32;
    frame.crop(x0, y0, x0 + target_w, y0 + target_h)
}

/// Cleanly crops `window_rect` out of a full-screen frame captured at `(screen_origin_x, screen_origin_y)`
/// in 1:1 native pixels (for high-res VLM foreground window viewing).
pub fn crop_window_rect_from_frame(
    screen_frame: &RgbFrame,
    window_rect: ScreenRect,
    screen_origin_x: i32,
    screen_origin_y: i32,
) -> Option<RgbFrame> {
    if screen_frame.width == 0 || screen_frame.height == 0 || !window_rect.is_capturable() {
        return None;
    }
    let x0 = (window_rect.left - screen_origin_x).clamp(0, screen_frame.width as i32) as u32;
    let y0 = (window_rect.top - screen_origin_y).clamp(0, screen_frame.height as i32) as u32;
    let x1 = (window_rect.right - screen_origin_x).clamp(0, screen_frame.width as i32) as u32;
    let y1 = (window_rect.bottom - screen_origin_y).clamp(0, screen_frame.height as i32) as u32;
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    screen_frame.crop(x0, y0, x1, y1)
}

/// Captures the foreground window cleanly via `foreground_window_rect()` and extracts a 1:1 native
/// cursor ROI (`768x512` by default) when the cursor lies inside the window.
pub fn capture_foreground_with_cursor_roi(
    capturer: &dyn ScreenCapturer,
    cursor_screen: Option<(i32, i32)>,
    roi_w: u32,
    roi_h: u32,
) -> Result<Option<(ScreenRect, RgbFrame, Option<RgbFrame>)>> {
    let Some((rect, frame)) = capturer.capture_foreground()? else {
        return Ok(None);
    };
    let cursor_rel = cursor_screen
        .or_else(cursor_screen_pos)
        .and_then(|pos| cursor_relative_to_rect(pos, rect));
    let roi = cursor_rel.and_then(|(cx, cy)| crop_cursor_roi_1to1(&frame, cx, cy, roi_w, roi_h));
    Ok(Some((rect, frame, roi)))
}

/// Injectable screen capturer interface so unit tests run completely isolated from the desktop.
pub trait ScreenCapturer: Send + Sync {
    fn capture_rect(&self, rect: ScreenRect) -> Result<RgbFrame>;

    fn capture_foreground(&self) -> Result<Option<(ScreenRect, RgbFrame)>> {
        let Some(rect) = foreground_window_rect() else {
            return Ok(None);
        };
        Ok(Some((rect, self.capture_rect(rect)?)))
    }

    fn capture_primary_screen(&self) -> Result<RgbFrame> {
        let (w, h) = unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) };
        if w <= 0 || h <= 0 {
            bail!("invalid primary screen dimensions {w}x{h}");
        }
        self.capture_rect(ScreenRect {
            left: 0,
            top: 0,
            right: w,
            bottom: h,
        })
    }
}

/// Native Win32 GDI capturer with automatic own-window masking fallback.
#[derive(Debug, Default, Clone, Copy)]
pub struct Win32GdiCapturer;

impl ScreenCapturer for Win32GdiCapturer {
    fn capture_rect(&self, rect: ScreenRect) -> Result<RgbFrame> {
        let w = rect.width();
        let h = rect.height();
        if w == 0 || h == 0 {
            bail!("cannot capture empty screen rect {:?}", rect);
        }
        unsafe {
            let screen_dc = GetDC(ptr::null_mut());
            if screen_dc.is_null() {
                bail!("GetDC(NULL) failed");
            }
            let mem_dc = CreateCompatibleDC(screen_dc);
            if mem_dc.is_null() {
                ReleaseDC(ptr::null_mut(), screen_dc);
                bail!("CreateCompatibleDC failed");
            }
            let bmp = CreateCompatibleBitmap(screen_dc, w as i32, h as i32);
            if bmp.is_null() {
                DeleteDC(mem_dc);
                ReleaseDC(ptr::null_mut(), screen_dc);
                bail!("CreateCompatibleBitmap failed");
            }
            let old_obj = SelectObject(mem_dc, bmp);
            let blt_ok = BitBlt(
                mem_dc,
                0,
                0,
                w as i32,
                h as i32,
                screen_dc,
                rect.left,
                rect.top,
                SRCCOPY | CAPTUREBLT,
            ) != 0;

            let mut bgra = vec![0u8; (w as usize) * (h as usize) * 4];
            let mut bi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: w as i32,
                    biHeight: -(h as i32), // top-down DIB
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB,
                    biSizeImage: 0,
                    biXPelsPerMeter: 0,
                    biYPelsPerMeter: 0,
                    biClrUsed: 0,
                    biClrImportant: 0,
                },
                bmiColors: [std::mem::zeroed()],
            };
            let lines = if blt_ok {
                GetDIBits(
                    mem_dc,
                    bmp,
                    0,
                    h,
                    bgra.as_mut_ptr() as *mut _,
                    &mut bi,
                    DIB_RGB_COLORS,
                )
            } else {
                0
            };

            SelectObject(mem_dc, old_obj);
            DeleteObject(bmp);
            DeleteDC(mem_dc);
            ReleaseDC(ptr::null_mut(), screen_dc);

            if !blt_ok || lines == 0 {
                bail!("BitBlt / GetDIBits failed for rect {:?}", rect);
            }

            let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
            for px in bgra.chunks_exact(4) {
                rgb.push(px[2]);
                rgb.push(px[1]);
                rgb.push(px[0]);
            }
            let mut frame = RgbFrame {
                width: w,
                height: h,
                rgb: std::sync::Arc::new(rgb),
            };
            for own in own_unexcluded_window_rects() {
                frame.mask_rect(own, rect.left, rect.top);
            }
            Ok(frame)
        }
    }
}

/// Deterministic mock capturer for isolated CPU tests (counts every capture attempt).
pub struct MockScreenCapturer {
    queue: Mutex<VecDeque<RgbFrame>>,
    fallback: RgbFrame,
    capture_count: AtomicUsize,
}

impl MockScreenCapturer {
    pub fn from_frames(frames: Vec<RgbFrame>) -> Self {
        let fallback = frames
            .last()
            .cloned()
            .unwrap_or_else(|| RgbFrame::from_solid(64, 36, [0, 0, 0]));
        Self {
            queue: Mutex::new(VecDeque::from(frames)),
            fallback,
            capture_count: AtomicUsize::new(0),
        }
    }

    pub fn capture_count(&self) -> usize {
        self.capture_count.load(Ordering::SeqCst)
    }

    fn next_frame(&self) -> RgbFrame {
        self.capture_count.fetch_add(1, Ordering::SeqCst);
        self.queue
            .lock()
            .pop_front()
            .unwrap_or_else(|| self.fallback.clone())
    }
}

impl ScreenCapturer for MockScreenCapturer {
    fn capture_rect(&self, _rect: ScreenRect) -> Result<RgbFrame> {
        Ok(self.next_frame())
    }

    fn capture_foreground(&self) -> Result<Option<(ScreenRect, RgbFrame)>> {
        let frame = self.next_frame();
        let rect = ScreenRect {
            left: 0,
            top: 0,
            right: frame.width as i32,
            bottom: frame.height as i32,
        };
        Ok(Some((rect, frame)))
    }

    fn capture_primary_screen(&self) -> Result<RgbFrame> {
        Ok(self.next_frame())
    }
}
