//! Native desktop shell lifecycle, WebView2 window orchestration, background hitbox ticker,
//! and `tao` event-loop dispatch.

use super::bus_bridge::{attach_bus_listeners_with_notifier, spawn_hotkey_manager};
use crate::commands::RuntimeCommand;
use super::controller::{
    capsule_layout_to_json, parse_capsule_resize_meta, CapsuleHitState, CapsuleWindowController,
    CtxMenuState, PendingDpiReapply, PreviousForegroundTracker,
};
#[cfg(windows)]
use super::controller::CTX_FOCUS_GRACE;
use super::dxgi_igpu::{build_webview2_browser_args, detect_hardware_igpu_luid};
use super::win32_host::{
    apply_capsule_click_through_mode, available_monitor_work_areas_at_scale,
    available_monitor_work_areas_phys, capture_external_foreground_hwnd, center_modal_on_monitor,
    copy_text_to_clipboard, focus_native_window, is_window_or_child_focused,
    monitor_logical_bounds_at_scale, resolve_click_through_mode, resolve_monitor_logical_for_rect,
    restore_foreground_hwnd, set_native_window_bounds, CapsuleClickThroughMode, ClickThroughInputs,
};
use super::{assemble_capsule_html, assemble_ctx_menu_html, assemble_modal_html, UiEvent};
use crate::hotkeys::HotkeyManager;
use crate::ipc::{
    build_capsule_snapshot, build_ctx_menu_snapshot, build_modal_snapshot, current_dark_mode,
    handle_ui_command, push_json_to_webview, UiCommand,
};
use crate::spotlight::{
    compute_capsule_layout, compute_ctx_menu_popup_rect, CapsuleLayoutRequest, Size2,
    CTX_MENU_DEFAULT_HEIGHT, CTX_MENU_DEFAULT_WIDTH, CTX_MENU_SHADOW_PAD, CTX_MENU_WINDOW_TITLE,
    SPOTLIGHT_WINDOW_TITLE,
};
#[cfg(windows)]
use crate::spotlight::Point2;
use crate::state::WifeUiState;
use crate::theme::load_tao_icon_for_theme;
use crate::tray::{TrayCommand, TrayCommandHandler, TrayManager};
use parking_lot::{Condvar, Mutex};
use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tao::dpi::{LogicalPosition, LogicalSize};
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy};
use tao::platform::run_return::EventLoopExtRunReturn;
use tao::window::{Window, WindowBuilder, WindowId};
use wife_core::autostart::{AutoStartBackend, Win32RunRegistry};
use wife_core::home::AppHome;
use wry::{WebContext, WebView, WebViewBuilder};

#[cfg(windows)]
use tao::platform::windows::{WindowBuilderExtWindows, WindowExtWindows};
#[cfg(windows)]
use wry::WebViewBuilderExtWindows;

const MODAL_WIDTH: f64 = 980.0;
const MODAL_HEIGHT: f64 = 710.0;

struct WebViewSpec<'a> {
    url: &'a str,
    html: Arc<Vec<u8>>,
    clipboard: bool,
    browser_args: Option<&'a str>,
}

fn build_shell_webview(
    window: &Window,
    web_context: &mut WebContext,
    proxy: &EventLoopProxy<UiEvent>,
    spec: WebViewSpec<'_>,
) -> anyhow::Result<WebView> {
    let p_ipc = proxy.clone();
    let html_proto = spec.html;
    let mut builder = WebViewBuilder::new_with_web_context(web_context)
        .with_transparent(true)
        .with_background_color((0, 0, 0, 0));
    if spec.clipboard {
        builder = builder.with_clipboard(true);
    }
    builder = builder
        .with_custom_protocol("wife".into(), move |_id, _req| {
            wry::http::Response::builder()
                .status(200)
                .header("Content-Type", "text/html; charset=utf-8")
                .body(Cow::Owned((*html_proto).clone()))
                .unwrap()
        })
        .with_url(spec.url)
        .with_ipc_handler(move |req| {
            let _ = p_ipc.send_event(UiEvent::Ipc {
                raw: req.into_body(),
            });
        });
    #[cfg(windows)]
    {
        builder = builder
            .with_default_context_menus(false)
            .with_browser_accelerator_keys(false);
        if let Some(args) = spec.browser_args {
            builder = builder.with_additional_browser_args(args.to_string());
        }
    }
    #[cfg(not(windows))]
    {
        let _ = spec.browser_args;
    }
    Ok(builder.build(window)?)
}

fn apply_native_theme_icons(
    modal_window: &Window,
    tray: &TrayManager,
    project_root: &PathBuf,
    dark: bool,
) {
    tray.set_dark_theme(dark);
    if let Some(icon) = load_tao_icon_for_theme(Some(project_root), dark) {
        modal_window.set_window_icon(Some(icon.clone()));
        #[cfg(windows)]
        modal_window.set_taskbar_icon(Some(icon));
    }
}

fn spawn_ui_ticker(
    ticker_stop: Arc<(Mutex<bool>, Condvar)>,
    hit_state: Arc<Mutex<CapsuleHitState>>,
    proxy: EventLoopProxy<UiEvent>,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    std::thread::Builder::new()
        .name("wife-ui-ticker".into())
        .spawn(move || {
            let mut last_ui_tick = Instant::now();
            let mut stopped = ticker_stop.0.lock();
            while !*stopped {
                let mut wait_dur = Duration::from_millis(250)
                    .saturating_sub(last_ui_tick.elapsed())
                    .max(Duration::from_millis(8));
                #[cfg(windows)]
                {
                    let (visible, ghost, drag_active, scale, origin, layout, prev_in) = {
                        let hs = hit_state.lock();
                        (
                            hs.visible,
                            hs.ghost_click_through,
                            hs.drag_active,
                            hs.scale_factor,
                            hs.win_phys_origin,
                            hs.layout,
                            hs.last_cursor_in_hitbox,
                        )
                    };
                    if visible && !ghost {
                        use windows_sys::Win32::Foundation::POINT;
                        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
                            GetAsyncKeyState, VK_LBUTTON,
                        };
                        use windows_sys::Win32::UI::WindowsAndMessaging::GetCursorPos;
                        let mut pt = POINT { x: 0, y: 0 };
                        if unsafe { GetCursorPos(&mut pt) } != 0 {
                            let local_x = ((pt.x - origin.0) as f64 / scale) as f32;
                            let local_y = ((pt.y - origin.1) as f64 / scale) as f32;
                            let local_pt = Point2::new(local_x, local_y);
                            let lbtn_down =
                                (unsafe { GetAsyncKeyState(VK_LBUTTON as i32) } as u16 & 0x8000)
                                    != 0;
                            if drag_active && !lbtn_down {
                                drop(stopped);
                                if proxy.send_event(UiEvent::DragFinished).is_err() {
                                    break;
                                }
                                stopped = ticker_stop.0.lock();
                                if *stopped {
                                    break;
                                }
                            }
                            let in_hitbox = if drag_active || (prev_in && lbtn_down) {
                                true
                            } else {
                                layout.contains_local_hit_point(local_pt)
                            };
                            if in_hitbox != prev_in {
                                hit_state.lock().last_cursor_in_hitbox = in_hitbox;
                                drop(stopped);
                                if proxy.send_event(UiEvent::HitboxChanged(in_hitbox)).is_err() {
                                    break;
                                }
                                stopped = ticker_stop.0.lock();
                                if *stopped {
                                    break;
                                }
                            }
                            let near_win = local_x >= -48.0
                                && local_x <= layout.window_rect.w + 48.0
                                && local_y >= -48.0
                                && local_y <= layout.window_rect.h + 48.0;
                            let poll_ms = if near_win || drag_active { 12 } else { 60 };
                            wait_dur = wait_dur.min(Duration::from_millis(poll_ms));
                        }
                    }
                }
                #[cfg(not(windows))]
                {
                    let _ = &hit_state;
                }

                let _ = ticker_stop.1.wait_for(&mut stopped, wait_dur);
                if *stopped {
                    break;
                }
                if last_ui_tick.elapsed() >= Duration::from_millis(250) {
                    last_ui_tick = Instant::now();
                    drop(stopped);
                    if proxy.send_event(UiEvent::Tick).is_err() {
                        break;
                    }
                    stopped = ticker_stop.0.lock();
                }
            }
        })
}

struct DesktopShell {
    state: Arc<Mutex<WifeUiState>>,
    project_root: PathBuf,
    proxy: EventLoopProxy<UiEvent>,
    tray: TrayManager,
    hotkeys: Option<HotkeyManager>,
    ticker_stop: Arc<(Mutex<bool>, Condvar)>,
    capsule_id: WindowId,
    ctx_id: WindowId,
    modal_id: WindowId,
    // Drop order invariant (RFC 1857): WebView2 controllers MUST drop before host HWNDs and WebContext.
    ctx_webview: Option<WebView>,
    modal_webview: Option<WebView>,
    capsule_webview: Option<WebView>,
    ctx_window: Option<Window>,
    modal_window: Option<Window>,
    capsule_window: Option<Window>,
    _keep_web_context: WebContext,
    cap_ctrl: CapsuleWindowController,
    ctx_state: CtxMenuState,
    pending_dpi: PendingDpiReapply,
    prev_foreground: PreviousForegroundTracker,
    applied_hk_ver: u64,
    applied_dark: bool,
    applied_ct_mode: CapsuleClickThroughMode,
    capsule_was_focused: bool,
}

impl DesktopShell {
    fn sync_capsule(&self, dark: bool) {
        let Some(wv) = self.capsule_webview.as_ref() else {
            return;
        };
        let mut snap = {
            let mut st = self.state.lock();
            let s = build_capsule_snapshot(&st, dark);
            st.spotlight.focus_input_next_frame = false;
            s
        };
        snap["layout"] = capsule_layout_to_json(&self.cap_ctrl.layout);
        push_json_to_webview(wv, &snap);
    }

    fn sync_ctx_menu(&self, dark: bool) {
        let Some(wv) = self.ctx_webview.as_ref() else {
            return;
        };
        let snap = build_ctx_menu_snapshot(&self.state.lock(), dark);
        push_json_to_webview(wv, &snap);
    }

    fn sync_modal(&self, dark: bool) {
        let Some(wv) = self.modal_webview.as_ref() else {
            return;
        };
        let snap = build_modal_snapshot(&self.state.lock(), dark);
        push_json_to_webview(wv, &snap);
    }

    fn position_ctx_popup(&mut self) {
        let Some(ref popup_win) = self.ctx_window else {
            return;
        };
        let core_screen = self.cap_ctrl.layout.core_screen;
        // Use capsule_window's scale (matching core_screen logical space) instead of
        // hidden popup_win.scale_factor(), which may still reflect a different DPI monitor.
        let target_scale = self
            .capsule_window
            .as_ref()
            .map(|cw| cw.scale_factor().max(0.5))
            .unwrap_or_else(|| popup_win.scale_factor().max(0.5));
        let phys_monitors = self
            .capsule_window
            .as_ref()
            .map(available_monitor_work_areas_phys)
            .unwrap_or_default();
        let target_mon =
            resolve_monitor_logical_for_rect(core_screen, target_scale, &phys_monitors)
                .or_else(|| {
                    self.capsule_window
                        .as_ref()
                        .and_then(|cw| monitor_logical_bounds_at_scale(cw, target_scale))
                })
                .or_else(|| monitor_logical_bounds_at_scale(popup_win, target_scale));
        let popup_rect = compute_ctx_menu_popup_rect(
            core_screen,
            self.ctx_state.menu_size,
            CTX_MENU_SHADOW_PAD,
            target_mon,
        );
        set_native_window_bounds(
            popup_win,
            popup_rect,
            target_scale,
            &mut self.ctx_state.applied_phys_bounds,
        );
    }

    fn close_ctx_popup(&mut self) {
        self.ctx_state.close_explicit();
        if let Some(ref pw) = self.ctx_window {
            pw.set_visible(false);
        }
    }

    fn sync_tray(&self) {
        let tray_m = self.state.lock().tray_menu_model();
        self.tray.update_model(tray_m);
    }

    fn sync_click_through(&mut self, force_interactive: bool) {
        let Some(ref win) = self.capsule_window else {
            return;
        };
        self.cap_ctrl.sync_hit_state(&self.state, win);
        let ghost = self.state.lock().spotlight.effective_click_through();
        let want = resolve_click_through_mode(ClickThroughInputs {
            ghost,
            cursor_in_hitbox: self.cap_ctrl.cursor_in_hitbox || self.cap_ctrl.drag_active,
            force_interactive,
        });
        if force_interactive || want != self.applied_ct_mode {
            apply_capsule_click_through_mode(win, want);
            self.applied_ct_mode = want;
        }
    }

    fn teardown_windows_and_services(&mut self) {
        // Ensure all WebView2 controllers and native windows are dropped cleanly before web_context drops.
        drop(self.ctx_webview.take());
        drop(self.modal_webview.take());
        drop(self.capsule_webview.take());
        drop(self.ctx_window.take());
        drop(self.modal_window.take());
        drop(self.capsule_window.take());
        {
            *self.ticker_stop.0.lock() = true;
            self.ticker_stop.1.notify_all();
        }
        if let Some(hm) = self.hotkeys.take() {
            hm.stop();
        }
        self.tray.stop();
    }

    fn handle_window_event(&mut self, window_id: WindowId, event: WindowEvent<'_>) {
        match event {
            WindowEvent::CloseRequested => {
                if window_id == self.modal_id {
                    self.state.lock().close_modal();
                    if let Some(ref w) = self.modal_window {
                        w.set_visible(false);
                    }
                } else if window_id == self.ctx_id {
                    self.close_ctx_popup();
                } else if window_id == self.capsule_id {
                    self.close_ctx_popup();
                    if let Some(ref w) = self.capsule_window {
                        w.set_visible(false);
                    }
                }
            }
            WindowEvent::Focused(focused) => {
                if window_id == self.ctx_id {
                    if !focused
                        && self
                            .ctx_window
                            .as_ref()
                            .is_some_and(is_window_or_child_focused)
                    {
                        // Spurious WM_KILLFOCUS while transferring focus into our own child WebView2.
                        self.ctx_state.was_focused = true;
                    } else if self.ctx_state.on_focus_changed(focused, Instant::now()) {
                        if let Some(ref pw) = self.ctx_window {
                            pw.set_visible(false);
                        }
                    }
                } else if window_id == self.capsule_id {
                    if focused {
                        self.capsule_was_focused = true;
                    } else if self.capsule_was_focused {
                        if self
                            .capsule_window
                            .as_ref()
                            .is_some_and(is_window_or_child_focused)
                        {
                            // Spurious WM_KILLFOCUS while transferring focus into capsule's child WebView2.
                        } else {
                            self.capsule_was_focused = false;
                            self.prev_foreground.clear();
                            // Keep typing/recap intact while focus transfers to the dedicated context menu popup.
                            if !self.ctx_state.open {
                                let closed_overlay = {
                                    let mut st = self.state.lock();
                                    let was_recap = st.spotlight.recap_open;
                                    st.spotlight.on_window_blur();
                                    let closed_typing = if st.spotlight.typing_open
                                        && !st.spotlight.reposition_mode
                                    {
                                        st.spotlight.close_typing();
                                        true
                                    } else {
                                        false
                                    };
                                    closed_typing || was_recap
                                };
                                if closed_overlay {
                                    self.sync_click_through(false);
                                    self.sync_tray();
                                    let dark = current_dark_mode(&self.state.lock());
                                    self.sync_capsule(dark);
                                    self.sync_ctx_menu(dark);
                                }
                            }
                        }
                    }
                }
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                // Defer bounds reapplication past tao-0.38.0's post-callback
                // WM_DPICHANGED SetWindowPos(suggested_rect) so OS never clobbers our layout.
                if window_id == self.capsule_id {
                    let next_scale = scale_factor.max(0.5) as f32;
                    let old_scale = self.cap_ctrl.scale;
                    self.cap_ctrl.scale = next_scale;
                    self.cap_ctrl.applied_phys_bounds = None;
                    self.ctx_state.invalidate_bounds();
                    let mut need_reapply = self.pending_dpi.record_capsule_scale_change(
                        old_scale,
                        next_scale,
                        self.cap_ctrl.drag_active,
                    );
                    if self.pending_dpi.record_ctx_scale_change(self.ctx_state.open) {
                        need_reapply = true;
                    }
                    if need_reapply {
                        let _ = self.proxy.send_event(UiEvent::ReapplyAfterDpiChange);
                    }
                } else if window_id == self.ctx_id {
                    self.ctx_state.invalidate_bounds();
                    if self.pending_dpi.record_ctx_scale_change(self.ctx_state.open) {
                        let _ = self.proxy.send_event(UiEvent::ReapplyAfterDpiChange);
                    }
                }
            }
            WindowEvent::Resized(_) => {
                if window_id == self.capsule_id {
                    self.cap_ctrl.applied_phys_bounds = None;
                    if let Some(ref cw) = self.capsule_window {
                        self.cap_ctrl.sync_hit_state(&self.state, cw);
                    }
                } else if window_id == self.ctx_id {
                    self.ctx_state.invalidate_bounds();
                }
            }
            WindowEvent::Moved(phys_pos) => {
                if window_id == self.capsule_id && phys_pos.x > -10_000 && phys_pos.y > -10_000 {
                    if self.cap_ctrl.drag_active && self.ctx_state.open {
                        self.close_ctx_popup();
                    }
                    if let Some(ref cw) = self.capsule_window {
                        self.cap_ctrl
                            .on_window_moved(&self.state, cw, phys_pos.x, phys_pos.y);
                    }
                } else if window_id == self.ctx_id {
                    self.ctx_state.invalidate_bounds();
                }
            }
            _ => {}
        }
    }

    fn handle_user_event(&mut self, ui_ev: UiEvent, control_flow: &mut ControlFlow) {
        match ui_ev {
            UiEvent::HitboxChanged(in_hitbox) => {
                self.cap_ctrl.cursor_in_hitbox = in_hitbox;
                self.sync_click_through(false);
            }
            UiEvent::DragFinished => {
                if let Some(ref cw) = self.capsule_window {
                    self.cap_ctrl
                        .on_drag_finished(&self.state, cw, &self.capsule_webview);
                }
                self.sync_click_through(false);
            }
            UiEvent::ReapplyAfterDpiChange => {
                let pending = self.pending_dpi.take();
                if let Some(transition) = pending.capsule_transition {
                    if !self.cap_ctrl.drag_active {
                        self.cap_ctrl.applied_phys_bounds = None;
                        if let Some(ref cw) = self.capsule_window {
                            self.cap_ctrl.recompute_and_apply(
                                &self.state,
                                cw,
                                &self.capsule_webview,
                                Some(transition),
                            );
                        }
                    }
                }
                if (pending.ctx_reposition || pending.capsule_transition.is_some())
                    && self.ctx_state.open
                {
                    self.ctx_state.invalidate_bounds();
                    self.position_ctx_popup();
                }
            }
            UiEvent::SyncAll => {
                let dark = current_dark_mode(&self.state.lock());
                if dark != self.applied_dark {
                    self.applied_dark = dark;
                    if let Some(ref mw) = self.modal_window {
                        apply_native_theme_icons(mw, &self.tray, &self.project_root, dark);
                    }
                }
                self.sync_click_through(false);
                let (modal_open, recap_open, ghost_now) = {
                    let st = self.state.lock();
                    (
                        st.is_modal_open(),
                        st.spotlight.recap_open,
                        st.spotlight.effective_click_through(),
                    )
                };
                if ghost_now && self.ctx_state.open {
                    self.close_ctx_popup();
                }
                if recap_open {
                    if let Some(ref cw) = self.capsule_window {
                        cw.set_visible(true);
                    }
                }
                self.sync_tray();
                self.sync_capsule(dark);
                self.sync_ctx_menu(dark);
                if modal_open {
                    self.sync_modal(dark);
                }
            }
            UiEvent::OpenTyping => {
                self.close_ctx_popup();
                let typing_open = self.state.lock().spotlight.typing_open;
                self.sync_click_through(typing_open);
                self.sync_tray();
                if typing_open {
                    if let Some(ref cw) = self.capsule_window {
                        let prev = capture_external_foreground_hwnd(cw);
                        self.prev_foreground.capture(prev);
                        cw.set_visible(true);
                        focus_native_window(cw);
                    }
                    if let Some(ref cwv) = self.capsule_webview {
                        let _ = cwv.focus();
                    }
                } else if let Some(prev) = self.prev_foreground.take() {
                    if let Some(ref cw) = self.capsule_window {
                        let _ = restore_foreground_hwnd(prev, cw);
                    }
                }
                let dark = current_dark_mode(&self.state.lock());
                self.sync_capsule(dark);
                self.sync_ctx_menu(dark);
            }
            UiEvent::ToggleCapsule => {
                self.close_ctx_popup();
                let (visible, click_through) = {
                    let st = self.state.lock();
                    (st.spotlight.visible, st.spotlight.effective_click_through())
                };
                self.sync_click_through(visible && !click_through);
                self.sync_tray();
                if let Some(ref cw) = self.capsule_window {
                    cw.set_visible(visible);
                    if visible && !click_through {
                        focus_native_window(cw);
                    }
                }
                let dark = current_dark_mode(&self.state.lock());
                if visible {
                    if !click_through {
                        if let Some(ref cwv) = self.capsule_webview {
                            let _ = cwv.focus();
                        }
                    }
                    self.sync_capsule(dark);
                }
                self.sync_ctx_menu(dark);
            }
            UiEvent::ToggleRecap => {
                self.close_ctx_popup();
                let recap_open = self.state.lock().spotlight.recap_open;
                self.sync_click_through(recap_open);
                self.sync_tray();
                if recap_open {
                    if let Some(ref cw) = self.capsule_window {
                        cw.set_visible(true);
                        focus_native_window(cw);
                    }
                    if let Some(ref cwv) = self.capsule_webview {
                        let _ = cwv.focus();
                    }
                }
                let dark = current_dark_mode(&self.state.lock());
                self.sync_capsule(dark);
                self.sync_ctx_menu(dark);
            }
            UiEvent::Tray(cmd) => self.handle_tray_command(cmd, control_flow),
            UiEvent::Ipc { raw } => self.handle_ipc(raw),
            UiEvent::Tick => self.handle_tick(),
        }
    }

    fn handle_tray_command(&mut self, cmd: TrayCommand, control_flow: &mut ControlFlow) {
        if cmd == TrayCommand::Quit {
            // 1. Immediately dispatch Quit command into LifecycleActor BEFORE any teardown.
            self.state.lock().send_command(RuntimeCommand::Quit);
            // 2. Close modal state and cancel voice preview/commit work.
            {
                let mut st = self.state.lock();
                st.close_modal();
                st.voice_work.stop();
            }
            // 3. Hide and drop all WebView2 controllers before native HWNDs on the STA UI thread.
            self.close_ctx_popup();
            if let Some(ref mw) = self.modal_window {
                mw.set_visible(false);
            }
            if let Some(ref cw) = self.capsule_window {
                cw.set_visible(false);
            }
            // 4. Stop ticker, hotkeys, and tray icon without deadlocking UI thread.
            self.teardown_windows_and_services();
            // 5. Exit tao event loop immediately without waiting for starved WM_PAINT.
            *control_flow = ControlFlow::Exit;
            #[cfg(windows)]
            unsafe {
                windows_sys::Win32::UI::WindowsAndMessaging::PostQuitMessage(0);
            }
            return;
        }
        self.close_ctx_popup();
        let bring_modal = {
            let mut st = self.state.lock();
            let backend: Option<&dyn AutoStartBackend> = Some(&Win32RunRegistry);
            st.handle_tray_command(cmd.clone(), backend)
        };
        let (dark, now_typing, now_recap, now_reposition) = {
            let st = self.state.lock();
            (
                current_dark_mode(&st),
                st.spotlight.typing_open,
                st.spotlight.recap_open,
                st.spotlight.reposition_mode,
            )
        };
        let want_focus_capsule = (matches!(cmd, TrayCommand::ChatWithHer) && now_typing)
            || (matches!(cmd, TrayCommand::ToggleRecap) && now_recap)
            || (matches!(cmd, TrayCommand::ToggleRepositionMode) && now_reposition);
        self.sync_click_through(want_focus_capsule);
        self.sync_tray();
        self.sync_ctx_menu(dark);
        if want_focus_capsule {
            if let Some(ref cw) = self.capsule_window {
                cw.set_visible(true);
                focus_native_window(cw);
            }
            if let Some(ref cwv) = self.capsule_webview {
                let _ = cwv.focus();
            }
            self.sync_capsule(dark);
            if self.state.lock().is_modal_open() {
                self.sync_modal(dark);
            }
        } else if bring_modal {
            if let Some(ref mw) = self.modal_window {
                center_modal_on_monitor(mw, MODAL_WIDTH, MODAL_HEIGHT);
                mw.set_visible(true);
                focus_native_window(mw);
            }
            if let Some(ref mwv) = self.modal_webview {
                let _ = mwv.focus();
            }
            self.sync_modal(dark);
        } else {
            self.sync_capsule(dark);
            if self.state.lock().is_modal_open() {
                self.sync_modal(dark);
            }
        }
    }

    fn handle_ipc(&mut self, raw: String) {
        let resize_meta = parse_capsule_resize_meta(&raw);
        let parsed: Result<UiCommand, _> = serde_json::from_str(&raw);
        match parsed {
            Ok(cmd) => {
                let is_capsule_ready =
                    matches!(&cmd, UiCommand::Ready { view } if view == "capsule");
                let is_appearance_change = matches!(&cmd, UiCommand::SetGlassAppearance { .. });
                let fx = handle_ui_command(&self.state, cmd, true);
                if fx.close_ctx_menu {
                    self.close_ctx_popup();
                }
                if fx.ctx_menu_blur && self.ctx_state.open {
                    let still_inside = self
                        .ctx_window
                        .as_ref()
                        .is_some_and(is_window_or_child_focused);
                    if !still_inside && self.ctx_state.dismiss_on_external_blur(Instant::now()) {
                        if let Some(ref pw) = self.ctx_window {
                            pw.set_visible(false);
                        }
                    }
                }
                if let Some((cw, ch)) = fx.resize_ctx_menu {
                    if self.ctx_state.update_size(cw, ch) && self.ctx_state.open {
                        self.position_ctx_popup();
                    }
                }
                if fx.drag_capsule {
                    self.cap_ctrl.drag_active = true;
                    self.cap_ctrl.cursor_in_hitbox = true;
                    if self.capsule_window.is_some() {
                        self.sync_click_through(true);
                        if let Some(ref cw) = self.capsule_window {
                            let _ = cw.drag_window();
                        }
                    }
                }
                if fx.drag_modal {
                    if let Some(ref mw) = self.modal_window {
                        let _ = mw.drag_window();
                    }
                }
                if let Some((w, h)) = fx.resize_capsule {
                    let idle_side = self.state.lock().spotlight.idle_core_size().w;
                    self.cap_ctrl.req = CapsuleLayoutRequest {
                        idle_core_side: idle_side,
                        capsule_w: w.max(idle_side),
                        capsule_h: h.max(idle_side),
                        expanded: resize_meta
                            .expanded
                            .unwrap_or(w > idle_side + 1.0 || h > idle_side + 1.0),
                    };
                    if !self.cap_ctrl.drag_active {
                        let mut reposition_ctx = false;
                        if let Some(ref cw) = self.capsule_window {
                            let dpi_tr = self.pending_dpi.take_capsule_transition();
                            self.cap_ctrl.recompute_and_apply(
                                &self.state,
                                cw,
                                &self.capsule_webview,
                                dpi_tr,
                            );
                            if dpi_tr.is_some() && self.ctx_state.open {
                                reposition_ctx = true;
                            }
                        }
                        if reposition_ctx {
                            self.ctx_state.invalidate_bounds();
                            self.position_ctx_popup();
                        }
                    }
                } else if (is_appearance_change || is_capsule_ready) && !self.cap_ctrl.drag_active {
                    let mut reposition_ctx = false;
                    if let Some(ref cw) = self.capsule_window {
                        let dpi_tr = self.pending_dpi.take_capsule_transition();
                        self.cap_ctrl.recompute_and_apply(
                            &self.state,
                            cw,
                            &self.capsule_webview,
                            dpi_tr,
                        );
                        if dpi_tr.is_some() && self.ctx_state.open {
                            reposition_ctx = true;
                        }
                    }
                    if reposition_ctx {
                        self.ctx_state.invalidate_bounds();
                        self.position_ctx_popup();
                    }
                }
                if fx.click_through_changed || is_capsule_ready || fx.focus_capsule {
                    self.sync_click_through(fx.focus_capsule);
                }
                if fx.click_through_changed || is_capsule_ready || fx.sync_capsule || fx.sync_modal
                {
                    self.sync_tray();
                }
                if fx.focus_capsule {
                    if let Some(ref cw) = self.capsule_window {
                        if self.state.lock().spotlight.typing_open {
                            let prev = capture_external_foreground_hwnd(cw);
                            self.prev_foreground.capture(prev);
                        }
                        cw.set_visible(true);
                        focus_native_window(cw);
                    }
                    if let Some(ref cwv) = self.capsule_webview {
                        let _ = cwv.focus();
                    }
                }
                if fx.restore_previous_focus {
                    if let Some(prev) = self.prev_foreground.take() {
                        if let Some(ref cw) = self.capsule_window {
                            let _ = restore_foreground_hwnd(prev, cw);
                        }
                    }
                }
                if fx.open_modal {
                    if let Some(ref mw) = self.modal_window {
                        center_modal_on_monitor(mw, MODAL_WIDTH, MODAL_HEIGHT);
                        mw.set_visible(true);
                        focus_native_window(mw);
                    }
                    if let Some(ref mwv) = self.modal_webview {
                        let _ = mwv.focus();
                    }
                }
                if fx.close_modal {
                    if let Some(ref mw) = self.modal_window {
                        mw.set_visible(false);
                    }
                }
                if let Some(clip) = fx.copy_clipboard {
                    copy_text_to_clipboard(&clip);
                }
                let dark = current_dark_mode(&self.state.lock());
                if fx.theme_changed || dark != self.applied_dark {
                    self.applied_dark = dark;
                    if let Some(ref mw) = self.modal_window {
                        apply_native_theme_icons(mw, &self.tray, &self.project_root, dark);
                    }
                }
                if fx.hotkeys_changed {
                    let cur_ver = self.state.lock().hotkeys_version;
                    if cur_ver != self.applied_hk_ver {
                        if let Some(old) = self.hotkeys.take() {
                            old.stop();
                        }
                        self.hotkeys = Some(spawn_hotkey_manager(&self.state, &self.proxy));
                        self.applied_hk_ver = cur_ver;
                    }
                }
                if fx.sync_capsule {
                    self.sync_capsule(dark);
                }
                if fx.sync_ctx_menu || fx.theme_changed {
                    self.sync_ctx_menu(dark);
                }
                if fx.toggle_ctx_menu {
                    // Dedicated popup toggle: capsule_window is NEVER moved or resized!
                    if self.ctx_state.toggle_requested(Instant::now()) {
                        self.position_ctx_popup();
                        if let Some(ref pw) = self.ctx_window {
                            pw.set_visible(true);
                            focus_native_window(pw);
                        }
                        if let Some(ref pwv) = self.ctx_webview {
                            let _ = pwv.focus();
                        }
                    } else if let Some(ref pw) = self.ctx_window {
                        pw.set_visible(false);
                    }
                }
                if fx.sync_modal && self.state.lock().is_modal_open() {
                    self.sync_modal(dark);
                }
                if let Some(msg) = fx.toast {
                    if !msg.is_empty() && self.state.lock().is_modal_open() {
                        if let (Some(ref mwv), Ok(arg)) =
                            (&self.modal_webview, serde_json::to_string(&msg))
                        {
                            let _ = mwv.evaluate_script(&format!(
                                "window.__wifeToast && window.__wifeToast({arg});"
                            ));
                        }
                    }
                }
            }
            Err(e) => {
                tracing::warn!("invalid WebView IPC payload: {e}");
            }
        }
    }

    fn handle_tick(&mut self) {
        let mut need_cap_sync = false;
        let mut need_mod_sync = false;

        // 1. OS Light/Dark dynamic sync
        let dark = current_dark_mode(&self.state.lock());
        if dark != self.applied_dark {
            self.applied_dark = dark;
            if let Some(ref mw) = self.modal_window {
                apply_native_theme_icons(mw, &self.tray, &self.project_root, dark);
            }
            need_cap_sync = true;
            need_mod_sync = true;
        }

        // 2. Subtitle hold, light-recap inactivity, and typing state tick
        {
            let mut st = self.state.lock();
            let subtitles = crate::spotlight::SubtitleVisibility {
                reply: st.policy.reply_subtitles,
                voice: st.policy.voice_subtitles,
            };
            let was_exp = st.spotlight.is_expanded(subtitles);
            let was_typing = st.spotlight.typing_open;
            let was_recap = st.spotlight.recap_open;
            let _ = st.spotlight.tick(Instant::now());
            let now_exp = st.spotlight.is_expanded(subtitles);
            if was_exp != now_exp
                || was_typing != st.spotlight.typing_open
                || was_recap != st.spotlight.recap_open
            {
                need_cap_sync = true;
            }

            // 3. Mobile service polling while perception tab is open
            let in_perception = matches!(
                &st.modal_mode,
                crate::state::ModalMode::Settings { tab } if tab == "perception"
            );
            let mob_enabled = st.config.get_bool("mobile_enabled", true);
            if st.mobile.tick(crate::mobile_panel::MobileTickContext {
                enabled: mob_enabled,
                active_view: in_perception,
            }) {
                need_mod_sync = true;
            }

            // 4. Unidirectional projection sync from LifecycleActor (ZERO db_dirty polling)
            if st.sync_from_projection() {
                need_cap_sync = true;
                if st.is_modal_open() {
                    need_mod_sync = true;
                }
            }

            // 5. Handle Her PC preview request from runtime tool
            if let Some((until, tx)) = st.preview_request.take() {
                if Instant::now() <= until {
                    st.open_her_pc();
                    let _ = tx.send(true);
                    need_mod_sync = true;
                } else {
                    let _ = tx.send(false);
                }
            }
        }

        let modal_open = self.state.lock().is_modal_open();
        // Re-clamp stationary dock anchor if active monitor topology or taskbar work areas changed
        // (e.g. fullscreen game exit, monitor disconnect, display resolution change).
        // Never fire mid-drag across a mixed-DPI seam or ahead of a queued DPI reapply.
        if !self.cap_ctrl.drag_active && !self.pending_dpi.is_pending() {
            let topology_changed = self.capsule_window.as_ref().is_some_and(|cw| {
                let scale = cw.scale_factor().max(0.5);
                let cur_areas = available_monitor_work_areas_at_scale(cw, scale);
                !cur_areas.is_empty() && cur_areas != self.cap_ctrl.monitor_areas
            });
            if topology_changed {
                self.close_ctx_popup();
                if let Some(ref cw) = self.capsule_window {
                    self.cap_ctrl
                        .recompute_and_apply(&self.state, cw, &self.capsule_webview, None);
                }
            }
        }
        if self.state.lock().spotlight.effective_click_through() && self.ctx_state.open {
            self.close_ctx_popup();
        }
        // Fallback foreground guard: if OS focus moved to another app while WebView2
        // swallowed WM_NCACTIVATE(false) after child-focus WM_KILLFOCUS, dismiss cleanly.
        #[cfg(windows)]
        if self.ctx_state.open
            && self
                .ctx_state
                .opened_at
                .is_some_and(|t| t.elapsed() >= CTX_FOCUS_GRACE)
        {
            if let Some(ref pw) = self.ctx_window {
                if !is_window_or_child_focused(pw)
                    && self.ctx_state.dismiss_on_external_blur(Instant::now())
                {
                    pw.set_visible(false);
                }
            }
        }
        self.sync_click_through(false);
        if let Some(ref mw) = self.modal_window {
            if modal_open && !mw.is_visible() {
                center_modal_on_monitor(mw, MODAL_WIDTH, MODAL_HEIGHT);
                mw.set_visible(true);
                need_mod_sync = true;
            }
        }

        if need_cap_sync {
            self.sync_tray();
            self.sync_capsule(dark);
            self.sync_ctx_menu(dark);
        }
        if need_mod_sync && modal_open {
            self.sync_modal(dark);
        }
    }
}

impl Drop for DesktopShell {
    fn drop(&mut self) {
        self.teardown_windows_and_services();
    }
}

/// Launches the clean-room native `tao` + `wry` (WebView2) Zero-UI desktop shell.
pub fn run_desktop_ui(state: Arc<Mutex<WifeUiState>>) -> anyhow::Result<()> {
    let (
        project_root,
        initial_dark,
        initial_modal_open,
        initial_anchor,
        initial_av_size,
        initial_hk_ver,
        initial_mouse_invisible,
        initial_click_through,
    ) = {
        let st = state.lock();
        (
            st.project_root.clone(),
            current_dark_mode(&st),
            st.is_modal_open(),
            st.spotlight.anchor_pos,
            st.spotlight.appearance.avatar_size,
            st.hotkeys_version,
            st.spotlight.appearance.mouse_invisible,
            st.spotlight.effective_click_through(),
        )
    };

    // Portable WebView2 cache directory strictly under <AppHome>/cache/webview2
    let webview_cache = AppHome::from_root(&project_root)
        .cache_dir()
        .join("webview2");
    std::fs::create_dir_all(&webview_cache)?;
    let mut web_context = WebContext::new(Some(webview_cache));

    let mut event_loop = EventLoopBuilder::<UiEvent>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    // Wire Bus & MobilePanel notifications to wake the native event loop immediately
    {
        let p_bus = proxy.clone();
        attach_bus_listeners_with_notifier(
            &state,
            Some(Arc::new(move || {
                let _ = p_bus.send_event(UiEvent::SyncAll);
            })),
        );
        let p_mob = proxy.clone();
        state
            .lock()
            .mobile
            .set_wake_callback(Arc::new(move || {
                let _ = p_mob.send_event(UiEvent::SyncAll);
            }));
    }

    // Window 1: Borderless, transparent, always-on-top, skip-taskbar Floating Avatar Capsule
    let idle_cap_side = initial_av_size + crate::spotlight::AVATAR_INSET * 2.0;
    let init_req = CapsuleLayoutRequest {
        idle_core_side: idle_cap_side,
        capsule_w: idle_cap_side,
        capsule_h: idle_cap_side,
        expanded: false,
    };
    let init_layout = compute_capsule_layout(initial_anchor, init_req, None);
    let init_bounds = init_layout.window_rect;

    let mut cap_builder = WindowBuilder::new()
        .with_title(SPOTLIGHT_WINDOW_TITLE)
        .with_decorations(false)
        .with_transparent(true)
        .with_always_on_top(true)
        .with_resizable(false)
        .with_position(LogicalPosition::new(
            init_bounds.x as f64,
            init_bounds.y as f64,
        ))
        .with_inner_size(LogicalSize::new(
            init_bounds.w as f64,
            init_bounds.h as f64,
        ))
        .with_visible(true);
    #[cfg(windows)]
    {
        cap_builder = cap_builder
            .with_skip_taskbar(true)
            .with_undecorated_shadow(false);
    }
    let capsule_window = cap_builder.build(&event_loop)?;
    #[cfg(windows)]
    {
        let hwnd = capsule_window.hwnd();
        state.lock().spotlight.apply_capture_exclusion(hwnd);
    }

    // Window 2: Pre-warmed hidden dedicated Right-Click Context Menu Popup (zero capsule resize!)
    let init_ctx_bounds = compute_ctx_menu_popup_rect(
        init_layout.core_screen,
        Size2::new(CTX_MENU_DEFAULT_WIDTH, CTX_MENU_DEFAULT_HEIGHT),
        CTX_MENU_SHADOW_PAD,
        None,
    );
    let mut ctx_builder = WindowBuilder::new()
        .with_title(CTX_MENU_WINDOW_TITLE)
        .with_decorations(false)
        .with_transparent(true)
        .with_always_on_top(true)
        .with_resizable(false)
        .with_position(LogicalPosition::new(
            init_ctx_bounds.x as f64,
            init_ctx_bounds.y as f64,
        ))
        .with_inner_size(LogicalSize::new(
            init_ctx_bounds.w as f64,
            init_ctx_bounds.h as f64,
        ))
        .with_visible(false);
    #[cfg(windows)]
    {
        ctx_builder = ctx_builder
            .with_skip_taskbar(true)
            .with_undecorated_shadow(false);
    }
    let ctx_window = ctx_builder.build(&event_loop)?;
    #[cfg(windows)]
    {
        // Exclude ctx_window directly by its own HWND (never reuse spotlight's memoized bool!).
        let ctx_hwnd = ctx_window.hwnd();
        let _ = wife_services::drivers::win32_screen::exclude_window_from_capture(ctx_hwnd);
    }

    // Window 3: On-Demand Borderless Transparent Calm Liquid-Glass Modal (hidden when models ready!)
    let mut modal_builder = WindowBuilder::new()
        .with_title("Wife")
        .with_decorations(false)
        .with_transparent(true)
        .with_resizable(false)
        .with_inner_size(LogicalSize::new(MODAL_WIDTH, MODAL_HEIGHT))
        .with_visible(initial_modal_open);
    #[cfg(windows)]
    {
        modal_builder = modal_builder.with_undecorated_shadow(false);
    }
    let modal_window = modal_builder.build(&event_loop)?;
    center_modal_on_monitor(&modal_window, MODAL_WIDTH, MODAL_HEIGHT);

    let capsule_html = Arc::new(assemble_capsule_html());
    let ctx_menu_html = Arc::new(assemble_ctx_menu_html());
    let modal_html = Arc::new(assemble_modal_html());

    // Query DXGI for hardware iGPU LUID once so all WebView2 instances share identical browser args.
    let igpu_luid = detect_hardware_igpu_luid();
    let webview2_browser_args = build_webview2_browser_args(igpu_luid);

    // Build Capsule, Context Menu, and Modal WebView2 instances sharing web_context & iGPU LUID
    let capsule_webview = build_shell_webview(
        &capsule_window,
        &mut web_context,
        &proxy,
        WebViewSpec {
            url: "wife://localhost/capsule.html",
            html: capsule_html,
            clipboard: true,
            browser_args: webview2_browser_args.as_deref(),
        },
    )?;
    let initial_ct_mode = if initial_click_through {
        CapsuleClickThroughMode::Ghost
    } else {
        CapsuleClickThroughMode::MarginPassthrough
    };
    apply_capsule_click_through_mode(&capsule_window, initial_ct_mode);

    let ctx_webview = build_shell_webview(
        &ctx_window,
        &mut web_context,
        &proxy,
        WebViewSpec {
            url: "wife://localhost/ctx_menu.html",
            html: ctx_menu_html,
            clipboard: false,
            browser_args: webview2_browser_args.as_deref(),
        },
    )?;

    let modal_webview = build_shell_webview(
        &modal_window,
        &mut web_context,
        &proxy,
        WebViewSpec {
            url: "wife://localhost/modal.html",
            html: modal_html,
            clipboard: true,
            browser_args: webview2_browser_args.as_deref(),
        },
    )?;

    {
        use std::io::Write;
        let log_dir = project_root.join("logs");
        let _ = std::fs::create_dir_all(&log_dir);
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_dir.join("wife_startup.log"))
        {
            let luid_desc = igpu_luid
                .map(|l| format!("{},{}", l.high_part, l.low_part))
                .unwrap_or_else(|| "default".to_string());
            let _ = writeln!(
                f,
                "[{}] WEBVIEW2_SHELL_READY: capsule_visible=true, modal_visible={}, mouse_invisible={}, effective_click_through={}, igpu_luid={}, legacy_sidebar=false, cache_dir={}",
                chrono::Local::now().format("%Y-%m-%d %H:%M:%S"),
                initial_modal_open,
                initial_mouse_invisible,
                initial_click_through,
                luid_desc,
                AppHome::from_root(&project_root).cache_dir().join("webview2").display()
            );
        }
    }

    // Native Windows System Tray with dynamic Light/Dark 2D icon
    let tray_model = state.lock().tray_menu_model();
    let ico_path = project_root.join("wife_icon.ico");
    let p_tray = proxy.clone();
    let tray_handler: TrayCommandHandler = Arc::new(move |cmd: &TrayCommand| -> bool {
        let _ = p_tray.send_event(UiEvent::Tray(cmd.clone()));
        true
    });
    let tray = TrayManager::with_icon_and_handler(tray_model, Some(ico_path), Some(tray_handler));
    tray.start();
    apply_native_theme_icons(&modal_window, &tray, &project_root, initial_dark);

    // Global Hotkeys (Alt+Space, RCtrl, Ctrl+Shift+M, Alt+R recap, PTT)
    let hotkeys = Some(spawn_hotkey_manager(&state, &proxy));
    let initial_scale = capsule_window.scale_factor().max(0.5);
    let init_phys_origin = capsule_window
        .outer_position()
        .map(|p| (p.x, p.y))
        .unwrap_or((
            (init_bounds.x as f64 * initial_scale).round() as i32,
            (init_bounds.y as f64 * initial_scale).round() as i32,
        ));
    let hit_state = Arc::new(Mutex::new(CapsuleHitState {
        visible: true,
        ghost_click_through: initial_click_through,
        drag_active: false,
        scale_factor: initial_scale,
        win_phys_origin: init_phys_origin,
        layout: init_layout,
        last_cursor_in_hitbox: false,
    }));
    let mut cap_ctrl = CapsuleWindowController {
        bounds: init_bounds,
        applied_phys_bounds: None,
        scale: initial_scale as f32,
        monitor_areas: Vec::new(),
        layout: init_layout,
        req: init_req,
        drag_active: false,
        cursor_in_hitbox: false,
        hit_state: Arc::clone(&hit_state),
    };
    cap_ctrl.recompute_and_apply(&state, &capsule_window, &None, None);

    // Lightweight background ticker for subtitle collapse, OS theme sync, and precision hitbox polling
    let ticker_stop = Arc::new((Mutex::new(false), Condvar::new()));
    let ticker_thread = spawn_ui_ticker(
        Arc::clone(&ticker_stop),
        Arc::clone(&hit_state),
        proxy.clone(),
    );

    let capsule_id = capsule_window.id();
    let ctx_id = ctx_window.id();
    let modal_id = modal_window.id();

    let mut shell = DesktopShell {
        state,
        project_root,
        proxy,
        tray,
        hotkeys,
        ticker_stop,
        capsule_id,
        ctx_id,
        modal_id,
        ctx_webview: Some(ctx_webview),
        modal_webview: Some(modal_webview),
        capsule_webview: Some(capsule_webview),
        ctx_window: Some(ctx_window),
        modal_window: Some(modal_window),
        capsule_window: Some(capsule_window),
        _keep_web_context: web_context,
        cap_ctrl,
        ctx_state: CtxMenuState::new(),
        pending_dpi: PendingDpiReapply::default(),
        prev_foreground: PreviousForegroundTracker::default(),
        applied_hk_ver: initial_hk_ver,
        applied_dark: initial_dark,
        applied_ct_mode: initial_ct_mode,
        capsule_was_focused: false,
    };

    let _exit_code = event_loop.run_return(|event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        match event {
            Event::WindowEvent {
                window_id, event, ..
            } => shell.handle_window_event(window_id, event),
            Event::UserEvent(ui_ev) => shell.handle_user_event(ui_ev, control_flow),
            _ => {}
        }
    });

    shell.teardown_windows_and_services();
    if let Ok(handle) = ticker_thread {
        let _ = handle.join();
    }
    Ok(())
}
