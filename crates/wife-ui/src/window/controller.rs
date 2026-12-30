//! Capsule layout controller, deferred post-DPI reapply state machine,
//! and dedicated right-click context menu popup state machine.

use super::win32_host::{
    available_monitor_work_areas_at_scale, available_monitor_work_areas_phys,
    monitor_logical_bounds_at_scale, resolve_monitor_logical_for_rect, set_native_window_bounds,
    PhysicalWindowBounds,
};
use crate::spotlight::{
    clamp_capsule_to_work_area, compute_capsule_layout, rescale_capsule_for_dpi,
    CapsuleLayoutRequest, CapsuleWindowLayout, Point2, Rect2, Size2, CTX_MENU_DEFAULT_HEIGHT,
    CTX_MENU_DEFAULT_WIDTH,
};
use crate::state::WifeUiState;
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tao::window::Window;

pub(super) const CTX_BLUR_TOGGLE_DEBOUNCE: Duration = Duration::from_millis(200);
pub(super) const CTX_FOCUS_GRACE: Duration = Duration::from_millis(120);

/// Tracks the external foreground window active right before the typing input box was summoned,
/// so pressing Enter returns OS focus seamlessly to the user's previous app.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct PreviousForegroundTracker {
    prev_hwnd: Option<isize>,
}

impl PreviousForegroundTracker {
    pub(super) fn capture(&mut self, hwnd: Option<isize>) {
        if let Some(h) = hwnd.filter(|&v| v != 0) {
            self.prev_hwnd = Some(h);
        }
    }

    pub(super) fn take(&mut self) -> Option<isize> {
        self.prev_hwnd.take()
    }

    pub(super) fn clear(&mut self) {
        self.prev_hwnd = None;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CapsuleResizeMeta {
    pub(super) expanded: Option<bool>,
}

pub(super) fn parse_capsule_resize_meta(raw: &str) -> CapsuleResizeMeta {
    let Ok(val) = serde_json::from_str::<Value>(raw) else {
        return CapsuleResizeMeta { expanded: None };
    };
    let expanded = val.get("expanded").and_then(Value::as_bool);
    CapsuleResizeMeta { expanded }
}

pub(super) fn capsule_layout_to_json(layout: &CapsuleWindowLayout) -> Value {
    json!({
        "expand_left": layout.direction.expand_left,
        "expand_up": layout.direction.expand_up,
        "win_w": layout.window_rect.w,
        "win_h": layout.window_rect.h,
        "core_x": layout.core_local.x,
        "core_y": layout.core_local.y,
        "core_inset_right": layout.core_inset_right(),
        "core_inset_bottom": layout.core_inset_bottom(),
        "core_size": layout.core_local.w,
        "capsule_x": layout.capsule_local.x,
        "capsule_y": layout.capsule_local.y,
        "capsule_w": layout.capsule_local.w,
        "capsule_h": layout.capsule_local.h,
    })
}

pub(super) fn push_capsule_layout(wv: &Option<wry::WebView>, layout: &CapsuleWindowLayout) {
    let Some(wv) = wv.as_ref() else {
        return;
    };
    let payload = capsule_layout_to_json(layout);
    let _ = wv.evaluate_script(&format!(
        "window.__wifeLayout && window.__wifeLayout({payload});"
    ));
}

/// Composes deferred post-`WM_DPICHANGED` bounds reapplication so `SetWindowPos` runs strictly
/// AFTER `tao-0.38.0`'s post-callback `SetWindowPos(suggested_rect)` completes.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub(super) struct PendingDpiReapply {
    pub(super) capsule_transition: Option<(f32, f32)>,
    pub(super) ctx_reposition: bool,
}

impl PendingDpiReapply {
    /// Records a capsule `ScaleFactorChanged` event. Skips `rescale_capsule_for_dpi` while
    /// `drag_active` is true to prevent double-scaling `anchor_pos` across a mixed-DPI seam.
    pub(super) fn record_capsule_scale_change(
        &mut self,
        old_scale: f32,
        next_scale: f32,
        drag_active: bool,
    ) -> bool {
        if drag_active {
            return false;
        }
        let base_old = self.capsule_transition.map_or(old_scale, |(o, _)| o);
        self.capsule_transition = Some((base_old, next_scale));
        true
    }

    pub(super) fn record_ctx_scale_change(&mut self, ctx_open: bool) -> bool {
        if ctx_open {
            self.ctx_reposition = true;
            true
        } else {
            false
        }
    }

    pub(super) fn is_pending(&self) -> bool {
        self.capsule_transition.is_some() || self.ctx_reposition
    }

    pub(super) fn take_capsule_transition(&mut self) -> Option<(f32, f32)> {
        self.capsule_transition.take()
    }

    pub(super) fn take(&mut self) -> Self {
        std::mem::take(self)
    }
}

/// Pure-Rust state machine for the dedicated right-click context menu popup window.
#[derive(Debug, Clone)]
pub(super) struct CtxMenuState {
    pub(super) open: bool,
    pub(super) was_focused: bool,
    pub(super) opened_at: Option<Instant>,
    pub(super) last_blur_closed_at: Option<Instant>,
    pub(super) menu_size: Size2,
    pub(super) applied_phys_bounds: Option<PhysicalWindowBounds>,
}

impl CtxMenuState {
    pub(super) fn new() -> Self {
        Self {
            open: false,
            was_focused: false,
            opened_at: None,
            last_blur_closed_at: None,
            menu_size: Size2::new(CTX_MENU_DEFAULT_WIDTH, CTX_MENU_DEFAULT_HEIGHT),
            applied_phys_bounds: None,
        }
    }

    pub(super) fn invalidate_bounds(&mut self) {
        self.applied_phys_bounds = None;
    }

    /// Toggles popup visibility on right-click. Suppresses immediate reopen if the popup
    /// JUST closed on focus loss because the user right-clicked the orb to dismiss it.
    pub(super) fn toggle_requested(&mut self, now: Instant) -> bool {
        if self.open {
            self.close_explicit();
            return false;
        }
        if self
            .last_blur_closed_at
            .is_some_and(|t| now.saturating_duration_since(t) <= CTX_BLUR_TOGGLE_DEBOUNCE)
        {
            self.last_blur_closed_at = None;
            return false;
        }
        self.open = true;
        self.was_focused = false;
        self.opened_at = Some(now);
        self.last_blur_closed_at = None;
        true
    }

    /// Handles popup window focus changes. Returns `true` when focus loss dismissed the popup.
    pub(super) fn on_focus_changed(&mut self, focused: bool, now: Instant) -> bool {
        if focused {
            self.was_focused = true;
            return false;
        }
        if self.open
            && (self.was_focused
                || self
                    .opened_at
                    .is_some_and(|t| now.saturating_duration_since(t) >= CTX_FOCUS_GRACE))
        {
            self.open = false;
            self.was_focused = false;
            self.opened_at = None;
            self.last_blur_closed_at = Some(now);
            return true;
        }
        false
    }

    /// Dismisses the popup immediately on confirmed external focus loss (recording debounce timestamp).
    pub(super) fn dismiss_on_external_blur(&mut self, now: Instant) -> bool {
        if !self.open {
            return false;
        }
        self.open = false;
        self.was_focused = false;
        self.opened_at = None;
        self.last_blur_closed_at = Some(now);
        true
    }

    /// Explicitly dismisses the popup (menu click, Esc, left-click/drag, ghost mode, quit).
    pub(super) fn close_explicit(&mut self) -> bool {
        let was_open = self.open;
        self.open = false;
        self.was_focused = false;
        self.opened_at = None;
        self.last_blur_closed_at = None;
        was_open
    }

    pub(super) fn update_size(&mut self, width: f32, height: f32) -> bool {
        let next = Size2::new(width.clamp(160.0, 420.0), height.clamp(100.0, 420.0));
        if (next.w - self.menu_size.w).abs() >= 1.0 || (next.h - self.menu_size.h).abs() >= 1.0 {
            self.menu_size = next;
            true
        } else {
            false
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct CapsuleHitState {
    pub(super) visible: bool,
    pub(super) ghost_click_through: bool,
    pub(super) drag_active: bool,
    pub(super) scale_factor: f64,
    pub(super) win_phys_origin: (i32, i32),
    pub(super) layout: CapsuleWindowLayout,
    pub(super) last_cursor_in_hitbox: bool,
}

pub(super) struct CapsuleWindowController {
    pub(super) bounds: Rect2,
    pub(super) applied_phys_bounds: Option<PhysicalWindowBounds>,
    pub(super) scale: f32,
    pub(super) monitor_areas: Vec<Rect2>,
    pub(super) layout: CapsuleWindowLayout,
    pub(super) req: CapsuleLayoutRequest,
    pub(super) drag_active: bool,
    pub(super) cursor_in_hitbox: bool,
    pub(super) hit_state: Arc<Mutex<CapsuleHitState>>,
}

pub(super) fn sync_request_for_idle_side(req: &mut CapsuleLayoutRequest, next_idle_side: f32) {
    let prev_idle = req.idle_core_side;
    req.idle_core_side = next_idle_side;
    if !req.expanded {
        if (req.capsule_w - prev_idle).abs() < 1.0 && (req.capsule_h - prev_idle).abs() < 1.0 {
            req.capsule_w = next_idle_side;
            req.capsule_h = next_idle_side;
        } else {
            req.capsule_w = req.capsule_w.max(next_idle_side);
            req.capsule_h = req.capsule_h.max(next_idle_side);
        }
    } else {
        req.capsule_w = req.capsule_w.max(next_idle_side);
        req.capsule_h = req.capsule_h.max(next_idle_side);
    }
}

impl CapsuleWindowController {
    pub(super) fn sync_hit_state(&self, state: &Arc<Mutex<WifeUiState>>, cw: &Window) {
        let (visible, ghost) = {
            let st = state.lock();
            (st.spotlight.visible, st.spotlight.effective_click_through())
        };
        let scale = cw.scale_factor().max(0.5);
        let origin = cw
            .outer_position()
            .map(|p| (p.x, p.y))
            .unwrap_or((
                (self.bounds.x as f64 * scale).round() as i32,
                (self.bounds.y as f64 * scale).round() as i32,
            ));
        let mut hs = self.hit_state.lock();
        hs.visible = visible;
        hs.ghost_click_through = ghost;
        hs.drag_active = self.drag_active;
        hs.scale_factor = scale;
        hs.win_phys_origin = origin;
        hs.layout = self.layout;
    }

    pub(super) fn recompute_and_apply(
        &mut self,
        state: &Arc<Mutex<WifeUiState>>,
        cw: &Window,
        wv: &Option<wry::WebView>,
        dpi_transition: Option<(f32, f32)>,
    ) {
        let scale = cw.scale_factor().max(0.5);
        let phys_monitors = available_monitor_work_areas_phys(cw);
        let monitors: Vec<Rect2> = phys_monitors
            .iter()
            .map(|m| m.logical_at_scale(scale))
            .collect();
        let (anchor, idle_side) = {
            let mut st = state.lock();
            let idle_sz = st.spotlight.idle_core_size();
            if !monitors.is_empty() {
                if let Some((old_s, new_s)) = dpi_transition {
                    st.spotlight.anchor_pos = rescale_capsule_for_dpi(
                        st.spotlight.anchor_pos,
                        old_s,
                        new_s,
                        idle_sz,
                        &monitors,
                    );
                }
                st.spotlight.clamp_anchor_to_monitors(&monitors);
            }
            (st.spotlight.anchor_pos, idle_sz.w)
        };
        sync_request_for_idle_side(&mut self.req, idle_side);
        let core_rect = Rect2::new(anchor.x, anchor.y, idle_side, idle_side);
        let target_mon = resolve_monitor_logical_for_rect(core_rect, scale, &phys_monitors)
            .or_else(|| monitor_logical_bounds_at_scale(cw, scale));
        let next_layout = compute_capsule_layout(anchor, self.req, target_mon);
        set_native_window_bounds(cw, next_layout.window_rect, scale, &mut self.applied_phys_bounds);
        self.bounds = next_layout.window_rect;
        self.layout = next_layout;
        if !monitors.is_empty() {
            self.monitor_areas = monitors;
        }
        self.sync_hit_state(state, cw);
        push_capsule_layout(wv, &self.layout);
    }

    pub(super) fn on_window_moved(
        &mut self,
        state: &Arc<Mutex<WifeUiState>>,
        cw: &Window,
        phys_x: i32,
        phys_y: i32,
    ) {
        let scale = cw.scale_factor().max(0.5);
        let lx = (phys_x as f64 / scale) as f32;
        let ly = (phys_y as f64 / scale) as f32;
        self.bounds.x = lx;
        self.bounds.y = ly;
        self.applied_phys_bounds = None;
        {
            let mut hs = self.hit_state.lock();
            hs.win_phys_origin = (phys_x, phys_y);
            hs.scale_factor = scale;
        }
        // Only genuine user drags may update the stationary docked corner anchor;
        // programmatic window moves from right-click or expansion NEVER overwrite `anchor_pos`.
        if self.drag_active {
            let monitors = available_monitor_work_areas_at_scale(cw, scale);
            let new_core = Point2::new(lx + self.layout.core_local.x, ly + self.layout.core_local.y);
            let mut st = state.lock();
            let idle_sz = st.spotlight.idle_core_size();
            st.spotlight.anchor_pos = if monitors.is_empty() {
                new_core
            } else {
                clamp_capsule_to_work_area(new_core, idle_sz, &monitors)
            };
        }
    }

    pub(super) fn on_drag_finished(
        &mut self,
        state: &Arc<Mutex<WifeUiState>>,
        cw: &Window,
        wv: &Option<wry::WebView>,
    ) {
        if !self.drag_active {
            return;
        }
        self.drag_active = false;
        let scale = cw.scale_factor().max(0.5);
        let monitors = available_monitor_work_areas_at_scale(cw, scale);
        {
            let mut st = state.lock();
            if !monitors.is_empty() {
                st.spotlight.clamp_anchor_to_monitors(&monitors);
            }
            st.save_capsule_anchor();
        }
        self.recompute_and_apply(state, cw, wv, None);
    }
}
