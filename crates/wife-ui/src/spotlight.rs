//! Harmonized `v4` Warm Dusk-Rose Liquid-Glass Avatar-Anchored Floating Companion Strip (`Spotlight`).
//!
//! Pure-Rust headless state machine and geometry engine backing the native `tao` + `wry`
//! transparent floating capsule window (zero `egui` dependency).
//!
//! Design invariants:
//! - Applies `WDA_EXCLUDEFROMCAPTURE` (`wife_services::vision::exclude_window_from_capture`) on window
//!   creation so her screen perception never captures her own floating strip.
//! - Avatar-anchored top-left coordinate invariant: `AVATAR_INSET` and `CAPSULE_SHADOW_PAD` are
//!   constant across ALL states (idle circular avatar, hovered, listening, streaming her reply,
//!   typing box open, voice confirm). Expanding grows STRICTLY rightward and downward with
//!   `0.0 px` horizontal or vertical jump on the circular avatar anchor.
//! - Typing input is hidden by default during normal idle and voice states; summoned ONLY on global
//!   typing hotkey (`open_typing`) or clicking the avatar/strip (immediately auto-focused), and
//!   auto-hides cleanly on `Enter`, `Esc`, or empty-input inactivity.

use crate::theme::{RgbaColor, WifePalette};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use wife_i18n::UiKey;
use wife_services::drivers::win32_screen::exclude_window_from_capture;

/// Duration to keep desktop subtitles visible after audio finishes (default 2 seconds).
pub const SUBTITLE_HOLD_AFTER_AUDIO: Duration = Duration::from_secs(2);
/// Empty typing box auto-hide inactivity timeout (matches `v4` spec).
pub const TYPING_IDLE_TIMEOUT: Duration = Duration::from_secs(9);
/// Auto-close inactivity timeout for the ephemeral Recent Dialogue Light-Recap overlay.
pub const RECAP_IDLE_TIMEOUT: Duration = Duration::from_secs(12);
/// Maximum number of recent turns retained in the desktop Light-Recap ring buffer.
pub const RECAP_MAX_TURNS: usize = 6;
/// Constant top-left inset of the circular avatar inside the floating capsule across EVERY state.
/// Keeping this constant guarantees 0.0px horizontal or vertical jump when morphing between idle,
/// typing, listening, and streaming states.
pub const AVATAR_INSET: f32 = 7.0;
/// Constant transparent feathering margin around the borderless living core inside the
/// transparent WebView2 window so the Gaussian nebula alpha tail reaches 0.0 cleanly before
/// touching any window edge.
pub const CAPSULE_SHADOW_PAD: f32 = 36.0;
/// Safe corner-docking margin in logical pixels (kept minimal so she can rest snugly in any corner).
pub const CORNER_DOCK_MARGIN: f32 = 4.0;
/// Gap in logical pixels between the floating core and the right-click context menu.
pub const CTX_MENU_GAP: f32 = 6.0;
/// Transparent drop-shadow apron around the dedicated right-click context menu popup window.
pub const CTX_MENU_SHADOW_PAD: f32 = 16.0;
/// Initial logical width of the dedicated right-click context menu surface before JS measurement.
pub const CTX_MENU_DEFAULT_WIDTH: f32 = 232.0;
/// Initial logical height of the dedicated right-click context menu surface before JS measurement.
pub const CTX_MENU_DEFAULT_HEIGHT: f32 = 228.0;
/// Window title for the dedicated right-click context menu popup window.
pub const CTX_MENU_WINDOW_TITLE: &str = "WifeContextMenu";
/// Extra radial tolerance in logical pixels around the visible circular core for OS hit-testing,
/// allowing WebView to emit clean mouseleave events before click-through re-engages.
pub const CORE_HIT_SLOP: f32 = 6.0;
/// Maximum organic capsule width before streaming text wraps vertically.
pub const CAPSULE_MAX_WIDTH: f32 = 468.0;
/// Window title for the borderless floating companion strip.
pub const SPOTLIGHT_WINDOW_TITLE: &str = "WifeSpotlightBar";

/// Logical 2D screen coordinate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point2 {
    pub x: f32,
    pub y: f32,
}

impl Point2 {
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

/// Logical 2D size `(w, h)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Size2 {
    pub w: f32,
    pub h: f32,
}

impl Size2 {
    pub const fn new(w: f32, h: f32) -> Self {
        Self { w, h }
    }
}

/// Logical 2D screen rectangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect2 {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect2 {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    pub const fn min_x(self) -> f32 {
        self.x
    }
    pub const fn min_y(self) -> f32 {
        self.y
    }
    pub const fn width(self) -> f32 {
        self.w
    }
    pub const fn height(self) -> f32 {
        self.h
    }
    pub fn center(self) -> Point2 {
        Point2::new(self.x + self.w * 0.5, self.y + self.h * 0.5)
    }

    pub fn contains_point(self, p: Point2) -> bool {
        p.x >= self.x && p.x <= self.x + self.w && p.y >= self.y && p.y <= self.y + self.h
    }
}

/// Screen-quadrant expansion direction derived from the stationary docked core anchor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpandDirection {
    /// True when docked in the right half of the monitor: panel and menu expand leftward.
    pub expand_left: bool,
    /// True when docked in the bottom half of the monitor: panel and menu expand upward.
    pub expand_up: bool,
}

/// Transient layout request describing current capsule dimensions (strictly orb + expanded body).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapsuleLayoutRequest {
    pub idle_core_side: f32,
    pub capsule_w: f32,
    pub capsule_h: f32,
    pub expanded: bool,
}

/// Complete transient native window geometry and compact interactive hit-testing layout.
///
/// Separates the user's stationary corner dock anchor (`anchor_pos`) from transient expansion
/// offsets so expanding near any screen edge never overwrites the saved dock anchor and never
/// shoves the visual core out of its corner.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapsuleWindowLayout {
    pub direction: ExpandDirection,
    /// Outer native window rectangle in logical screen coordinates (includes `CAPSULE_SHADOW_PAD`).
    pub window_rect: Rect2,
    /// Stationary circular core container rect in logical screen coordinates.
    pub core_screen: Rect2,
    /// Stationary circular core container rect in window-local CSS pixels.
    pub core_local: Rect2,
    /// Capsule body rect in logical screen coordinates.
    pub capsule_screen: Rect2,
    /// Capsule body rect in window-local CSS pixels.
    pub capsule_local: Rect2,
    /// True when expanded body content (typing, speech, recap, reposition, voice confirm) is active.
    pub expanded: bool,
    /// Visible circular avatar diameter in logical pixels.
    pub avatar_size: f32,
}

impl CapsuleWindowLayout {
    /// Tight circular OS hit radius around the visible core center.
    pub fn collapsed_hit_radius(&self) -> f32 {
        (self.avatar_size * 0.5 + CORE_HIT_SLOP).min(self.core_local.w * 0.5)
    }

    /// Distance from the right edge of the visible core to the right edge of the native window.
    /// Invariant across expand/collapse when `direction.expand_left` is true.
    pub fn core_inset_right(&self) -> f32 {
        (self.window_rect.w - (self.core_local.x + self.core_local.w)).max(0.0)
    }

    /// Distance from the bottom edge of the visible core to the bottom edge of the native window.
    /// Invariant across expand/collapse when `direction.expand_up` is true.
    pub fn core_inset_bottom(&self) -> f32 {
        (self.window_rect.h - (self.core_local.y + self.core_local.h)).max(0.0)
    }

    /// Tests whether a window-local CSS point lies inside the compact interactive hit region.
    ///
    /// Invariants:
    /// - Full-window transparent shadow padding (`CAPSULE_SHADOW_PAD`) is NEVER interactive.
    /// - Collapsed hit region is strictly the tight circular core.
    /// - Expanded hit region is strictly a superset of the collapsed hit region.
    pub fn contains_local_hit_point(&self, local_pt: Point2) -> bool {
        if !local_pt.x.is_finite() || !local_pt.y.is_finite() {
            return false;
        }
        let center = self.core_local.center();
        let dx = local_pt.x - center.x;
        let dy = local_pt.y - center.y;
        let r = self.collapsed_hit_radius();
        if dx * dx + dy * dy <= r * r {
            return true;
        }
        if self.expanded && self.capsule_local.contains_point(local_pt) {
            return true;
        }
        false
    }

    /// Tests whether a logical screen-space point lies inside the compact interactive hit region.
    pub fn contains_screen_hit_point(&self, screen_pt: Point2) -> bool {
        self.contains_local_hit_point(Point2::new(
            screen_pt.x - self.window_rect.x,
            screen_pt.y - self.window_rect.y,
        ))
    }
}

/// Resolves inward expansion direction from the stationary dock anchor's monitor quadrant.
pub fn resolve_expand_direction(
    dock_anchor: Point2,
    idle_core_side: f32,
    monitor: Option<Rect2>,
) -> ExpandDirection {
    let Some(m) = monitor else {
        return ExpandDirection {
            expand_left: false,
            expand_up: false,
        };
    };
    let side = if idle_core_side.is_finite() {
        idle_core_side.max(40.0)
    } else {
        70.0
    };
    let core_cx = dock_anchor.x + side * 0.5;
    let core_cy = dock_anchor.y + side * 0.5;
    let mon_cx = m.x + m.w * 0.5;
    let mon_cy = m.y + m.h * 0.5;
    ExpandDirection {
        expand_left: core_cx > mon_cx,
        expand_up: core_cy > mon_cy,
    }
}

/// Computes the transient native window bounds, inward-flipped expansion/menu placement,
/// and compact hit-test geometry from the user's stationary `dock_anchor`.
///
/// The transparent `CAPSULE_SHADOW_PAD` feathering apron is allowed to extend past the
/// monitor work-area edge while all visible interactive content (core, expanded body,
/// context menu) stays strictly inside the monitor work area. This lets the user park her
/// flush in any of the four screen corners with 0.0 px jump when right-clicking or expanding.
pub fn compute_capsule_layout(
    dock_anchor: Point2,
    req: CapsuleLayoutRequest,
    monitor: Option<Rect2>,
) -> CapsuleWindowLayout {
    let idle = if req.idle_core_side.is_finite() {
        req.idle_core_side.max(40.0)
    } else {
        70.0
    };
    let cap_w = if req.capsule_w.is_finite() {
        req.capsule_w.max(idle)
    } else {
        idle
    };
    let cap_h = if req.capsule_h.is_finite() {
        req.capsule_h.max(idle)
    } else {
        idle
    };
    let avatar_size = (idle - AVATAR_INSET * 2.0).max(24.0);
    let anchor = Point2::new(
        if dock_anchor.x.is_finite() {
            dock_anchor.x
        } else {
            0.0
        },
        if dock_anchor.y.is_finite() {
            dock_anchor.y
        } else {
            0.0
        },
    );

    let direction = resolve_expand_direction(anchor, idle, monitor);

    let mut cap_x = if direction.expand_left {
        anchor.x + idle - cap_w
    } else {
        anchor.x
    };
    let mut cap_y = if direction.expand_up {
        anchor.y + idle - cap_h
    } else {
        anchor.y
    };

    if let Some(m) = monitor {
        let max_x = (m.x + m.w - cap_w).max(m.x);
        let max_y = (m.y + m.h - cap_h).max(m.y);
        cap_x = cap_x.clamp(m.x, max_x);
        cap_y = cap_y.clamp(m.y, max_y);
    }

    let core_x = if direction.expand_left {
        cap_x + cap_w - idle
    } else {
        cap_x
    };
    let core_y = if direction.expand_up {
        cap_y + cap_h - idle
    } else {
        cap_y
    };
    let core_screen = Rect2::new(core_x, core_y, idle, idle);
    let capsule_screen = Rect2::new(cap_x, cap_y, cap_w, cap_h);

    let win_x = (capsule_screen.x - CAPSULE_SHADOW_PAD).floor();
    let win_y = (capsule_screen.y - CAPSULE_SHADOW_PAD).floor();
    let win_r = (capsule_screen.x + capsule_screen.w + CAPSULE_SHADOW_PAD).ceil();
    let win_b = (capsule_screen.y + capsule_screen.h + CAPSULE_SHADOW_PAD).ceil();
    let window_rect = Rect2::new(
        win_x,
        win_y,
        (win_r - win_x).max(1.0),
        (win_b - win_y).max(1.0),
    );

    let core_local = Rect2::new(core_screen.x - win_x, core_screen.y - win_y, idle, idle);
    let capsule_local = Rect2::new(
        capsule_screen.x - win_x,
        capsule_screen.y - win_y,
        capsule_screen.w,
        capsule_screen.h,
    );

    CapsuleWindowLayout {
        direction,
        window_rect,
        core_screen,
        core_local,
        capsule_screen,
        capsule_local,
        expanded: req.expanded,
        avatar_size,
    }
}

/// Computes the outer native popup window rect (including transparent `shadow_pad` apron)
/// for the dedicated right-click context menu window.
///
/// Opens strictly inward from `core_screen` (`expand_left` / `expand_up`), clamps the visible
/// menu surface inside `monitor` work area across all four corners and multi-monitor layouts
/// (including negative coordinates), and never mutates `anchor_pos` or `capsule_window` bounds.
pub fn compute_ctx_menu_popup_rect(
    core_screen: Rect2,
    menu_size: Size2,
    shadow_pad: f32,
    monitor: Option<Rect2>,
) -> Rect2 {
    let core_x = if core_screen.x.is_finite() {
        core_screen.x
    } else {
        0.0
    };
    let core_y = if core_screen.y.is_finite() {
        core_screen.y
    } else {
        0.0
    };
    let core_w = if core_screen.w.is_finite() {
        core_screen.w.max(40.0)
    } else {
        70.0
    };
    let core_h = if core_screen.h.is_finite() {
        core_screen.h.max(40.0)
    } else {
        70.0
    };
    let mw = if menu_size.w.is_finite() {
        menu_size.w.clamp(160.0, 420.0)
    } else {
        CTX_MENU_DEFAULT_WIDTH
    };
    let mh = if menu_size.h.is_finite() {
        menu_size.h.clamp(100.0, 420.0)
    } else {
        CTX_MENU_DEFAULT_HEIGHT
    };
    let pad = if shadow_pad.is_finite() {
        shadow_pad.clamp(0.0, 48.0)
    } else {
        CTX_MENU_SHADOW_PAD
    };

    let valid_monitor = monitor.filter(|m| {
        m.x.is_finite()
            && m.y.is_finite()
            && m.w.is_finite()
            && m.h.is_finite()
            && m.w > 0.0
            && m.h > 0.0
    });
    let direction = resolve_expand_direction(Point2::new(core_x, core_y), core_w, valid_monitor);

    let mut mx = if direction.expand_left {
        core_x - CTX_MENU_GAP - mw
    } else {
        core_x + core_w + CTX_MENU_GAP
    };
    let mut my = if direction.expand_up {
        core_y + core_h - mh
    } else {
        core_y
    };

    if let Some(m) = valid_monitor {
        let max_mx = (m.x + m.w - mw).max(m.x);
        let max_my = (m.y + m.h - mh).max(m.y);
        mx = mx.clamp(m.x, max_mx);
        my = my.clamp(m.y, max_my);
    }

    let win_x = (mx - pad).floor();
    let win_y = (my - pad).floor();
    let win_r = (mx + mw + pad).ceil();
    let win_b = (my + mh + pad).ceil();
    Rect2::new(
        win_x,
        win_y,
        (win_r - win_x).max(1.0),
        (win_b - win_y).max(1.0),
    )
}

/// User-configurable borderless living-core appearance parameters (persisted in `wife_config.json`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassAppearanceSettings {
    pub idle_opacity: f32,
    pub active_opacity: f32,
    pub her_text_opacity: f32,
    pub glass_blur: u32,
    pub collapse_delay_secs: u32,
    pub avatar_size: f32,
    /// Desktop Mouse-Invisible Ghost Mode: OS-level click-through enabled by default so
    /// the cursor passes straight through her with zero accidental clicks.
    pub mouse_invisible: bool,
}

impl Default for GlassAppearanceSettings {
    fn default() -> Self {
        Self {
            idle_opacity: 0.46,
            active_opacity: 0.94,
            her_text_opacity: 1.0,
            glass_blur: 24,
            collapse_delay_secs: 10,
            avatar_size: 56.0,
            mouse_invisible: true,
        }
    }
}

/// Smooth damped-spring state for organic fluid capsule morphing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapsuleSpring {
    pub width: f32,
    pub vw: f32,
    pub target_width: f32,
    pub height: f32,
    pub vh: f32,
    pub target_height: f32,
    pub radius: f32,
    pub vr: f32,
    pub target_radius: f32,
    pub opacity: f32,
    pub vop: f32,
    pub target_opacity: f32,
}

impl CapsuleSpring {
    pub fn idle_for(appearance: &GlassAppearanceSettings) -> Self {
        let side = appearance.avatar_size + AVATAR_INSET * 2.0;
        let r = side * 0.5;
        Self {
            width: side,
            vw: 0.0,
            target_width: side,
            height: side,
            vh: 0.0,
            target_height: side,
            radius: r,
            vr: 0.0,
            target_radius: r,
            opacity: appearance.idle_opacity,
            vop: 0.0,
            target_opacity: appearance.idle_opacity,
        }
    }

    /// Advances the spring physics by `dt_secs` (clamped to `[0.004, 0.032]` for numerical stability).
    pub fn step(&mut self, dt_secs: f32) {
        let dt = dt_secs.clamp(0.004, 0.032);
        let k = 195.0f32;
        let d = 25.0f32;

        let aw = (self.target_width - self.width) * k - self.vw * d;
        self.vw += aw * dt;
        self.width = (self.width + self.vw * dt).max(40.0);

        let ah = (self.target_height - self.height) * k - self.vh * d;
        self.vh += ah * dt;
        self.height = (self.height + self.vh * dt).max(40.0);

        let ar = (self.target_radius - self.radius) * k - self.vr * d;
        self.vr += ar * dt;
        self.radius = (self.radius + self.vr * dt).max(18.0);

        let aop = (self.target_opacity - self.opacity) * 140.0 - self.vop * 22.0;
        self.vop += aop * dt;
        self.opacity = (self.opacity + self.vop * dt).clamp(0.14, 1.0);
    }

    pub fn is_settling(&self) -> bool {
        (self.target_width - self.width).abs() > 0.5
            || (self.target_height - self.height).abs() > 0.5
            || (self.target_opacity - self.opacity).abs() > 0.005
    }
}

/// Pending recognized text awaiting confirmation when confirm-before-send is enabled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingVoiceConfirm {
    pub text: String,
    pub unsure: bool,
}

/// Locks recipient character and message ID while holding the UI lock, passed to the host with the user's retry text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DesktopMessage {
    pub recipient: String,
    pub text: String,
    pub msg_id: String,
}

#[derive(Debug, Clone)]
pub struct FailedMessage {
    pub message: DesktopMessage,
    pub notice: UiKey,
}

/// Speaker role inside the ephemeral desktop Recent Dialogue Light-Recap ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecapSpeaker {
    User,
    Companion,
}

/// Single turn stored inside the bounded Recent Dialogue Light-Recap ring (last 6 turns).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecapTurn {
    pub speaker: RecapSpeaker,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<i64>,
}

/// Transition emitted by desktop Light-Recap open/close/toggle controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecapAction {
    Opened,
    Closed,
    Toggled(bool),
}

/// Actions emitted from Spotlight interactions to the host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpotlightAction {
    SubmitText(String),
    InterruptSpeaking,
    ConfirmVoice(Option<String>),
    CancelVoice,
    CloseRequested,
    OpenSettingsRequested,
}

/// Clamps a capsule top-left position `pos` of logical `size` strictly inside the nearest
/// active monitor work area in `monitors` (which already excludes the OS taskbar/dock).
///
/// Guarantees the borderless living core never drifts off-screen or hides behind the taskbar
/// after DPI changes, monitor disconnects, or fullscreen-game resolution transitions.
pub fn clamp_capsule_to_work_area(
    pos: Point2,
    size: Size2,
    monitors: &[Rect2],
) -> Point2 {
    let w = if size.w.is_finite() { size.w.max(0.0) } else { 0.0 };
    let h = if size.h.is_finite() { size.h.max(0.0) } else { 0.0 };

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
        let sx = if pos.x.is_finite() { pos.x } else { 0.0 };
        let sy = if pos.y.is_finite() { pos.y } else { 0.0 };
        return Point2::new(sx, sy);
    }

    if !pos.x.is_finite() || !pos.y.is_finite() {
        let m = valid[0];
        let max_x = (m.x + m.w - w).max(m.x);
        let max_y = (m.y + m.h - h).max(m.y);
        return Point2::new(
            (m.x + 112.0).clamp(m.x, max_x),
            (m.y + 112.0).clamp(m.y, max_y),
        );
    }

    let cx = pos.x + w * 0.5;
    let cy = pos.y + h * 0.5;
    let cap_right = pos.x + w;
    let cap_bottom = pos.y + h;

    let mut best = valid[0];
    let mut best_dist_sq = f32::INFINITY;
    let mut best_overlap = -1.0f32;

    for m in valid {
        let m_right = m.x + m.w;
        let m_bottom = m.y + m.h;

        let dx = if cx < m.x {
            m.x - cx
        } else if cx > m_right {
            cx - m_right
        } else {
            0.0
        };
        let dy = if cy < m.y {
            m.y - cy
        } else if cy > m_bottom {
            cy - m_bottom
        } else {
            0.0
        };
        let dist_sq = dx * dx + dy * dy;

        let ov_w = (cap_right.min(m_right) - pos.x.max(m.x)).max(0.0);
        let ov_h = (cap_bottom.min(m_bottom) - pos.y.max(m.y)).max(0.0);
        let overlap = ov_w * ov_h;

        let is_better = if (dist_sq - best_dist_sq).abs() > 1e-3 {
            dist_sq < best_dist_sq
        } else {
            overlap > best_overlap
        };

        if is_better {
            best = m;
            best_dist_sq = dist_sq;
            best_overlap = overlap;
        }
    }

    let max_x = (best.x + best.w - w).max(best.x);
    let max_y = (best.y + best.h - h).max(best.y);
    Point2::new(pos.x.clamp(best.x, max_x), pos.y.clamp(best.y, max_y))
}

/// Rescales a logical capsule anchor across a DPI scale-factor transition and clamps it cleanly
/// inside the nearest active monitor work area.
pub fn rescale_capsule_for_dpi(
    pos: Point2,
    old_scale: f32,
    new_scale: f32,
    size: Size2,
    monitors: &[Rect2],
) -> Point2 {
    let ratio = if old_scale.is_finite()
        && new_scale.is_finite()
        && old_scale > 0.0
        && new_scale > 0.0
    {
        old_scale / new_scale
    } else {
        1.0
    };
    let scaled = Point2::new(pos.x * ratio, pos.y * ratio);
    clamp_capsule_to_work_area(scaled, size, monitors)
}

/// Computes the outer native window bounds for the floating capsule window from the stationary
/// docked core `anchor_pos` (screen-space top-left of the idle core itself).
///
/// Automatically flips expansion inward when docked near the right or bottom half of the monitor
/// while keeping the visible core anchored with 0.0 px displacement.
pub fn compute_capsule_window_bounds(
    anchor_pos: Point2,
    capsule_w: f32,
    capsule_h: f32,
    monitor_bounds: Option<Rect2>,
) -> Rect2 {
    let idle = capsule_w.min(capsule_h).clamp(54.0, 98.0);
    let layout = compute_capsule_layout(
        anchor_pos,
        CapsuleLayoutRequest {
            idle_core_side: idle,
            capsule_w,
            capsule_h,
            expanded: capsule_w > idle + 1.0 || capsule_h > idle + 1.0,
        },
        monitor_bounds,
    );
    layout.window_rect
}

/// Headless Spotlight state (100% deterministic unit tests without a GUI).
#[derive(Debug, Clone)]
pub struct SpotlightState {
    pub visible: bool,
    pub pinned: bool,
    /// Typing input box is hidden by default; shown ONLY via global hotkey or Tray/click.
    pub typing_open: bool,
    /// Temporary reposition unlock mode triggered from System Tray or Settings so the user
    /// can drag her borderless core to a preferred corner even when mouse-invisible is ON.
    pub reposition_mode: bool,
    /// Ephemeral Recent Dialogue Light-Recap overlay visibility (false by default: zero permanent chrome).
    pub recap_open: bool,
    /// Last user interaction timestamp while `recap_open` is active (for inactivity auto-close).
    pub recap_last_activity: Option<Instant>,
    /// Bounded ring buffer of the last 6 dialogue turns for zero-chrome light-recap viewing.
    pub recent_turns: VecDeque<RecapTurn>,
    pub typing_last_activity: Option<Instant>,
    pub input_text: String,
    pub last_user_text: String,
    pub latest_msg_id: String,
    pub failed_send: Option<FailedMessage>,
    pub her_reply: String,
    pub her_inner_thought: String,
    pub her_interpretation: String,
    pub her_next_seed: String,
    pub show_inner_thought: bool,
    pub is_speaking: bool,
    pub audio_playing: bool,
    pub is_listening: bool,
    pub subtitle_hold_until: Option<Instant>,
    pub latest_turn_id: i64,
    pub(crate) audio_done: bool,
    pub(crate) cancelled: bool,
    pub(crate) showing_follow_beat: bool,
    pub voice_partial: String,
    pub pending_voice: Option<PendingVoiceConfirm>,
    pub capture_excluded: bool,
    pub focus_input_next_frame: bool,
    pub last_viewport_width: f32,
    pub last_viewport_height: f32,
    /// Top-left anchor coordinate invariant: expanding the capsule grows strictly right & down.
    pub anchor_pos: Point2,
    pub hovered: bool,
    pub appearance: GlassAppearanceSettings,
    pub spring: CapsuleSpring,
    last_spring_tick: Option<Instant>,
}

impl Default for SpotlightState {
    fn default() -> Self {
        let appearance = GlassAppearanceSettings::default();
        let spring = CapsuleSpring::idle_for(&appearance);
        Self {
            visible: true,
            pinned: false,
            typing_open: false,
            reposition_mode: false,
            recap_open: false,
            recap_last_activity: None,
            recent_turns: VecDeque::with_capacity(RECAP_MAX_TURNS),
            typing_last_activity: None,
            input_text: String::new(),
            last_user_text: String::new(),
            latest_msg_id: String::new(),
            failed_send: None,
            her_reply: String::new(),
            her_inner_thought: String::new(),
            her_interpretation: String::new(),
            her_next_seed: String::new(),
            show_inner_thought: true,
            is_speaking: false,
            audio_playing: false,
            is_listening: false,
            subtitle_hold_until: None,
            latest_turn_id: 0,
            audio_done: false,
            cancelled: false,
            showing_follow_beat: false,
            voice_partial: String::new(),
            pending_voice: None,
            capture_excluded: false,
            focus_input_next_frame: false,
            last_viewport_width: spring.width,
            last_viewport_height: spring.height,
            anchor_pos: Point2::new(112.0, 112.0),
            hovered: false,
            appearance,
            spring,
            last_spring_tick: None,
        }
    }
}

/// Subtitle display switches controlling desktop spotlight expansion and layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubtitleVisibility {
    pub reply: bool,
    pub voice: bool,
}

impl SubtitleVisibility {
    pub const ALL: Self = Self {
        reply: true,
        voice: true,
    };
    pub const NONE: Self = Self {
        reply: false,
        voice: false,
    };
}

/// Delivery phase and expected audio behavior for a companion reply update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplyDelivery {
    pub is_final: bool,
    pub expect_audio: bool,
}

impl SpotlightState {
    /// Effective OS-level click-through state for the floating companion window.
    ///
    /// Truth table:
    /// `effective_click_through = mouse_invisible && !typing_open && !reposition_mode && !recap_open && pending_voice.is_none()`
    /// True by default; temporarily yields to input when typing is summoned, during explicit
    /// reposition mode, while browsing the ephemeral light-recap, or while confirming recognized
    /// voice input, then automatically re-engages.
    pub fn effective_click_through(&self) -> bool {
        self.appearance.mouse_invisible
            && !self.typing_open
            && !self.reposition_mode
            && !self.recap_open
            && self.pending_voice.is_none()
    }

    /// Returns the stationary idle circular core bounding box size (`idle_side x idle_side`).
    pub fn idle_core_size(&self) -> Size2 {
        let side = self.appearance.avatar_size.clamp(40.0, 84.0) + AVATAR_INSET * 2.0;
        Size2::new(side, side)
    }

    /// Clamps `self.anchor_pos` strictly inside the nearest active monitor work area using ONLY
    /// the stationary idle core size so transient expansion or right-click menus NEVER shove or
    /// overwrite the user's docked corner coordinates.
    pub fn clamp_anchor_to_monitors(&mut self, monitors: &[Rect2]) -> Point2 {
        let size = self.idle_core_size();
        self.anchor_pos = clamp_capsule_to_work_area(self.anchor_pos, size, monitors);
        self.anchor_pos
    }

    /// Records a dialogue turn into the bounded `recent_turns` ring (max `RECAP_MAX_TURNS` = 6).
    /// Streaming updates with the same `(speaker, Some(turn_id))` update the tail entry in place.
    pub fn push_recap_turn(&mut self, speaker: RecapSpeaker, text: &str, turn_id: Option<i64>) {
        let clean = text.trim();
        if clean.is_empty() {
            return;
        }
        if let Some(tid) = turn_id {
            if let Some(last) = self.recent_turns.back_mut() {
                if last.speaker == speaker && last.turn_id == Some(tid) {
                    last.text.clear();
                    last.text.push_str(clean);
                    return;
                }
            }
        }
        if self.recent_turns.len() >= RECAP_MAX_TURNS {
            self.recent_turns.pop_front();
        }
        self.recent_turns.push_back(RecapTurn {
            speaker,
            text: clean.to_string(),
            turn_id,
        });
    }

    /// Opens the ephemeral Recent Dialogue Light-Recap overlay and starts its inactivity timer.
    pub fn open_recap(&mut self, now: Instant) -> RecapAction {
        self.visible = true;
        self.recap_open = true;
        self.recap_last_activity = Some(now);
        RecapAction::Opened
    }

    /// Closes the ephemeral Recent Dialogue Light-Recap overlay cleanly.
    pub fn close_recap(&mut self) -> RecapAction {
        self.recap_open = false;
        self.recap_last_activity = None;
        RecapAction::Closed
    }

    /// Toggles the ephemeral Recent Dialogue Light-Recap overlay.
    pub fn toggle_recap(&mut self, now: Instant) -> RecapAction {
        if self.recap_open {
            self.close_recap();
            RecapAction::Toggled(false)
        } else {
            self.open_recap(now);
            RecapAction::Toggled(true)
        }
    }

    /// Refreshes the light-recap inactivity countdown (e.g. while the user scrolls recent turns).
    pub fn touch_recap_activity(&mut self, now: Instant) {
        if self.recap_open {
            self.recap_last_activity = Some(now);
        }
    }

    /// Auto-closes transient light-recap state when the floating capsule loses window focus.
    pub fn on_window_blur(&mut self) {
        if self.recap_open {
            self.close_recap();
        }
    }

    /// Dismisses transient capsule overlays on Escape (`recap_open`, `reposition_mode`, `typing_open`).
    /// Returns `true` if any overlay was dismissed.
    pub fn on_escape(&mut self) -> bool {
        if self.recap_open {
            self.close_recap();
            return true;
        }
        if self.reposition_mode {
            self.set_reposition_mode(false);
            return true;
        }
        if self.typing_open {
            self.close_typing();
            return true;
        }
        false
    }

    /// Toggles temporary reposition mode so the user can drag her core even while ghost mode is on.
    pub fn set_reposition_mode(&mut self, active: bool) {
        self.reposition_mode = active;
        if active {
            self.visible = true;
            self.close_typing();
            self.close_recap();
        }
    }

    /// Returns true whenever any body content (typing box, reposition hint, light-recap,
    /// voice confirm, recognized speech, streaming reply, or visible inner thought) requires
    /// expanding past the core.
    pub fn is_expanded(&self, subtitles: SubtitleVisibility) -> bool {
        self.typing_open
            || self.reposition_mode
            || self.recap_open
            || self.pending_voice.is_some()
            || self.failed_send.is_some()
            || self.is_listening
            || self.is_speaking
            || self.audio_playing
            || (subtitles.voice && !self.voice_partial.is_empty())
            || (subtitles.reply && !self.her_reply.is_empty())
            || (self.show_inner_thought && !self.her_inner_thought.is_empty())
    }

    /// Computes target capsule dimensions `(width, height, radius, opacity)` for the current content.
    /// The top-left anchor (`self.anchor_pos`) is NEVER modified during expansion, ensuring 0.0px
    /// horizontal shift when opening the typing box or streaming text.
    pub fn compute_target_geometry(
        &self,
        subtitles: SubtitleVisibility,
    ) -> (f32, f32, f32, f32) {
        let av = self.appearance.avatar_size.clamp(40.0, 84.0);
        let idle_side = av + AVATAR_INSET * 2.0;

        if !self.is_expanded(subtitles) {
            let op = if self.hovered {
                self.appearance.idle_opacity.max(0.88)
            } else {
                self.appearance.idle_opacity
            };
            return (idle_side, idle_side, idle_side * 0.5, op);
        }

        let show_his = subtitles.voice && !self.voice_partial.is_empty();
        let show_thought = self.show_inner_thought && !self.her_inner_thought.is_empty();
        let show_her = subtitles.reply && !self.her_reply.is_empty();

        let longest_chars = [
            if show_his { self.voice_partial.chars().count() + 6 } else { 0 },
            if show_thought { self.her_inner_thought.chars().count() + 4 } else { 0 },
            if show_her { self.her_reply.chars().count() } else { 0 },
        ]
        .into_iter()
        .max()
        .unwrap_or(0);

        let min_body_w = if self.typing_open || self.pending_voice.is_some() || self.recap_open {
            310.0f32
        } else {
            196.0f32
        };
        let char_px = 14.5f32;
        let desired_body_w = ((longest_chars as f32) * char_px + 28.0).max(min_body_w);
        let max_body_w = (CAPSULE_MAX_WIDTH - av - AVATAR_INSET * 2.0 - 16.0).max(200.0);
        let body_w = desired_body_w.min(max_body_w);
        let target_w =
            (av + AVATAR_INSET * 2.0 + 12.0 + body_w).clamp(av + 216.0, CAPSULE_MAX_WIDTH);

        let chars_per_line = ((body_w / 14.5).floor() as usize).max(12);
        let lines_for = |s: &str| -> usize {
            let c = s.chars().count();
            if c == 0 {
                0
            } else {
                (c + chars_per_line - 1) / chars_per_line
            }
        };

        let mut body_h = 22.0f32;
        if show_his {
            body_h += (lines_for(&self.voice_partial) as f32) * 19.0 + 6.0;
        }
        if show_thought {
            body_h += (lines_for(&self.her_inner_thought) as f32) * 18.0 + 10.0;
        }
        if show_her {
            body_h += (lines_for(&self.her_reply) as f32) * 23.0 + 6.0;
        }
        if self.recap_open {
            let recap_rows = self.recent_turns.len().clamp(1, RECAP_MAX_TURNS) as f32;
            body_h += (recap_rows * 30.0 + 18.0).min(176.0);
        }
        if self.failed_send.is_some() {
            body_h += 28.0;
        }
        if self.pending_voice.is_some() {
            body_h += 60.0;
        } else if self.typing_open {
            body_h += 44.0;
        } else if self.reposition_mode {
            body_h += 40.0;
        }

        let max_h = if self.recap_open { 440.0 } else { 380.0 };
        let target_h = (body_h + AVATAR_INSET * 2.0 + 8.0).clamp(idle_side, max_h);
        let target_r = if target_h <= idle_side + 16.0 {
            target_h * 0.5
        } else {
            24.0
        };
        (target_w, target_h, target_r, self.appearance.active_opacity)
    }

    /// Computes the world-space capsule rect anchored at `self.anchor_pos` (top-left invariant!).
    pub fn capsule_rect(&self) -> Rect2 {
        Rect2::new(
            self.anchor_pos.x,
            self.anchor_pos.y,
            self.spring.width,
            self.spring.height,
        )
    }

    /// Computes the world-space circular avatar rect inside the capsule.
    /// Because `anchor_pos` and `AVATAR_INSET` are invariant across idle and expanded states,
    /// the avatar stays locked at the exact same pixel coordinate with 0.0px shift.
    pub fn avatar_rect(&self) -> Rect2 {
        let av = self.appearance.avatar_size.clamp(40.0, 84.0);
        Rect2::new(
            self.anchor_pos.x + AVATAR_INSET,
            self.anchor_pos.y + AVATAR_INSET,
            av,
            av,
        )
    }

    /// Updates spring targets and steps spring interpolation by elapsed time.
    pub fn step_animation(&mut self, subtitles: SubtitleVisibility, now: Instant) {
        let (tw, th, tr, top) = self.compute_target_geometry(subtitles);
        self.spring.target_width = tw;
        self.spring.target_height = th;
        self.spring.target_radius = tr;
        self.spring.target_opacity = top;

        let dt = self
            .last_spring_tick
            .map(|prev| now.saturating_duration_since(prev).as_secs_f32())
            .unwrap_or(0.016);
        self.last_spring_tick = Some(now);
        self.spring.step(dt);
    }

    /// Opens the typing box explicitly (triggered ONLY by global typing hotkey or clicking the avatar/strip).
    /// Auto-focuses the input immediately without shifting `self.anchor_pos`.
    pub fn open_typing(&mut self, now: Instant) {
        self.visible = true;
        self.typing_open = true;
        self.focus_input_next_frame = true;
        self.typing_last_activity = Some(now);
        self.subtitle_hold_until = None;
    }

    /// Closes the typing input box cleanly.
    pub fn close_typing(&mut self) {
        self.typing_open = false;
        self.focus_input_next_frame = false;
        self.typing_last_activity = None;
    }

    /// Collapses the floating strip cleanly back into her idle circular avatar.
    pub fn collapse_to_avatar(&mut self) {
        self.close_typing();
        self.close_recap();
        self.her_reply.clear();
        self.her_inner_thought.clear();
        self.voice_partial.clear();
        self.pending_voice = None;
        self.is_listening = false;
        self.is_speaking = false;
        self.audio_playing = false;
        self.subtitle_hold_until = None;
    }

    pub fn show(&mut self, focus_input: bool) {
        self.visible = true;
        if focus_input {
            self.typing_open = true;
            self.focus_input_next_frame = true;
            self.typing_last_activity = Some(Instant::now());
        }
    }

    pub fn hide(&mut self) {
        self.close_typing();
        self.close_recap();
        if !self.pinned {
            self.visible = false;
        }
        self.subtitle_hold_until = None;
    }

    pub fn toggle(&mut self) {
        if self.visible && self.typing_open && !self.pinned {
            self.hide();
        } else {
            self.show(true);
        }
    }

    /// Thought and subtitle may arrive in either order; clear the previous turn only on the first arrival.
    pub fn accept_turn(&mut self, turn_id: i64) -> bool {
        if turn_id < self.latest_turn_id {
            return false;
        }
        if turn_id > self.latest_turn_id {
            if self.latest_turn_id > 0 {
                self.is_speaking = false;
                self.audio_playing = false;
            }
            self.latest_turn_id = turn_id;
            self.cancelled = false;
            self.audio_done = false;
            self.showing_follow_beat = false;
            self.her_reply.clear();
            self.her_inner_thought.clear();
            self.her_interpretation.clear();
            self.her_next_seed.clear();
        }
        !self.cancelled
    }

    pub fn reset_for_character(&mut self) {
        *self = Self {
            latest_turn_id: wife_mind::brain::next_turn_id(),
            pinned: self.pinned,
            visible: true,
            show_inner_thought: self.show_inner_thought,
            capture_excluded: self.capture_excluded,
            anchor_pos: self.anchor_pos,
            appearance: self.appearance,
            spring: CapsuleSpring::idle_for(&self.appearance),
            ..Self::default()
        };
    }

    /// Reply update entry point with explicit voice mode and clock.
    /// Typing input remains hidden during voice replies.
    pub fn update_reply_with_voice_mode(
        &mut self,
        turn_id: i64,
        text: &str,
        delivery: ReplyDelivery,
        now: Instant,
    ) {
        let trimmed = text.trim();
        if !self.accept_turn(turn_id) || trimmed.is_empty() {
            return;
        }
        self.her_reply = trimmed.to_string();
        self.push_recap_turn(RecapSpeaker::Companion, trimmed, Some(turn_id));
        self.is_listening = false;
        self.visible = true;

        let hold = self.subtitle_hold_duration();
        if self.audio_done || (delivery.is_final && !delivery.expect_audio) {
            self.is_speaking = false;
            self.audio_playing = false;
            self.subtitle_hold_until = hold.map(|d| now + d);
        } else if !delivery.is_final {
            self.is_speaking = true;
            self.subtitle_hold_until = None;
        } else {
            self.is_speaking = self.audio_playing;
            self.subtitle_hold_until = None;
        }
    }

    fn subtitle_hold_duration(&self) -> Option<Duration> {
        if self.appearance.collapse_delay_secs == 0 {
            None
        } else {
            Some(SUBTITLE_HOLD_AFTER_AUDIO)
        }
    }

    /// Synchronizes the underlying audio player's `Topic::AiSpeaking` state.
    pub fn set_audio_speaking(&mut self, speaking: bool, now: Instant) {
        let was_playing = self.audio_playing;
        self.audio_playing = speaking;
        if speaking {
            self.is_speaking = true;
            self.subtitle_hold_until = None;
        } else if was_playing {
            self.is_speaking = false;
            if !self.her_reply.is_empty() {
                self.subtitle_hold_until = self.subtitle_hold_duration().map(|d| now + d);
            }
        }
    }

    /// Called when audio playback finishes (`Topic::ReplyAudioDone`): retains desktop subtitles briefly before collapsing to avatar.
    pub fn on_reply_audio_done(&mut self, turn_id: i64, now: Instant) {
        if !self.accept_turn(turn_id) || self.audio_done {
            return;
        }
        self.audio_done = true;
        self.audio_playing = false;
        self.is_speaking = false;
        if !self.her_reply.is_empty() {
            self.visible = true;
            self.subtitle_hold_until = self.subtitle_hold_duration().map(|d| now + d);
        }
    }

    /// Advances subtitle retention and light-recap inactivity countdowns.
    ///
    /// Never auto-collapses while `typing_open` is active: the WebView typing bar owns
    /// focus/IME-aware blur collapse so active typing or IME composition is never interrupted.
    pub fn tick(&mut self, now: Instant) -> Option<Duration> {
        // Auto-close ephemeral light-recap after inactivity.
        let mut recap_remaining: Option<Duration> = None;
        if self.recap_open {
            if let Some(last) = self.recap_last_activity {
                let deadline = last + RECAP_IDLE_TIMEOUT;
                if now >= deadline {
                    self.close_recap();
                } else {
                    recap_remaining = Some(deadline.saturating_duration_since(now));
                }
            }
        }

        // Never auto-collapse subtitles or the capsule while typing_open is active.
        let subtitle_remaining = if self.typing_open {
            None
        } else if let Some(deadline) = self.subtitle_hold_until {
            if now < deadline {
                Some(deadline.saturating_duration_since(now))
            } else {
                self.subtitle_hold_until = None;
                self.her_reply.clear();
                self.her_inner_thought.clear();
                self.voice_partial.clear();
                self.is_listening = false;
                None
            }
        } else {
            None
        };

        match (subtitle_remaining, recap_remaining) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    pub fn cancel_reply(&mut self, turn_id: i64) {
        if self.accept_turn(turn_id) {
            self.cancelled = true;
            self.is_speaking = false;
            self.audio_playing = false;
            self.subtitle_hold_until = self.subtitle_hold_duration().map(|d| Instant::now() + d);
        }
    }

    pub fn set_voice_partial(&mut self, text: &str) {
        self.voice_partial = text.trim().to_string();
        if !self.voice_partial.is_empty() {
            self.is_listening = true;
            self.visible = true;
        }
    }

    /// Shows the editable confirmation bar when confirm-before-send is triggered.
    pub fn set_voice_pending(&mut self, text: &str, unsure: bool) {
        let clean = text.trim();
        if clean.is_empty() {
            return;
        }
        self.pending_voice = Some(PendingVoiceConfirm {
            text: clean.to_string(),
            unsure,
        });
        self.is_listening = false;
        self.visible = true;
        self.focus_input_next_frame = true;
    }

    pub fn confirm_pending_voice(&mut self) -> Option<SpotlightAction> {
        let pending = self.pending_voice.take()?;
        let clean = pending.text.trim().to_string();
        if clean.is_empty() {
            Some(SpotlightAction::CancelVoice)
        } else {
            self.last_user_text = clean.clone();
            self.push_recap_turn(RecapSpeaker::User, &clean, None);
            Some(SpotlightAction::ConfirmVoice(Some(clean)))
        }
    }

    pub fn cancel_pending_voice(&mut self) -> Option<SpotlightAction> {
        self.pending_voice.take()?;
        Some(SpotlightAction::CancelVoice)
    }

    /// Submits current typed text and cleanly auto-hides the typing input box.
    pub fn submit_current_input(&mut self) -> Option<SpotlightAction> {
        let clean = self.input_text.trim().to_string();
        if clean.is_empty() {
            return None;
        }
        self.input_text.clear();
        self.last_user_text = clean.clone();
        self.push_recap_turn(RecapSpeaker::User, &clean, None);
        self.close_typing();
        Some(SpotlightAction::SubmitText(clean))
    }

    pub(crate) fn prepare_message(&mut self, recipient: &str, text: String) -> DesktopMessage {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let retry = self
            .failed_send
            .take()
            .map(|f| f.message)
            .filter(|m| m.recipient == recipient && m.text == text);
        let message = retry.unwrap_or_else(|| DesktopMessage {
            recipient: recipient.to_owned(),
            text,
            msg_id: format!(
                "desktop-{}-{}-{}",
                std::process::id(),
                chrono::Utc::now().timestamp_micros(),
                SEQ.fetch_add(1, Ordering::Relaxed),
            ),
        });
        self.latest_msg_id.clone_from(&message.msg_id);
        message
    }

    pub(crate) fn send_failed(&mut self, message: DesktopMessage, notice: UiKey) {
        if self.input_text.is_empty() {
            self.input_text.clone_from(&message.text);
        }
        self.failed_send = Some(FailedMessage { message, notice });
        self.open_typing(Instant::now());
    }

    /// Enables capture exclusion (`WDA_EXCLUDEFROMCAPTURE`) on the native window handle.
    pub fn apply_capture_exclusion(&mut self, hwnd: isize) -> bool {
        if self.capture_excluded {
            return true;
        }
        if exclude_window_from_capture(hwnd) {
            self.capture_excluded = true;
            true
        } else {
            false
        }
    }

    /// Returns liquid-glass fill and specular rim colors for the floating strip.
    pub fn liquid_glass_colors(
        palette: &WifePalette,
        active: bool,
        presence_opacity: f32,
    ) -> (RgbaColor, RgbaColor) {
        (
            palette.liquid_glass_fill(active, presence_opacity),
            palette.liquid_glass_rim(active, presence_opacity),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fx(key: &str) -> &'static str {
        static FX: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
        let val = FX.get_or_init(|| {
            serde_json::from_str(include_str!("../tests/fixtures/spotlight.json"))
                .expect("valid spotlight fixture json")
        });
        val[key].as_str().expect(key)
    }

    #[test]
    fn typing_box_hidden_by_default_and_expansion_has_zero_horizontal_shift() {
        let mut sp = SpotlightState::default();
        sp.anchor_pos = Point2::new(140.0, 120.0);
        let t0 = Instant::now();
        let monitor = Some(Rect2::new(0.0, 0.0, 1920.0, 1080.0));

        // 1. Default state: typing box hidden, idle circular avatar geometry
        assert!(sp.visible, "zero-UI floating avatar should be visible on normal startup");
        assert!(!sp.typing_open);
        assert!(!sp.is_expanded(SubtitleVisibility::ALL));
        let idle_capsule = sp.capsule_rect();
        let idle_avatar = sp.avatar_rect();
        let idle_window =
            compute_capsule_window_bounds(sp.anchor_pos, idle_capsule.w, idle_capsule.h, monitor);
        assert_eq!(idle_capsule.x, 140.0);
        assert_eq!(idle_capsule.y, 120.0);
        assert_eq!(idle_capsule.width(), idle_capsule.height());
        assert_eq!(
            (idle_avatar.x, idle_avatar.y),
            (140.0 + AVATAR_INSET, 120.0 + AVATAR_INSET)
        );

        // 2. Summon typing box via hotkey/click -> must expand strictly rightward & downward
        //    with ZERO (0.0 px) horizontal or vertical shift on window origin, capsule, AND avatar center!
        sp.open_typing(t0);
        assert!(sp.typing_open);
        assert!(sp.focus_input_next_frame);
        for step in 1..=30 {
            sp.step_animation(
                SubtitleVisibility::ALL,
                t0 + Duration::from_millis(step * 16),
            );
            let cap = sp.capsule_rect();
            let av = sp.avatar_rect();
            let win = compute_capsule_window_bounds(sp.anchor_pos, cap.w, cap.h, monitor);
            assert_eq!(
                win.x, idle_window.x,
                "native window outer_x shifted horizontally on frame {step}"
            );
            assert_eq!(
                win.y, idle_window.y,
                "native window outer_y shifted vertically on frame {step}"
            );
            assert_eq!(
                cap.min_x(),
                idle_capsule.min_x(),
                "capsule left edge shifted horizontally on frame {step}"
            );
            assert_eq!(
                cap.min_y(),
                idle_capsule.min_y(),
                "capsule top edge shifted vertically on frame {step}"
            );
            assert_eq!(
                av.center(),
                idle_avatar.center(),
                "avatar center jumped on frame {step}"
            );
        }
        assert!(sp.capsule_rect().width() > idle_capsule.width() + 150.0);

        // 3. Submitting text cleanly auto-hides the typing box
        sp.input_text = "hello".into();
        let act = sp.submit_current_input();
        assert_eq!(act, Some(SpotlightAction::SubmitText("hello".into())));
        assert!(!sp.typing_open);

        // 4. tick() never auto-collapses typing_open even past TYPING_IDLE_TIMEOUT / collapse_delay_secs
        sp.open_typing(t0);
        assert!(sp.typing_open);
        sp.tick(t0 + TYPING_IDLE_TIMEOUT + Duration::from_secs(30));
        assert!(
            sp.typing_open,
            "tick() must never auto-collapse while typing_open is active"
        );
        sp.close_typing();
        assert!(!sp.typing_open);
    }

    #[test]
    fn tick_never_auto_collapses_while_typing_open_even_after_collapse_delay() {
        let mut sp = SpotlightState::default();
        sp.appearance.collapse_delay_secs = 2;
        let t0 = Instant::now();

        sp.open_typing(t0);
        sp.update_reply_with_voice_mode(
            42,
            "hello",
            ReplyDelivery {
                is_final: true,
                expect_audio: false,
            },
            t0,
        );
        assert!(sp.typing_open);
        assert!(sp.subtitle_hold_until.is_some());

        let later = t0 + Duration::from_secs(60);
        assert_eq!(sp.tick(later), None);
        assert!(sp.typing_open);
        assert!(sp.is_expanded(SubtitleVisibility::ALL));
        assert!(!sp.her_reply.is_empty());

        // Closing typing explicitly allows normal subtitle expiry on subsequent ticks
        sp.close_typing();
        assert_eq!(sp.tick(later), None);
        assert!(sp.her_reply.is_empty());
        assert!(!sp.is_expanded(SubtitleVisibility::ALL));
    }

    #[test]
    fn test_spotlight_streaming_and_voice_confirm_flow() {
        let mut sp = SpotlightState::default();
        let t0 = Instant::now();
        sp.update_reply_with_voice_mode(
            2,
            fx("reply_half"),
            ReplyDelivery {
                is_final: false,
                expect_audio: true,
            },
            t0,
        );
        assert!(sp.visible);
        assert!(sp.is_speaking);
        assert!(!sp.typing_open, "voice reply must NOT open typing box");
        assert_eq!(sp.her_reply, fx("reply_half"));

        // Stale turn id is ignored
        sp.update_reply_with_voice_mode(
            1,
            fx("reply_stale"),
            ReplyDelivery {
                is_final: true,
                expect_audio: true,
            },
            t0,
        );
        assert_eq!(sp.her_reply, fx("reply_half"));

        sp.update_reply_with_voice_mode(
            2,
            fx("reply_done"),
            ReplyDelivery {
                is_final: true,
                expect_audio: true,
            },
            t0,
        );
        assert!(!sp.is_speaking);
        assert_eq!(sp.her_reply, fx("reply_done"));

        // Voice confirmation bar lifecycle
        sp.set_voice_pending(fx("voice_pending_weather"), true);
        assert!(sp.pending_voice.as_ref().unwrap().unsure);
        sp.pending_voice.as_mut().unwrap().text = fx("voice_edited_weather").into();
        assert_eq!(
            sp.confirm_pending_voice(),
            Some(SpotlightAction::ConfirmVoice(Some(
                fx("voice_edited_weather").into()
            )))
        );
        assert!(sp.pending_voice.is_none());

        sp.set_voice_pending(fx("voice_accidental"), false);
        assert_eq!(sp.cancel_pending_voice(), Some(SpotlightAction::CancelVoice));
        assert!(sp.pending_voice.is_none());

        assert!(!sp.apply_capture_exclusion(0));
        assert!(!sp.capture_excluded);
    }

    #[test]
    fn test_spotlight_liquid_glass_contrast_hierarchy() {
        for pal in [WifePalette::light(), WifePalette::dark()] {
            let (idle_bg, idle_rim) = SpotlightState::liquid_glass_colors(&pal, false, 0.46);
            let (active_bg, active_rim) = SpotlightState::liquid_glass_colors(&pal, true, 0.94);
            let her_fg = pal.her_text_color(1.0);
            assert!(idle_bg.a() < active_bg.a());
            assert!(idle_rim.a() > 0 && active_rim.a() > idle_rim.a());
            assert!(
                her_fg.a() > active_bg.a(),
                "her spoken words must have higher opacity than glass"
            );
            assert!(her_fg.a() > pal.text_thought.a());
            assert!(her_fg.a() > pal.text_his.a());
        }
    }

    #[test]
    fn test_subtitle_holds_two_seconds_after_audio_done_then_collapses_to_avatar() {
        let mut sp = SpotlightState::default();
        let t0 = Instant::now();
        sp.update_reply_with_voice_mode(
            10,
            fx("reply_done"),
            ReplyDelivery {
                is_final: true,
                expect_audio: true,
            },
            t0,
        );
        assert!(sp.visible);
        assert!(sp.is_expanded(SubtitleVisibility::ALL));
        assert_eq!(sp.subtitle_hold_until, None);
        assert_eq!(sp.tick(t0 + Duration::from_secs(10)), None);
        assert!(sp.is_expanded(SubtitleVisibility::ALL));

        let t_done = t0 + Duration::from_secs(12);
        sp.on_reply_audio_done(10, t_done);
        assert!(sp.subtitle_hold_until.is_some());
        assert!(sp.tick(t_done + Duration::from_secs(1)).is_some());
        assert!(sp.is_expanded(SubtitleVisibility::ALL));

        assert_eq!(
            sp.tick(t_done + SUBTITLE_HOLD_AFTER_AUDIO + Duration::from_millis(5)),
            None
        );
        // Zero-UI floating avatar stays visible on desktop, cleanly collapsed back to idle circle!
        assert!(sp.visible);
        assert!(sp.her_reply.is_empty());
        assert!(!sp.is_expanded(SubtitleVisibility::ALL));
    }

    #[test]
    fn mouse_invisible_defaults_true_and_effective_click_through_truth_table() {
        let mut sp = SpotlightState::default();
        let t0 = Instant::now();

        // 1. Default ON: mouse_invisible == true and effective click-through == true
        assert!(sp.appearance.mouse_invisible);
        assert!(!sp.typing_open);
        assert!(!sp.reposition_mode);
        assert!(sp.effective_click_through());

        // 2. Voice speaking / listening stays 100% click-through
        sp.set_voice_partial("hello");
        assert!(sp.effective_click_through());
        sp.update_reply_with_voice_mode(
            1,
            "hi there",
            ReplyDelivery {
                is_final: false,
                expect_audio: true,
            },
            t0,
        );
        assert!(sp.effective_click_through());

        // 3. Summoning typing via global hotkey disables click-through
        sp.open_typing(t0);
        assert!(sp.typing_open);
        assert!(!sp.effective_click_through());

        // 4. Sending message (Enter) hides typing and immediately restores click-through
        sp.input_text = "good evening".into();
        let _ = sp.submit_current_input();
        assert!(!sp.typing_open);
        assert!(sp.effective_click_through());

        // 5. Closing typing via Esc restores click-through
        sp.open_typing(t0);
        assert!(!sp.effective_click_through());
        sp.close_typing();
        assert!(sp.effective_click_through());

        // 6. Reposition mode temporarily disables click-through; locking restores it
        sp.set_reposition_mode(true);
        assert!(sp.reposition_mode);
        assert!(!sp.effective_click_through());
        sp.set_reposition_mode(false);
        assert!(!sp.reposition_mode);
        assert!(sp.effective_click_through());

        // 7. When user turns off mouse_invisible, click-through stays false
        sp.appearance.mouse_invisible = false;
        assert!(!sp.effective_click_through());
        sp.open_typing(t0);
        assert!(!sp.effective_click_through());
        sp.close_typing();
        assert!(!sp.effective_click_through());
    }

    #[test]
    fn test_clamp_capsule_to_work_area_multi_monitor_taskbar_and_disconnect() {
        let primary = Rect2::new(0.0, 0.0, 1920.0, 1040.0); // 40px bottom taskbar excluded
        let right = Rect2::new(1920.0, 0.0, 2560.0, 1400.0);
        let left = Rect2::new(-1920.0, 40.0, 1920.0, 1040.0); // 40px top taskbar excluded
        let cap_size = Size2::new(70.0, 70.0);

        // 1. Inside primary remains unchanged
        let inside = clamp_capsule_to_work_area(Point2::new(200.0, 300.0), cap_size, &[primary, right]);
        assert_eq!(inside, Point2::new(200.0, 300.0));

        // 2. Trying to drift behind bottom taskbar clamps cleanly above taskbar
        let taskbar_clamped =
            clamp_capsule_to_work_area(Point2::new(200.0, 1020.0), cap_size, &[primary]);
        assert_eq!(taskbar_clamped, Point2::new(200.0, 970.0));

        // 3. Negative-coordinate left monitor stays cleanly on left monitor & below top taskbar
        let on_left =
            clamp_capsule_to_work_area(Point2::new(-400.0, 10.0), cap_size, &[primary, left]);
        assert_eq!(on_left, Point2::new(-400.0, 40.0));

        // 4. Right monitor disconnects -> capsule previously at (2600, 500) snaps into primary work area
        let after_disconnect =
            clamp_capsule_to_work_area(Point2::new(2600.0, 500.0), cap_size, &[primary]);
        assert_eq!(after_disconnect, Point2::new(1850.0, 500.0));

        // 5. Fullscreen game shrinks work area to 1280x680 -> capsule stays visible inside work area
        let game_res = Rect2::new(0.0, 0.0, 1280.0, 680.0);
        let during_game =
            clamp_capsule_to_work_area(Point2::new(1800.0, 900.0), cap_size, &[game_res]);
        assert_eq!(during_game, Point2::new(1210.0, 610.0));

        // 6. DPI scale transition (100% -> 150%) rescales & clamps cleanly
        let scaled = rescale_capsule_for_dpi(
            Point2::new(1800.0, 1000.0),
            1.0,
            1.5,
            cap_size,
            &[Rect2::new(0.0, 0.0, 1280.0, 693.0)],
        );
        assert!(scaled.x >= 0.0 && scaled.x + cap_size.w <= 1280.0);
        assert!(scaled.y >= 0.0 && scaled.y + cap_size.h <= 693.0);

        // 7. Non-finite coordinates and empty monitor slices are sanitized safely
        let nan_fixed = clamp_capsule_to_work_area(Point2::new(f32::NAN, f32::INFINITY), cap_size, &[primary]);
        assert!(nan_fixed.x.is_finite() && nan_fixed.y.is_finite());
        assert!(nan_fixed.x >= primary.x && nan_fixed.x + cap_size.w <= primary.x + primary.w);
        assert_eq!(
            clamp_capsule_to_work_area(Point2::new(f32::NAN, 42.0), cap_size, &[]),
            Point2::new(0.0, 42.0)
        );
    }

    #[test]
    fn test_recent_dialogue_light_recap_ring_and_auto_close_transitions() {
        let mut sp = SpotlightState::default();
        let t0 = Instant::now();

        // Zero permanent chrome by default
        assert!(!sp.recap_open);
        assert!(sp.recent_turns.is_empty());
        assert!(sp.effective_click_through());

        // Push 8 turns -> bounded ring strictly keeps the latest 6 turns
        for i in 1..=8 {
            if i % 2 == 1 {
                sp.push_recap_turn(RecapSpeaker::User, &format!("user line {i}"), None);
            } else {
                sp.push_recap_turn(
                    RecapSpeaker::Companion,
                    &format!("companion line {i}"),
                    Some(i as i64),
                );
            }
        }
        assert_eq!(sp.recent_turns.len(), RECAP_MAX_TURNS);
        assert_eq!(sp.recent_turns.front().unwrap().text, "user line 3");
        assert_eq!(sp.recent_turns.back().unwrap().text, "companion line 8");

        // Streaming update for same companion turn_id updates in place without duplicating
        sp.push_recap_turn(RecapSpeaker::Companion, "companion line 8 extended", Some(8));
        assert_eq!(sp.recent_turns.len(), RECAP_MAX_TURNS);
        assert_eq!(
            sp.recent_turns.back().unwrap().text,
            "companion line 8 extended"
        );

        // Toggle open -> expands capsule & temporarily disables click-through
        assert_eq!(sp.toggle_recap(t0), RecapAction::Toggled(true));
        assert!(sp.recap_open);
        assert!(sp.is_expanded(SubtitleVisibility::NONE));
        assert!(!sp.effective_click_through());

        // Scrolling / activity refreshes timeout
        sp.touch_recap_activity(t0 + Duration::from_secs(8));
        assert!(sp.tick(t0 + Duration::from_secs(14)).is_some());
        assert!(sp.recap_open);

        // Inactivity timer auto-closes recap and restores click-through
        assert_eq!(
            sp.tick(t0 + Duration::from_secs(8) + RECAP_IDLE_TIMEOUT + Duration::from_millis(5)),
            None
        );
        assert!(!sp.recap_open);
        assert!(sp.effective_click_through());

        // Escape dismisses open recap cleanly
        assert_eq!(sp.open_recap(t0), RecapAction::Opened);
        assert!(sp.on_escape());
        assert!(!sp.recap_open);
        assert!(sp.effective_click_through());

        // Window blur auto-closes open recap cleanly
        assert_eq!(sp.open_recap(t0), RecapAction::Opened);
        sp.on_window_blur();
        assert!(!sp.recap_open);
        assert!(sp.effective_click_through());

        // Switching character clears previous character's recap turns
        sp.reset_for_character();
        assert!(sp.recent_turns.is_empty());
        assert!(!sp.recap_open);
    }

    #[test]
    fn four_corner_dock_right_click_expand_and_collapse_preserve_anchor_with_zero_shift() {
        let mon = Rect2::new(0.0, 0.0, 1920.0, 1040.0);
        let idle = 70.0f32;
        let margin = CORNER_DOCK_MARGIN; // 4.0 px corner dock margin (within 0..8 px)

        let corners = [
            ("top_left", Point2::new(margin, margin), false, false),
            ("top_right", Point2::new(mon.w - idle - margin, margin), true, false),
            ("bottom_left", Point2::new(margin, mon.h - idle - margin), false, true),
            (
                "bottom_right",
                Point2::new(mon.w - idle - margin, mon.h - idle - margin),
                true,
                true,
            ),
        ];

        for (label, dock, expect_left, expect_up) in corners {
            let mut sp = SpotlightState::default();
            sp.anchor_pos = dock;
            // Clamping even while spring has expanded size must NEVER overwrite stationary corner dock
            sp.spring.width = 468.0;
            sp.spring.height = 360.0;
            let clamped = sp.clamp_anchor_to_monitors(&[mon]);
            assert_eq!(clamped, dock, "{label}: clamp_anchor_to_monitors shifted corner dock");
            assert_eq!(sp.anchor_pos, dock, "{label}: anchor_pos mutated on clamp");

            // 1. Idle collapsed layout
            let idle_layout = compute_capsule_layout(
                sp.anchor_pos,
                CapsuleLayoutRequest {
                    idle_core_side: idle,
                    capsule_w: idle,
                    capsule_h: idle,
                    expanded: false,
                },
                Some(mon),
            );
            assert_eq!(idle_layout.direction.expand_left, expect_left, "{label}: expand_left");
            assert_eq!(idle_layout.direction.expand_up, expect_up, "{label}: expand_up");
            assert_eq!(idle_layout.core_screen, Rect2::new(dock.x, dock.y, idle, idle), "{label}: idle core");

            // 2. Right-click context menu uses dedicated popup window: capsule layout and anchor NEVER mutate
            let menu_sz = Size2::new(220.0, 216.0);
            let pad = CTX_MENU_SHADOW_PAD;
            let popup = compute_ctx_menu_popup_rect(idle_layout.core_screen, menu_sz, pad, Some(mon));
            let ctx = Rect2::new(popup.x + pad, popup.y + pad, popup.w - pad * 2.0, popup.h - pad * 2.0);
            assert!(ctx.x >= mon.x && ctx.x + ctx.w <= mon.x + mon.w, "{label}: ctx x inside monitor");
            assert!(ctx.y >= mon.y && ctx.y + ctx.h <= mon.y + mon.h, "{label}: ctx y inside monitor");
            if expect_left {
                assert!(ctx.x + ctx.w <= dock.x, "{label}: ctx must flip left of core");
            } else {
                assert!(ctx.x >= dock.x + idle, "{label}: ctx must open right of core");
            }
            if expect_up {
                assert!(ctx.y <= dock.y, "{label}: ctx must flip upward");
            } else {
                assert!(ctx.y >= dock.y, "{label}: ctx must open downward");
            }
            assert_eq!(sp.anchor_pos, dock, "{label}: anchor_pos unchanged after ctx open");

            // 3. Expanding (typing / speech / recap) flips inward with 0.0 px core shift and invariant edge insets
            let exp_layout = compute_capsule_layout(
                sp.anchor_pos,
                CapsuleLayoutRequest {
                    idle_core_side: idle,
                    capsule_w: 420.0,
                    capsule_h: 260.0,
                    expanded: true,
                },
                Some(mon),
            );
            assert_eq!(exp_layout.core_screen, idle_layout.core_screen, "{label}: expansion shifted core");
            if expect_left {
                assert!(
                    (exp_layout.core_inset_right() - idle_layout.core_inset_right()).abs() < 0.01,
                    "{label}: core_inset_right must stay invariant during expand_left"
                );
            } else {
                assert!(
                    (exp_layout.core_local.x - idle_layout.core_local.x).abs() < 0.01,
                    "{label}: core_local.x must stay invariant during expand_right"
                );
            }
            if expect_up {
                assert!(
                    (exp_layout.core_inset_bottom() - idle_layout.core_inset_bottom()).abs() < 0.01,
                    "{label}: core_inset_bottom must stay invariant during expand_up"
                );
            } else {
                assert!(
                    (exp_layout.core_local.y - idle_layout.core_local.y).abs() < 0.01,
                    "{label}: core_local.y must stay invariant during expand_down"
                );
            }
            let cap = exp_layout.capsule_screen;
            assert!(cap.x >= mon.x && cap.x + cap.w <= mon.x + mon.w, "{label}: expanded x inside monitor");
            assert!(cap.y >= mon.y && cap.y + cap.h <= mon.y + mon.h, "{label}: expanded y inside monitor");
            if expect_left {
                assert!((cap.x + cap.w - (dock.x + idle)).abs() < 0.01, "{label}: right edge stays locked to core");
            } else {
                assert!((cap.x - dock.x).abs() < 0.01, "{label}: left edge stays locked to core");
            }
            if expect_up {
                assert!((cap.y + cap.h - (dock.y + idle)).abs() < 0.01, "{label}: bottom edge stays locked to core");
            } else {
                assert!((cap.y - dock.y).abs() < 0.01, "{label}: top edge stays locked to core");
            }
            assert_eq!(sp.anchor_pos, dock, "{label}: anchor_pos unchanged after expand");

            // 4. Collapsing back returns to exact original idle window rect and anchor
            let collapsed_again = compute_capsule_layout(
                sp.anchor_pos,
                CapsuleLayoutRequest {
                    idle_core_side: idle,
                    capsule_w: idle,
                    capsule_h: idle,
                    expanded: false,
                },
                Some(mon),
            );
            assert_eq!(collapsed_again.window_rect, idle_layout.window_rect, "{label}: collapse window rect");
            assert_eq!(collapsed_again.core_screen, idle_layout.core_screen, "{label}: collapse core");
            assert_eq!(sp.anchor_pos, dock, "{label}: anchor_pos unchanged after collapse");
        }
    }

    #[test]
    fn collapsed_hitbox_is_tight_circular_core_and_expanded_is_strict_superset() {
        let mon = Rect2::new(0.0, 0.0, 1920.0, 1040.0);
        let idle = 70.0f32;
        let dock = Point2::new(1846.0, 966.0); // bottom-right corner

        let collapsed = compute_capsule_layout(
            dock,
            CapsuleLayoutRequest {
                idle_core_side: idle,
                capsule_w: idle,
                capsule_h: idle,
                expanded: false,
            },
            Some(mon),
        );
        let expanded = compute_capsule_layout(
            dock,
            CapsuleLayoutRequest {
                idle_core_side: idle,
                capsule_w: 380.0,
                capsule_h: 160.0,
                expanded: true,
            },
            Some(mon),
        );

        let core_center = collapsed.core_screen.center();
        // Center of visible core hits in all states
        assert!(collapsed.contains_screen_hit_point(core_center));
        assert!(expanded.contains_screen_hit_point(core_center));

        // Transparent shadow pad outside core must NOT hit when collapsed
        let shadow_corner = Point2::new(collapsed.window_rect.x + 6.0, collapsed.window_rect.y + 6.0);
        assert!(!collapsed.contains_screen_hit_point(shadow_corner));
        // Outer square corner of the 70x70 core container (outside circular radius) must NOT hit
        let core_square_corner = Point2::new(dock.x + 1.0, dock.y + 1.0);
        assert!(!collapsed.contains_screen_hit_point(core_square_corner));

        // Every point in a grid that hits collapsed MUST also hit expanded (strict superset invariant)
        let mut collapsed_hits = 0usize;
        let mut expanded_hits = 0usize;
        let step = 4.0f32;
        let mut y = expanded.window_rect.y;
        while y <= expanded.window_rect.y + expanded.window_rect.h {
            let mut x = expanded.window_rect.x;
            while x <= expanded.window_rect.x + expanded.window_rect.w {
                let pt = Point2::new(x, y);
                let hc = collapsed.contains_screen_hit_point(pt);
                let he = expanded.contains_screen_hit_point(pt);
                if hc {
                    collapsed_hits += 1;
                    assert!(
                        he,
                        "expanded hitbox must be a superset of collapsed hitbox at ({x}, {y})"
                    );
                }
                if he {
                    expanded_hits += 1;
                }
                x += step;
            }
            y += step;
        }
        assert!(collapsed_hits > 0);
        assert!(
            expanded_hits > collapsed_hits * 4,
            "expanded hitbox ({expanded_hits}) must be strictly larger than collapsed ({collapsed_hits})"
        );

        // Expanded shadow pad outside expanded body must still NOT hit
        let exp_shadow = Point2::new(expanded.window_rect.x + 4.0, expanded.window_rect.y + 4.0);
        assert!(!expanded.contains_screen_hit_point(exp_shadow));
    }

    #[test]
    fn ctx_menu_popup_rect_clamps_across_four_corners_user_repro_and_multi_monitor() {
        let primary = Rect2::new(0.0, 0.0, 1920.0, 1040.0);
        let left_neg = Rect2::new(-1920.0, 40.0, 1920.0, 1040.0);
        let right_mon = Rect2::new(1920.0, 0.0, 2560.0, 1400.0);
        let menu_sz = Size2::new(232.0, 228.0);
        let pad = CTX_MENU_SHADOW_PAD;
        let idle = 70.0f32;

        // 1. User's exact bottom-left repro coordinates (243, 907): expand_left=false, expand_up=true
        let repro_layout = compute_capsule_layout(
            Point2::new(243.0, 907.0),
            CapsuleLayoutRequest {
                idle_core_side: idle,
                capsule_w: idle,
                capsule_h: idle,
                expanded: false,
            },
            Some(primary),
        );
        let repro_popup =
            compute_ctx_menu_popup_rect(repro_layout.core_screen, menu_sz, pad, Some(primary));
        let repro_vis = Rect2::new(
            repro_popup.x + pad,
            repro_popup.y + pad,
            repro_popup.w - pad * 2.0,
            repro_popup.h - pad * 2.0,
        );
        assert!((repro_vis.x - (243.0 + idle + CTX_MENU_GAP)).abs() < 0.01);
        assert!((repro_vis.y + repro_vis.h - (907.0 + idle)).abs() < 0.01);
        assert!(repro_vis.x >= primary.x && repro_vis.x + repro_vis.w <= primary.x + primary.w);
        assert!(repro_vis.y >= primary.y && repro_vis.y + repro_vis.h <= primary.y + primary.h);

        // 2. Multi-monitor (including negative-coordinate left monitor and high-res right monitor)
        for (label, mon) in [
            ("primary", primary),
            ("left_negative", left_neg),
            ("right_hi_res", right_mon),
        ] {
            let m = CORNER_DOCK_MARGIN;
            let corners = [
                ("tl", Point2::new(mon.x + m, mon.y + m), false, false),
                ("tr", Point2::new(mon.x + mon.w - idle - m, mon.y + m), true, false),
                ("bl", Point2::new(mon.x + m, mon.y + mon.h - idle - m), false, true),
                (
                    "br",
                    Point2::new(mon.x + mon.w - idle - m, mon.y + mon.h - idle - m),
                    true,
                    true,
                ),
            ];
            for (clabel, dock, expect_left, expect_up) in corners {
                let core = Rect2::new(dock.x, dock.y, idle, idle);
                let popup = compute_ctx_menu_popup_rect(core, menu_sz, pad, Some(mon));
                let vis = Rect2::new(
                    popup.x + pad,
                    popup.y + pad,
                    popup.w - pad * 2.0,
                    popup.h - pad * 2.0,
                );
                assert!(
                    vis.x >= mon.x && vis.x + vis.w <= mon.x + mon.w,
                    "{label}/{clabel}: popup x out of monitor work area"
                );
                assert!(
                    vis.y >= mon.y && vis.y + vis.h <= mon.y + mon.h,
                    "{label}/{clabel}: popup y out of monitor work area"
                );
                if expect_left {
                    assert!(vis.x + vis.w <= core.x, "{label}/{clabel}: must open left");
                } else {
                    assert!(vis.x >= core.x + core.w, "{label}/{clabel}: must open right");
                }
                if expect_up {
                    assert!(vis.y <= core.y, "{label}/{clabel}: must open upward");
                } else {
                    assert!(vis.y >= core.y, "{label}/{clabel}: must open downward");
                }
            }
        }
    }
}
