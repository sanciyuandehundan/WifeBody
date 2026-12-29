//! Clean-room native Rust `tao` + `wry` (Windows WebView2) desktop shell.
//!
//! Zero legacy `egui` dashboard window:
//! - Window 1 (`WifeSpotlightBar`): Borderless, transparent, always-on-top, skip-taskbar
//!   Warm Dusk-Rose Liquid-Glass Floating Avatar Capsule (`WDA_EXCLUDEFROMCAPTURE`).
//!   Launches alone when models are ready (100% Zero-UI).
//! - Window 2 (`WifeCtxMenu`): Pre-warmed hidden dedicated right-click context menu popup
//!   excluded from screen capture by its own HWND.
//! - Window 3 (`Wife`): On-demand borderless transparent Calm Liquid-Glass Modal window
//!   (7-tab Settings, 4-step First-Launch Wizard with live model downloader + blank-canvas
//!   character creator + 10-prompt voiceprint enrollment + walkthrough, Mind Inspector, Her PC).
//!   Hidden until needed (auto-opens ONLY when required models are missing on empty-folder launch
//!   or summoned explicitly from avatar / right-click / tray).

mod bus_bridge;
mod controller;
mod dxgi_igpu;
mod shell;
mod win32_host;

#[cfg(test)]
mod tests;

pub use bus_bridge::{
    attach_bus_listeners, build_hotkey_bindings, drain_and_dispatch_host_actions,
    extract_inner_thought,
};
pub use dxgi_igpu::{
    build_webview2_browser_args, format_adapter_luid_arg, select_hardware_igpu_luid,
    DxgiAdapterCandidate, GpuAdapterLuid, DXGI_ADAPTER_FLAG_SOFTWARE, WRY_DEFAULT_BROWSER_ARGS,
};
pub use shell::run_desktop_ui;
pub use win32_host::{monitor_containing_point, resolve_monitor_logical_for_rect, MonitorWorkArea};

use crate::tray::TrayCommand;

pub(self) const THEME_CSS: &str = include_str!("../../assets/theme.css");
pub(self) const CAPSULE_HTML_TPL: &str = include_str!("../../assets/capsule.html");
pub(self) const CAPSULE_JS: &str = include_str!("../../assets/capsule.js");
pub(self) const CTX_MENU_HTML_TPL: &str = include_str!("../../assets/ctx_menu.html");
pub(self) const CTX_MENU_JS: &str = include_str!("../../assets/ctx_menu.js");
pub(self) const MODAL_HTML_TPL: &str = include_str!("../../assets/modal.html");
pub(self) const MODAL_JS: &str = include_str!("../../assets/modal.js");

/// Custom event loop messages bridged safely from background threads (Bus, Hotkeys, Tray, IPC, Ticker).
#[derive(Debug)]
pub(self) enum UiEvent {
    SyncAll,
    OpenTyping,
    ToggleCapsule,
    ToggleRecap,
    Tray(TrayCommand),
    Ipc {
        raw: String,
    },
    HitboxChanged(bool),
    DragFinished,
    ReapplyAfterDpiChange,
    Tick,
}

pub(self) fn assemble_capsule_html() -> Vec<u8> {
    CAPSULE_HTML_TPL
        .replace("__WIFE_THEME_CSS__", THEME_CSS)
        .replace("__WIFE_CAPSULE_JS__", CAPSULE_JS)
        .into_bytes()
}

pub(self) fn assemble_ctx_menu_html() -> Vec<u8> {
    CTX_MENU_HTML_TPL
        .replace("__WIFE_THEME_CSS__", THEME_CSS)
        .replace("__WIFE_CTX_MENU_JS__", CTX_MENU_JS)
        .into_bytes()
}

pub(self) fn assemble_modal_html() -> Vec<u8> {
    MODAL_HTML_TPL
        .replace("__WIFE_THEME_CSS__", THEME_CSS)
        .replace("__WIFE_MODAL_JS__", MODAL_JS)
        .into_bytes()
}
