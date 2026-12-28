//! Harmonized `v4` Warm Dusk-Rose Liquid-Glass visual design tokens, OS Light/Dark theme detection,
//! dual 2D Light/Dark window icons, and strictly user-upload-only circular avatar helpers.
//!
//! Zero `egui` dependency: all desktop rendering runs natively in `tao` + `wry` (Windows WebView2).

use base64::Engine;
use image::imageops::FilterType;
use std::path::{Path, PathBuf};

/// Approved `v4` warm dusk-rose liquid-glass styling is enabled on desktop.
pub const DESKTOP_LIQUID_GLASS_ENABLED: bool = true;

/// Unmultiplied 8-bit RGBA color token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RgbaColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl RgbaColor {
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    pub const fn r(self) -> u8 {
        self.r
    }
    pub const fn g(self) -> u8 {
        self.g
    }
    pub const fn b(self) -> u8 {
        self.b
    }
    pub const fn a(self) -> u8 {
        self.a
    }
}

/// Harmonized `v4` Dusk-Rose / Twilight-Plum (dark) and Blossom-Alabaster (light) color palette.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WifePalette {
    pub dark: bool,
    pub window: RgbaColor,
    pub side: RgbaColor,
    pub surface: RgbaColor,
    pub sunken: RgbaColor,
    pub hero: RgbaColor,
    pub text: RgbaColor,
    pub muted: RgbaColor,
    pub border: RgbaColor,
    pub accent: RgbaColor,
    pub accent_start: RgbaColor,
    pub accent_end: RgbaColor,
    pub accent_soft: RgbaColor,
    pub on_accent: RgbaColor,
    pub awake: RgbaColor,
    pub ok: RgbaColor,
    pub warning: RgbaColor,
    pub hover: RgbaColor,
    // Liquid-glass floating strip tokens
    pub glass_tint: RgbaColor,
    pub glass_tint_strong: RgbaColor,
    pub glass_sheen: RgbaColor,
    pub glass_rim: RgbaColor,
    pub glass_rim_soft: RgbaColor,
    pub text_her: RgbaColor,
    pub text_his: RgbaColor,
    pub text_thought: RgbaColor,
    pub empty_avatar_bg: RgbaColor,
    pub empty_avatar_stroke: RgbaColor,
}

impl WifePalette {
    /// Light (`Blossom Alabaster Glass`): `#FCF7F6` / `#F6ECEA`, rose-champagne rim,
    /// `#E2887D -> #D46B84 -> #8E64B5`, her spoken words in deep warm plum-ink `#291C26`.
    pub const fn light() -> Self {
        Self {
            dark: false,
            window: RgbaColor::rgb(0xFC, 0xF7, 0xF6),
            side: RgbaColor::rgb(0xF6, 0xEC, 0xEA),
            surface: RgbaColor::rgb(0xFF, 0xFB, 0xF9),
            sunken: RgbaColor::rgb(0xF1, 0xE7, 0xEB),
            hero: RgbaColor::rgb(0xF8, 0xEC, 0xEB),
            text: RgbaColor::rgb(0x29, 0x1C, 0x26),
            muted: RgbaColor::rgb(0x68, 0x4A, 0x60),
            border: RgbaColor::rgb(0xE4, 0xCC, 0xD5),
            accent: RgbaColor::rgb(0xD4, 0x6B, 0x84),
            accent_start: RgbaColor::rgb(0xE2, 0x88, 0x7D),
            accent_end: RgbaColor::rgb(0x8E, 0x64, 0xB5),
            accent_soft: RgbaColor::rgb(0xF8, 0xE3, 0xE9),
            on_accent: RgbaColor::rgb(0xFF, 0xF9, 0xF8),
            awake: RgbaColor::rgb(0xE2, 0x88, 0x7D),
            ok: RgbaColor::rgb(0x3B, 0x8F, 0x60),
            warning: RgbaColor::rgb(0xB8, 0x6D, 0x30),
            hover: RgbaColor::rgb(0xF3, 0xE3, 0xE7),
            glass_tint: RgbaColor::rgba(252, 247, 246, 163),
            glass_tint_strong: RgbaColor::rgba(246, 236, 234, 217),
            glass_sheen: RgbaColor::rgba(255, 255, 255, 168),
            glass_rim: RgbaColor::rgba(255, 255, 255, 224),
            glass_rim_soft: RgbaColor::rgba(218, 146, 168, 71),
            text_her: RgbaColor::rgb(0x29, 0x1C, 0x26),
            text_his: RgbaColor::rgba(68, 44, 62, 184),
            text_thought: RgbaColor::rgba(96, 66, 88, 153),
            empty_avatar_bg: RgbaColor::rgb(0xF5, 0xE7, 0xEA),
            empty_avatar_stroke: RgbaColor::rgba(196, 104, 130, 145),
        }
    }

    /// Dark (`Twilight Plum Glass`): `#1B1420` / `#261C2C`, warm peach-rose rim,
    /// `#F7B6A2 -> #EB89AD -> #AE7FE0`, her spoken words in warm pearl ivory `#FFF7F5`.
    pub const fn dark() -> Self {
        Self {
            dark: true,
            window: RgbaColor::rgb(0x1B, 0x14, 0x20),
            side: RgbaColor::rgb(0x14, 0x0E, 0x19),
            surface: RgbaColor::rgb(0x26, 0x1C, 0x2C),
            sunken: RgbaColor::rgb(0x20, 0x17, 0x26),
            hero: RgbaColor::rgb(0x2D, 0x20, 0x35),
            text: RgbaColor::rgb(0xFF, 0xF7, 0xF5),
            muted: RgbaColor::rgb(0xB9, 0x9C, 0xAE),
            border: RgbaColor::rgb(0x3D, 0x2C, 0x45),
            accent: RgbaColor::rgb(0xEB, 0x89, 0xAD),
            accent_start: RgbaColor::rgb(0xF7, 0xB6, 0xA2),
            accent_end: RgbaColor::rgb(0xAE, 0x7F, 0xE0),
            accent_soft: RgbaColor::rgb(0x3B, 0x25, 0x38),
            on_accent: RgbaColor::rgb(0x1B, 0x12, 0x1F),
            awake: RgbaColor::rgb(0xF7, 0xB6, 0xA2),
            ok: RgbaColor::rgb(0x92, 0xD4, 0xAC),
            warning: RgbaColor::rgb(0xF4, 0xBA, 0x8B),
            hover: RgbaColor::rgb(0x31, 0x24, 0x39),
            glass_tint: RgbaColor::rgba(27, 20, 32, 153),
            glass_tint_strong: RgbaColor::rgba(38, 28, 44, 204),
            glass_sheen: RgbaColor::rgba(255, 222, 214, 34),
            glass_rim: RgbaColor::rgba(255, 206, 192, 87),
            glass_rim_soft: RgbaColor::rgba(255, 206, 192, 56),
            text_her: RgbaColor::rgb(0xFF, 0xF7, 0xF5),
            text_his: RgbaColor::rgba(255, 232, 234, 184),
            text_thought: RgbaColor::rgba(245, 214, 226, 148),
            empty_avatar_bg: RgbaColor::rgb(0x2F, 0x22, 0x36),
            empty_avatar_stroke: RgbaColor::rgba(247, 182, 162, 155),
        }
    }

    pub const fn for_dark(dark: bool) -> Self {
        if dark {
            Self::dark()
        } else {
            Self::light()
        }
    }

    /// Computes her spoken-word color with explicit high-clarity opacity (`0.88..=1.0`, default `1.0`).
    pub fn her_text_color(&self, opacity: f32) -> RgbaColor {
        let a = (opacity.clamp(0.88, 1.0) * 255.0).round() as u8;
        RgbaColor::rgba(self.text_her.r, self.text_her.g, self.text_her.b, a)
    }

    /// Computes translucent liquid-glass fill modulated by `presence_opacity` (`0.15..=1.0`).
    pub fn liquid_glass_fill(&self, active: bool, presence_opacity: f32) -> RgbaColor {
        let base = if active {
            self.glass_tint_strong
        } else {
            self.glass_tint
        };
        let a = ((base.a as f32) * presence_opacity.clamp(0.15, 1.0))
            .round()
            .clamp(28.0, 248.0) as u8;
        RgbaColor::rgba(base.r, base.g, base.b, a)
    }

    /// Computes specular liquid-glass rim stroke color for the floating strip.
    pub fn liquid_glass_rim(&self, active: bool, presence_opacity: f32) -> RgbaColor {
        let base = if active {
            self.glass_rim
        } else {
            self.glass_rim_soft
        };
        let scale = (0.45 + 0.55 * presence_opacity.clamp(0.15, 1.0)).clamp(0.35, 1.0);
        let a = ((base.a as f32) * scale).round().clamp(24.0, 240.0) as u8;
        RgbaColor::rgba(base.r, base.g, base.b, a)
    }

    /// Verifies that translucent liquid glass tokens are configured with proper warm specular contrast.
    pub const fn has_liquid_glass_tokens(&self) -> bool {
        DESKTOP_LIQUID_GLASS_ENABLED
            && self.glass_tint.a < 255
            && self.glass_rim_soft.a > 0
            && self.text_her.a == 255
    }
}

/// Theme preference: follows Windows OS Light/Dark theme by default, with explicit Light/Dark override.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThemePreference {
    #[default]
    System,
    Light,
    Dark,
}

impl ThemePreference {
    pub fn from_config_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "light" => Self::Light,
            "dark" => Self::Dark,
            _ => Self::System,
        }
    }

    pub const fn as_config_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Light => "light",
            Self::Dark => "dark",
        }
    }

    pub fn is_dark(self, system_dark: bool) -> bool {
        match self {
            Self::System => system_dark,
            Self::Light => false,
            Self::Dark => true,
        }
    }

    pub fn palette(self, system_dark: bool) -> WifePalette {
        WifePalette::for_dark(self.is_dark(system_dark))
    }

    pub fn toggle(&mut self, current_dark: bool) {
        *self = if current_dark {
            Self::Light
        } else {
            Self::Dark
        };
    }
}

/// Detects the current Windows OS application theme via `HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize\AppsUseLightTheme`.
/// Returns `Some(true)` for Dark mode (`0`), `Some(false)` for Light mode (`1`), or `None` if unavailable.
#[cfg(windows)]
pub fn detect_system_dark_mode() -> Option<bool> {
    use std::ptr;

    const HKEY_CURRENT_USER: isize = 0x8000_0001u32 as i32 as isize;
    const KEY_QUERY_VALUE: u32 = 0x0001;
    const REG_DWORD: u32 = 4;
    const ERROR_SUCCESS: u32 = 0;

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(
            hkey: isize,
            lp_sub_key: *const u16,
            ul_options: u32,
            sam_desired: u32,
            phk_result: *mut isize,
        ) -> u32;
        fn RegQueryValueExW(
            hkey: isize,
            lp_value_name: *const u16,
            lp_reserved: *mut u32,
            lp_type: *mut u32,
            lp_data: *mut u8,
            lpcb_data: *mut u32,
        ) -> u32;
        fn RegCloseKey(hkey: isize) -> u32;
    }

    let subkey: Vec<u16> = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let value_name: Vec<u16> = "AppsUseLightTheme"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();

    let mut hkey: isize = 0;
    let status = unsafe {
        RegOpenKeyExW(
            HKEY_CURRENT_USER,
            subkey.as_ptr(),
            0,
            KEY_QUERY_VALUE,
            &mut hkey,
        )
    };
    if status != ERROR_SUCCESS || hkey == 0 {
        return None;
    }

    let mut value_type: u32 = 0;
    let mut data: u32 = 1;
    let mut byte_len: u32 = std::mem::size_of::<u32>() as u32;
    let q_status = unsafe {
        let s = RegQueryValueExW(
            hkey,
            value_name.as_ptr(),
            ptr::null_mut(),
            &mut value_type,
            (&mut data as *mut u32) as *mut u8,
            &mut byte_len,
        );
        RegCloseKey(hkey);
        s
    };

    if q_status == ERROR_SUCCESS && value_type == REG_DWORD {
        Some(data == 0)
    } else {
        None
    }
}

#[cfg(not(windows))]
pub fn detect_system_dark_mode() -> Option<bool> {
    None
}

/// Resolves live dark mode for `ThemePreference` using Windows OS `AppsUseLightTheme`.
pub fn resolve_theme_dark(pref: ThemePreference) -> bool {
    let sys_dark = detect_system_dark_mode().unwrap_or(true);
    pref.is_dark(sys_dark)
}

// -- Harmonized 2D Light/Dark App Icon & User-Upload-Only Avatar Decoding -----

/// Decodes the harmonized 2D app icon matching `dark` (`wife_icon_dark.png` / `wife_icon_light.png`)
/// into RGBA pixels suitable for native window and taskbar icons.
pub fn load_app_icon_rgba_for_theme(
    project_root: Option<&Path>,
    dark: bool,
) -> Option<(u32, u32, Vec<u8>)> {
    let embedded = if dark {
        wife_core::embedded_assets::APP_ICON_DARK_PNG
    } else {
        wife_core::embedded_assets::APP_ICON_LIGHT_PNG
    };
    let rel = if dark {
        "resources/icons/wife_icon_dark.png"
    } else {
        "resources/icons/wife_icon_light.png"
    };
    let disk_bytes = project_root
        .map(|r| r.join(rel))
        .filter(|p| p.is_file())
        .and_then(|p| std::fs::read(p).ok());
    let raw = disk_bytes.as_deref().unwrap_or(embedded);
    let img = image::load_from_memory(raw).ok()?;
    let resized = if img.width() > 256 || img.height() > 256 {
        img.resize_exact(128, 128, FilterType::Triangle)
    } else {
        img
    };
    let rgba = resized.to_rgba8();
    let (w, h) = rgba.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    Some((w, h, rgba.into_raw()))
}

/// Decodes the default dark harmonized app icon into RGBA pixels.
pub fn load_app_icon_rgba(project_root: Option<&Path>) -> Option<(u32, u32, Vec<u8>)> {
    load_app_icon_rgba_for_theme(project_root, true)
}

/// Builds a native `tao::window::Icon` matching the active Light/Dark theme.
pub fn load_tao_icon_for_theme(
    project_root: Option<&Path>,
    dark: bool,
) -> Option<tao::window::Icon> {
    let (width, height, rgba) = load_app_icon_rgba_for_theme(project_root, dark)?;
    tao::window::Icon::from_rgba(rgba, width, height).ok()
}

/// Center-crops an RGBA image to a square, scales to `out_size x out_size`, and applies a smooth
/// anti-aliased circular alpha mask (corners alpha == 0, center preserves source alpha).
pub fn make_circular_avatar_rgba(
    src_rgba: &[u8],
    src_w: u32,
    src_h: u32,
    out_size: u32,
) -> Vec<u8> {
    if src_w == 0 || src_h == 0 || out_size == 0 {
        return Vec::new();
    }
    let expected = (src_w as usize)
        .saturating_mul(src_h as usize)
        .saturating_mul(4);
    if src_rgba.len() != expected {
        return Vec::new();
    }

    let Some(img) = image::RgbaImage::from_raw(src_w, src_h, src_rgba.to_vec()) else {
        return Vec::new();
    };
    let side = src_w.min(src_h);
    let ox = (src_w - side) / 2;
    let oy = (src_h - side) / 2;
    let cropped = image::imageops::crop_imm(&img, ox, oy, side, side).to_image();
    let mut scaled = if side == out_size {
        cropped
    } else {
        image::imageops::resize(&cropped, out_size, out_size, FilterType::CatmullRom)
    };

    let center = out_size as f32 * 0.5;
    let radius = center - 0.75;
    let aa_half = 0.75_f32;
    let raw = scaled.as_mut();

    for y in 0..out_size {
        let dy = (y as f32 + 0.5) - center;
        for x in 0..out_size {
            let dx = (x as f32 + 0.5) - center;
            let dist = (dx * dx + dy * dy).sqrt();
            let cov = if dist <= radius - aa_half {
                1.0
            } else if dist >= radius + aa_half {
                0.0
            } else {
                ((radius + aa_half - dist) / (2.0 * aa_half)).clamp(0.0, 1.0)
            };
            let idx = ((y as usize) * (out_size as usize) + (x as usize)) * 4;
            let orig_a = raw[idx + 3] as f32;
            raw[idx + 3] = (orig_a * cov).round().clamp(0.0, 255.0) as u8;
        }
    }

    scaled.into_raw()
}

/// Resolves ONLY the user-uploaded avatar image path for a character.
/// Never falls back to any built-in stock avatar (user-upload only).
pub fn resolve_character_avatar_path(
    profile_path: &Path,
    state_dir: &Path,
    project_root: &Path,
    _is_default_wife: bool,
) -> Option<PathBuf> {
    let state_avatar = state_dir.join("avatar.png");
    if state_avatar.is_file() {
        return Some(state_avatar);
    }
    if let Some(p) = wife_core::character::avatar_picture(profile_path, project_root) {
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Loads a user-uploaded avatar image file and encodes it as a PNG data URL for WebView display.
/// Returns `None` when no user-uploaded avatar exists (zero stock avatar fallback).
pub fn load_avatar_data_url(path: Option<&Path>) -> Option<String> {
    let p = path?;
    let bytes = std::fs::read(p).ok()?;
    if bytes.is_empty() {
        return None;
    }
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let mime = match ext.as_str() {
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        _ => "image/png",
    };
    let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
    Some(format!("data:{mime};base64,{encoded}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_app_icon_rgba_decodes_both_dark_and_light_2d_icons() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let (dw, dh, drgba) =
            load_app_icon_rgba_for_theme(Some(&root), true).expect("load dark icon");
        let (lw, lh, lrgba) =
            load_app_icon_rgba_for_theme(Some(&root), false).expect("load light icon");
        assert!(dw > 0 && dh > 0);
        assert_eq!((dw, dh), (lw, lh));
        assert_eq!(drgba.len(), (dw as usize) * (dh as usize) * 4);
        assert_ne!(drgba, lrgba, "dark and light harmonized icons must differ");

        // Embedded fallback also decodes cleanly without disk path
        let (fw, fh, frgba) = load_app_icon_rgba_for_theme(None, true).expect("embedded dark icon");
        let (flw, flh, flrgba) =
            load_app_icon_rgba_for_theme(None, false).expect("embedded light icon");
        assert_eq!((fw, fh), (dw, dh));
        assert_eq!((flw, flh), (lw, lh));
        assert_ne!(frgba, flrgba);

        // Tao window icon constructs cleanly for both themes
        assert!(load_tao_icon_for_theme(Some(&root), true).is_some());
        assert!(load_tao_icon_for_theme(Some(&root), false).is_some());
    }

    #[test]
    fn test_make_circular_avatar_rgba_masks_corners_and_preserves_center() {
        let src_w = 64u32;
        let src_h = 48u32;
        let mut src = vec![0u8; (src_w * src_h * 4) as usize];
        for px in src.chunks_exact_mut(4) {
            px[0] = 235;
            px[1] = 137;
            px[2] = 173;
            px[3] = 255;
        }

        let out_size = 64u32;
        let out = make_circular_avatar_rgba(&src, src_w, src_h, out_size);
        assert_eq!(out.len(), (out_size * out_size * 4) as usize);

        let alpha_at = |x: u32, y: u32| -> u8 { out[((y * out_size + x) * 4 + 3) as usize] };

        assert_eq!(alpha_at(0, 0), 0);
        assert_eq!(alpha_at(out_size - 1, 0), 0);
        assert_eq!(alpha_at(0, out_size - 1), 0);
        assert_eq!(alpha_at(out_size - 1, out_size - 1), 0);
        assert_eq!(alpha_at(out_size / 2, out_size / 2), 255);
    }

    #[test]
    fn test_v4_dusk_rose_theme_resolution_and_liquid_glass_tokens() {
        let light = WifePalette::light();
        let dark = WifePalette::dark();
        assert!(!light.dark);
        assert!(dark.dark);
        // Exact approved v4 palette anchors
        assert_eq!(dark.window, RgbaColor::rgb(0x1B, 0x14, 0x20));
        assert_eq!(dark.surface, RgbaColor::rgb(0x26, 0x1C, 0x2C));
        assert_eq!(dark.accent, RgbaColor::rgb(0xEB, 0x89, 0xAD));
        assert_eq!(dark.text_her, RgbaColor::rgb(0xFF, 0xF7, 0xF5));

        assert_eq!(light.window, RgbaColor::rgb(0xFC, 0xF7, 0xF6));
        assert_eq!(light.side, RgbaColor::rgb(0xF6, 0xEC, 0xEA));
        assert_eq!(light.accent, RgbaColor::rgb(0xD4, 0x6B, 0x84));
        assert_eq!(light.text_her, RgbaColor::rgb(0x29, 0x1C, 0x26));

        // System / Light / Dark resolution
        let mut pref = ThemePreference::from_config_str("");
        assert_eq!(pref, ThemePreference::System);
        assert!(!pref.is_dark(false));
        assert!(pref.is_dark(true));
        assert_eq!(pref.palette(false), light);
        assert_eq!(pref.palette(true), dark);

        assert_eq!(ThemePreference::from_config_str("light"), ThemePreference::Light);
        assert_eq!(ThemePreference::from_config_str("dark"), ThemePreference::Dark);
        assert_eq!(ThemePreference::System.as_config_str(), "system");

        pref.toggle(false);
        assert_eq!(pref, ThemePreference::Dark);
        assert!(pref.is_dark(false));

        pref.toggle(true);
        assert_eq!(pref, ThemePreference::Light);
        assert!(!pref.is_dark(true));

        assert!(DESKTOP_LIQUID_GLASS_ENABLED);
        assert!(light.has_liquid_glass_tokens());
        assert!(dark.has_liquid_glass_tokens());
        // Her spoken words maintain higher opacity than translucent backdrop
        assert!(dark.her_text_color(1.0).a() > dark.liquid_glass_fill(false, 0.46).a());
        assert!(light.her_text_color(1.0).a() > light.liquid_glass_fill(false, 0.46).a());
    }
}
