//! Layer 0 (`engines/rgb_frame`): Pure zero-copy RGB24 frame & screen-geometry primitives.

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

pub const THUMB_W: usize = 64;
pub const THUMB_H: usize = 36;
pub const FRAME_CHANGE_THRESHOLD: f32 = 12.0;
pub const DRIFT_THRESHOLD: f32 = 45.0;
pub const THUMB_STALE_SECS: f64 = 5.0;

pub const OCR_CURSOR_RADIUS_PX: f32 = 250.0;
pub const DEFAULT_CURSOR_ROI_W: u32 = 768;
pub const DEFAULT_CURSOR_ROI_H: u32 = 512;

/// Dynamic box ceiling scaled to capture resolution (replaces static `OCR_MAX_BOXES = 80`).
#[inline]
pub fn dynamic_ocr_max_boxes(width: u32, height: u32) -> usize {
    let pixels = (width as u64).saturating_mul(height as u64);
    ((pixels / 24_000) as usize).clamp(48, 160)
}

/// Dynamic OCR character budget scaled to capture resolution (1080p ~ 300 chars, 4K up to 640 chars).
#[inline]
pub fn dynamic_ocr_budget(width: u32, height: u32) -> usize {
    let pixels = (width as u64).saturating_mul(height as u64);
    ((pixels / 6_912) as usize).clamp(240, 640)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl ScreenRect {
    pub fn width(self) -> u32 {
        (self.right - self.left).max(0) as u32
    }

    pub fn height(self) -> u32 {
        (self.bottom - self.top).max(0) as u32
    }

    pub fn is_capturable(self) -> bool {
        self.right - self.left > 50 && self.bottom - self.top > 50
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbFrame {
    pub width: u32,
    pub height: u32,
    /// Zero-copy shared packed RGB24 (`width * height * 3` bytes).
    pub rgb: Arc<Vec<u8>>,
}

// Immutable borrowed crop. Rotated reads use the same source coordinates
// as rot90_ccw, including the final pixel of a single-column region.
pub(crate) struct RgbView<'a> {
    rgb: &'a [u8],
    stride: usize,
    origin: usize,
    pub(crate) width: u32,
    pub(crate) height: u32,
    rotated: bool,
}

impl<'a> RgbView<'a> {
    pub(crate) fn new(frame: &'a RgbFrame, bounds: (u32, u32, u32, u32), rotated: bool) -> Self {
        let (x0, y0, x1, y1) = bounds;
        debug_assert!(x0 < x1 && x1 <= frame.width && y0 < y1 && y1 <= frame.height);
        let (w, h) = (x1 - x0, y1 - y0);
        let stride = frame.width as usize;
        Self {
            rgb: &frame.rgb, stride, origin: y0 as usize * stride + x0 as usize,
            width: if rotated { h } else { w },
            height: if rotated { w } else { h },
            rotated,
        }
    }

    fn offset(&self, x: u32, y: u32) -> usize {
        let (x, y) = if self.rotated { (self.height - 1 - y, x) } else { (x, y) };
        (self.origin + y as usize * self.stride + x as usize) * 3
    }

    // The recognizer's training transform rounds to u8 before converting
    // BGR to NCHW. Keep this exact path without an intermediate RGB crop.
    pub(crate) fn recognition_row(&self, width: usize, pitch: usize, row: &mut [f32]) {
        debug_assert!(width <= pitch && row.len() == 3 * 48 * pitch);
        self.resize_components(width as u32, 48, |x, y, c, value| {
            row[((2 - c) * 48 + y) * pitch + x] = (value as f32 / 255.0 - 0.5) / 0.5;
        });
    }

    fn resize_components(
        &self, dst_w: u32, dst_h: u32, mut emit: impl FnMut(usize, usize, usize, u8),
    ) {
        let sw = self.width as f32;
        let sh = self.height as f32;
        for dy in 0..dst_h {
            let sy = (((dy as f32 + 0.5) * sh / dst_h as f32) - 0.5).clamp(0.0, sh - 1.0);
            let y0 = sy.floor() as u32;
            let y1 = (y0 + 1).min(self.height - 1);
            let wy = sy - y0 as f32;
            for dx in 0..dst_w {
                let sx = (((dx as f32 + 0.5) * sw / dst_w as f32) - 0.5).clamp(0.0, sw - 1.0);
                let x0 = sx.floor() as u32;
                let x1 = (x0 + 1).min(self.width - 1);
                let wx = sx - x0 as f32;
                let i00 = self.offset(x0, y0);
                let i10 = self.offset(x1, y0);
                let i01 = self.offset(x0, y1);
                let i11 = self.offset(x1, y1);
                for c in 0..3 {
                    let top = self.rgb[i00 + c] as f32
                        + (self.rgb[i10 + c] as f32 - self.rgb[i00 + c] as f32) * wx;
                    let bot = self.rgb[i01 + c] as f32
                        + (self.rgb[i11 + c] as f32 - self.rgb[i01 + c] as f32) * wx;
                    emit(dx as usize, dy as usize, c, (top + (bot - top) * wy).round().clamp(0.0, 255.0) as u8);
                }
            }
        }
    }
}

impl RgbFrame {
    pub fn new(width: u32, height: u32, rgb: Vec<u8>) -> Result<Self> {
        Self::from_arc(width, height, Arc::new(rgb))
    }

    pub fn from_arc(width: u32, height: u32, rgb: Arc<Vec<u8>>) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .context("frame dimensions overflow")?;
        if width == 0 || height == 0 || rgb.len() != expected {
            bail!(
                "invalid RGB frame: {}x{}, got {} bytes (expected {})",
                width,
                height,
                rgb.len(),
                expected
            );
        }
        Ok(Self { width, height, rgb })
    }

    /// Zero-copy borrowed view directly shared with `wife_infer::vision::Qwen4Vit` (T6 <-> main brain zero redundant copy).
    #[inline]
    pub fn as_infer_view(&self) -> Result<wife_infer::vision::RgbFrameView<'_>> {
        wife_infer::vision::RgbFrameView::new(self.width, self.height, &self.rgb)
    }

    /// Single-pass fused bilinear resize + normalization + channel reorder (NCHW `f32`) with zero intermediate frame copies.
    pub fn resize_normalize_nchw(
        &self,
        dst_w: u32,
        dst_h: u32,
        bgr: bool,
        mean: [f32; 3],
        std: [f32; 3],
    ) -> Vec<f32> {
        let dst_w = dst_w.max(1);
        let dst_h = dst_h.max(1);
        let hw = (dst_w as usize) * (dst_h as usize);
        let mut nchw = vec![0.0f32; 3 * hw];
        if self.width == 0 || self.height == 0 {
            return nchw;
        }
        let sw = self.width as f32;
        let sh = self.height as f32;
        let inv255 = 1.0 / 255.0;
        let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];
        let chan_map = if bgr { [2usize, 1, 0] } else { [0usize, 1, 2] };

        for dy in 0..dst_h {
            let sy = (((dy as f32 + 0.5) * sh / dst_h as f32) - 0.5).clamp(0.0, sh - 1.0);
            let y0 = sy.floor() as u32;
            let y1 = (y0 + 1).min(self.height - 1);
            let wy = sy - y0 as f32;
            let row0 = (y0 * self.width) as usize;
            let row1 = (y1 * self.width) as usize;
            let out_row = (dy * dst_w) as usize;
            for dx in 0..dst_w {
                let sx = (((dx as f32 + 0.5) * sw / dst_w as f32) - 0.5).clamp(0.0, sw - 1.0);
                let x0 = sx.floor() as u32;
                let x1 = (x0 + 1).min(self.width - 1);
                let wx = sx - x0 as f32;
                let i00 = (row0 + x0 as usize) * 3;
                let i10 = (row0 + x1 as usize) * 3;
                let i01 = (row1 + x0 as usize) * 3;
                let i11 = (row1 + x1 as usize) * 3;
                let oidx = out_row + dx as usize;
                for c in 0..3 {
                    let sc = chan_map[c];
                    let top = self.rgb[i00 + sc] as f32
                        + (self.rgb[i10 + sc] as f32 - self.rgb[i00 + sc] as f32) * wx;
                    let bot = self.rgb[i01 + sc] as f32
                        + (self.rgb[i11 + sc] as f32 - self.rgb[i01 + sc] as f32) * wx;
                    let v = (top + (bot - top) * wy) * inv255;
                    nchw[c * hw + oidx] = (v - mean[c]) * inv_std[c];
                }
            }
        }
        nchw
    }

    pub fn from_solid(width: u32, height: u32, color: [u8; 3]) -> Self {
        let pixels = (width as usize) * (height as usize);
        let mut rgb = Vec::with_capacity(pixels * 3);
        for _ in 0..pixels {
            rgb.extend_from_slice(&color);
        }
        Self {
            width,
            height,
            rgb: Arc::new(rgb),
        }
    }

    /// Downsamples the frame to a 64x36 grayscale luma thumbnail (0..=255) for drift detection.
    pub fn to_grayscale_64x36(&self) -> [f32; THUMB_W * THUMB_H] {
        let mut out = [0.0f32; THUMB_W * THUMB_H];
        if self.width == 0 || self.height == 0 {
            return out;
        }
        let sw = self.width as f32;
        let sh = self.height as f32;
        for ty in 0..THUMB_H {
            let sy = (((ty as f32 + 0.5) * sh / THUMB_H as f32) - 0.5).clamp(0.0, sh - 1.0);
            let y0 = sy.floor() as u32;
            let y1 = (y0 + 1).min(self.height - 1);
            let wy = sy - y0 as f32;
            for tx in 0..THUMB_W {
                let sx = (((tx as f32 + 0.5) * sw / THUMB_W as f32) - 0.5).clamp(0.0, sw - 1.0);
                let x0 = sx.floor() as u32;
                let x1 = (x0 + 1).min(self.width - 1);
                let wx = sx - x0 as f32;

                let l00 = self.luma_at(x0, y0);
                let l10 = self.luma_at(x1, y0);
                let l01 = self.luma_at(x0, y1);
                let l11 = self.luma_at(x1, y1);
                let top = l00 + (l10 - l00) * wx;
                let bot = l01 + (l11 - l01) * wx;
                out[ty * THUMB_W + tx] = top + (bot - top) * wy;
            }
        }
        out
    }

    #[inline]
    pub(crate) fn luma_at(&self, x: u32, y: u32) -> f32 {
        let idx = ((y * self.width + x) * 3) as usize;
        0.299 * self.rgb[idx] as f32
            + 0.587 * self.rgb[idx + 1] as f32
            + 0.114 * self.rgb[idx + 2] as f32
    }

    pub fn resize_bilinear(&self, dst_w: u32, dst_h: u32) -> RgbFrame {
        let dst_w = dst_w.max(1);
        let dst_h = dst_h.max(1);
        if self.width == dst_w && self.height == dst_h {
            return self.clone();
        }
        let mut out = vec![0u8; (dst_w as usize) * (dst_h as usize) * 3];
        let view = RgbView::new(self, (0, 0, self.width, self.height), false);
        view.resize_components(dst_w, dst_h, |x, y, c, value| {
            out[(y * dst_w as usize + x) * 3 + c] = value;
        });
        RgbFrame {
            width: dst_w,
            height: dst_h,
            rgb: Arc::new(out),
        }
    }

    pub fn crop(&self, x0: u32, y0: u32, x1: u32, y1: u32) -> Option<RgbFrame> {
        let x0 = x0.min(self.width);
        let y0 = y0.min(self.height);
        let x1 = x1.min(self.width);
        let y1 = y1.min(self.height);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        let cw = x1 - x0;
        let ch = y1 - y0;
        let mut out = Vec::with_capacity((cw as usize) * (ch as usize) * 3);
        for y in y0..y1 {
            let start = ((y * self.width + x0) * 3) as usize;
            let end = start + (cw as usize) * 3;
            out.extend_from_slice(&self.rgb[start..end]);
        }
        Some(RgbFrame {
            width: cw,
            height: ch,
            rgb: Arc::new(out),
        })
    }

    /// Rotates 90 degrees counter-clockwise (matches `np.rot90` for vertical OCR crops).
    pub fn rot90_ccw(&self) -> RgbFrame {
        let dst_w = self.height;
        let dst_h = self.width;
        let mut out = vec![0u8; self.rgb.len()];
        for y in 0..self.height {
            for x in 0..self.width {
                let src = ((y * self.width + x) * 3) as usize;
                let nx = y;
                let ny = self.width - 1 - x;
                let dst = ((ny * dst_w + nx) * 3) as usize;
                out[dst..dst + 3].copy_from_slice(&self.rgb[src..src + 3]);
            }
        }
        RgbFrame {
            width: dst_w,
            height: dst_h,
            rgb: Arc::new(out),
        }
    }

    /// Blacks out a screen-space rectangle inside this captured frame (own-window fallback mask).
    pub fn mask_rect(&mut self, rect: ScreenRect, origin_x: i32, origin_y: i32) {
        let x0 = (rect.left - origin_x).clamp(0, self.width as i32) as u32;
        let y0 = (rect.top - origin_y).clamp(0, self.height as i32) as u32;
        let x1 = (rect.right - origin_x).clamp(0, self.width as i32) as u32;
        let y1 = (rect.bottom - origin_y).clamp(0, self.height as i32) as u32;
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let pixels = Arc::make_mut(&mut self.rgb);
        for y in y0..y1 {
            let start = ((y * self.width + x0) * 3) as usize;
            let end = ((y * self.width + x1) * 3) as usize;
            pixels[start..end].fill(0);
        }
    }

    /// Encodes an uncompressed 24-bit BMP image for zero-dependency downstream consumption.
    pub fn encode_bmp(&self) -> Vec<u8> {
        let row_bytes = self.width * 3;
        let pad = (4 - (row_bytes % 4)) % 4;
        let stride = row_bytes + pad;
        let pixel_bytes = stride * self.height;
        let file_size = 54 + pixel_bytes;
        let mut out = Vec::with_capacity(file_size as usize);
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&file_size.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&54u32.to_le_bytes());
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&(self.width as i32).to_le_bytes());
        out.extend_from_slice(&(self.height as i32).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&24u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&pixel_bytes.to_le_bytes());
        out.extend_from_slice(&2835i32.to_le_bytes());
        out.extend_from_slice(&2835i32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for y in (0..self.height).rev() {
            for x in 0..self.width {
                let idx = ((y * self.width + x) * 3) as usize;
                out.push(self.rgb[idx + 2]);
                out.push(self.rgb[idx + 1]);
                out.push(self.rgb[idx]);
            }
            for _ in 0..pad {
                out.push(0);
            }
        }
        out
    }
}

// -- Native Win32 screen capture + WDA_EXCLUDEFROMCAPTURE ---------------------


#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PointI32 {
    pub x: i32,
    pub y: i32,
}

