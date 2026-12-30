//! Layer 2a (`senses/screen`): Win32 screen capture + SigLIP2/mmproj + cursor-first OCR
//! + line-diff condenser -> writes `SlotId::{ScreenVision, ScreenOcr, ScreenDelta}` + `Arc<RgbFrame>` pulse.
//! Strictly Layer 2a: ZERO cross-sense imports, ZERO imports of `outputs/`, `mind_loop/`, or `bootstrap`.

use anyhow::{bail, Result};
use serde::Serialize;
use parking_lot::{Mutex, RwLock};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex as StdMutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use wife_mind::policy::{EffectivePolicy, PolicyAuthority, PreferencePolicy};
use wife_mind::slots::{FrameChangeKind, SenseSlotId, SlotValue};

use crate::drivers::win32_screen::{
    crop_cursor_roi_1to1, cursor_relative_to_rect, cursor_screen_pos, is_browser_process,
    is_own_process, ScreenCapturer,
};
use crate::drivers::win32_window::{capture_window, foreground_window, ForegroundSnapshot};
use crate::models::vision_ocr::{
    ocr_policy_allowed, rank_ocr_by_cursor, redact_tiered_ocr, OcrLine, OcrReader,
};
use crate::models::vision_siglip2::{Siglip2ImageEmbedder, Siglip2SemanticTag};
use crate::models::rgb_frame::{RgbFrame, THUMB_H, THUMB_W};
use crate::models::traits::{CapabilityHealth, ImageSemantic, ServicesSpec, TextCondenser};
use crate::senses::spatiotemporal::{SenseDomain, TextSemanticCheckpointInput};
use crate::senses::text_sanitize::{clamp_chars, clean_sensor_line};
use crate::senses::world_state::{FrameSource, LiveWorld, SensoryPulse};
use crate::senses::{SenseId, SenseSocket};

pub const FRAME_CHANGE_THRESHOLD: f32 = 12.0;
pub const DRIFT_THRESHOLD: f32 = 45.0;
pub const THUMB_STALE_SECS: f64 = 5.0;

pub fn frame_luma_diff(a: &[f32; THUMB_W * THUMB_H], b: &[f32; THUMB_W * THUMB_H]) -> f32 {
    let sum: f32 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum();
    sum / (THUMB_W * THUMB_H) as f32
}

/// Mean absolute difference (0..=255) of two 64x36 grayscale thumbnails averaged down to 16x9
/// blocks so small in-game motion stays below `DRIFT_THRESHOLD` while page/scene switches trip it.
pub fn coarse_difference(a: &[f32; THUMB_W * THUMB_H], b: &[f32; THUMB_W * THUMB_H]) -> f32 {
    const BLOCK_W: usize = 4;
    const BLOCK_H: usize = 4;
    const COLS: usize = THUMB_W / BLOCK_W; // 16
    const ROWS: usize = THUMB_H / BLOCK_H; // 9
    let mut total = 0.0f32;
    for by in 0..ROWS {
        for bx in 0..COLS {
            let mut sum_a = 0.0f32;
            let mut sum_b = 0.0f32;
            for dy in 0..BLOCK_H {
                let row_off = (by * BLOCK_H + dy) * THUMB_W + bx * BLOCK_W;
                for dx in 0..BLOCK_W {
                    sum_a += a[row_off + dx];
                    sum_b += b[row_off + dx];
                }
            }
            let inv = 1.0 / (BLOCK_W * BLOCK_H) as f32;
            total += (sum_a * inv - sum_b * inv).abs();
        }
    }
    total / (COLS * ROWS) as f32
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameChange {
    pub changed: bool,
    pub window_switched: bool,
    pub mad: f32,
    pub coarse_diff: f32,
}

#[derive(Debug, Clone)]
pub struct ScreenMark {
    pub process: String,
    pub title: String,
    pub thumb: Option<[f32; THUMB_W * THUMB_H]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriftKind {
    None,
    WindowChanged,
    PictureChanged,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriftResult {
    pub kind: DriftKind,
    pub diff: f32,
}

pub struct FrameDriftDetector {
    change_threshold: f32,
    drift_threshold: f32,
    last_window: Option<(String, String)>,
    last_thumb: Option<[f32; THUMB_W * THUMB_H]>,
    last_at: Option<Instant>,
}

impl Default for FrameDriftDetector {
    fn default() -> Self {
        Self::new(FRAME_CHANGE_THRESHOLD, DRIFT_THRESHOLD)
    }
}

impl FrameDriftDetector {
    pub fn new(change_threshold: f32, drift_threshold: f32) -> Self {
        Self {
            change_threshold,
            drift_threshold,
            last_window: None,
            last_thumb: None,
            last_at: None,
        }
    }

    pub fn reset(&mut self) {
        self.last_window = None;
        self.last_thumb = None;
        self.last_at = None;
    }

    /// Evaluates whether `frame` changed enough to warrant OCR / SigLIP2 / VLM processing.
    pub fn observe(&mut self, process: &str, title: &str, frame: &RgbFrame) -> FrameChange {
        let cur_win = (process.to_ascii_lowercase(), title.to_string());
        let thumb = frame.to_grayscale_64x36();
        let window_switched = self.last_window.as_ref() != Some(&cur_win);
        let (mad, coarse_diff, changed) = if window_switched {
            (255.0, 255.0, true)
        } else if let Some(prev) = &self.last_thumb {
            let mad = frame_luma_diff(prev, &thumb);
            let coarse = coarse_difference(prev, &thumb);
            (mad, coarse, mad > self.change_threshold)
        } else {
            (255.0, 255.0, true)
        };
        self.last_window = Some(cur_win);
        self.last_thumb = Some(thumb);
        self.last_at = Some(Instant::now());
        FrameChange {
            changed,
            window_switched,
            mad,
            coarse_diff,
        }
    }

    /// Snapshots what she was looking at when she started thinking of a line.
    pub fn mark(&self, process: &str, title: &str) -> ScreenMark {
        let key = (process.to_ascii_lowercase(), title.to_string());
        let fresh = self
            .last_at
            .map(|t| t.elapsed().as_secs_f64() < THUMB_STALE_SECS)
            .unwrap_or(false);
        let thumb = if fresh && self.last_window.as_ref() == Some(&key) {
            self.last_thumb
        } else {
            None
        };
        ScreenMark {
            process: key.0,
            title: key.1,
            thumb,
        }
    }

    /// Snapshots the most recently observed `(process, title)` + thumbnail, if any.
    pub fn mark_latest(&self) -> Option<ScreenMark> {
        let (proc_name, title) = self.last_window.as_ref()?;
        Some(self.mark(proc_name, title))
    }

    /// Returns the most recently observed `(process, title)` pair.
    pub fn latest_window(&self) -> Option<(&str, &str)> {
        self.last_window
            .as_ref()
            .map(|(p, t)| (p.as_str(), t.as_str()))
    }

    /// Checks before first spoken audio whether the screen drifted away from `mark`.
    pub fn check_drift(
        &self,
        mark: &ScreenMark,
        current_process: &str,
        current_title: &str,
    ) -> DriftResult {
        let proc_lower = current_process.to_ascii_lowercase();
        if is_own_process(&proc_lower) {
            return DriftResult {
                kind: DriftKind::None,
                diff: 0.0,
            };
        }
        if proc_lower != mark.process || current_title != mark.title {
            return DriftResult {
                kind: DriftKind::WindowChanged,
                diff: 0.0,
            };
        }
        let fresh = self
            .last_at
            .map(|t| t.elapsed().as_secs_f64() < THUMB_STALE_SECS)
            .unwrap_or(false);
        if let (Some(prev), Some(cur)) = (mark.thumb.as_ref(), self.last_thumb.as_ref()) {
            if fresh {
                let diff = coarse_difference(prev, cur);
                return DriftResult {
                    kind: if diff > self.drift_threshold {
                        DriftKind::PictureChanged
                    } else {
                        DriftKind::None
                    },
                    diff,
                };
            }
        }
        DriftResult {
            kind: DriftKind::None,
            diff: 0.0,
        }
    }
}

// -- Dual-Tower SigLIP2 CPU ONNX zero-shot semantic vision (0 MiB VRAM) -------

pub struct OnDemandVisionGate {
    policy: Arc<PolicyAuthority>,
    cooldown: Duration,
    last_capture: Mutex<Option<Instant>>,
}

impl OnDemandVisionGate {
    pub fn with_policy_authority(policy: Arc<PolicyAuthority>, cooldown_secs: f32) -> Self {
        Self {
            policy,
            cooldown: Duration::from_secs_f32(cooldown_secs.max(0.0)),
            last_capture: Mutex::new(None),
        }
    }

    pub fn new(sees_screen: bool, cooldown_secs: f32) -> Self {
        let mut hw = wife_mind::policy::HardwareMasterPolicy::default();
        hw.sees_screen = sees_screen;
        Self::with_policy_authority(
            Arc::new(PolicyAuthority::new(hw, Default::default())),
            cooldown_secs,
        )
    }

    pub fn sees_screen(&self) -> bool {
        self.policy.snapshot().preferences.sees_screen
    }

    pub fn should_attach_screen(&self, explicit_request: bool) -> bool {
        if !self.sees_screen() {
            return false;
        }
        if explicit_request {
            return true;
        }
        let guard = self.last_capture.lock();
        match *guard {
            None => true,
            Some(t) => t.elapsed() >= self.cooldown,
        }
    }

    /// Hard host gate combining `PreferencePolicy` (`sees_screen` + process blacklist) with cooldown.
    pub fn should_attach_screen_for(
        &self,
        policy: &PreferencePolicy,
        process: &str,
        title: &str,
        explicit_request: bool,
    ) -> bool {
        if is_own_process(process) || capture_window(policy, process, title).is_err() {
            return false;
        }
        self.should_attach_screen(explicit_request)
    }
}

// -- Incremental dirty-region ROI tracker for PP-OCRv6 ------------------------

const OCR_TILE_X: usize = 32;
const OCR_TILE_Y: usize = 18;
const OCR_TILE_DIFF_THRESH: f32 = 10.0;

#[derive(Default)]
struct OcrDirtyTracker {
    process: String,
    title: String,
    width: u32,
    height: u32,
    tile_luma: Vec<f32>,
    cached_lines: Vec<OcrLine>,
}

impl OcrDirtyTracker {
    fn reset(&mut self) {
        self.process.clear();
        self.title.clear();
        self.width = 0;
        self.height = 0;
        self.tile_luma.clear();
        self.cached_lines.clear();
    }

    fn compute_tiles(frame: &RgbFrame) -> Vec<f32> {
        let mut tiles = vec![0.0f32; OCR_TILE_X * OCR_TILE_Y];
        if frame.width == 0 || frame.height == 0 {
            return tiles;
        }
        for ty in 0..OCR_TILE_Y {
            let y = (((ty as f32 + 0.5) * frame.height as f32) / OCR_TILE_Y as f32)
                .clamp(0.0, (frame.height - 1) as f32) as u32;
            for tx in 0..OCR_TILE_X {
                let x = (((tx as f32 + 0.5) * frame.width as f32) / OCR_TILE_X as f32)
                    .clamp(0.0, (frame.width - 1) as f32) as u32;
                tiles[ty * OCR_TILE_X + tx] = frame.luma_at(x, y);
            }
        }
        tiles
    }

    /// Returns `Some((x0, y0, x1, y1))` when a localized dirty ROI (`< 45%` of screen area)
    /// changed on the same window/resolution, allowing incremental ROI-only OCR instead of a
    /// full-frame pass. Returns `None` when a full-frame OCR pass is required.
    fn localized_dirty_roi(
        &self,
        process: &str,
        title: &str,
        frame: &RgbFrame,
        new_tiles: &[f32],
    ) -> Option<(u32, u32, u32, u32)> {
        if self.tile_luma.len() != new_tiles.len()
            || self.cached_lines.is_empty()
            || self.process != process
            || self.title != title
            || self.width != frame.width
            || self.height != frame.height
        {
            return None;
        }
        let mut min_tx = OCR_TILE_X;
        let mut min_ty = OCR_TILE_Y;
        let mut max_tx = 0usize;
        let mut max_ty = 0usize;
        let mut dirty_tiles = 0usize;
        for ty in 0..OCR_TILE_Y {
            for tx in 0..OCR_TILE_X {
                let i = ty * OCR_TILE_X + tx;
                if (self.tile_luma[i] - new_tiles[i]).abs() >= OCR_TILE_DIFF_THRESH {
                    dirty_tiles += 1;
                    min_tx = min_tx.min(tx);
                    min_ty = min_ty.min(ty);
                    max_tx = max_tx.max(tx);
                    max_ty = max_ty.max(ty);
                }
            }
        }
        if dirty_tiles == 0 {
            return Some((0, 0, 0, 0));
        }
        let bbox_tiles = (max_tx - min_tx + 1) * (max_ty - min_ty + 1);
        if bbox_tiles * 100 >= OCR_TILE_X * OCR_TILE_Y * 45 {
            return None;
        }
        let pad = 24u32;
        let x0 = ((min_tx as u32 * frame.width) / OCR_TILE_X as u32).saturating_sub(pad);
        let y0 = ((min_ty as u32 * frame.height) / OCR_TILE_Y as u32).saturating_sub(pad);
        let x1 = (((max_tx as u32 + 1) * frame.width).div_ceil(OCR_TILE_X as u32) + pad)
            .min(frame.width);
        let y1 = (((max_ty as u32 + 1) * frame.height).div_ceil(OCR_TILE_Y as u32) + pad)
            .min(frame.height);
        (x1 > x0 && y1 > y0).then_some((x0, y0, x1, y1))
    }

    fn update_full(&mut self, process: &str, title: &str, frame: &RgbFrame, tiles: Vec<f32>, lines: Vec<OcrLine>) {
        self.process.clear();
        self.process.push_str(process);
        self.title.clear();
        self.title.push_str(title);
        self.width = frame.width;
        self.height = frame.height;
        self.tile_luma = tiles;
        self.cached_lines = lines;
    }

    fn merge_roi(&mut self, roi: (u32, u32, u32, u32), tiles: Vec<f32>, roi_lines: Vec<OcrLine>) -> Vec<OcrLine> {
        let (rx0, ry0, rx1, ry1) = (roi.0 as i32, roi.1 as i32, roi.2 as i32, roi.3 as i32);
        let mut merged: Vec<OcrLine> = self
            .cached_lines
            .iter()
            .filter(|l| {
                let lx1 = l.x + l.w;
                let ly1 = l.y + l.h;
                lx1 <= rx0 || l.x >= rx1 || ly1 <= ry0 || l.y >= ry1
            })
            .cloned()
            .collect();
        for mut line in roi_lines {
            line.x += rx0;
            line.y += ry0;
            merged.push(line);
        }
        self.tile_luma = tiles;
        self.cached_lines = merged.clone();
        merged
    }
}

// -- End-to-end policy-enforced vision pipeline -------------------------------

#[derive(Debug, Clone)]
pub struct VisionGlance {
    pub skipped_reason: Option<&'static str>,
    pub changed: bool,
    pub frame_mad: f32,
    pub redacted_title: String,
    pub ocr_text: String,
    /// Structured OCR lines preserving `(x, y, w, h, score, text)` coordinates.
    pub ocr_lines: Vec<OcrLine>,
    pub image_embedding: Option<Vec<f32>>,
    /// Zero-shot semantic scene tags from Dual-Tower SigLIP2 (`logits_per_image`).
    pub semantic_tags: Vec<Siglip2SemanticTag>,
    pub attach_to_vlm: bool,
    pub captured_frame: Option<RgbFrame>,
    pub focus: Option<(i32, i32)>,
    pub transition: ScreenTransition,
}

impl VisionGlance {
    fn skipped(reason: &'static str) -> Self {
        Self {
            skipped_reason: Some(reason),
            changed: false,
            frame_mad: 0.0,
            redacted_title: String::new(),
            ocr_text: String::new(),
            ocr_lines: Vec::new(),
            image_embedding: None,
            semantic_tags: Vec::new(),
            attach_to_vlm: false,
            captured_frame: None,
            focus: None,
            transition: Default::default(),
        }
    }

    /// Return clean separate frames `[whole_resized, cursor_roi_1to1]` for multi-span 3D M-RoPE
    /// without stitching an artificial 4px black separator bar.
    pub fn detail_frames(&self) -> Vec<RgbFrame> {
        let Some(source) = self.captured_frame.as_ref() else {
            return Vec::new();
        };
        if source.width <= 1280 && source.height <= 900 {
            return vec![source.clone()];
        }
        let scale = (1280. / source.width as f64).min(900. / source.height as f64);
        let whole = source.resize_bilinear(
            ((source.width as f64 * scale).round() as u32).max(1),
            ((source.height as f64 * scale).round() as u32).max(1),
        );
        let mut out = vec![whole];
        if let Some((x, y)) = self.focus {
            if let Some(detail) = crop_cursor_roi_1to1(source, x, y, 0, 0) {
                out.push(detail);
            }
        }
        out
    }
}

/// Orchestrates screen capture, frame-drift gating, OCR, Dual-Tower SigLIP2 semantic tagging,
/// and on-demand VLM attachment under strict `PreferencePolicy` privacy enforcement.
pub struct VisionPipeline {
    capturer: Arc<dyn ScreenCapturer>,
    pub drift: FrameDriftDetector,
    pub delta: ScreenFrameDeltaDetector,
    pub gate: OnDemandVisionGate,
    ocr: Option<Arc<dyn OcrReader>>,
    ocr_dirty: OcrDirtyTracker,
    siglip2: Option<Arc<Siglip2ImageEmbedder>>,
}

impl VisionPipeline {
    pub fn new(
        capturer: Arc<dyn ScreenCapturer>,
        gate: OnDemandVisionGate,
        ocr: Option<Arc<dyn OcrReader>>,
        siglip2: Option<Arc<Siglip2ImageEmbedder>>,
    ) -> Self {
        Self {
            capturer,
            drift: FrameDriftDetector::default(),
            delta: ScreenFrameDeltaDetector::default(),
            gate,
            ocr,
            ocr_dirty: OcrDirtyTracker::default(),
            siglip2,
        }
    }

    /// Runs one screen glance with hard `PreferencePolicy` gates before touching pixels or OCR.
    pub fn glance(
        &mut self,
        policy: &PreferencePolicy,
        process: &str,
        title: &str,
        explicit_look: bool,
    ) -> Result<VisionGlance> {
        self.glance_inner(&GlanceInnerReq { policy, process, title, explicit_look, cursor_override: None }, || {
            capture_window(policy, process, title)
        })
    }

    /// Runs one screen glance with an explicitly injected window-relative cursor position
    /// (deterministic for offline tests or callers that already queried `GetCursorPos`).
    pub fn glance_with_cursor(
        &mut self,
        policy: &PreferencePolicy,
        process: &str,
        title: &str,
        explicit_look: bool,
        cursor_xy: Option<(i32, i32)>,
    ) -> Result<VisionGlance> {
        self.glance_inner(&GlanceInnerReq { policy, process, title, explicit_look, cursor_override: Some(cursor_xy) }, || {
            capture_window(policy, process, title)
        })
    }

    fn glance_inner(
        &mut self,
        req: &GlanceInnerReq<'_>,
        verify: impl Fn() -> std::result::Result<Option<ForegroundSnapshot>, &'static str>,
    ) -> Result<VisionGlance> {
        let GlanceInnerReq {
            policy,
            process,
            title,
            explicit_look,
            cursor_override,
        } = *req;
        let check = || {
            if !policy.sees_screen {
                return Err("sees_screen_off");
            }
            if is_own_process(process) {
                return Err("own_process");
            }
            verify()
        };
        let before = match check() {
            Ok(window) => window,
            Err(reason) => {
                self.drift.reset();
                self.delta.reset();
                self.ocr_dirty.reset();
                return Ok(VisionGlance::skipped(reason));
            }
        };
        let Some((rect, frame)) = self.capturer.capture_foreground()? else {
            self.drift.reset();
            self.delta.reset();
            self.ocr_dirty.reset();
            return Ok(VisionGlance::skipped("no_window"));
        };
        // Tabs or focus may switch during GDI capture; do not even retain the thumbnail if re-verification fails.
        if check() != Ok(before) {
            self.drift.reset();
            self.delta.reset();
            self.ocr_dirty.reset();
            return Ok(VisionGlance::skipped("window_changed"));
        }
        let change = self.drift.observe(process, title, &frame);
        if !change.changed && !explicit_look {
            return Ok(VisionGlance {
                skipped_reason: Some("static_frame"),
                changed: false,
                frame_mad: change.mad,
                redacted_title: policy.redact_window_title(title),
                ocr_text: String::new(),
                ocr_lines: Vec::new(),
                image_embedding: None,
                semantic_tags: Vec::new(),
                attach_to_vlm: false,
                captured_frame: None,
                focus: None,
                transition: Default::default(),
            });
        }

        let cursor_xy = match cursor_override {
            Some(explicit) => explicit,
            None if cfg!(test) => None,
            None => cursor_screen_pos().and_then(|pos| cursor_relative_to_rect(pos, rect)),
        };

        let redacted_title = policy.redact_window_title(title);
        let (ocr_text, ocr_lines) = if ocr_policy_allowed(policy, process, title) {
            if let Some(reader) = &self.ocr {
                if reader.is_ready() {
                    let browser = is_browser_process(process);
                    let tiles = OcrDirtyTracker::compute_tiles(&frame);
                    let raw_lines = if let Some(roi) =
                        self.ocr_dirty.localized_dirty_roi(process, title, &frame, &tiles)
                    {
                        if roi == (0, 0, 0, 0) {
                            self.ocr_dirty.cached_lines.clone()
                        } else if let Some(crop) = frame.crop(roi.0, roi.1, roi.2, roi.3) {
                            let local_cursor = cursor_xy
                                .map(|(cx, cy)| (cx - roi.0 as i32, cy - roi.1 as i32));
                            let roi_lines = reader
                                .read_lines_focused(&crop, browser, local_cursor)
                                .unwrap_or_else(|e| {
                                    tracing::warn!("screen ROI OCR failed: {e:#}");
                                    Vec::new()
                                });
                            self.ocr_dirty.merge_roi(roi, tiles, roi_lines)
                        } else {
                            let full = reader
                                .read_lines_focused(&frame, browser, cursor_xy)
                                .unwrap_or_default();
                            self.ocr_dirty.update_full(process, title, &frame, tiles, full.clone());
                            full
                        }
                    } else {
                        let full = reader
                            .read_lines_focused(&frame, browser, cursor_xy)
                            .unwrap_or_else(|e| {
                                tracing::warn!("screen OCR failed: {e:#}");
                                Vec::new()
                            });
                        self.ocr_dirty.update_full(process, title, &frame, tiles, full.clone());
                        full
                    };
                    let tiered = rank_ocr_by_cursor(
                        &raw_lines,
                        frame.width,
                        frame.height,
                        browser,
                        cursor_xy,
                    );
                    let text = redact_tiered_ocr(&tiered, policy);
                    tracing::debug!(lines = raw_lines.len(), chars = text.chars().count(), "screen OCR filtered");
                    (text, raw_lines)
                } else {
                    (String::new(), Vec::new())
                }
            } else {
                (String::new(), Vec::new())
            }
        } else {
            tracing::debug!(enabled = policy.screen_text_enabled, "screen OCR disabled by sensory or privacy policy");
            (String::new(), Vec::new())
        };

        let (image_embedding, semantic_tags) = match &self.siglip2 {
            Some(emb) if emb.is_available() => match emb.classify_frame(&frame) {
                Ok(out) => (Some(out.embedding), out.semantic_tags),
                Err(e) => {
                    tracing::warn!("screen SigLIP2 classification failed: {e:#}");
                    (None, Vec::new())
                }
            },
            _ => (None, Vec::new()),
        };

        let attach_to_vlm =
            self.gate
                .should_attach_screen_for(policy, process, title, explicit_look);
        if attach_to_vlm {
            *self.gate.last_capture.lock() = Some(Instant::now());
        }

        Ok(VisionGlance {
            skipped_reason: None,
            changed: change.changed,
            frame_mad: change.mad,
            redacted_title,
            ocr_text,
            ocr_lines,
            image_embedding,
            semantic_tags,
            attach_to_vlm,
            focus: cursor_xy,
            transition: self.delta.observe(process, title, &frame, change, Instant::now()),
            captured_frame: Some(frame),
        })
    }
}

/// Raw cursor, screen delta, and window-switch rhythm. The model viewing it judges what the screen represents.
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize)]
pub struct ScreenTransition {
    pub switched: bool,
    pub returned: bool,
    pub switches: usize,
    pub color_change: f32,
    pub previous_gap_ms: Option<u64>,
}

#[derive(Default)]
pub struct ScreenFrameDeltaDetector {
    windows: VecDeque<(Instant, String, String)>,
    last: Option<(Instant, f32)>,
}

impl ScreenFrameDeltaDetector {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
    fn observe(
        &mut self,
        process: &str,
        title: &str,
        frame: &RgbFrame,
        change: FrameChange,
        now: Instant,
    ) -> ScreenTransition {
        self.windows.retain(|(t, _, _)| now.saturating_duration_since(*t).as_secs() < 90);
        let switched = change.window_switched && self.last.is_some();
        let returned = switched && self.windows.iter().any(|(_, p, t)| p == process && t == title);
        if change.window_switched || self.windows.is_empty() {
            if self.windows.len() == 32 {
                self.windows.pop_front();
            }
            self.windows.push_back((now, process.into(), title.into()));
        }
        let saturation = mean_rgb_saturation(frame);
        let previous = self.last.replace((now, saturation));
        ScreenTransition {
            switched,
            returned,
            switches: self.windows.len().saturating_sub(1),
            color_change: previous.filter(|_| !switched).map_or(0., |(_, v)| saturation - v),
            previous_gap_ms: previous.map(|(t, _)| now.saturating_duration_since(t).as_millis() as u64),
        }
    }
}

impl VisionGlance {
    /// Keeps the full window; when explicitly inspecting closely, attaches an extra native-resolution crop around the pointer below.
    pub fn with_detail(&self) -> Option<RgbFrame> {
        let (x, y) = self.focus?;
        let source = self.captured_frame.as_ref()?;
        if source.width <= 1280 && source.height <= 900 {
            return None;
        }
        let detail = crop_cursor_roi_1to1(source, x, y, 0, 0)?;
        let scale = (1280. / source.width as f64).min(900. / source.height as f64);
        let whole = source.resize_bilinear(
            ((source.width as f64 * scale).round() as u32).max(1),
            ((source.height as f64 * scale).round() as u32).max(1),
        );
        let width = whole.width.max(detail.width);
        let height = whole.height + detail.height + 4;
        let mut rgb = vec![0; (width * height * 3) as usize];
        for (image, start) in [(&whole, 0), (&detail, whole.height + 4)] {
            let x = (width - image.width) / 2;
            for (row, src) in image.rgb.chunks_exact(image.width as usize * 3).enumerate() {
                let offset = ((row + start as usize) * width as usize + x as usize) * 3;
                rgb[offset..offset + src.len()].copy_from_slice(src);
            }
        }
        RgbFrame::new(width, height, rgb).ok()
    }
}

/// Computes mean HSV saturation (`0.0..=1.0`) over a fast strided sample grid of `frame`.
pub fn mean_rgb_saturation(frame: &RgbFrame) -> f32 {
    if frame.width == 0 || frame.height == 0 {
        return 0.0;
    }
    let step_x = (frame.width / 64).max(1);
    let step_y = (frame.height / 36).max(1);
    let mut sum = 0.0f32;
    let mut count = 0usize;
    let mut y = 0u32;
    while y < frame.height {
        let mut x = 0u32;
        while x < frame.width {
            let idx = ((y * frame.width + x) * 3) as usize;
            let r = frame.rgb[idx] as f32;
            let g = frame.rgb[idx + 1] as f32;
            let b = frame.rgb[idx + 2] as f32;
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            if max_c > 0.0 {
                sum += (max_c - min_c) / max_c;
            }
            count += 1;
            x += step_x;
        }
        y += step_y;
    }
    if count == 0 {
        0.0
    } else {
        sum / count as f32
    }
}

// -- Silent micro-expression vision sensing (smile / frown / sigh) and false-positive gate --

/// Silent micro-expression cue recognized in the camera frame.
struct GlanceInnerReq<'a> {
    policy: &'a PreferencePolicy,
    process: &'a str,
    title: &'a str,
    explicit_look: bool,
    cursor_override: Option<Option<(i32, i32)>>,
}

fn screen_unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Optional foreground window provider (defaults to live Win32 `foreground_window`).
pub type ForegroundProvider = Arc<dyn Fn() -> ForegroundSnapshot + Send + Sync>;

/// Typed configuration for `ScreenSense::with_config` (<= 5 fields, zero positional bools).
pub struct ScreenSenseConfig {
    pub policy: Option<Arc<PolicyAuthority>>,
    pub poll_interval: Duration,
    pub is_busy: Option<Arc<AtomicBool>>,
    pub foreground_provider: Option<ForegroundProvider>,
    pub condenser: Option<Arc<dyn TextCondenser>>,
}

impl Default for ScreenSenseConfig {
    fn default() -> Self {
        Self {
            policy: None,
            poll_interval: Duration::from_secs(2),
            is_busy: None,
            foreground_provider: None,
            condenser: None,
        }
    }
}

struct ScreenWakeState {
    explicit_requested: bool,
}

struct ScreenCore {
    world: Arc<LiveWorld>,
    pipeline: Arc<Mutex<VisionPipeline>>,
    vlm: Option<Arc<dyn ImageSemantic>>,
    condenser: Option<Arc<dyn TextCondenser>>,
    policy: Arc<PolicyAuthority>,
    is_busy: Option<Arc<AtomicBool>>,
    foreground_provider: ForegroundProvider,
    poll_interval: Duration,
    running: AtomicBool,
    cancel: AtomicBool,
    health: RwLock<CapabilityHealth>,
}

impl ScreenCore {
    fn clear_stale_screen_state(&self) {
        {
            let mut pipe = self.pipeline.lock();
            pipe.drift.reset();
            pipe.delta.reset();
            pipe.ocr_dirty.reset();
        }
        self.world.clear_sense_slot(SenseSlotId::ScreenVision);
        self.world.clear_sense_slot(SenseSlotId::ScreenOcr);
        self.world.clear_sense_slot(SenseSlotId::ScreenDelta);
        self.world.clear_sense_slot(SenseSlotId::ScreenTrend);
        self.world.clear_latest_screen_frame();
        self.world.reset_screen_drift();
        self.world.spatiotemporal().clear_domain(SenseDomain::Screen);
    }

    fn effective_policy(&self) -> PreferencePolicy {
        self.policy.snapshot().preferences.clone()
    }

    fn on_policy_update(&self, effective: &EffectivePolicy) {
        let p = &effective.preferences;
        self.world
            .set_source_enabled(FrameSource::Screen, p.sees_screen);
        if !p.sees_screen {
            self.clear_stale_screen_state();
            return;
        }
        if !p.screen_text_enabled {
            self.world.clear_sense_slot(SenseSlotId::ScreenOcr);
        }
        let fg = (self.foreground_provider)();
        if p.blocks_window(&fg.process, &fg.title) {
            self.clear_stale_screen_state();
        }
    }

    fn observe_glance(
        &self,
        snap: &ForegroundSnapshot,
        policy: &PreferencePolicy,
        explicit_request: bool,
        at: f64,
    ) -> Result<VisionGlance> {
        if !self.running.load(Ordering::Acquire) {
            bail!("screen sense stopped");
        }
        if !policy.sees_screen {
            self.clear_stale_screen_state();
            return Ok(VisionGlance::skipped("sees_screen_off"));
        }
        let stamp = self.world.start_capture(FrameSource::Screen);
        let glance = self
            .pipeline
            .lock()
            .glance(policy, &snap.process, &snap.title, explicit_request)
            .inspect_err(|_| self.clear_stale_screen_state())?;
        if let Some(reason) = glance.skipped_reason {
            if reason == "static_frame" {
                if self.world.is_user_active(at) {
                    let st_events = self.world.spatiotemporal().note_screen_static(at);
                    if !st_events.is_empty() {
                        self.world.emit_spatiotemporal_observations(st_events);
                    }
                }
            } else {
                self.clear_stale_screen_state();
            }
            return Ok(glance);
        }
        let Some(ref frame) = glance.captured_frame else {
            return Ok(glance);
        };
        let frame_arc = Arc::new(frame.clone());
        if !self.world.store_frame(stamp, Arc::clone(&frame_arc), at) {
            return Ok(VisionGlance::skipped("capture_invalidated"));
        }
        self.world
            .observe_screen_drift(&snap.process, &snap.title, &frame_arc);

        let ocr_budget = ServicesSpec::global().screen.vlm_budget_chars;
        if let Some(clean_ocr) = clean_sensor_line(&glance.ocr_text) {
            self.world.set_sense_value(
                SenseSlotId::ScreenOcr,
                SlotValue::ScreenOcr {
                    text: clamp_chars(&clean_ocr, ocr_budget),
                },
                at,
            );
        } else if !policy.screen_text_enabled {
            self.world.clear_sense_slot(SenseSlotId::ScreenOcr);
        }

        if glance.transition.switched {
            self.world.set_sense_value(
                SenseSlotId::ScreenDelta,
                SlotValue::ScreenDelta {
                    change: FrameChangeKind::Window,
                },
                at,
            );
        } else if glance.changed {
            self.world.set_sense_value(
                SenseSlotId::ScreenDelta,
                SlotValue::ScreenDelta {
                    change: FrameChangeKind::Scene,
                },
                at,
            );
        }

        let mut screen_summary = String::new();
        if let Some(ref vlm) = self.vlm {
            if glance.attach_to_vlm || explicit_request {
                let prompt = wife_i18n::global()
                    .her()
                    .text(wife_i18n::PromptKey::AuxVlmScreen)
                    .into_string();
                let raw_desc = vlm.describe_rgb(&frame_arc, &prompt)?;
                if let Some(clean_desc) = clean_sensor_line(&raw_desc) {
                    let bounded = clamp_chars(&clean_desc, ocr_budget);
                    screen_summary = bounded.clone();
                    self.world.set_sense_value(
                        SenseSlotId::ScreenVision,
                        SlotValue::ScreenVision {
                            description: bounded,
                        },
                        at,
                    );
                }
            } else if !glance.semantic_tags.is_empty() {
                let summary = glance
                    .semantic_tags
                    .iter()
                    .take(3)
                    .map(|t| t.label.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                if let Some(clean_tags) = clean_sensor_line(&summary) {
                    let bounded = clamp_chars(&clean_tags, ocr_budget);
                    screen_summary = bounded.clone();
                    self.world.set_sense_value(
                        SenseSlotId::ScreenVision,
                        SlotValue::ScreenVision {
                            description: bounded,
                        },
                        at,
                    );
                }
            }
            *self.health.write() = CapabilityHealth::Active;
            self.world
                .set_health("sense.screen", CapabilityHealth::Active);
        } else {
            let reason = "screen ImageSemantic VLM unavailable";
            *self.health.write() = CapabilityHealth::unavailable(reason);
            self.world
                .set_health("sense.screen", CapabilityHealth::unavailable(reason));
        }

        if let Some(ref condenser) = self.condenser {
            let summary_for_cp = if !screen_summary.is_empty() {
                screen_summary
            } else {
                clamp_chars(&glance.ocr_text, ocr_budget)
            };
            if !summary_for_cp.trim().is_empty() {
                if let Ok(Some(sem_obs)) = self
                    .world
                    .spatiotemporal()
                    .evaluate_text_semantic_checkpoint(&TextSemanticCheckpointInput {
                        domain: SenseDomain::Screen,
                        current_summary: &summary_for_cp,
                        condenser: condenser.as_ref(),
                        cancel: &self.cancel,
                        at,
                    })
                {
                    self.world.emit_spatiotemporal_observations(vec![sem_obs]);
                }
            }
        }

        // Single authoritative pulse per glance (avoids double subconscious evaluation).
        self.world.emit_pulse(SensoryPulse::ScreenFrame {
            frame: frame_arc,
            process: snap.process.clone(),
            title: glance.redacted_title.clone(),
            ocr: glance.ocr_text.clone(),
            at,
        });
        Ok(glance)
    }

    fn worker_step(&self, explicit_request: bool, now: f64) {
        if self
            .is_busy
            .as_ref()
            .is_some_and(|b| b.load(Ordering::Acquire))
            && !explicit_request
        {
            return;
        }
        let policy = self.effective_policy();
        if !policy.sees_screen {
            self.clear_stale_screen_state();
            return;
        }
        let fg = (self.foreground_provider)();
        if is_own_process(&fg.process) || capture_window(&policy, &fg.process, &fg.title).is_err() {
            self.clear_stale_screen_state();
            return;
        }
        if let Err(e) = self.observe_glance(&fg, &policy, explicit_request, now) {
            tracing::warn!("screen worker glance failed: {e:#}");
        }
    }
}

/// Plug-and-play screen sense writing `SlotId::{ScreenVision, ScreenOcr, ScreenDelta}` and
/// broadcasting zero-copy `SensoryPulse::ScreenFrame(Arc<RgbFrame>)` + `SensoryPulse::ScreenChanged`.
pub struct ScreenSense {
    core: Arc<ScreenCore>,
    wake: Arc<(StdMutex<ScreenWakeState>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl ScreenSense {
    pub fn new(
        world: Arc<LiveWorld>,
        pipeline: Arc<Mutex<VisionPipeline>>,
        vlm: Option<Arc<dyn ImageSemantic>>,
    ) -> Self {
        Self::with_config(world, pipeline, vlm, ScreenSenseConfig::default())
    }

    /// Construct `ScreenSense` with explicit policy, poll interval, busy guard, and foreground provider.
    pub fn with_config(
        world: Arc<LiveWorld>,
        pipeline: Arc<Mutex<VisionPipeline>>,
        vlm: Option<Arc<dyn ImageSemantic>>,
        config: ScreenSenseConfig,
    ) -> Self {
        let health = if vlm.is_some() {
            CapabilityHealth::Active
        } else {
            CapabilityHealth::unavailable("screen ImageSemantic VLM unavailable")
        };
        world.set_health("sense.screen", health.clone());
        let policy = config
            .policy
            .unwrap_or_else(|| Arc::clone(&pipeline.lock().gate.policy));
        let core = Arc::new(ScreenCore {
            world,
            pipeline,
            vlm,
            condenser: config.condenser,
            policy,
            is_busy: config.is_busy,
            foreground_provider: config
                .foreground_provider
                .unwrap_or_else(|| Arc::new(foreground_window)),
            poll_interval: config.poll_interval.max(Duration::from_millis(20)),
            running: AtomicBool::new(true),
            cancel: AtomicBool::new(false),
            health: RwLock::new(health),
        });
        Self {
            core,
            wake: Arc::new((
                StdMutex::new(ScreenWakeState {
                    explicit_requested: false,
                }),
                Condvar::new(),
            )),
            worker: Mutex::new(None),
        }
    }

    pub fn pipeline(&self) -> &Arc<Mutex<VisionPipeline>> {
        &self.core.pipeline
    }

    /// Active revocation handler invoked whenever `PolicyAuthority` updates.
    pub fn on_policy_update(&self, effective: &EffectivePolicy) {
        self.core.on_policy_update(effective);
    }

    /// Wake the background vision worker immediately for an on-demand explicit glance.
    pub fn request_glance(&self) {
        if let Ok(mut st) = self.wake.0.lock() {
            st.explicit_requested = true;
            self.wake.1.notify_all();
        }
    }

    /// Observe one screen glance and write `ScreenVision`, `ScreenOcr`, `ScreenDelta` into `LiveWorld`.
    pub fn observe_glance(
        &self,
        snap: &ForegroundSnapshot,
        policy: &PreferencePolicy,
        explicit_request: bool,
        at: f64,
    ) -> Result<VisionGlance> {
        self.core.observe_glance(snap, policy, explicit_request, at)
    }
}

impl SenseSocket for ScreenSense {
    fn id(&self) -> SenseId {
        SenseId::Screen
    }

    fn name(&self) -> &'static str {
        "sense.screen"
    }

    fn health(&self) -> CapabilityHealth {
        self.core.health.read().clone()
    }

    fn start(&self) -> Result<()> {
        if self.core.vlm.is_none() {
            let reason = "screen ImageSemantic VLM unavailable";
            *self.core.health.write() = CapabilityHealth::unavailable(reason);
            self.core
                .world
                .set_health("sense.screen", CapabilityHealth::unavailable(reason));
            bail!("{reason}");
        }
        let mut guard = self.worker.lock();
        if guard.is_some() && self.core.running.load(Ordering::Acquire) {
            return Ok(());
        }
        self.core.running.store(true, Ordering::Release);
        let core = Arc::clone(&self.core);
        let wake = Arc::clone(&self.wake);
        let handle = std::thread::Builder::new()
            .name("screen-vision-worker".into())
            .spawn(move || {
                while core.running.load(Ordering::Acquire) {
                    let explicit = {
                        let Ok(mut st) = wake.0.lock() else {
                            break;
                        };
                        if !st.explicit_requested {
                            let Ok((next, _)) = wake.1.wait_timeout_while(
                                st,
                                core.poll_interval,
                                |s| core.running.load(Ordering::Acquire) && !s.explicit_requested,
                            ) else {
                                break;
                            };
                            st = next;
                        }
                        if !core.running.load(Ordering::Acquire) {
                            break;
                        }
                        std::mem::take(&mut st.explicit_requested)
                    };
                    core.worker_step(explicit, screen_unix_now());
                }
            })?;
        *guard = Some(handle);
        *self.core.health.write() = CapabilityHealth::Active;
        self.core
            .world
            .set_health("sense.screen", CapabilityHealth::Active);
        Ok(())
    }

    fn stop(&self) {
        self.core.cancel.store(true, Ordering::Release);
        self.core.running.store(false, Ordering::Release);
        self.wake.1.notify_all();
        if let Some(h) = self.worker.lock().take() {
            let _ = h.join();
        }
        self.core.clear_stale_screen_state();
        *self.core.health.write() = CapabilityHealth::DisabledByUser;
        self.core
            .world
            .set_health("sense.screen", CapabilityHealth::DisabledByUser);
    }
}

impl Drop for ScreenSense {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drivers::win32_screen::MockScreenCapturer;
    use crate::models::vision_ocr::MockOcrReader;

    struct FakeScreenVlm;
    impl ImageSemantic for FakeScreenVlm {
        fn describe_rgb(&self, _frame: &Arc<RgbFrame>, _prompt: &str) -> Result<String> {
            Ok("code editor open with Rust unit tests".into())
        }
    }

    #[test]
    fn screen_sense_worker_captures_and_respects_privacy_toggle() {
        let world = Arc::new(LiveWorld::new());
        let frame = RgbFrame::new(64, 36, vec![120u8; 64 * 36 * 3]).unwrap();
        let cap = Arc::new(MockScreenCapturer::from_frames(vec![frame]));
        let ocr = Arc::new(MockOcrReader::new(vec![OcrLine {
            text: "fn main()".into(),
            x: 4,
            y: 4,
            w: 40,
            h: 12,
            score: 0.99,
        }]));
        let policy = Arc::new(PolicyAuthority::new(
            wife_mind::policy::HardwareMasterPolicy {
                sees_screen: true,
                screen_text_enabled: true,
                ..Default::default()
            },
            Default::default(),
        ));

        let gate = OnDemandVisionGate::with_policy_authority(Arc::clone(&policy), 0.0);
        let pipe = Arc::new(Mutex::new(VisionPipeline::new(cap, gate, Some(ocr), None)));
        let sense = ScreenSense::with_config(
            Arc::clone(&world),
            pipe,
            Some(Arc::new(FakeScreenVlm)),
            ScreenSenseConfig {
                policy: Some(Arc::clone(&policy)),
                poll_interval: Duration::from_millis(30),
                is_busy: None,
                foreground_provider: Some(Arc::new(|| {
                    ForegroundSnapshot::new("code.exe", "editor.rs", false)
                })),
                condenser: None,
            },
        );

        sense.start().expect("screen worker starts");
        sense.request_glance();
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let now = screen_unix_now();
            if world.get_sense_value(SenseSlotId::ScreenVision, now).is_some()
                && world.get_sense_value(SenseSlotId::ScreenOcr, now).is_some()
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        let now = screen_unix_now();
        assert!(world.get_sense_value(SenseSlotId::ScreenVision, now).is_some());
        assert!(world.get_sense_value(SenseSlotId::ScreenOcr, now).is_some());
        assert!(world.latest_screen_frame(10.0, now).is_some());

        // Turn sees_screen OFF -> worker must clear stale screen slots & frame!
        let mut hw = policy.snapshot().hardware.clone();
        hw.sees_screen = false;
        policy.update_hardware(hw);
        sense.on_policy_update(&policy.snapshot());
        sense.request_glance();
        let deadline2 = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline2 {
            let t = screen_unix_now();
            if world.get_sense_value(SenseSlotId::ScreenVision, t).is_none()
                && world.latest_screen_frame(10.0, t).is_none()
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        let t = screen_unix_now();
        assert!(world.get_sense_value(SenseSlotId::ScreenVision, t).is_none());
        assert!(world.get_sense_value(SenseSlotId::ScreenOcr, t).is_none());
        assert!(world.latest_screen_frame(10.0, t).is_none());
        sense.stop();
        assert_eq!(sense.health(), CapabilityHealth::DisabledByUser);
    }

    #[test]
    fn screen_sense_wires_text_semantic_checkpoint_via_condenser() {
        use crate::models::traits::TextCondenser;
        use crate::senses::spatiotemporal::SenseDomain;
        use std::sync::atomic::AtomicUsize;

        struct ScreenCheckpointCondenser {
            calls: AtomicUsize,
            saw_camera_prompt: AtomicBool,
        }
        impl TextCondenser for ScreenCheckpointCondenser {
            fn condense(
                &self,
                _existing_gist: &str,
                _new_lines: &[String],
                _char_budget: usize,
                _cancel: &AtomicBool,
            ) -> Result<String> {
                Ok(String::new())
            }
            fn analyze_json_with_schema(
                &self,
                prompt: &str,
                schema: serde_json::Value,
                _cancel: &AtomicBool,
            ) -> Result<String> {
                assert!(schema.get("required").is_some());
                let cam_cue = wife_i18n::global()
                    .her()
                    .text(wife_i18n::PromptKey::VisionCueCameraFmt)
                    .into_string();
                if !cam_cue.is_empty() && prompt.contains(&cam_cue) {
                    self.saw_camera_prompt.store(true, Ordering::SeqCst);
                }
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(r#"{"changed":false,"stagnant":true,"salience":0.82,"subject_key":"compile_error","observation":"stuck_on_same_build_error_70m","anchor_summary":"rust compiler error E0308"}"#.into())
            }
        }

        let world = Arc::new(LiveWorld::new());
        let mut rx = world.subscribe();
        let f1 = RgbFrame::new(64, 36, vec![80u8; 64 * 36 * 3]).unwrap();
        let f2 = RgbFrame::new(64, 36, vec![160u8; 64 * 36 * 3]).unwrap();
        let cap = Arc::new(MockScreenCapturer::from_frames(vec![f1, f2]));
        let gate = OnDemandVisionGate::new(true, 0.0);
        let pipe = Arc::new(Mutex::new(VisionPipeline::new(cap, gate, None, None)));
        let condenser = Arc::new(ScreenCheckpointCondenser {
            calls: AtomicUsize::new(0),
            saw_camera_prompt: AtomicBool::new(false),
        });
        let sense = ScreenSense::with_config(
            Arc::clone(&world),
            pipe,
            Some(Arc::new(FakeScreenVlm)),
            ScreenSenseConfig {
                policy: None,
                poll_interval: Duration::from_millis(50),
                is_busy: None,
                foreground_provider: None,
                condenser: Some(Arc::clone(&condenser) as Arc<dyn TextCondenser>),
            },
        );
        let mut pol = PreferencePolicy::default();
        pol.sees_screen = true;
        let fg = ForegroundSnapshot::new("code.exe", "lib.rs", false);

        // First glance seeds anchor at t=100; second glance at t=4300 triggers semantic checkpoint!
        let _ = sense.observe_glance(&fg, &pol, true, 100.0).unwrap();
        let _ = sense.observe_glance(&fg, &pol, true, 4300.0).unwrap();

        assert_eq!(condenser.calls.load(Ordering::SeqCst), 1);
        assert!(!condenser.saw_camera_prompt.load(Ordering::SeqCst));
        let mut saw_screen_st = false;
        while let Ok(pulse) = rx.try_recv() {
            if let SensoryPulse::SpatiotemporalChange { domain, .. } = pulse {
                if domain == SenseDomain::Screen {
                    saw_screen_st = true;
                }
            }
        }
        assert!(saw_screen_st, "expected Screen SpatiotemporalChange pulse from condenser");
    }

    #[test]
    fn screen_stagnation_suppressed_while_user_away_35m_and_when_capture_goes_stale() {
        use crate::senses::spatiotemporal::SpatiotemporalKind;

        let world = Arc::new(LiveWorld::new());
        let same_frame = RgbFrame::new(64, 36, vec![110u8; 64 * 36 * 3]).unwrap();
        let cap = Arc::new(MockScreenCapturer::from_frames(vec![
            same_frame.clone(),
            same_frame.clone(),
            same_frame.clone(),
            same_frame,
        ]));
        let gate = OnDemandVisionGate::new(true, 0.0);
        let pipe = Arc::new(Mutex::new(VisionPipeline::new(cap, gate, None, None)));
        let sense = ScreenSense::with_config(
            Arc::clone(&world),
            pipe,
            Some(Arc::new(FakeScreenVlm)),
            ScreenSenseConfig::default(),
        );
        let mut pol = PreferencePolicy::default();
        pol.sees_screen = true;
        let fg = ForegroundSnapshot::new("code.exe", "lib.rs", false);

        // Active user at t=100 observes initial frame.
        world.record_user_activity(true, 100.0);
        let _ = sense.observe_glance(&fg, &pol, true, 100.0).unwrap();

        // User steps away at t=200 (screen unlocked) for 35 minutes.
        world.record_user_activity(false, 200.0);
        world.spatiotemporal().note_desktop_away();
        for t in [600.0, 1500.0, 2300.0] {
            let glance = sense.observe_glance(&fg, &pol, false, t).unwrap();
            assert_eq!(glance.skipped_reason, Some("static_frame"));
        }
        assert!(
            world
                .spatiotemporal()
                .active_observations(2300.0)
                .iter()
                .all(|o| o.kind != SpatiotemporalKind::ScreenStagnation),
            "static_frame polling while user is away must never emit ScreenStagnation"
        );
    }
}
