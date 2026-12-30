//! Layer 0 (`models/vision_ocr`): Pure CPU ONNX `PP-OCRv6-Small` screen text reader + privacy redaction (0 VRAM).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use parking_lot::Mutex;
use wife_core::cpu_topology::CpuLane;
use wife_core::privacy::redact;
use wife_infer::onnx_simd::{NativeOnnxSession, OnnxInput};
use wife_mind::preference_policy::PreferencePolicy;

use crate::models::downloader::{catalog_entry, slot_rel_dir};
use crate::models::rgb_frame::{
    dynamic_ocr_budget, dynamic_ocr_max_boxes, RgbFrame, RgbView, OCR_CURSOR_RADIUS_PX,
};
use crate::models::traits::OcrEngine;

pub const OCR_SCORE_FLOOR: f32 = 0.55;
pub const BROWSER_BAR_RATIO: f32 = 0.08;
pub const BROWSER_CORNER_X: f32 = 0.85;
pub const BROWSER_CORNER_Y: f32 = 0.14;

// -- Native PP-OCRv6 CPU ONNX screen text reader ------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct OcrLine {
    pub text: String,
    pub score: f32,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

#[derive(Debug, Clone, Copy)]
pub struct DbPostParams {
    pub thresh: f32,
    pub box_thresh: f32,
    pub unclip: f32,
}

impl Default for DbPostParams {
    fn default() -> Self {
        Self {
            thresh: 0.2,
            box_thresh: 0.45,
            unclip: 1.4,
        }
    }
}

/// Trait abstracting OCR inference so `VisionPipeline` can be unit-tested with mock lines.
pub trait OcrReader: Send + Sync {
    fn is_ready(&self) -> bool;
    fn read_lines(&self, frame: &RgbFrame, is_browser: bool) -> Result<Vec<OcrLine>>;
    /// Cursor-aware OCR entrypoint: ranks detected DB boxes by cursor proximity BEFORE truncation
    /// so text around the pointer is never starved by boxes elsewhere on screen.
    fn read_lines_focused(
        &self,
        frame: &RgbFrame,
        is_browser: bool,
        _cursor_xy: Option<(i32, i32)>,
    ) -> Result<Vec<OcrLine>> {
        self.read_lines(frame, is_browser)
    }
}

fn is_ocr_clock(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    let Some(sep) = chars.iter().position(|&c| wife_core::text::is_colon(c)) else {
        return false;
    };
    let (h, m) = (&chars[..sep], &chars[sep + 1..]);
    (1..=2).contains(&h.len())
        && m.len() == 2
        && h.iter().all(|c| c.is_ascii_digit())
        && m.iter().all(|c| c.is_ascii_digit())
}

fn is_ocr_cjk(c: char) -> bool {
    wife_core::text::is_cjk_or_kana(c)
}

fn has_ocr_cjk(s: &str) -> bool {
    s.chars().any(is_ocr_cjk)
}

fn has_ocr_letter(s: &str) -> bool {
    s.chars().any(|c| c.is_ascii_alphabetic() || is_ocr_cjk(c))
}

fn is_ocr_punct(c: char) -> bool {
    wife_core::text::is_ocr_punct_or_space(c)
}

/// Pure policy-level OCR window check (zero Win32 driver dependency inside Layer 0).
pub fn ocr_policy_allowed(policy: &PreferencePolicy, process: &str, title: &str) -> bool {
    policy.screen_text_enabled && !policy.blocks_window(process, title)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OcrFocusTier {
    /// Within 250px radius of the current mouse cursor.
    CursorNeighborhood,
    /// Prominent text inside the foreground window's visual center region.
    VisualCenter,
    /// Large titles, headers, or status bar text outside the visual center.
    TitleOrStatus,
}

impl OcrFocusTier {
    #[inline]
    fn order_rank(self) -> u8 {
        match self {
            Self::CursorNeighborhood => 0,
            Self::VisualCenter => 1,
            Self::TitleOrStatus => 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RankedOcrBox {
    pub line: OcrLine,
    pub tier: OcrFocusTier,
    pub priority: f32,
    pub cursor_dist_px: Option<f32>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TieredOcrSelection {
    pub main_lines: Vec<String>,
    pub cursor_lines: Vec<String>,
}

fn normalize_ocr_dedup_key(text: &str) -> String {
    text.trim().to_owned()
}

fn point_to_box_distance(px: f32, py: f32, b: &OcrLine) -> f32 {
    let x0 = b.x as f32;
    let y0 = b.y as f32;
    let x1 = (b.x + b.w.max(0)) as f32;
    let y1 = (b.y + b.h.max(0)) as f32;
    let dx = if px < x0 {
        x0 - px
    } else if px > x1 {
        px - x1
    } else {
        0.0
    };
    let dy = if py < y0 {
        y0 - py
    } else if py > y1 {
        py - y1
    } else {
        0.0
    };
    (dx * dx + dy * dy).sqrt()
}

/// Pure 3-tier cursor-aware OCR box ranker and deduplicator:
/// `[mouse cursor 250px neighborhood] -> [foreground visual center] -> [title / status bar]`.
pub fn rank_ocr_boxes_with_cursor(
    boxes: &[OcrLine],
    frame_w: u32,
    frame_h: u32,
    cursor_xy: Option<(i32, i32)>,
) -> Vec<RankedOcrBox> {
    let fw = frame_w.max(1) as f32;
    let fh = frame_h.max(1) as f32;
    let mut ranked: Vec<RankedOcrBox> = Vec::with_capacity(boxes.len());

    for b in boxes {
        if b.text.trim().is_empty() {
            continue;
        }
        let cx = b.x as f32 + (b.w.max(0) as f32) * 0.5;
        let cy = b.y as f32 + (b.h.max(0) as f32) * 0.5;
        let cursor_dist_px = cursor_xy.map(|(mx, my)| point_to_box_distance(mx as f32, my as f32, b));

        let (tier, priority) = if let Some(dist) = cursor_dist_px.filter(|&d| d <= OCR_CURSOR_RADIUS_PX) {
            let p = 1000.0
                + (OCR_CURSOR_RADIUS_PX - dist) * 2.0
                + (b.h.max(1) as f32).min(64.0) * 0.5;
            (OcrFocusTier::CursorNeighborhood, p)
        } else if cx >= 0.15 * fw && cx <= 0.85 * fw && cy >= 0.15 * fh && cy <= 0.85 * fh {
            let nx = (cx / fw - 0.5) / 0.35;
            let ny = (cy / fh - 0.5) / 0.35;
            let center_closeness = (1.5 - (nx * nx + ny * ny).sqrt()).max(0.0);
            let p = 500.0 + center_closeness * 80.0 + (b.h.max(1) as f32).min(80.0) * 1.5;
            (OcrFocusTier::VisualCenter, p)
        } else {
            let top_bonus = if cy < 0.15 * fh { 25.0 } else { 0.0 };
            let p = 100.0 + top_bonus + (b.h.max(1) as f32).min(120.0) * 2.0;
            (OcrFocusTier::TitleOrStatus, p)
        };

        ranked.push(RankedOcrBox {
            line: b.clone(),
            tier,
            priority,
            cursor_dist_px,
        });
    }

    ranked.sort_by(|a, b| {
        a.tier
            .order_rank()
            .cmp(&b.tier.order_rank())
            .then_with(|| b.priority.total_cmp(&a.priority))
            .then_with(|| a.line.y.cmp(&b.line.y))
            .then_with(|| a.line.x.cmp(&b.line.x))
    });

    let mut seen = std::collections::HashSet::with_capacity(ranked.len());
    let mut deduped = Vec::with_capacity(ranked.len());
    for item in ranked {
        let key = normalize_ocr_dedup_key(&item.line.text);
        if key.is_empty() || !seen.insert(key) {
            continue;
        }
        deduped.push(item);
    }
    deduped
}

/// Selects high-confidence screen lines with cursor-neighborhood priority, pairs non-private
/// labels with adjacent numbers, excludes browser chrome by geometry, deduplicates, and splits
/// into main-region vs cursor-neighborhood buckets within the 300-char total budget.
pub fn rank_ocr_by_cursor(
    lines: &[OcrLine],
    width: u32,
    height: u32,
    is_browser: bool,
    cursor_xy: Option<(i32, i32)>,
) -> TieredOcrSelection {
    let w_f = width as f32;
    let h_f = height as f32;
    let is_clear = |l: &OcrLine| -> bool {
        if !l.score.is_finite() || l.score < OCR_SCORE_FLOOR {
            return false;
        }
        !(is_browser
            && ((l.y as f32) < BROWSER_BAR_RATIO * h_f
                || ((l.x as f32) > BROWSER_CORNER_X * w_f
                    && (l.y as f32) < BROWSER_CORNER_Y * h_f)))
    };
    let is_digits = |l: &OcrLine| -> bool {
        let t = l.text.trim();
        !has_ocr_letter(t)
            && !is_ocr_clock(t)
            && t.chars().any(|c| c.is_ascii_digit())
    };
    let strip_punct_len = |s: &str| -> usize {
        s.chars().filter(|&c| !is_ocr_punct(c)).count()
    };
    let keep = |l: &OcrLine| -> bool {
        let t = l.text.trim();
        if !is_clear(l) {
            return false;
        }
        if !has_ocr_letter(t) {
            return is_ocr_clock(t);
        }
        if strip_punct_len(t) <= 1 {
            return has_ocr_cjk(t)
                && l.score >= 0.95
                && (l.h as f32) >= 0.02 * h_f;
        }
        true
    };

    let kept_indices: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| keep(l))
        .map(|(i, _)| i)
        .collect();
    let label_indices: Vec<usize> = kept_indices
        .iter()
        .copied()
        .filter(|&i| {
            let t = lines[i].text.trim();
            strip_punct_len(t) > 1 && has_ocr_letter(t)
        })
        .collect();

    let mut pairs: HashMap<usize, usize> = HashMap::new(); // label_idx -> number_idx
    for (num_idx, num) in lines.iter().enumerate() {
        if !is_digits(num) || !is_clear(num) {
            continue;
        }
        let mut best: Option<(usize, f32)> = None;
        for &lbl_idx in &label_indices {
            let lbl = &lines[lbl_idx];
            let h = num.h.max(lbl.h) as f32;
            let (nx0, nx1, ny0, ny1) = (
                num.x as f32,
                (num.x + num.w) as f32,
                num.y as f32,
                (num.y + num.h) as f32,
            );
            let (lx0, lx1, ly0, ly1) = (
                lbl.x as f32,
                (lbl.x + lbl.w) as f32,
                lbl.y as f32,
                (lbl.y + lbl.h) as f32,
            );
            let overlap = nx1.min(lx1) - nx0.max(lx0);
            let (ok, gap) = if ((ny0 + ny1) - (ly0 + ly1)).abs() * 0.5 <= 0.5 * h {
                let g = nx0 - lx1;
                (-0.5 * h <= g && g <= 2.0 * h, g)
            } else {
                let g = (ly0 - ny1).max(ny0 - ly1);
                let stacked = 0.0 <= g + 0.2 * h
                    && g + 0.2 * h <= h
                    && overlap >= 0.5 * (num.w.min(lbl.w) as f32);
                let hotbar_key = ny0 > ly0 && strip_punct_len(&num.text) == 1;
                (stacked && !hotbar_key, g)
            };
            if ok && best.map(|(_, bg)| gap < bg).unwrap_or(true) {
                best = Some((lbl_idx, gap));
            }
        }
        if let Some((lbl_idx, _)) = best {
            let lbl = &lines[lbl_idx];
            {
                let replace = match pairs.get(&lbl_idx) {
                    None => true,
                    Some(&prev_num_idx) => {
                        let prev = &lines[prev_num_idx];
                        let d_new = (num.y - lbl.y).abs() + (num.x - lbl.x).abs();
                        let d_old = (prev.y - lbl.y).abs() + (prev.x - lbl.x).abs();
                        d_new < d_old
                    }
                };
                if replace {
                    pairs.insert(lbl_idx, num_idx);
                }
            }
        }
    }

    let mut candidate_lines: Vec<OcrLine> = Vec::with_capacity(kept_indices.len());
    let mut pair_keys: std::collections::HashSet<String> = std::collections::HashSet::new();
    for idx in kept_indices {
        if let Some(&num_idx) = pairs.get(&idx) {
            let lbl = &lines[idx];
            let num = &lines[num_idx];
            let x0 = lbl.x.min(num.x);
            let y0 = lbl.y.min(num.y);
            let x1 = (lbl.x + lbl.w).max(num.x + num.w);
            let h = lbl.h.max(num.h);
            let text = format!("{} {}", lbl.text.trim(), num.text.trim());
            pair_keys.insert(normalize_ocr_dedup_key(&text));
            candidate_lines.push(OcrLine {
                text,
                score: lbl.score.min(num.score),
                x: x0,
                y: y0,
                w: x1 - x0,
                h,
            });
        } else {
            candidate_lines.push(lines[idx].clone());
        }
    }

    let ranked = rank_ocr_boxes_with_cursor(&candidate_lines, width, height, cursor_xy);
    let total_budget = dynamic_ocr_budget(width, height);
    let pair_budget = (total_budget * 4) / 5;
    let cursor_budget = (total_budget * 2) / 5;
    let has_main_candidates = ranked
        .iter()
        .any(|r| r.tier != OcrFocusTier::CursorNeighborhood);
    let cursor_cap = if has_main_candidates {
        cursor_budget
    } else {
        total_budget
    };

    let mut chosen_cursor: Vec<OcrLine> = Vec::new();
    let mut chosen_main: Vec<OcrLine> = Vec::new();
    let mut used_cursor = 0usize;
    let mut used_total = 0usize;
    let mut used_pair = 0usize;

    for item in ranked {
        let len = item.line.text.trim().chars().count();
        if len == 0 || used_total + len > total_budget {
            continue;
        }
        let is_pair = pair_keys.contains(&normalize_ocr_dedup_key(&item.line.text));
        if is_pair && used_pair + len > pair_budget {
            continue;
        }
        match item.tier {
            OcrFocusTier::CursorNeighborhood => {
                if used_cursor + len <= cursor_cap {
                    used_cursor += len;
                    used_total += len;
                    if is_pair {
                        used_pair += len;
                    }
                    chosen_cursor.push(item.line);
                }
            }
            OcrFocusTier::VisualCenter | OcrFocusTier::TitleOrStatus => {
                used_total += len;
                if is_pair {
                    used_pair += len;
                }
                chosen_main.push(item.line);
            }
        }
    }

    sort_ocr_lines_reading_order(&mut chosen_main);
    sort_ocr_lines_reading_order(&mut chosen_cursor);
    TieredOcrSelection {
        main_lines: chosen_main
            .into_iter()
            .map(|l| l.text.trim().to_string())
            .collect(),
        cursor_lines: chosen_cursor
            .into_iter()
            .map(|l| l.text.trim().to_string())
            .collect(),
    }
}

/// Redacts private user names (via `PreferencePolicy::redact_screen_text`) and deterministic
/// secrets/PII (delegated strictly to the single source of truth `wife_core::privacy::redact`).
pub fn redact_ocr_words(words: &[String], policy: &PreferencePolicy) -> String {
    if words.is_empty() {
        return String::new();
    }
    if !policy.mask_ocr {
        return policy.redact_screen_text(&words.join(" / "));
    }
    let joined = words.join("\n");
    let after_names = policy.redact_screen_text(&joined);
    redact(&after_names, "maximum")
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" / ")
}

/// Applies full private-name and maximum-level PII redaction to BOTH main-region and
/// cursor-neighborhood OCR buckets, then formats a compact tiered summary without empty tags.
pub fn redact_tiered_ocr(selection: &TieredOcrSelection, policy: &PreferencePolicy) -> String {
    let main_text = redact_ocr_words(&selection.main_lines, policy);
    let cursor_text = redact_ocr_words(&selection.cursor_lines, policy);
    match (main_text.is_empty(), cursor_text.is_empty()) {
        (false, false) => wife_i18n::global().her().fmt_vision_cue_main_and_cursor(&cursor_text, &main_text).into_string(),
        (true, false) => wife_i18n::global().her().fmt_vision_cue_cursor_only(&cursor_text).into_string(),
        (false, true) => main_text,
        (true, true) => String::new(),
    }
}

/// Geometry and threshold configuration for `db_postprocess`.
#[derive(Debug, Clone, Copy)]
pub struct DbPostConfig {
    pub map_w: usize,
    pub map_h: usize,
    pub scale_x: f32,
    pub scale_y: f32,
    pub params: DbPostParams,
}

/// DBPostProcess on upright boxes (8-connected run union-find + mean threshold + unclip).
pub fn db_postprocess(prob: &[f32], cfg: DbPostConfig) -> Vec<(f32, f32, f32, f32)> {
    let DbPostConfig {
        map_w,
        map_h,
        scale_x,
        scale_y,
        params,
    } = cfg;
    if map_w == 0 || map_h == 0 || prob.len() < map_w * map_h {
        return Vec::new();
    }
    struct Run {
        row: usize,
        start: usize,
        end: usize,
    }
    let mut runs: Vec<Run> = Vec::new();
    let mut row_bounds = vec![0usize; map_h + 1];
    for r in 0..map_h {
        row_bounds[r] = runs.len();
        let row_off = r * map_w;
        let mut c = 0;
        while c < map_w {
            if prob[row_off + c] > params.thresh {
                let start = c;
                while c < map_w && prob[row_off + c] > params.thresh {
                    c += 1;
                }
                runs.push(Run {
                    row: r,
                    start,
                    end: c,
                });
            } else {
                c += 1;
            }
        }
    }
    row_bounds[map_h] = runs.len();
    if runs.is_empty() {
        return Vec::new();
    }

    let mut parent: Vec<usize> = (0..runs.len()).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }

    for r in 0..map_h.saturating_sub(1) {
        let (mut a, a_end) = (row_bounds[r], row_bounds[r + 1]);
        let (mut b, b_end) = (row_bounds[r + 1], row_bounds[r + 2]);
        while a < a_end && b < b_end {
            if runs[b].start <= runs[a].end && runs[a].start <= runs[b].end {
                let ra = find(&mut parent, a);
                let rb = find(&mut parent, b);
                if ra != rb {
                    parent[rb] = ra;
                }
            }
            if runs[a].end < runs[b].end {
                a += 1;
            } else {
                b += 1;
            }
        }
    }

    let mut regions: HashMap<usize, [usize; 4]> = HashMap::new(); // [y0, x0, y1, x1]
    for (i, run) in runs.iter().enumerate() {
        let root = find(&mut parent, i);
        let entry = regions
            .entry(root)
            .or_insert([run.row, run.start, run.row + 1, run.end]);
        entry[0] = entry[0].min(run.row);
        entry[1] = entry[1].min(run.start);
        entry[2] = entry[2].max(run.row + 1);
        entry[3] = entry[3].max(run.end);
    }

    let mut boxes = Vec::new();
    for [y0, x0, y1, x1] in regions.into_values().take(3000) {
        let w = (x1 - x0) as f32;
        let h = (y1 - y0) as f32;
        if w.min(h) < 3.0 {
            continue;
        }
        let mut sum = 0.0f32;
        for r in y0..y1 {
            let off = r * map_w;
            for c in x0..x1 {
                sum += prob[off + c];
            }
        }
        let mean = sum / (w * h);
        if mean < params.box_thresh {
            continue;
        }
        let grow = w * h * params.unclip / (2.0 * (w + h));
        if w.min(h) + 2.0 * grow < 5.0 {
            continue;
        }
        boxes.push((
            (x0 as f32 - grow) * scale_x,
            (y0 as f32 - grow) * scale_y,
            (x1 as f32 + grow) * scale_x,
            (y1 as f32 + grow) * scale_y,
        ));
    }
    boxes
}

/// Greedy CTC decoder matching PaddleOCR `CTCLabelDecode`.
pub fn ctc_decode(probs: &[f32], steps: usize, vocab: usize, chars: &[String]) -> (String, f32) {
    if steps == 0 || vocab == 0 || probs.len() < steps * vocab {
        return (String::new(), 0.0);
    }
    let mut text = String::new();
    let mut conf_sum = 0.0f32;
    let mut count = 0usize;
    let mut prev_id = usize::MAX;
    for t in 0..steps {
        let slice = &probs[t * vocab..(t + 1) * vocab];
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &v) in slice.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = idx;
            }
        }
        if best_id != 0 && best_id != prev_id {
            if let Some(ch) = chars.get(best_id) {
                text.push_str(ch);
            }
            conf_sum += best_val;
            count += 1;
        }
        prev_id = best_id;
    }
    let score = if count > 0 {
        conf_sum / count as f32
    } else {
        0.0
    };
    (text, score)
}

fn parse_det_yml(path: &Path) -> DbPostParams {
    let mut params = DbPostParams::default();
    let Ok(raw) = std::fs::read_to_string(path) else {
        return params;
    };
    for line in raw.lines() {
        let trimmed = line.trim();
        if let Some(v) = trimmed.strip_prefix("thresh:") {
            if let Ok(f) = v.trim().parse::<f32>() {
                params.thresh = f;
            }
        } else if let Some(v) = trimmed.strip_prefix("box_thresh:") {
            if let Ok(f) = v.trim().parse::<f32>() {
                params.box_thresh = f;
            }
        } else if let Some(v) = trimmed.strip_prefix("unclip_ratio:") {
            if let Ok(f) = v.trim().parse::<f32>() {
                params.unclip = f;
            }
        }
    }
    params
}

fn parse_rec_chars_yml(path: &Path) -> Result<Vec<String>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("read PP-OCR rec yml {}", path.display()))?;
    let mut chars = vec!["<blank>".to_string()];
    let mut in_dict = false;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed == "character_dict:" {
            in_dict = true;
            continue;
        }
        if !in_dict {
            continue;
        }
        // The dictionary contains a standalone fullwidth space; trim() would drop that class and shift every CTC index.
        if let Some(item) = line.trim_start().strip_prefix("- ") {
            let unquoted = if item.len() >= 2 && item.starts_with('\'') && item.ends_with('\'') {
                item[1..item.len() - 1].replace("''", "'")
            } else if item.len() >= 2 && item.starts_with('"') && item.ends_with('"') {
                serde_json::from_str::<String>(item).unwrap_or_else(|_| item.to_string())
            } else {
                item.to_string()
            };
            chars.push(unquoted);
        } else if !trimmed.is_empty() && !line.starts_with(' ') && !line.starts_with('\t') {
            break;
        }
    }
    chars.push(" ".to_string());
    Ok(chars)
}

struct OcrLoadedState {
    det: NativeOnnxSession,
    rec: NativeOnnxSession,
    post: DbPostParams,
    chars: Vec<String>,
}

/// CPU-only ONNX PP-OCRv6 small screen text extractor (gracefully inactive if models are absent).
pub struct NativeOcrEngine {
    model_dir: PathBuf,
    threads: usize,
    state: Mutex<Option<OcrLoadedState>>,
}

impl NativeOcrEngine {
    pub fn new(model_dir: impl Into<PathBuf>, threads: usize) -> Self {
        Self {
            model_dir: model_dir.into(),
            threads: threads.max(1),
            state: Mutex::new(None),
        }
    }

    pub fn default_model_dir_in(home: &wife_core::home::AppHome) -> PathBuf {
        if let Ok(p) = std::env::var("WIFE_OCR_MODEL_DIR") {
            let pb = PathBuf::from(p);
            if pb.is_dir() {
                return pb;
            }
        }
        let rel = slot_rel_dir("ocr")
            .unwrap_or_else(|| PathBuf::from("ocr"));
        home.find_model_path(&rel)
            .unwrap_or_else(|| home.models_dir().join(rel))
    }

    fn resolve_catalog_file(&self, role_hint: &str, ext: &str) -> PathBuf {
        if let Some(entry) = catalog_entry("ocr") {
            if let Some(spec) = entry.files.iter().find(|f| {
                let low = f.rel_path.to_ascii_lowercase();
                low.contains(role_hint) && low.ends_with(ext)
            }) {
                return self.model_dir.join(&spec.rel_path);
            }
        }
        self.model_dir.join(format!("{role_hint}{ext}"))
    }

    fn det_onnx(&self) -> PathBuf {
        self.resolve_catalog_file("det", ".onnx")
    }

    fn det_yml(&self) -> PathBuf {
        self.resolve_catalog_file("det", ".yml")
    }

    fn rec_onnx(&self) -> PathBuf {
        self.resolve_catalog_file("rec", ".onnx")
    }

    fn rec_yml(&self) -> PathBuf {
        self.resolve_catalog_file("rec", ".yml")
    }

    pub fn unload(&self) {
        *self.state.lock() = None;
    }

    fn ensure_loaded(&self, slot: &mut Option<OcrLoadedState>) -> Result<()> {
        if slot.is_some() {
            return Ok(());
        }
        let det = crate::models::load_onnx_session(self.det_onnx(), CpuLane::Background, self.threads)?;
        let rec = crate::models::load_onnx_session(self.rec_onnx(), CpuLane::Background, self.threads)?;
        let post = parse_det_yml(&self.det_yml());
        let chars = parse_rec_chars_yml(&self.rec_yml())?;
        *slot = Some(OcrLoadedState {
            det,
            rec,
            post,
            chars,
        });
        Ok(())
    }
}

impl OcrReader for NativeOcrEngine {
    fn is_ready(&self) -> bool {
        self.det_onnx().is_file()
            && self.det_yml().is_file()
            && self.rec_onnx().is_file()
            && self.rec_yml().is_file()
    }

    fn read_lines(&self, frame: &RgbFrame, is_browser: bool) -> Result<Vec<OcrLine>> {
        self.read_lines_focused(frame, is_browser, None)
    }

    fn read_lines_focused(
        &self,
        frame: &RgbFrame,
        is_browser: bool,
        cursor_xy: Option<(i32, i32)>,
    ) -> Result<Vec<OcrLine>> {
        if !self.is_ready() {
            bail!(
                "NativeOcrEngine models unavailable in {}",
                self.model_dir.display()
            );
        }
        if frame.width == 0 || frame.height == 0 {
            return Ok(Vec::new());
        }
        let mut guard = self.state.lock();
        self.ensure_loaded(&mut guard)?;
        let st = guard.as_ref().unwrap();

        let scale = (4000.0 / frame.width.max(frame.height) as f32).min(1.0);
        let dw = ((((frame.width as f32 * scale) / 32.0).round() as u32) * 32).max(32);
        let dh = ((((frame.height as f32 * scale) / 32.0).round() as u32) * 32).max(32);
        // Det preprocessing: fused single-pass bilinear resize + RGB->BGR + ImageNet normalize into NCHW (zero intermediate RgbFrame copy).
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const STD: [f32; 3] = [0.229, 0.224, 0.225];
        let det_in = frame.resize_normalize_nchw(dw, dh, true, MEAN, STD);
        let det_shape = [1i64, 3, dh as i64, dw as i64];
        let det_out = st.det.run_f32_outputs(
            &[OnnxInput::SharedF32 {
                name: "x",
                data: Arc::new(det_in),
                shape: &det_shape,
            }],
            &["fetch_name_0"],
        )?;
        let prob = &det_out[0];
        let raw_boxes = db_postprocess(
            prob,
            DbPostConfig {
                map_w: dw as usize,
                map_h: dh as usize,
                scale_x: frame.width as f32 / dw as f32,
                scale_y: frame.height as f32 / dh as f32,
                params: st.post,
            },
        );

        let mut boxes: Vec<(u32, u32, u32, u32)> = raw_boxes
            .into_iter()
            .filter_map(|(x0, y0, x1, y1)| {
                let bx0 = x0.max(0.0) as u32;
                let by0 = y0.max(0.0) as u32;
                let bx1 = ((x1 + 1.0) as u32).min(frame.width);
                let by1 = ((y1 + 1.0) as u32).min(frame.height);
                if bx1 <= bx0 || by1 <= by0 {
                    return None;
                }
                if is_browser
                    && ((by0 as f32) < BROWSER_BAR_RATIO * frame.height as f32
                        || ((bx0 as f32) > BROWSER_CORNER_X * frame.width as f32
                            && (by0 as f32) < BROWSER_CORNER_Y * frame.height as f32))
                {
                    return None;
                }
                Some((bx0, by0, bx1, by1))
            })
            .collect();
        // Rank detected DB boxes by cursor proximity BEFORE truncating so cursor-region text
        // is never starved by boxes elsewhere on screen!
        let fw = frame.width.max(1) as f32;
        let fh = frame.height.max(1) as f32;
        let box_priority = |b: &(u32, u32, u32, u32)| -> f32 {
            let h = (b.3 - b.1) as f32;
            let cx = (b.0 + b.2) as f32 * 0.5;
            let cy = (b.1 + b.3) as f32 * 0.5;
            if let Some((mx, my)) = cursor_xy {
                let (mxf, myf) = (mx as f32, my as f32);
                let dx = if mxf < b.0 as f32 {
                    b.0 as f32 - mxf
                } else if mxf > b.2 as f32 {
                    mxf - b.2 as f32
                } else {
                    0.0
                };
                let dy = if myf < b.1 as f32 {
                    b.1 as f32 - myf
                } else if myf > b.3 as f32 {
                    myf - b.3 as f32
                } else {
                    0.0
                };
                let dist = (dx * dx + dy * dy).sqrt();
                if dist <= OCR_CURSOR_RADIUS_PX {
                    return 10_000.0 + (OCR_CURSOR_RADIUS_PX - dist) * 4.0 + h.min(64.0);
                }
            }
            if cx >= 0.15 * fw && cx <= 0.85 * fw && cy >= 0.15 * fh && cy <= 0.85 * fh {
                1_000.0 + h.min(120.0) * 2.0
            } else {
                h.min(120.0) * 2.0
            }
        };
        boxes.sort_by(|a, b| box_priority(b).total_cmp(&box_priority(a)));
        boxes.truncate(dynamic_ocr_max_boxes(frame.width, frame.height));

        let mut crops: Vec<_> = boxes.into_iter().map(|bounds| {
            let (x0, y0, x1, y1) = bounds;
            let vertical = (y1 - y0) as f32 / (x1 - x0) as f32 >= 1.5;
            (bounds, RgbView::new(frame, bounds, vertical))
        }).collect();
        crops.sort_by(|a, b| {
            let ra = a.1.width as f32 / a.1.height as f32;
            let rb = b.1.width as f32 / b.1.height as f32;
            ra.total_cmp(&rb)
        });

        let vocab = st.chars.len();
        let mut found = Vec::new();
        // The buffer lives only for this frame. No screenshot or recognized
        // text is retained between captures.
        let mut input = Arc::new(Vec::new());
        for batch in crops.chunks(8) {
            let max_ratio = batch
                .iter()
                .map(|(_, c)| c.width as f32 / c.height as f32)
                .fold(320.0f32 / 48.0, f32::max);
            let rec_w = ((48.0 * max_ratio) as u32).max(1);
            let bsz = batch.len();
            let stride_img = 3 * 48 * rec_w as usize;
            let rec_in = Arc::make_mut(&mut input);
            rec_in.clear();
            rec_in.resize(bsz * stride_img, 0.0f32);
            for (k, (_, crop)) in batch.iter().enumerate() {
                let part_w = ((48.0 * crop.width as f32 / crop.height as f32).ceil() as u32)
                    .clamp(1, rec_w);
                let base = k * stride_img;
                crop.recognition_row(part_w as usize, rec_w as usize, &mut rec_in[base..base + stride_img]);
            }
            let rec_shape = [bsz as i64, 3, 48, rec_w as i64];
            let rec_out = st.rec.run_f32_outputs(
                &[OnnxInput::SharedF32 {
                    name: "x",
                    data: Arc::clone(&input),
                    shape: &rec_shape,
                }],
                &["fetch_name_0"],
            )?;
            let probs = &rec_out[0];
            if vocab == 0 || bsz == 0 || probs.len() % (bsz * vocab) != 0 {
                anyhow::bail!("{}", wife_i18n::his().fmt_error_svc_vision_ocr_mismatch(&bsz.to_string(), &probs.len().to_string(), &vocab.to_string()));
            }
            let steps = probs.len() / (bsz * vocab);
            for (k, (b, _)) in batch.iter().enumerate() {
                let sample = &probs[k * steps * vocab..(k + 1) * steps * vocab];
                let (text, score) = ctc_decode(sample, steps, vocab, &st.chars);
                if !text.trim().is_empty() {
                    found.push(OcrLine {
                        text,
                        score,
                        x: b.0 as i32,
                        y: b.1 as i32,
                        w: (b.2 - b.0) as i32,
                        h: (b.3 - b.1) as i32,
                    });
                }
            }
        }
        sort_ocr_lines_reading_order(&mut found);
        Ok(found)
    }
}

/// Sorts recognized OCR lines in natural reading order:
/// - When detected boxes are predominantly vertical (`height > width * 1.5`, e.g. Japanese vertical
///   manga/novel columns), groups boxes into columns right-to-left (descending X), then sorts each
///   column top-to-bottom (ascending Y);
/// - Otherwise groups horizontal lines into rows top-to-bottom (ascending Y), then sorts each row
///   left-to-right (ascending X).
pub fn sort_ocr_lines_reading_order(lines: &mut [OcrLine]) {
    if lines.len() <= 1 {
        return;
    }
    let vertical_count = lines
        .iter()
        .filter(|l| l.w > 0 && (l.h as f32) > (l.w as f32) * 1.5)
        .count();
    let predominantly_vertical = vertical_count * 2 >= lines.len();
    if predominantly_vertical {
        let mut widths: Vec<i32> = lines.iter().map(|l| l.w.max(1)).collect();
        widths.sort_unstable();
        let median_w = widths[widths.len() / 2].max(8);
        let col_tol = (median_w as f32 * 0.75).max(8.0);
        // 1. Strict total order by descending center X.
        lines.sort_by(|a, b| {
            let ax = a.x as f32 + a.w as f32 * 0.5;
            let bx = b.x as f32 + b.w as f32 * 0.5;
            bx.total_cmp(&ax).then_with(|| a.y.cmp(&b.y))
        });
        // 2. Partition into columns within col_tol of column anchor X, then sort each column top-to-bottom.
        let mut start = 0usize;
        while start < lines.len() {
            let anchor_x = lines[start].x as f32 + lines[start].w as f32 * 0.5;
            let mut end = start + 1;
            while end < lines.len() {
                let cx = lines[end].x as f32 + lines[end].w as f32 * 0.5;
                if (anchor_x - cx).abs() <= col_tol {
                    end += 1;
                } else {
                    break;
                }
            }
            lines[start..end].sort_by(|a, b| a.y.cmp(&b.y).then_with(|| b.x.cmp(&a.x)));
            start = end;
        }
    } else {
        let mut heights: Vec<i32> = lines.iter().map(|l| l.h.max(1)).collect();
        heights.sort_unstable();
        let median_h = heights[heights.len() / 2].max(8);
        let row_tol = (median_h as f32 * 0.6).max(6.0);
        // 1. Strict total order by ascending center Y.
        lines.sort_by(|a, b| {
            let ay = a.y as f32 + a.h as f32 * 0.5;
            let by = b.y as f32 + b.h as f32 * 0.5;
            ay.total_cmp(&by).then_with(|| a.x.cmp(&b.x))
        });
        // 2. Partition into rows within row_tol of row anchor Y, then sort each row left-to-right.
        let mut start = 0usize;
        while start < lines.len() {
            let anchor_y = lines[start].y as f32 + lines[start].h as f32 * 0.5;
            let mut end = start + 1;
            while end < lines.len() {
                let cy = lines[end].y as f32 + lines[end].h as f32 * 0.5;
                if (cy - anchor_y).abs() <= row_tol {
                    end += 1;
                } else {
                    break;
                }
            }
            lines[start..end].sort_by(|a, b| a.x.cmp(&b.x).then_with(|| a.y.cmp(&b.y)));
            start = end;
        }
    }
}

/// Deterministic mock OCR reader for unit tests (counts calls so hard privacy skip is verified).
pub struct MockOcrReader {
    lines: Vec<OcrLine>,
    call_count: AtomicUsize,
}

impl MockOcrReader {
    pub fn new(lines: Vec<OcrLine>) -> Self {
        Self {
            lines,
            call_count: AtomicUsize::new(0),
        }
    }

    pub fn call_count(&self) -> usize {
        self.call_count.load(Ordering::SeqCst)
    }
}

impl OcrReader for MockOcrReader {
    fn is_ready(&self) -> bool {
        true
    }

    fn read_lines(&self, _frame: &RgbFrame, _is_browser: bool) -> Result<Vec<OcrLine>> {
        self.call_count.fetch_add(1, Ordering::SeqCst);
        Ok(self.lines.clone())
    }
}

impl OcrEngine for NativeOcrEngine {
    fn recognize_rgb(&self, frame: &RgbFrame) -> Result<Vec<String>> {
        let lines = self.read_lines(frame, false)?;
        Ok(lines.into_iter().map(|l| l.text).collect())
    }
}



#[cfg(test)]
mod vertical_reading_order_tests {
    use super::*;

    fn mk_line(text: &str, x: i32, y: i32, w: i32, h: i32) -> OcrLine {
        OcrLine {
            text: text.to_string(),
            score: 0.99,
            x,
            y,
            w,
            h,
        }
    }

    #[test]
    fn vertical_columns_sort_right_to_left_then_top_to_bottom() {
        let mut lines = vec![
            mk_line("col_left_bottom", 40, 220, 24, 120),
            mk_line("col_mid_top", 120, 30, 24, 120),
            mk_line("col_right_bottom", 200, 200, 24, 120),
            mk_line("col_left_top", 42, 40, 24, 120),
            mk_line("col_right_top", 198, 20, 24, 120),
        ];
        sort_ocr_lines_reading_order(&mut lines);
        let ordered: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(
            ordered,
            vec![
                "col_right_top",
                "col_right_bottom",
                "col_mid_top",
                "col_left_top",
                "col_left_bottom",
            ]
        );
    }

    #[test]
    fn horizontal_rows_sort_top_to_bottom_then_left_to_right() {
        let mut lines = vec![
            mk_line("row2_right", 220, 120, 120, 24),
            mk_line("row1_right", 210, 22, 120, 24),
            mk_line("row2_left", 30, 118, 120, 24),
            mk_line("row1_left", 25, 20, 120, 24),
        ];
        sort_ocr_lines_reading_order(&mut lines);
        let ordered: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(
            ordered,
            vec!["row1_left", "row1_right", "row2_left", "row2_right"]
        );
    }

    #[test]
    fn rank_ocr_by_cursor_preserves_vertical_column_reading_order() {
        let lines = vec![
            mk_line("col_left_bottom", 400, 420, 26, 140),
            mk_line("col_right_bottom", 620, 400, 26, 140),
            mk_line("col_left_top", 402, 240, 26, 140),
            mk_line("col_right_top", 618, 220, 26, 140),
        ];
        let tiered = rank_ocr_by_cursor(&lines, 1280, 720, false, None);
        assert_eq!(
            tiered.main_lines,
            vec![
                "col_right_top",
                "col_right_bottom",
                "col_left_top",
                "col_left_bottom",
            ]
        );
    }
}
