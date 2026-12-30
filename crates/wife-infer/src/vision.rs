//! Qwen4 native 27-layer ViT vision engine (aligned with `qwen3vl.cpp` & `export_golden_refs.py`).
//!
//! Zero BMP/JPEG/Base64 round-trip: borrows `RgbFrameView` straight from `wife-services`.

use anyhow::{bail, Result};

#[cfg(not(cpu_only))]
mod packed;

/// Fallback special token IDs used only when a tokenizer or `.w4m` config does not specify them.
/// Production code resolves IDs dynamically via `VisionSpecialTokens::from_w4m` / `Qwen4Tokenizer::special`.
pub const VISION_START_TOKEN_ID: u32 = 248_053;
pub const VISION_END_TOKEN_ID: u32 = 248_054;
pub const IMAGE_PAD_TOKEN_ID: u32 = 248_056;

/// Dynamically resolved vision delimiter/pad token IDs from `.w4m` header/config or tokenizer vocab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionSpecialTokens {
    pub vision_start: u32,
    pub vision_end: u32,
    pub image_pad: u32,
}

impl VisionSpecialTokens {
    pub fn from_tokenizer(tok: &crate::tokenizer::Qwen4Tokenizer) -> Self {
        Self {
            vision_start: tok.special.vision_start,
            vision_end: tok.special.vision_end,
            image_pad: tok.special.image_pad,
        }
    }

    pub fn from_w4m(header: &crate::w4m::W4mHeader, config_json: &serde_json::Value) -> Self {
        let tok_special = crate::tokenizer::Qwen4Tokenizer::from_w4m_config(config_json)
            .map(|t| t.special)
            .unwrap_or_default();
        let vision_start = config_json["vision_start_token_id"]
            .as_u64()
            .map(|v| v as u32)
            .unwrap_or(tok_special.vision_start);
        let vision_end = config_json["vision_end_token_id"]
            .as_u64()
            .map(|v| v as u32)
            .unwrap_or(tok_special.vision_end);
        let image_pad = if header.image_token_id > 0 {
            header.image_token_id
        } else {
            config_json["image_token_id"]
                .as_u64()
                .map(|v| v as u32)
                .unwrap_or(tok_special.image_pad)
        };
        Self {
            vision_start,
            vision_end,
            image_pad,
        }
    }
}

/// Zero-copy borrowed view over packed RGB24 (`width * height * 3` bytes).
#[derive(Clone, Copy, Debug)]
pub struct RgbFrameView<'a> {
    pub width: u32,
    pub height: u32,
    pub rgb: &'a [u8],
}

impl<'a> RgbFrameView<'a> {
    pub fn new(width: u32, height: u32, rgb: &'a [u8]) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| anyhow::anyhow!("RGB frame dimension overflow"))?;
        if width == 0 || height == 0 || rgb.len() != expected {
            bail!(
                "invalid RgbFrameView: {}x{}, got {} bytes (expected {})",
                width,
                height,
                rgb.len(),
                expected
            );
        }
        Ok(Self { width, height, rgb })
    }
}

/// Owned packed RGB24 frame matching `wife_services::vision::RgbFrame`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbFrame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl RgbFrame {
    pub fn as_view(&self) -> Result<RgbFrameView<'_>> {
        RgbFrameView::new(self.width, self.height, &self.rgb)
    }
}

#[derive(Clone, Debug)]
pub struct Qwen4VitConfig {
    pub depth: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub num_pos_embed_side: usize,
    pub out_hidden_size: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
}

impl Qwen4VitConfig {
    /// Resolve ViT architecture parameters strictly from `.w4m` `config_json["vision_config"]`.
    pub fn from_w4m_config(config_json: &serde_json::Value) -> Result<Self> {
        let vc = config_json
            .get("vision_config")
            .ok_or_else(|| anyhow::anyhow!("missing vision_config in .w4m config_json"))?;
        let req_u = |k: &str| -> Result<usize> {
            vc.get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| anyhow::anyhow!("missing required vision_config.{k}"))
        };
        let num_pos = req_u("num_position_embeddings")?;
        let num_pos_embed_side = (num_pos as f64).sqrt().round() as usize;
        anyhow::ensure!(
            num_pos_embed_side > 0 && num_pos_embed_side * num_pos_embed_side == num_pos,
            "vision_config.num_position_embeddings ({num_pos}) must be a positive square"
        );
        let out_hidden_size = vc
            .get("out_hidden_size")
            .and_then(|v| v.as_u64())
            .or_else(|| {
                config_json
                    .pointer("/text_config/hidden_size")
                    .and_then(|v| v.as_u64())
            })
            .map(|v| v as usize)
            .ok_or_else(|| {
                anyhow::anyhow!("missing vision_config.out_hidden_size (or text_config.hidden_size)")
            })?;
        let rope_theta = vc
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(10_000.0);
        let norm_eps = vc
            .get("layer_norm_eps")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(1e-6);
        let cfg = Self {
            depth: req_u("depth")?,
            patch_size: req_u("patch_size")?,
            temporal_patch_size: req_u("temporal_patch_size")?,
            spatial_merge_size: req_u("spatial_merge_size")?,
            hidden_size: req_u("hidden_size")?,
            num_heads: req_u("num_heads")?,
            intermediate_size: req_u("intermediate_size")?,
            num_pos_embed_side,
            out_hidden_size,
            rope_theta,
            norm_eps,
        };
        anyhow::ensure!(
            cfg.num_heads > 0 && cfg.hidden_size % cfg.num_heads == 0,
            "invalid ViT config from w4m: hidden={} num_heads={}",
            cfg.hidden_size,
            cfg.num_heads
        );
        Ok(cfg)
    }

    pub fn qwen4_35b_default() -> Self {
        Self {
            depth: 27,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            hidden_size: 1152,
            num_heads: 16,
            intermediate_size: 4304,
            num_pos_embed_side: 48,
            out_hidden_size: 2048,
            rope_theta: 10_000.0,
            norm_eps: 1e-6,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }
}

#[derive(Clone, Debug)]
pub struct VitBlockWeightsF32 {
    pub norm1_w: Vec<f32>,
    pub norm1_b: Vec<f32>,
    pub qkv_w: Vec<f32>,
    pub qkv_b: Vec<f32>,
    pub proj_w: Vec<f32>,
    pub proj_b: Vec<f32>,
    pub norm2_w: Vec<f32>,
    pub norm2_b: Vec<f32>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct Qwen4VitWeightsF32 {
    pub cfg: Qwen4VitConfig,
    pub patch_embed_w: Vec<f32>,
    pub patch_embed_b: Vec<f32>,
    pub pos_embed_w: Vec<f32>,
    pub blocks: Vec<VitBlockWeightsF32>,
    pub merger_norm_w: Vec<f32>,
    pub merger_norm_b: Vec<f32>,
    pub merger_fc1_w: Vec<f32>,
    pub merger_fc1_b: Vec<f32>,
    pub merger_fc2_w: Vec<f32>,
    pub merger_fc2_b: Vec<f32>,
}

/// Output of encoding one `RgbFrame` (or a 2-frame temporal delta pair) into merged
/// language-space embeddings and 3D M-RoPE coordinates.
#[derive(Clone)]
pub struct EncodedVisionSpan {
    pub merged_grid_t: usize,
    pub merged_grid_h: usize,
    pub merged_grid_w: usize,
    /// Row-major `[num_merged_tokens, out_hidden_size]`.
    pub(crate) rows: VisionRows,
}

#[derive(Clone)]
pub(crate) enum VisionRows {
    Host(Vec<f32>),
    #[cfg(not(cpu_only))]
    Device(std::sync::Arc<crate::cuda_ffi::DeviceBuffer<f32>>),
}

impl std::fmt::Debug for EncodedVisionSpan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncodedVisionSpan")
            .field("grid", &(self.merged_grid_t, self.merged_grid_h, self.merged_grid_w))
            .field("elements", &self.elements()).finish()
    }
}

impl EncodedVisionSpan {
    pub fn from_host_f32(merged_grid_h: usize, merged_grid_w: usize, rows: Vec<f32>) -> Self {
        Self {
            merged_grid_t: 1,
            merged_grid_h,
            merged_grid_w,
            rows: VisionRows::Host(rows),
        }
    }

    pub fn elements(&self) -> usize {
        match &self.rows {
            VisionRows::Host(rows) => rows.len(),
            #[cfg(not(cpu_only))]
            VisionRows::Device(rows) => rows.len(),
        }
    }

    /// Explicit reference readback. Production insertion stays on the device.
    pub fn read_embeddings(&self) -> Result<std::borrow::Cow<'_, [f32]>> {
        match &self.rows {
            VisionRows::Host(rows) => Ok(std::borrow::Cow::Borrowed(rows)),
            #[cfg(not(cpu_only))]
            VisionRows::Device(rows) => Ok(std::borrow::Cow::Owned(rows.to_vec()?)),
        }
    }

    pub fn num_tokens(&self) -> usize {
        self.merged_grid_t.max(1) * self.merged_grid_h * self.merged_grid_w
    }

    /// Generate exact 3D interleaved M-RoPE positions `(pos_t, pos_h, pos_w)`
    /// starting at text cursor `base_pos`. Supports multi-temporal (`merged_grid_t >= 1`)
    /// and multi-span grids cleanly.
    pub fn mrope_3d_coords(&self, base_pos: i32) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
        let gt = self.merged_grid_t.max(1) as i32;
        let n = self.num_tokens();
        let mut pt = Vec::with_capacity(n);
        let mut ph = Vec::with_capacity(n);
        let mut pw = Vec::with_capacity(n);
        for t in 0..gt {
            for gh in 0..self.merged_grid_h as i32 {
                for gw in 0..self.merged_grid_w as i32 {
                    pt.push(base_pos + t);
                    ph.push(base_pos + gh);
                    pw.push(base_pos + gw);
                }
            }
        }
        (pt, ph, pw)
    }

    /// Advance 1D text RoPE cursor cleanly past this vision span so subsequent text or
    /// additional vision spans in a multi-span turn never collide in 3D M-RoPE space.
    #[inline]
    pub fn next_rope_pos(&self, base_pos: usize) -> usize {
        base_pos + self.merged_grid_t.max(1).max(self.merged_grid_h).max(self.merged_grid_w)
    }
}

/// Generate concatenated 3D M-RoPE coordinates and final text cursor across multiple
/// vision spans (e.g. `[full_window, cursor_roi]` or `[frame_a, frame_b]`) without
/// stitching black separator bars into a single image.
pub fn mrope_3d_coords_multi_span(
    spans: &[&EncodedVisionSpan],
    base_pos: usize,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, usize) {
    let total: usize = spans.iter().map(|s| s.num_tokens()).sum();
    let mut pt = Vec::with_capacity(total);
    let mut ph = Vec::with_capacity(total);
    let mut pw = Vec::with_capacity(total);
    let mut cursor = base_pos;
    for span in spans {
        let (st, sh, sw) = span.mrope_3d_coords(cursor as i32);
        pt.extend_from_slice(&st);
        ph.extend_from_slice(&sh);
        pw.extend_from_slice(&sw);
        cursor = span.next_rope_pos(cursor);
    }
    (pt, ph, pw, cursor)
}

/// Compute padded ViT patch grid `(grid_h, grid_w)` aligned to `patch_size * spatial_merge_size`.
pub fn compute_grid_hw(cfg: &Qwen4VitConfig, width: u32, height: u32) -> Result<(usize, usize)> {
    let (p, m) = (cfg.patch_size, cfg.spatial_merge_size);
    if width == 0 || height == 0 || p == 0 || m == 0 {
        bail!("invalid ViT image or patch dimensions: {width}x{height}, patch={p}, merge={m}");
    }
    let stride = p
        .checked_mul(m)
        .ok_or_else(|| anyhow::anyhow!("ViT patch stride overflow"))?;
    let gh = (height as usize)
        .div_ceil(stride)
        .checked_mul(m)
        .ok_or_else(|| anyhow::anyhow!("ViT grid_h overflow"))?;
    let gw = (width as usize)
        .div_ceil(stride)
        .checked_mul(m)
        .ok_or_else(|| anyhow::anyhow!("ViT grid_w overflow"))?;
    Ok((gh, gw))
}

/// Normalize RGB24 `[H, W, 3]` to `[-1, 1]`, duplicate across `temporal_patch_size`,
/// and reorder into 2x2 spatial-merge patch sequence `[grid_h * grid_w, 3 * t_patch * p * p]`.
pub fn preprocess_rgb24_patches_cpu(
    cfg: &Qwen4VitConfig,
    frame: RgbFrameView<'_>,
) -> Result<((usize, usize), Vec<f32>)> {
    preprocess_rgb24_temporal_pair_cpu(cfg, frame, frame)
}

/// True 2-frame temporal patching (`temporal_patch_size = 2`): populates temporal slice `t_i = 0`
/// from `frame_prev` and `t_i >= 1` from `frame_curr`, encoding motion/delta natively inside
/// Qwen4-VL's Conv3D patch embedding instead of duplicating a static frame.
pub fn preprocess_rgb24_temporal_pair_cpu(
    cfg: &Qwen4VitConfig,
    frame_prev: RgbFrameView<'_>,
    frame_curr: RgbFrameView<'_>,
) -> Result<((usize, usize), Vec<f32>)> {
    RgbFrameView::new(frame_prev.width, frame_prev.height, frame_prev.rgb)?;
    RgbFrameView::new(frame_curr.width, frame_curr.height, frame_curr.rgb)?;
    let (grid_h, grid_w) = compute_grid_hw(cfg, frame_curr.width, frame_curr.height)?;
    let p = cfg.patch_size;
    let tp = cfg.temporal_patch_size;
    let m = cfg.spatial_merge_size;
    if tp == 0 {
        bail!("invalid ViT temporal_patch_size: 0");
    }
    let n_patches = grid_h * grid_w;
    let patch_dim = 3 * tp * p * p;
    let mut patches = vec![0.0f32; n_patches * patch_dim];
    let gm_w = grid_w / m;
    let cw = frame_curr.width as usize;
    let ch_h = frame_curr.height as usize;
    let pw = frame_prev.width as usize;
    let ph = frame_prev.height as usize;
    for n in 0..n_patches {
        let mut tmp = n;
        let mw = tmp % m;
        tmp /= m;
        let mh = tmp % m;
        tmp /= m;
        let gwm = tmp % gm_w;
        let ghm = tmp / gm_w;
        for ch in 0..3 {
            for t_i in 0..tp {
                for py in 0..p {
                    for px in 0..p {
                        let y = ((ghm * m + mh) * p + py).min(ch_h - 1);
                        let x = ((gwm * m + mw) * p + px).min(cw - 1);
                        let raw = if t_i == 0 {
                            let sy = (y * ph) / ch_h;
                            let sx = (x * pw) / cw;
                            frame_prev.rgb[(sy.min(ph - 1) * pw + sx.min(pw - 1)) * 3 + ch] as f32
                        } else {
                            frame_curr.rgb[(y * cw + x) * 3 + ch] as f32
                        };
                        let val = (raw / 255.0 - 0.5) / 0.5;
                        let d_idx = ((ch * tp + t_i) * p + py) * p + px;
                        patches[n * patch_dim + d_idx] = val;
                    }
                }
            }
        }
    }
    Ok(((grid_h, grid_w), patches))
}

fn checked_grid(w:&Qwen4VitWeightsF32,frame:RgbFrameView<'_>)->Result<(usize,usize)> {
    RgbFrameView::new(frame.width,frame.height,frame.rgb)?;
    let c=&w.cfg;
    let (h,i,o,m,p,t,s)=(c.hidden_size,c.intermediate_size,c.out_hidden_size,c.spatial_merge_size,c.patch_size,c.temporal_patch_size,c.num_pos_embed_side);
    if [h,i,o,m,p,t,s,c.num_heads].iter().any(|&v|v==0 || v>16384) ||
        m>8 || p>256 || t>16 || c.depth!=w.blocks.len() || h%c.num_heads!=0 || c.head_dim()%4!=0 || c.head_dim()>80 {
        bail!("invalid ViT configuration");
    }
    let merged=h*m*m;
    let (gh,gw)=compute_grid_hw(c,frame.width,frame.height)?;
    if gh.checked_mul(gw).and_then(|n|n.checked_mul((3*h).max(i).max(3*t*p*p).max(o))).is_none_or(|n|n>i32::MAX as usize-256) {
        bail!("ViT frame exceeds kernel dimensions");
    }
    if w.patch_embed_w.len()!=h*3*t*p*p || w.patch_embed_b.len()!=h || w.pos_embed_w.len()!=s*s*h
        || w.merger_norm_w.len()!=h || w.merger_norm_b.len()!=h || w.merger_fc1_w.len()!=merged*merged
        || w.merger_fc1_b.len()!=merged || w.merger_fc2_w.len()!=o*merged || w.merger_fc2_b.len()!=o
        || w.blocks.iter().any(|b| b.norm1_w.len()!=h || b.norm1_b.len()!=h || b.norm2_w.len()!=h || b.norm2_b.len()!=h
            || b.qkv_w.len()!=3*h*h || b.qkv_b.len()!=3*h || b.proj_w.len()!=h*h || b.proj_b.len()!=h
            || b.fc1_w.len()!=i*h || b.fc1_b.len()!=i || b.fc2_w.len()!=h*i || b.fc2_b.len()!=h) {
        bail!("ViT weight dimensions do not match configuration");
    }
    Ok((gh,gw))
}

/// Exact CPU FP32 reference implementation matching `export_golden_refs.py`.
pub fn vit_forward_cpu_ref(
    weights: &Qwen4VitWeightsF32,
    frame: RgbFrameView<'_>,
) -> Result<EncodedVisionSpan> {
    vit_forward_cpu_ref_pair(weights, frame, frame)
}

/// Exact CPU FP32 reference implementation for a true 2-frame temporal delta pair
/// (`frame_prev` at temporal index 0, `frame_curr` at temporal index 1).
pub fn vit_forward_cpu_ref_pair(
    weights: &Qwen4VitWeightsF32,
    frame_prev: RgbFrameView<'_>,
    frame_curr: RgbFrameView<'_>,
) -> Result<EncodedVisionSpan> {
    let cfg = &weights.cfg;
    let p = cfg.patch_size;
    let tp = cfg.temporal_patch_size;
    let m = cfg.spatial_merge_size;
    let hidden = cfg.hidden_size;
    let heads = cfg.num_heads;
    let (grid_h, grid_w) = checked_grid(weights, frame_curr)?;
    let hd = cfg.head_dim();
    let n_patches = grid_h * grid_w;
    let patch_dim = 3 * tp * p * p;

    // 1. Normalize + 2x2 merge patch reorder (true 2-frame temporal pair when frames differ)
    let (_, patches) = preprocess_rgb24_temporal_pair_cpu(cfg, frame_prev, frame_curr)?;
    let gm_w = grid_w / m;

    let linear_bias = |x: &[f32], w: &[f32], b: &[f32], n: usize, id: usize, od: usize| -> Vec<f32> {
        let mut y = vec![0.0f32; n * od];
        for r in 0..n {
            for o in 0..od {
                let mut acc = b[o];
                for k in 0..id {
                    acc += x[r * id + k] * w[o * id + k];
                }
                y[r * od + o] = acc;
            }
        }
        y
    };
    let layernorm = |x: &[f32], w: &[f32], b: &[f32], n: usize, d: usize, eps: f32| -> Vec<f32> {
        let mut y = vec![0.0f32; n * d];
        for r in 0..n {
            let xr = &x[r * d..(r + 1) * d];
            let mean: f32 = xr.iter().sum::<f32>() / d as f32;
            let var: f32 = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for i in 0..d {
                y[r * d + i] = (xr[i] - mean) * inv * w[i] + b[i];
            }
        }
        y
    };
    let gelu_tanh = |v: f32| -> f32 {
        let beta = 0.797_884_6_f32;
        0.5 * v * (1.0 + (beta * (v + 0.044715 * v * v * v)).tanh())
    };

    // 2. Patch embed
    let mut x = linear_bias(
        &patches,
        &weights.patch_embed_w,
        &weights.patch_embed_b,
        n_patches,
        patch_dim,
        hidden,
    );

    // 3. Bilinear align_corners=True pos_embed + 2x2 merge reorder
    let side = cfg.num_pos_embed_side;
    for n in 0..n_patches {
        let mut tmp = n;
        let mw = tmp % m;
        tmp /= m;
        let mh = tmp % m;
        tmp /= m;
        let gwm = tmp % gm_w;
        let ghm = tmp / gm_w;
        let gh = ghm * m + mh;
        let gw = gwm * m + mw;
        let fy = if grid_h > 1 {
            (gh as f32) * ((side - 1) as f32) / ((grid_h - 1) as f32)
        } else {
            0.0
        };
        let fx = if grid_w > 1 {
            (gw as f32) * ((side - 1) as f32) / ((grid_w - 1) as f32)
        } else {
            0.0
        };
        let y0 = fy.floor() as usize;
        let x0 = fx.floor() as usize;
        let y1 = (y0 + 1).min(side - 1);
        let x1 = (x0 + 1).min(side - 1);
        let wy = fy - y0 as f32;
        let wx = fx - x0 as f32;
        for d in 0..hidden {
            let v00 = weights.pos_embed_w[(y0 * side + x0) * hidden + d];
            let v01 = weights.pos_embed_w[(y0 * side + x1) * hidden + d];
            let v10 = weights.pos_embed_w[(y1 * side + x0) * hidden + d];
            let v11 = weights.pos_embed_w[(y1 * side + x1) * hidden + d];
            let top = v00 + (v01 - v00) * wx;
            let bot = v10 + (v11 - v10) * wx;
            x[n * hidden + d] += top + (bot - top) * wy;
        }
    }

    // 4. ViT blocks (LayerNorm w/ bias + 2D Vision RoPE + Full 2D Attention + gelu_tanh)
    let half = hd / 2;
    let qtr = half / 2;
    let scale = 1.0 / (hd as f32).sqrt();
    for blk in &weights.blocks {
        let xn = layernorm(&x, &blk.norm1_w, &blk.norm1_b, n_patches, hidden, cfg.norm_eps);
        let mut qkv = linear_bias(&xn, &blk.qkv_w, &blk.qkv_b, n_patches, hidden, 3 * hidden);

        // Apply 2D Vision RoPE to Q (0) and K (1)
        for n in 0..n_patches {
            let mut tmp = n;
            let mw = tmp % m;
            tmp /= m;
            let mh = tmp % m;
            tmp /= m;
            let gwm = tmp % gm_w;
            let ghm = tmp / gm_w;
            let pos_h = ghm * m + mh;
            let pos_w = gwm * m + mw;
            for qk in 0..2 {
                for h in 0..heads {
                    let base = ((n * 3 + qk) * heads + h) * hd;
                    for pair in 0..half {
                        let (f_idx, pos) = if pair < qtr {
                            (pair, pos_h)
                        } else {
                            (pair - qtr, pos_w)
                        };
                        let inv_freq = cfg.rope_theta.powf(-((2 * f_idx) as f32) / (half as f32));
                        let ang = pos as f32 * inv_freq;
                        let c = ang.cos();
                        let s = ang.sin();
                        let x1 = qkv[base + pair];
                        let x2 = qkv[base + pair + half];
                        qkv[base + pair] = x1 * c - x2 * s;
                        qkv[base + pair + half] = x2 * c + x1 * s;
                    }
                }
            }
        }

        // Full 2D attention
        let mut attn = vec![0.0f32; n_patches * hidden];
        for qi in 0..n_patches {
            for h in 0..heads {
                let qb = ((qi * 3) * heads + h) * hd;
                let mut scores = vec![0.0f32; n_patches];
                let mut max_s = f32::NEG_INFINITY;
                for ki in 0..n_patches {
                    let kb = ((ki * 3 + 1) * heads + h) * hd;
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qkv[qb + d] * qkv[kb + d];
                    }
                    let sc = dot * scale;
                    scores[ki] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let ob = (qi * heads + h) * hd;
                for ki in 0..n_patches {
                    let w = scores[ki] / sum_e;
                    let vb = ((ki * 3 + 2) * heads + h) * hd;
                    for d in 0..hd {
                        attn[ob + d] += w * qkv[vb + d];
                    }
                }
            }
        }
        let ao = linear_bias(&attn, &blk.proj_w, &blk.proj_b, n_patches, hidden, hidden);
        for (a, b) in x.iter_mut().zip(&ao) {
            *a += *b;
        }

        let xn2 = layernorm(&x, &blk.norm2_w, &blk.norm2_b, n_patches, hidden, cfg.norm_eps);
        let mut fc1 = linear_bias(
            &xn2,
            &blk.fc1_w,
            &blk.fc1_b,
            n_patches,
            hidden,
            cfg.intermediate_size,
        );
        for v in &mut fc1 {
            *v = gelu_tanh(*v);
        }
        let fc2 = linear_bias(
            &fc1,
            &blk.fc2_w,
            &blk.fc2_b,
            n_patches,
            cfg.intermediate_size,
            hidden,
        );
        for (a, b) in x.iter_mut().zip(&fc2) {
            *a += *b;
        }
    }

    // 5. Spatial patch merger
    let n_merged = n_patches / (m * m);
    let m_in = hidden * m * m;
    let xn = layernorm(
        &x,
        &weights.merger_norm_w,
        &weights.merger_norm_b,
        n_patches,
        hidden,
        cfg.norm_eps,
    );
    let mut m1 = linear_bias(
        &xn,
        &weights.merger_fc1_w,
        &weights.merger_fc1_b,
        n_merged,
        m_in,
        m_in,
    );
    for v in &mut m1 {
        *v = gelu_tanh(*v);
    }
    let out = linear_bias(
        &m1,
        &weights.merger_fc2_w,
        &weights.merger_fc2_b,
        n_merged,
        m_in,
        cfg.out_hidden_size,
    );
    Ok(EncodedVisionSpan {
        merged_grid_t: 1,
        merged_grid_h: grid_h / m,
        merged_grid_w: grid_w / m,
        rows: VisionRows::Host(out),
    })
}

// A weak reference keeps the identity of this exact allocation unique even
// when replacing a model while another thread holds the previous encoder.
#[cfg(not(cpu_only))]
#[derive(Default)]
pub struct VisionCache {
    owner: std::sync::Weak<Qwen4VitWeightsF32>,
    stream: Option<crate::cuda_ffi::CudaStream>,
    buffers: VisionBuffers,
}

#[cfg(not(cpu_only))]
type DeviceRows = std::sync::Arc<crate::cuda_ffi::DeviceBuffer<f32>>;

#[cfg(not(cpu_only))]
#[derive(Default)]
struct VisionBuffers {
    source: Option<packed::Source>,
    encoded: Option<crate::cuda_ffi::DeviceBuffer<u8>>,
    weights: std::collections::HashMap<(usize, usize), DeviceRows>,
    scratch: std::collections::HashMap<&'static str, DeviceRows>,
    keep_weights: bool,
}

#[cfg(not(cpu_only))]
impl VisionBuffers {
    fn workspace(&mut self, key: &'static str, len: usize) -> Result<DeviceRows> {
        if let Some(buffer) = self.scratch.get(key).filter(|b| b.len() >= len) {
            return Ok(buffer.clone());
        }
        self.scratch.remove(key);
        let buffer = std::sync::Arc::new(crate::cuda_ffi::DeviceBuffer::alloc(len)?);
        self.scratch.insert(key, buffer.clone());
        Ok(buffer)
    }
}

#[cfg(not(cpu_only))]
impl VisionCache {
    pub fn release(&mut self) {
        *self = Self::default();
    }

    /// Return all device allocations while retaining the compact host
    /// representation of the same immutable model.
    pub fn release_device(&mut self) {
        self.stream = None;
        self.buffers = VisionBuffers { source: self.buffers.source.take(), ..VisionBuffers::default() };
    }

    pub fn weight_bytes(&self) -> usize {
        self.buffers.weights.values().map(|b| b.len() * std::mem::size_of::<f32>()).sum()
    }

    pub fn encode(
        &mut self, weights: &std::sync::Arc<Qwen4VitWeightsF32>, frame: RgbFrameView<'_>,
        resident: bool, cancelled: &dyn Fn() -> bool,
    ) -> Result<EncodedVisionSpan> {
        self.encode_inner(weights, None, frame, resident, cancelled)
    }

    /// True 2-frame temporal delta encoding (`temporal_patch_size = 2`): `frame_prev` feeds
    /// temporal slot 0 and `frame_curr` feeds temporal slot 1 on the cached GPU ViT stream.
    pub fn encode_pair(
        &mut self,
        weights: &std::sync::Arc<Qwen4VitWeightsF32>,
        frame_prev: RgbFrameView<'_>,
        frame_curr: RgbFrameView<'_>,
        resident: bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<EncodedVisionSpan> {
        self.encode_inner(weights, Some(frame_prev), frame_curr, resident, cancelled)
    }

    fn encode_inner(
        &mut self,
        weights: &std::sync::Arc<Qwen4VitWeightsF32>,
        frame_prev: Option<RgbFrameView<'_>>,
        frame_curr: RgbFrameView<'_>,
        resident: bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<EncodedVisionSpan> {
        let identity = std::sync::Arc::downgrade(weights);
        if !self.owner.ptr_eq(&identity) {
            self.release();
            self.owner = identity;
        } else if !resident {
            self.release_device();
        }
        if self.stream.is_none() {
            self.stream = Some(crate::cuda_ffi::CudaStream::new_non_blocking()?);
        }
        self.buffers.keep_weights = resident;
        let result = forward_with_buffers(
            weights, frame_prev, frame_curr, &mut self.buffers, self.stream.as_ref().unwrap(), cancelled,
        );
        if !resident || result.is_err() { self.release_device(); }
        result
    }
}

/// Single-use reference entry for callers without a model owner.
#[cfg(not(cpu_only))]
pub fn vit_forward_gpu(
    weights: &Qwen4VitWeightsF32,
    frame: RgbFrameView<'_>,
) -> Result<EncodedVisionSpan> {
    let stream = crate::cuda_ffi::CudaStream::new_non_blocking()?;
    forward_with_buffers(weights, None, frame, &mut VisionBuffers::default(), &stream, &|| false)
}

/// Single-use GPU entry for a true 2-frame temporal delta pair (`frame_prev`, `frame_curr`).
#[cfg(not(cpu_only))]
pub fn vit_forward_gpu_pair(
    weights: &Qwen4VitWeightsF32,
    frame_prev: RgbFrameView<'_>,
    frame_curr: RgbFrameView<'_>,
) -> Result<EncodedVisionSpan> {
    let stream = crate::cuda_ffi::CudaStream::new_non_blocking()?;
    forward_with_buffers(
        weights,
        Some(frame_prev),
        frame_curr,
        &mut VisionBuffers::default(),
        &stream,
        &|| false,
    )
}

#[cfg(not(cpu_only))]
fn forward_with_buffers<'a>(
    weights: &'a Qwen4VitWeightsF32,
    frame_prev: Option<RgbFrameView<'_>>,
    frame: RgbFrameView<'_>,
    buffers: &mut VisionBuffers,
    stream: &crate::cuda_ffi::CudaStream,
    cancelled: &dyn Fn() -> bool,
) -> Result<EncodedVisionSpan> {
    use crate::cuda_ffi::{
        check_rt, qwen4_vit_add_inplace_f32, qwen4_vit_fa2_d72_f32, qwen4_vit_gelu_tanh_inplace,
        qwen4_vit_layernorm_f32, qwen4_vit_linear_bias_f32, qwen4_vit_pos_embed_bilinear_add,
        qwen4_vit_preprocess_rgb24, qwen4_vit_rope_2d_f32, DeviceBuffer,
    };

    let cfg = &weights.cfg;
    let p = cfg.patch_size;
    let tp = cfg.temporal_patch_size;
    let m = cfg.spatial_merge_size;
    let hidden = cfg.hidden_size;
    let heads = cfg.num_heads;
    let (grid_h, grid_w) = checked_grid(weights, frame)?;
    let hd = cfg.head_dim();
    let n_patches = grid_h * grid_w;
    let patch_dim = 3 * tp * p * p;

    if cancelled() { bail!("vision cancelled"); }
    let d_patches = buffers.workspace("d_patches", n_patches * patch_dim)?;
    if let Some(prev) = frame_prev {
        let (_, host_patches) = preprocess_rgb24_temporal_pair_cpu(cfg, prev, frame)?;
        check_rt(
            unsafe {
                crate::cuda_ffi::cudaMemcpyAsync(
                    d_patches.as_ptr() as *mut std::ffi::c_void,
                    host_patches.as_ptr() as *const std::ffi::c_void,
                    host_patches.len() * std::mem::size_of::<f32>(),
                    crate::cuda_ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream.raw(),
                )
            },
            "vit_temporal_pair_patches_h2d",
        )?;
        stream.sync()?;
    } else {
        let d_rgb = DeviceBuffer::from_slice(frame.rgb)?;
        check_rt(
            unsafe {
                qwen4_vit_preprocess_rgb24(
                    d_rgb.as_ptr(),
                    d_patches.as_ptr() as *mut f32,
                    frame.width as i32,
                    frame.height as i32,
                    p as i32,
                    tp as i32,
                    m as i32,
                    stream.raw(),
                )
            },
            "vit_preprocess_rgb24",
        )?;
    }

    // All weights below borrow the model for this entire invocation.
    // Drain on an error or cancellation before releasing those borrows.
    struct UploadGuard<'s>(Option<&'s crate::cuda_ffi::CudaStream>);
    impl Drop for UploadGuard<'_> {
        fn drop(&mut self) {
            if let Some(stream) = self.0 { let _ = stream.sync(); }
        }
    }
    let mut uploads = UploadGuard(Some(stream));
    let upload = |buffers: &mut VisionBuffers, slot, data: &'a [f32]| -> Result<DeviceRows> {
        let key = (data.as_ptr() as usize, data.len());
        if let Some(buffer) = buffers.weights.get(&key) {
            return Ok(buffer.clone());
        }
        let buffer = if buffers.keep_weights {
            let out = std::sync::Arc::new(DeviceBuffer::alloc(data.len())?);
            buffers.weights.insert(key, out.clone());
            out
        } else {
            // One weight and one bias are live per layer operation. The
            // next copy follows the previous consumer on the same stream.
            buffers.workspace(slot, data.len())?
        };
        // SAFETY: immutable host storage lives through the final fence
        // and the two staging slots are disjoint from each other and all
        // activation buffers. No other stream sees temporary storage.
        if let Some(source) = &buffers.source {
            unsafe { source.upload(key, &mut buffers.encoded, &buffer, stream)?; }
        } else {
            unsafe { buffer.copy_from_slice_at_async(0, data, stream)?; }
        }
        Ok(buffer)
    };
    let pair = |buffers: &mut VisionBuffers, matrix: &'a [f32], bias: &'a [f32]| {
        Ok::<_, anyhow::Error>((
            upload(buffers, "matrix", matrix)?, upload(buffers, "bias", bias)?,
        ))
    };
    let (d_pw, d_pb) = pair(buffers, &weights.patch_embed_w, &weights.patch_embed_b)?;
    let d_x = buffers.workspace("d_x", n_patches * hidden)?;
    check_rt(
        unsafe {
            qwen4_vit_linear_bias_f32(
                d_patches.as_ptr(),
                d_pw.as_ptr(),
                d_pb.as_ptr(),
                d_x.as_ptr() as *mut f32,
                n_patches as i32,
                patch_dim as i32,
                hidden as i32,
                stream.raw(),
            )
        },
        "vit_patch_embed",
    )?;

    let d_pos = upload(buffers, "matrix", &weights.pos_embed_w)?;
    check_rt(
        unsafe {
            qwen4_vit_pos_embed_bilinear_add(
                d_pos.as_ptr(),
                d_x.as_ptr() as *mut f32,
                cfg.num_pos_embed_side as i32,
                grid_h as i32,
                grid_w as i32,
                hidden as i32,
                m as i32,
                stream.raw(),
            )
        },
        "vit_pos_embed_bilinear_add",
    )?;

    let d_xn = buffers.workspace("d_xn", n_patches * hidden)?;
    let d_qkv = buffers.workspace("d_qkv", n_patches * 3 * hidden)?;
    let d_attn = buffers.workspace("d_attn", n_patches * hidden)?;
    let d_proj = buffers.workspace("d_proj", n_patches * hidden)?;
    let d_fc1 = buffers.workspace("d_fc1", n_patches * cfg.intermediate_size)?;
    let d_fc2 = buffers.workspace("d_fc2", n_patches * hidden)?;

    for blk in &weights.blocks {
        if cancelled() { bail!("vision cancelled"); }
        let (n1w, n1b) = pair(buffers, &blk.norm1_w, &blk.norm1_b)?;
        check_rt(
            unsafe {
                qwen4_vit_layernorm_f32(
                    d_x.as_ptr(),
                    n1w.as_ptr(),
                    n1b.as_ptr(),
                    d_xn.as_ptr() as *mut f32,
                    n_patches as i32,
                    hidden as i32,
                    cfg.norm_eps,
                    stream.raw(),
                )
            },
            "vit_norm1",
        )?;
        let (qkvw, qkvb) = pair(buffers, &blk.qkv_w, &blk.qkv_b)?;
        check_rt(
            unsafe {
                qwen4_vit_linear_bias_f32(
                    d_xn.as_ptr(),
                    qkvw.as_ptr(),
                    qkvb.as_ptr(),
                    d_qkv.as_ptr() as *mut f32,
                    n_patches as i32,
                    hidden as i32,
                    (3 * hidden) as i32,
                    stream.raw(),
                )
            },
            "vit_qkv",
        )?;
        check_rt(
            unsafe {
                qwen4_vit_rope_2d_f32(
                    d_qkv.as_ptr() as *mut f32,
                    grid_h as i32,
                    grid_w as i32,
                    heads as i32,
                    hd as i32,
                    m as i32,
                    cfg.rope_theta,
                    stream.raw(),
                )
            },
            "vit_rope_2d",
        )?;
        check_rt(
            unsafe {
                qwen4_vit_fa2_d72_f32(
                    d_qkv.as_ptr(),
                    d_attn.as_ptr() as *mut f32,
                    n_patches as i32,
                    heads as i32,
                    hd as i32,
                    stream.raw(),
                )
            },
            "vit_fa2_d72",
        )?;
        let (pw, pb) = pair(buffers, &blk.proj_w, &blk.proj_b)?;
        check_rt(
            unsafe {
                qwen4_vit_linear_bias_f32(
                    d_attn.as_ptr(),
                    pw.as_ptr(),
                    pb.as_ptr(),
                    d_proj.as_ptr() as *mut f32,
                    n_patches as i32,
                    hidden as i32,
                    hidden as i32,
                    stream.raw(),
                )
            },
            "vit_proj",
        )?;
        check_rt(
            unsafe {
                qwen4_vit_add_inplace_f32(
                    d_x.as_ptr() as *mut f32,
                    d_proj.as_ptr(),
                    (n_patches * hidden) as i32,
                    stream.raw(),
                )
            },
            "vit_res1",
        )?;

        let (n2w, n2b) = pair(buffers, &blk.norm2_w, &blk.norm2_b)?;
        check_rt(
            unsafe {
                qwen4_vit_layernorm_f32(
                    d_x.as_ptr(),
                    n2w.as_ptr(),
                    n2b.as_ptr(),
                    d_xn.as_ptr() as *mut f32,
                    n_patches as i32,
                    hidden as i32,
                    cfg.norm_eps,
                    stream.raw(),
                )
            },
            "vit_norm2",
        )?;
        let (f1w, f1b) = pair(buffers, &blk.fc1_w, &blk.fc1_b)?;
        check_rt(
            unsafe {
                qwen4_vit_linear_bias_f32(
                    d_xn.as_ptr(),
                    f1w.as_ptr(),
                    f1b.as_ptr(),
                    d_fc1.as_ptr() as *mut f32,
                    n_patches as i32,
                    hidden as i32,
                    cfg.intermediate_size as i32,
                    stream.raw(),
                )
            },
            "vit_fc1",
        )?;
        check_rt(
            unsafe {
                qwen4_vit_gelu_tanh_inplace(
                    d_fc1.as_ptr() as *mut f32,
                    (n_patches * cfg.intermediate_size) as i32,
                    stream.raw(),
                )
            },
            "vit_gelu",
        )?;
        let (f2w, f2b) = pair(buffers, &blk.fc2_w, &blk.fc2_b)?;
        check_rt(
            unsafe {
                qwen4_vit_linear_bias_f32(
                    d_fc1.as_ptr(),
                    f2w.as_ptr(),
                    f2b.as_ptr(),
                    d_fc2.as_ptr() as *mut f32,
                    n_patches as i32,
                    cfg.intermediate_size as i32,
                    hidden as i32,
                    stream.raw(),
                )
            },
            "vit_fc2",
        )?;
        check_rt(
            unsafe {
                qwen4_vit_add_inplace_f32(
                    d_x.as_ptr() as *mut f32,
                    d_fc2.as_ptr(),
                    (n_patches * hidden) as i32,
                    stream.raw(),
                )
            },
            "vit_res2",
        )?;
    }

    let n_merged = n_patches / (m * m);
    let m_in = hidden * m * m;
    let (mnw, mnb) = pair(buffers, &weights.merger_norm_w, &weights.merger_norm_b)?;
    check_rt(
        unsafe {
            qwen4_vit_layernorm_f32(
                d_x.as_ptr(),
                mnw.as_ptr(),
                mnb.as_ptr(),
                d_xn.as_ptr() as *mut f32,
                n_patches as i32,
                hidden as i32,
                cfg.norm_eps,
                stream.raw(),
            )
        },
        "vit_merger_norm",
    )?;
    let (mf1w, mf1b) = pair(buffers, &weights.merger_fc1_w, &weights.merger_fc1_b)?;
    let d_m1 = buffers.workspace("d_m1", n_merged * m_in)?;
    check_rt(
        unsafe {
            qwen4_vit_linear_bias_f32(
                d_xn.as_ptr(),
                mf1w.as_ptr(),
                mf1b.as_ptr(),
                d_m1.as_ptr() as *mut f32,
                n_merged as i32,
                m_in as i32,
                m_in as i32,
                stream.raw(),
            )
        },
        "vit_merger_fc1",
    )?;
    check_rt(
        unsafe {
            qwen4_vit_gelu_tanh_inplace(
                d_m1.as_ptr() as *mut f32,
                (n_merged * m_in) as i32,
                stream.raw(),
            )
        },
        "vit_merger_gelu",
    )?;
    let (mf2w, mf2b) = pair(buffers, &weights.merger_fc2_w, &weights.merger_fc2_b)?;
    let d_out = DeviceBuffer::<f32>::alloc(n_merged * cfg.out_hidden_size)?;
    check_rt(
        unsafe {
            qwen4_vit_linear_bias_f32(
                d_m1.as_ptr(),
                mf2w.as_ptr(),
                mf2b.as_ptr(),
                d_out.as_ptr() as *mut f32,
                n_merged as i32,
                m_in as i32,
                cfg.out_hidden_size as i32,
                stream.raw(),
            )
        },
        "vit_merger_fc2",
    )?;
    stream.sync()?;
    uploads.0 = None;

    Ok(EncodedVisionSpan {
        merged_grid_t: 1,
        merged_grid_h: grid_h / m,
        merged_grid_w: grid_w / m,
        rows: VisionRows::Device(std::sync::Arc::new(d_out)),
    })
}

#[cfg(test)]
mod temporal_and_token_tests {
    use super::*;

    fn tiny_vit_weights() -> Qwen4VitWeightsF32 {
        let cfg = Qwen4VitConfig {
            depth: 1,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            hidden_size: 16,
            num_heads: 2,
            intermediate_size: 32,
            num_pos_embed_side: 2,
            out_hidden_size: 32,
            rope_theta: 10_000.0,
            norm_eps: 1e-6,
        };
        let mut patch_embed_w = vec![0.0f32; 16 * 3 * 2 * 16 * 16];
        for (i, v) in patch_embed_w.iter_mut().enumerate() {
            // Distinct non-constant per-channel & temporal weights so LayerNorm sees real variance.
            let sign = if (i / (16 * 16)) % 2 == 0 { 1.0 } else { -1.5 };
            *v = sign * ((((i * 31 + 7) % 97) as f32) * 0.002 - 0.09);
        }
        Qwen4VitWeightsF32 {
            cfg,
            patch_embed_w,
            patch_embed_b: vec![0.0; 16],
            pos_embed_w: vec![0.0; 4 * 16],
            blocks: vec![VitBlockWeightsF32 {
                norm1_w: vec![1.0; 16],
                norm1_b: vec![0.0; 16],
                qkv_w: vec![0.02; 48 * 16],
                qkv_b: vec![0.0; 48],
                proj_w: vec![0.02; 16 * 16],
                proj_b: vec![0.0; 16],
                norm2_w: vec![1.0; 16],
                norm2_b: vec![0.0; 16],
                fc1_w: vec![0.02; 32 * 16],
                fc1_b: vec![0.0; 32],
                fc2_w: vec![0.02; 16 * 32],
                fc2_b: vec![0.0; 16],
            }],
            merger_norm_w: vec![1.0; 16],
            merger_norm_b: vec![0.0; 16],
            merger_fc1_w: (0..64 * 64)
                .map(|i| (((i * 13 + 5) % 41) as f32) * 0.02 - 0.4)
                .collect(),
            merger_fc1_b: vec![0.0; 64],
            merger_fc2_w: (0..32 * 64)
                .map(|i| (((i * 17 + 11) % 37) as f32) * 0.02 - 0.36)
                .collect(),
            merger_fc2_b: vec![0.0; 32],
        }
    }

    #[test]
    fn true_2frame_temporal_patching_differs_from_static_and_multi_span_mrope_advances() {
        let w = tiny_vit_weights();
        let frame_a = vec![40u8; 32 * 32 * 3];
        let mut frame_b = vec![210u8; 32 * 32 * 3];
        for (i, px) in frame_b.iter_mut().enumerate() {
            *px = ((i * 19 + 73) % 256) as u8;
        }
        let va = RgbFrameView::new(32, 32, &frame_a).unwrap();
        let vb = RgbFrameView::new(32, 32, &frame_b).unwrap();

        let static_span = vit_forward_cpu_ref(&w, va).unwrap();
        let pair_span = vit_forward_cpu_ref_pair(&w, va, vb).unwrap();
        assert_eq!(static_span.merged_grid_t, 1);
        assert_eq!(pair_span.merged_grid_t, 1);
        assert_eq!(static_span.num_tokens(), pair_span.num_tokens());

        let s_host = static_span.read_embeddings().unwrap();
        let p_host = pair_span.read_embeddings().unwrap();
        let max_delta = s_host
            .iter()
            .zip(p_host.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_delta > 1e-4, "2-frame temporal delta must differ from static duplicate: {max_delta}");

        let (pt, ph, pw, next_pos) =
            mrope_3d_coords_multi_span(&[&static_span, &pair_span], 10);
        assert_eq!(pt.len(), static_span.num_tokens() + pair_span.num_tokens());
        assert_eq!(ph.len(), pt.len());
        assert_eq!(pw.len(), pt.len());
        assert_eq!(pt[0], 10);
        assert!(next_pos > 10);

        let cfg_json = serde_json::json!({
            "vision_start_token_id": 111,
            "vision_end_token_id": 222,
            "image_token_id": 333
        });
        let hdr: crate::w4m::W4mHeader = unsafe { std::mem::zeroed() };
        let toks = VisionSpecialTokens::from_w4m(&hdr, &cfg_json);
        assert_eq!(toks.vision_start, 111);
        assert_eq!(toks.vision_end, 222);
        assert_eq!(toks.image_pad, 333);
    }
}
