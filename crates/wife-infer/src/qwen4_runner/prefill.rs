//! Immutable Q6_K weight views for batched prefill. Tensor Core and
//! adapter projections require different representations and reduction
//! orders. Neither view is referenced by the static decode graphs.

use super::{daily_residency, GpuAttnLayer, Matrix, Projection, Qwen4GpuRunner, VmmPool};
use crate::codec::{Q6_K_BLOCK_BYTES, Q6_K_BLOCK_SIZE};
use crate::cuda_ffi::{
    check_rt, qwen4_pack_projection, qwen4_projection_panel_bytes, qwen4_tc_unpack_matrices,
    Qwen4TcMatrix,
};
use anyhow::{ensure, Context, Result};

struct Panel {
    source: usize,
    data: usize,
    blocks: usize,
}

#[derive(Default)]
pub(super) struct PrefillWeights {
    data: Option<VmmPool>,
    pub(super) matrices: Vec<Qwen4TcMatrix>,
    panels: Vec<Panel>,
}

impl PrefillWeights {
    pub(super) fn is_resident(&self) -> bool {
        self.data.is_some()
    }

    pub(super) fn panels_for(&self, source: usize) -> *const u8 {
        match self.panels.binary_search_by_key(&source, |p| p.source) {
            Ok(index) => self.panels[index].data as *const u8,
            Err(_) => std::ptr::null(),
        }
    }
}

pub(super) fn available() -> Result<usize> {
    let (free, _) = VmmPool::query_vram_info()?;
    Ok(daily_residency(free, 0, crate::vram_guard::query_dxgi_video_memory_info()))
}

/// Reserve enough free VRAM above `DAILY_FREE_BYTES` when caching optional FP16 prefill weights
/// so warm 100%-resident turns keep both `prefill_weights` and `prefill_workspace` resident
/// without crossing `DAILY_FREE_BYTES` or triggering repeated evict/re-unpack thrashing.
const PREFILL_WEIGHTS_HEADROOM_BYTES: usize = 128 << 20;

impl Qwen4GpuRunner {
    pub(super) fn supports_tc_prefill(&self) -> bool {
        std::env::var("WIFE_NO_TC_PREFILL").as_deref() != Ok("1")
            && (self.cfg.hidden_size & 255) == 0
            && (self.cfg.moe_intermediate & 127) == 0
    }

    pub fn resident_prefill_bytes(&self) -> usize {
        self.prefill_weights.data.as_ref().map_or(0, VmmPool::mapped_bytes)
    }

    pub(super) fn make_room(&mut self, growth: usize) -> Result<()> {
        if growth > 0 && self.prefill_workspace.has_device_buffers() && available()? < growth {
            self.stream.sync()?;
            self.prefill_workspace.release_device_buffers();
        }
        if growth > 0 && !self.aux_prefix_cache.is_empty() && available()? < growth {
            self.stream.sync()?;
            self.aux_prefix_cache.clear();
        }
        if growth > 0 && self.prefill_weights.data.is_some() && available()? < growth {
            self.stream.sync()?;
            self.prefill_weights = PrefillWeights::default();
        }
        Ok(())
    }

    pub(super) fn prepare_prefill_weights(&mut self) -> Result<()> {
        if self.game || self.branching || self.prefill_weights.data.is_some()
            || self.active_hot_bytes < self.daily_hot_bytes
        {
            return Ok(());
        }
        let gran = self.memory.kv_pool.granularity();
        let capacity = available()?.saturating_sub(PREFILL_WEIGHTS_HEADROOM_BYTES) / gran * gran;
        let panel_bytes = unsafe { qwen4_projection_panel_bytes() };
        let mut bytes = 0usize;
        let mut matrices = Vec::new();
        let mut panels = Vec::new();
        let mut add = |matrix: &Matrix, adapted: bool| -> Result<()> {
            let Matrix::Packed(raw) = matrix else { return Ok(()) };
            ensure!(raw.len() % Q6_K_BLOCK_BYTES == 0, "invalid Q6_K prefill matrix");
            let blocks = raw.len() / Q6_K_BLOCK_BYTES;
            let stride = if adapted { panel_bytes } else { Q6_K_BLOCK_SIZE * size_of::<u16>() };
            let size = blocks.checked_mul(stride).context("prefill matrix size overflow")?;
            if size == 0 || size > capacity - bytes { return Ok(()); }
            let source = raw.as_ptr() as usize;
            if adapted {
                panels.push(Panel { source, data: bytes, blocks });
            } else {
                matrices.push(Qwen4TcMatrix {
                    q6: source, half_data: bytes, elements: blocks * Q6_K_BLOCK_SIZE,
                });
            }
            bytes += size;
            Ok(())
        };
        for block in self.blocks.iter().chain(&self.mtp_block) {
            for hc in [&block.attn_hc, &block.mlp_hc] {
                add(&hc.w_down, false)?;
                add(&hc.w_up, false)?;
            }
        }
        let mut projections = |layers: &[&Projection]| -> Result<()> {
            let adapted = layers.iter().any(|p| self.projection(p).count != 0);
            for p in layers {
                // Match the projection kernel's shape contract. Narrow
                // projections use the same warp reductions as decode.
                if !adapted || (p.rows >= 128 && p.cols % 256 == 0
                    && !(p.cols >= 4096 && p.rows <= 512))
                {
                    add(&p.matrix, adapted)?;
                }
            }
            Ok(())
        };
        for block in self.blocks.iter().chain(&self.mtp_block) {
            match &block.attn {
                GpuAttnLayer::Gdn(g) => projections(&[&g.w_qkv, &g.w_z, &g.w_a, &g.w_b, &g.w_out])?,
                GpuAttnLayer::Qsa(q) => projections(&[&q.w_q, &q.w_k, &q.w_v, &q.w_o])?,
            }
        }
        for block in &self.blocks {
            let moe = &block.moe;
            projections(&[&moe.sh_gate_w, &moe.sh_up_w, &moe.sh_down_w])?;
        }
        if bytes == 0 { return Ok(()); }
        // One mapping retires the entire immutable set on tier changes.
        let mut data = VmmPool::reserve_with_chunk(0, bytes, bytes)?;
        data.resize_mapped(bytes)?;
        for matrix in &mut matrices { matrix.half_data += data.va_base() as usize; }
        for panel in &mut panels { panel.data += data.va_base() as usize; }
        matrices.sort_unstable_by_key(|m| m.q6);
        panels.sort_unstable_by_key(|p| p.source);
        // SAFETY: every source is runner-owned and every destination is a
        // disjoint whole-block range. The stream orders all reads after
        // packing. Drain before releasing the allocation on submission error.
        let enqueue = || -> Result<()> {
            if !matrices.is_empty() {
                check_rt(unsafe {
                    qwen4_tc_unpack_matrices(matrices.as_ptr(), matrices.len(), self.stream.raw())
                }, "prepare Tensor Core weights")?;
            }
            for panel in &panels {
                check_rt(unsafe {
                    qwen4_pack_projection(
                        panel.source as *const u8, panel.data as *mut u8, panel.blocks, self.stream.raw(),
                    )
                }, "prepare adapter projection")?;
            }
            Ok(())
        };
        if let Err(err) = enqueue() {
            self.stream.sync()?;
            return Err(err);
        }
        self.prefill_weights = PrefillWeights { data: Some(data), matrices, panels };
        Ok(())
    }
}
