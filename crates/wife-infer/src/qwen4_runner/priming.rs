//! An uncommitted system prefix for an idle, empty runner. Unlike a normal
//! rewind checkpoint, this also owns the KV rows and pooled index keys.
//! User tokens, sampler state and the visible stream are never staged.

use super::{GpuStateSnapshot, IndexKeys, Qwen4GpuRunner};
use crate::cuda_ffi::{check_rt, cudaMemcpyAsync, DeviceBuffer, CUDA_MEMCPY_DEVICE_TO_DEVICE};
use anyhow::{ensure, Context, Result};
use std::sync::Arc;

pub struct PrimedPrefix {
    snapshot: GpuStateSnapshot,
    keys: DeviceBuffer<u8>,
}

impl Qwen4GpuRunner {
    pub fn can_prime(&self) -> bool {
        self.seq_pos == 0 && !self.branching && !self.isolated && self.spill_tokens() == 0
            && self.poisoned.is_none()
    }

    // Every completed QSA index group before the boundary is append-only.
    // The recurrent checkpoint already owns the unfinished group and MTP tail.
    fn prefix_ranges(&self, tokens: usize) -> Result<Vec<(*mut u8, usize)>> {
        let bytes = self.row_bytes.checked_mul(tokens).context("prefix KV size overflow")?;
        ensure!(bytes <= self.memory.kv_pool.mapped_bytes() && self.spill_tokens() == 0,
            "prefix KV is not resident");
        let mut ranges = vec![(self.memory.kv_pool.va_base() as *mut u8, bytes)];
        for kv in self.qsa_kv_states.iter().chain(&self.mtp_qsa_kv) {
            let IndexKeys::Main(buffer) = &kv.pooled_k else { anyhow::bail!("isolated prefix keys") };
            let count = (tokens / self.cfg.qsa_compress_ratio)
                .checked_mul(self.cfg.qsa_idx_dim).context("prefix index size overflow")?;
            ensure!(count <= buffer.len(), "prefix index outside resident buffer");
            if count > 0 {
                ranges.push((buffer.as_ptr().cast_mut().cast(), count * std::mem::size_of::<u16>()));
            }
        }
        Ok(ranges)
    }

    fn transfer_prefix(&self, prefix: &PrimedPrefix, save: bool) -> Result<()> {
        let ranges = self.prefix_ranges(prefix.snapshot.position())?;
        let mut offset = 0usize;
        for (live, bytes) in ranges {
            ensure!(bytes <= prefix.keys.len() - offset, "invalid prefix allocation");
            // SAFETY: both ranges are device-owned, disjoint and checked
            // above. The enclosing operation drains before releasing either.
            let packed = unsafe { prefix.keys.as_ptr().cast_mut().add(offset) };
            let (dst, src) = if save { (packed, live) } else { (live, packed) };
            check_rt(unsafe {
                cudaMemcpyAsync(dst.cast(), src.cast(), bytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, self.stream.raw())
            }, "copy primed KV")?;
            offset += bytes;
        }
        ensure!(offset == prefix.keys.len(), "prefix shape changed");
        Ok(())
    }

    pub(super) fn isolated_prefix_ranges(&self, tokens: usize) -> Result<Vec<(*mut u8, usize)>> {
        ensure!(self.isolated, "isolated_prefix_ranges requires isolated branch");
        let bytes = self.row_bytes.checked_mul(tokens).context("isolated prefix KV size overflow")?;
        ensure!(bytes <= self.branch_kv_buf.mapped_bytes(), "isolated prefix KV is not resident");
        let mut ranges = vec![(self.branch_kv_buf.va_base() as *mut u8, bytes)];
        for kv in &self.qsa_kv_states {
            let IndexKeys::Isolated(pool) = &kv.pooled_k else {
                anyhow::bail!("expected isolated QSA prefix keys");
            };
            let count = (tokens / self.cfg.qsa_compress_ratio.max(1))
                .checked_mul(self.cfg.qsa_idx_dim)
                .context("isolated prefix index size overflow")?;
            let idx_bytes = count
                .checked_mul(std::mem::size_of::<u16>())
                .context("isolated prefix index byte overflow")?;
            ensure!(idx_bytes <= pool.mapped_bytes(), "isolated prefix index outside resident pool");
            if idx_bytes > 0 {
                ranges.push((pool.va_base() as *mut u8, idx_bytes));
            }
        }
        Ok(ranges)
    }

    pub(super) fn transfer_isolated_prefix(
        &self,
        keys: &DeviceBuffer<u8>,
        tokens: usize,
        save: bool,
    ) -> Result<()> {
        let ranges = self.isolated_prefix_ranges(tokens)?;
        let mut offset = 0usize;
        for (live, bytes) in ranges {
            ensure!(bytes <= keys.len() - offset, "invalid isolated prefix allocation");
            // SAFETY: both ranges are device-owned, disjoint, and bounds-checked above.
            // Stream ordering guarantees completion before either buffer is reused or dropped.
            let packed = unsafe { keys.as_ptr().cast_mut().add(offset) };
            let (dst, src) = if save { (packed, live) } else { (live, packed) };
            check_rt(unsafe {
                cudaMemcpyAsync(dst.cast(), src.cast(), bytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, self.stream.raw())
            }, "copy isolated aux prefix KV")?;
            offset += bytes;
        }
        ensure!(offset == keys.len(), "isolated prefix shape changed");
        Ok(())
    }

    /// Use exactly the same prefill call and token grouping as a cold
    /// foreground request. Retire partial work before returning the runner.
    pub fn prime_system(
        &mut self, tokens: &[u32], task: &str, controls: &[f32; 16], lora: &[f32; 4],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<PrimedPrefix>> {
        if !self.can_prime() || tokens.is_empty() || tokens.len() >= self.active_rows() || cancelled() {
            return Ok(None);
        }
        // Only system tokens are evaluated. No generation budget is
        // reserved and no spill archive can be consumed by staging.
        self.begin_replay(0)?;
        let result = (|| {
            if !self.prefill_interruptible(tokens, task, true, controls, lora, cancelled)? {
                return Ok(None);
            }
            let ranges = self.prefix_ranges(tokens.len())?;
            let bytes = ranges.iter().try_fold(0usize, |acc, &(_, len)| acc.checked_add(len))
                .context("prefix size overflow")?;
            let growth = self.checkpoint_len().checked_mul(std::mem::size_of::<f32>())
                .and_then(|len| bytes.checked_add(len)).context("prefix state size overflow")?;
            self.make_room(growth)?;
            let mut checkpoint = None;
            self.save_checkpoint(&mut checkpoint)?;
            let prefix = PrimedPrefix {
                snapshot: checkpoint.context("missing system checkpoint")?,
                keys: DeviceBuffer::alloc(bytes)?,
            };
            self.transfer_prefix(&prefix, true)?;
            Ok(Some(prefix))
        })();
        let restore = self.reset_state_async();
        let drained = self.stream.sync();
        restore.and(drained).inspect_err(|e| {
            self.poisoned = Some(format!("system prefill cleanup failed: {e:#}"));
        })?;
        result
    }

    /// The caller must have matched the entire token sequence, epoch, mask,
    /// steering and adapters. A runner reset or tier change expires the copy.
    pub fn install_system(&mut self, prefix: PrimedPrefix) -> Result<Option<GpuStateSnapshot>> {
        if !self.can_prime() || !Arc::ptr_eq(&self.checkpoint_epoch, &prefix.snapshot.epoch) {
            return Ok(None);
        }
        self.ensure_kv_mapped(prefix.snapshot.position())?;
        let transfer = self.transfer_prefix(&prefix, false).and_then(|()| {
            self.transfer_checkpoint(&prefix.snapshot.state, prefix.snapshot.cursor, false)
        });
        transfer.and(self.stream.sync()).inspect_err(|e| {
            self.poisoned = Some(format!("install_system transfer/sync failed: {e:#}"));
        })?;
        self.set_cursor(prefix.snapshot.cursor);
        Ok(Some(prefix.snapshot))
    }
}
