//! A generated token has decode state. The same token in a later prompt
//! has batched prefill state. Keep the latter at delivery boundaries,
//! retaining complete tiles so extending a conversation only revisits
//! the open tile plus the newly delivered turn.

use super::{Anchors, Delivery, GpuStateSnapshot, LivingBrain};
use anyhow::{ensure, Context, Result};

/// A very short final tile must remain part of its original submission.
/// Calling the runner separately for it can select a decode graph instead
/// of the final prefill kernel. Keep all full tiles at their original width.
pub(super) fn history_boundary(system: usize, end: usize, tile: usize) -> usize {
    let size = end.saturating_sub(system);
    let tail = size % tile;
    let full = size - tail;
    let eligible = if (1..8).contains(&tail) { full.saturating_sub(tile) } else { full };
    system + eligible
}

impl Anchors {
    pub(super) fn best(
        &self, common: usize, system: usize, history: usize, prompt: usize, boundary: usize,
    ) -> Option<&GpuStateSnapshot> {
        let root = self.system.as_ref().filter(|s| s.position() == system && system <= common)?;
        let prior = self.history.as_ref().filter(|h| h.position() == history && history <= common);
        if ((history == system && self.history.is_none()) || prior.is_some()) && prompt <= common {
            if let Some(hit) = self.prompt.as_ref().filter(|p| p.position() == prompt) {
                return Some(hit);
            }
        }
        prior.or_else(|| self.tiles.as_ref().filter(|tile| {
            tile.position() <= boundary.min(common) && tile.position() > system
        })).or(Some(root))
    }

    pub(super) fn commit_history(
        &mut self, living: &mut LivingBrain, delivery: &Delivery, assistant: &[u32],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        let r = living.gpu_runner.as_mut().context("missing GPU runner")?;
        let system = self.system.as_ref().context("missing history origin")?;
        let end = delivery.prompt_len.checked_add(assistant.len()).context("delivered history overflow")?;
        let boundary = history_boundary(system.position(), end, r.prefill_tile_tokens());
        let base = self.tiles.as_ref()
            .filter(|p| p.position() <= boundary.min(delivery.prompt_len))
            .unwrap_or(system);
        let start = base.position();
        ensure!(start <= delivery.prompt_len, "history checkpoint exceeds prompt");
        let mut suffix = Vec::with_capacity(end - start);
        let mut offset = 0;
        for layer in &living.stream.layers {
            let next = offset + layer.len();
            let left = start.max(offset);
            let right = delivery.prompt_len.min(next);
            if left < right { suffix.extend_from_slice(&layer[left - offset..right - offset]); }
            offset = next;
            if offset >= delivery.prompt_len { break; }
        }
        suffix.extend_from_slice(assistant);
        ensure!(suffix.len() == end - start, "incomplete delivered history");
        r.rewind_checkpoint(base)?;
        // All old snapshots beyond start refer to rows about to be replaced.
        if self.history.is_none() { self.history = self.prompt.take(); }
        self.prompt = None;
        let cut = boundary - start;
        if cut == 0 && self.tiles.as_ref().is_some_and(|p| p.position() != start) {
            self.tiles = None;
        }
        let advance = |runner: &mut super::Qwen4GpuRunner, tokens: &[u32]| -> Result<()> {
            ensure!(runner.prefill_interruptible(
                tokens, &delivery.task, true, &delivery.cvec, &delivery.lora, cancelled,
            )?, "history prefill interrupted");
            Ok(())
        };
        if cut > 0 {
            advance(r, &suffix[..cut])?;
            if boundary < end {
                r.save_checkpoint(&mut self.tiles)?;
            }
        }
        if boundary < end {
            advance(r, &suffix[cut..])?;
        }
        r.save_checkpoint(&mut self.history)?;
        if boundary == end { self.tiles = self.history.clone(); }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoints_preserve_the_original_tile_width_and_short_tail_path() {
        let start = 317;
        for (tokens, reusable) in [
            (0, 0), (8, 0), (511, 0), (512, 512), (513, 0), (515, 0),
            (519, 0), (520, 512), (1024, 1024), (1025, 512), (1683, 1536),
        ] {
            assert_eq!(history_boundary(start, start + tokens, 512), start + reusable);
        }
    }
}
