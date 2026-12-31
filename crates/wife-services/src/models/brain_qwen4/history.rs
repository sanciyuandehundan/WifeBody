//! A generated token has decode state. The same token in a later prompt
//! has batched prefill state. Keep the latter at delivery boundaries,
//! retaining complete tiles so extending a conversation only revisits
//! the open tile plus the newly delivered turn.

use super::{Anchors, BrainCore, Delivery, GpuStateSnapshot};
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AnchorKind {
    System,
    Tiles,
    History,
    Prompt,
}

#[derive(Clone, Copy, Debug)]
struct AnchorPositions {
    system: Option<usize>,
    tiles: Option<usize>,
    history: Option<usize>,
    prompt: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
struct AnchorQuery {
    common: usize,
    system: usize,
    history: usize,
    prompt: usize,
    boundary: usize,
}

fn select_best_anchor(pos: AnchorPositions, q: AnchorQuery) -> Option<AnchorKind> {
    if pos.system != Some(q.system) || q.system > q.common {
        return None;
    }
    let exact_history = pos.history == Some(q.history) && q.history <= q.common;
    if ((q.history == q.system && pos.history.is_none()) || exact_history) && q.prompt <= q.common {
        if pos.prompt == Some(q.prompt) {
            return Some(AnchorKind::Prompt);
        }
    }
    if exact_history {
        return Some(AnchorKind::History);
    }
    let cap = q.common.min(q.prompt);
    let tile_cand = pos
        .tiles
        .filter(|&p| p > q.system && p <= q.boundary.min(cap))
        .map(|p| (p, AnchorKind::Tiles));
    let prompt_cand = pos
        .prompt
        .filter(|&p| p > q.system && p <= cap)
        .map(|p| (p, AnchorKind::Prompt));
    let history_cand = pos
        .history
        .filter(|&p| p > q.system && p <= cap)
        .map(|p| (p, AnchorKind::History));
    [prompt_cand, history_cand, tile_cand]
        .into_iter()
        .flatten()
        .max_by_key(|&(p, _)| p)
        .map(|(_, kind)| kind)
        .or(Some(AnchorKind::System))
}

impl Anchors {
    pub(super) fn best(
        &self, common: usize, system: usize, history: usize, prompt: usize, boundary: usize,
    ) -> Option<&GpuStateSnapshot> {
        let kind = select_best_anchor(
            AnchorPositions {
                system: self.system.as_ref().map(GpuStateSnapshot::position),
                tiles: self.tiles.as_ref().map(GpuStateSnapshot::position),
                history: self.history.as_ref().map(GpuStateSnapshot::position),
                prompt: self.prompt.as_ref().map(GpuStateSnapshot::position),
            },
            AnchorQuery {
                common,
                system,
                history,
                prompt,
                boundary,
            },
        )?;
        match kind {
            AnchorKind::System => self.system.as_ref(),
            AnchorKind::Tiles => self.tiles.as_ref(),
            AnchorKind::History => self.history.as_ref(),
            AnchorKind::Prompt => self.prompt.as_ref(),
        }
    }

    pub(super) fn commit_history(
        &mut self, living: &mut BrainCore, delivery: &Delivery, assistant: &[u32],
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

    #[test]
    fn best_anchor_reuses_deepest_history_or_prompt_checkpoint_across_turns() {
        // Turn 2 without commit_delivered_text: prompt checkpoint at 1840 beats system root 1555.
        assert_eq!(
            select_best_anchor(
                AnchorPositions {
                    system: Some(1555),
                    tiles: None,
                    history: None,
                    prompt: Some(1840),
                },
                AnchorQuery {
                    common: 1940,
                    system: 1555,
                    history: 1946,
                    prompt: 2200,
                    boundary: 1555,
                },
            ),
            Some(AnchorKind::Prompt)
        );
        // Turn 3 with history at 1946 and prompt at 2200: chooses 2200 instead of rewinding to 1555.
        assert_eq!(
            select_best_anchor(
                AnchorPositions {
                    system: Some(1555),
                    tiles: None,
                    history: Some(1946),
                    prompt: Some(2200),
                },
                AnchorQuery {
                    common: 2280,
                    system: 1555,
                    history: 2285,
                    prompt: 2536,
                    boundary: 2067,
                },
            ),
            Some(AnchorKind::Prompt)
        );
        // Exact history checkpoint hit remains preferred when commit_history ran.
        assert_eq!(
            select_best_anchor(
                AnchorPositions {
                    system: Some(1555),
                    tiles: Some(2067),
                    history: Some(2285),
                    prompt: None,
                },
                AnchorQuery {
                    common: 2285,
                    system: 1555,
                    history: 2285,
                    prompt: 2536,
                    boundary: 2067,
                },
            ),
            Some(AnchorKind::History)
        );
        // Diverged system prefix returns None so caller replays cleanly from 0.
        assert_eq!(
            select_best_anchor(
                AnchorPositions {
                    system: Some(1555),
                    tiles: None,
                    history: Some(1946),
                    prompt: Some(2200),
                },
                AnchorQuery {
                    common: 1000,
                    system: 1555,
                    history: 2285,
                    prompt: 2536,
                    boundary: 2067,
                },
            ),
            None
        );
    }
}
