//! Complete `63.09 MiB` recurrent state snapshot, 4-slot AnchorPool,
//! and MTP Pending-Replay lossless rollback buffer.
//!
//! Full Qwen4-35B-A3B recurrent state breakdown (doc 04 section 3):
//!   - 30L GDN FP32 state S (`[32, 128, 128]`): `60.00 MiB`
//!   - 30L GDN `conv1d(k=4)` 3-step state (`[8192, 3]`): `2.8125 MiB`
//!   - Layer-1 PLE 9-step dilated conv (`[8192, 9]` FP32): `288 KiB`
//!   - Last 2 token IDs (for PLE 2/3-gram hashing continuation)
//!   - QSA tail raw `k_idx` (`0..3` per QSA layer) + logical KV page refs

use std::sync::Arc;

use crate::kv_cache::{KvPage, PagedKvPool};

pub const NUM_GDN_LAYERS: usize = 30;
pub const NUM_QSA_LAYERS: usize = 10;
pub const PLE_CONV_HIST_STEPS: usize = 9; // (kernel=4 - 1) * dilation=3
pub const GDN_CONV_HIST_STEPS: usize = 3; // kernel=4 - 1

/// Canonical Qwen4-35B-A3B recurrent state byte size (matches doc 04 section 3: `63.09 MiB`).
pub const QWEN4_35B_RECURRENT_SNAPSHOT_BYTES: usize =
    NUM_GDN_LAYERS * (32 * 128 * 128 * 4)       // 62,914,560 B = 60.00 MiB
    + NUM_GDN_LAYERS * (8192 * 3 * 4)           //  2,949,120 B =  2.8125 MiB
    + (8192 * PLE_CONV_HIST_STEPS * 4);         //    294,912 B =  0.28125 MiB
                                                // = 66,158,592 B = 63.09375 MiB

#[derive(Clone, Debug)]
pub struct QsaLayerTailSnapshot {
    pub pages: Vec<Arc<KvPage>>,
    pub total_tokens: usize,
    pub pooled_k:Vec<Arc<Vec<f32>>>,
    pub tail_raw_k_idx: Vec<Vec<f32>>,
}

#[derive(Clone, Debug)]
pub struct RecurrentStateSnapshot {
    pub seq_len: usize,
    pub gdn_state_f32: Vec<Vec<f32>>,
    pub gdn_conv_f32: Vec<Vec<f32>>,
    pub ple_conv_hist_f32: Vec<f32>,
    /// Oldest-first last 2 effective token IDs for exact PLE 2/3-gram continuation.
    pub last_two_tokens: [i64; 2],
    pub qsa_tails: Vec<QsaLayerTailSnapshot>,
}

impl RecurrentStateSnapshot {
    pub fn empty(
        num_gdn_layers: usize,
        gdn_s_elems: usize,
        gdn_conv_elems: usize,
        ple_hist_elems: usize,
        num_qsa_layers: usize,
    ) -> Self {
        Self {
            seq_len: 0,
            gdn_state_f32: (0..num_gdn_layers).map(|_| vec![0.0f32; gdn_s_elems]).collect(),
            gdn_conv_f32: (0..num_gdn_layers).map(|_| vec![0.0f32; gdn_conv_elems]).collect(),
            ple_conv_hist_f32: vec![0.0f32; ple_hist_elems],
            last_two_tokens: [-1, -1],
            qsa_tails: (0..num_qsa_layers)
                .map(|_| QsaLayerTailSnapshot {
                    pages: Vec::new(),
                    total_tokens: 0,
                    pooled_k:Vec::new(),
                    tail_raw_k_idx: Vec::new(),
                })
                .collect(),
        }
    }

    pub fn capture(
        gdn_state_f32: &[Vec<f32>],
        gdn_conv_f32: &[Vec<f32>],
        ple_conv_hist_f32: &[f32],
        last_two_tokens: [i64; 2],
        kv_pool: &PagedKvPool,
    ) -> Self {
        let qsa_tails = kv_pool
            .layers
            .iter()
            .map(|l| QsaLayerTailSnapshot {
                pages: l.pages.clone(), // Arc refcount bump only (zero KV page copy!)
                total_tokens: l.total_tokens,
                pooled_k:l.pooled_k.clone(),
                tail_raw_k_idx: l.tail_raw_k_idx.clone(),
            })
            .collect();
        Self {
            seq_len: kv_pool.total_tokens(),
            gdn_state_f32: gdn_state_f32.to_vec(),
            gdn_conv_f32: gdn_conv_f32.to_vec(),
            ple_conv_hist_f32: ple_conv_hist_f32.to_vec(),
            last_two_tokens,
            qsa_tails,
        }
    }

    pub fn restore_into(
        &self,
        gdn_state_f32: &mut [Vec<f32>],
        gdn_conv_f32: &mut [Vec<f32>],
        ple_conv_hist_f32: &mut [f32],
        last_two_tokens: &mut [i64; 2],
        kv_pool: &mut PagedKvPool,
    ) {
        for (dst, src) in gdn_state_f32.iter_mut().zip(&self.gdn_state_f32) {
            dst.copy_from_slice(src);
        }
        for (dst, src) in gdn_conv_f32.iter_mut().zip(&self.gdn_conv_f32) {
            dst.copy_from_slice(src);
        }
        ple_conv_hist_f32.copy_from_slice(&self.ple_conv_hist_f32);
        *last_two_tokens = self.last_two_tokens;
        for (layer, snap) in kv_pool.layers.iter_mut().zip(&self.qsa_tails) {
            layer.restore_anchor(snap);
        }
    }

    pub fn byte_size(&self) -> usize {
        self.gdn_state_f32.iter().map(|v| v.len() * 4).sum::<usize>()
            + self.gdn_conv_f32.iter().map(|v| v.len() * 4).sum::<usize>()
            + self.ple_conv_hist_f32.len() * 4
    }
}

/// 4-slot AnchorPool: slot 0 pinned to static L1+L2+L3 prefix; slots 1..=3 ring recent turns.
pub struct AnchorPool {
    pub static_prefix: Option<RecurrentStateSnapshot>,
    pub recent_turns: [Option<RecurrentStateSnapshot>; 3],
    next_ring: usize,
}

impl Default for AnchorPool {
    fn default() -> Self {
        Self {
            static_prefix: None,
            recent_turns: [None, None, None],
            next_ring: 0,
        }
    }
}

impl AnchorPool {
    pub fn set_static_prefix(&mut self, snap: RecurrentStateSnapshot) {
        self.clear();
        self.static_prefix = Some(snap);
    }

    pub fn push_turn_anchor(&mut self, snap: RecurrentStateSnapshot) {
        // Replaying a revised tail can reach an old length with different
        // recurrent state. Replace that point and invalidate its descendants.
        self.discard_after(snap.seq_len);
        for slot in &mut self.recent_turns {
            if slot.as_ref().is_some_and(|s| s.seq_len == snap.seq_len) {
                *slot = Some(snap);
                return;
            }
        }
        self.recent_turns[self.next_ring] = Some(snap);
        self.next_ring = (self.next_ring + 1) % self.recent_turns.len();
    }

    pub fn discard_after(&mut self, boundary: usize) {
        for slot in self.recent_turns.iter_mut().chain(std::iter::once(&mut self.static_prefix)) {
            if slot.as_ref().is_some_and(|s| s.seq_len > boundary) { *slot = None; }
        }
    }

    /// Find the latest anchor with `seq_len <= target_len`.
    pub fn best_anchor_at_or_before(&self, target_len: usize) -> Option<&RecurrentStateSnapshot> {
        let mut best: Option<&RecurrentStateSnapshot> = None;
        for cand in self
            .recent_turns
            .iter()
            .flatten()
            .chain(self.static_prefix.iter())
        {
            if cand.seq_len <= target_len
                && best.is_none_or(|b| cand.seq_len > b.seq_len)
            {
                best = Some(cand);
            }
        }
        best
    }

    pub fn clear(&mut self) {
        self.static_prefix = None;
        self.recent_turns = [None, None, None];
        self.next_ring = 0;
    }

    pub fn is_empty(&self) -> bool {
        self.static_prefix.is_none() && self.recent_turns.iter().all(|s| s.is_none())
    }
}

/// Pending-Replay buffer for lossless MTP (`blk.40`) speculative verification rollback.
///
/// Before running `M=2/3` speculative draft verification, the committed recurrent state
/// stays frozen in `base_snapshot`. After checking how many candidate tokens `k_acc`
/// were accepted (`1..=M`), we commit only the accepted prefix `[0..k_acc]` cleanly,
/// guaranteeing zero state contamination from rejected drafts!
#[derive(Clone, Debug)]
pub struct MtpPendingReplay {
    base_snapshot: Option<RecurrentStateSnapshot>,
    staged_tokens: Vec<i64>,
    staged_kv:Vec<Vec<QsaLayerTailSnapshot>>,
    staged_gdn_states: Vec<Vec<Vec<f32>>>,
    staged_gdn_convs: Vec<Vec<Vec<f32>>>,
    staged_ple_hists: Vec<Vec<f32>>,
}

impl Default for MtpPendingReplay {
    fn default() -> Self {
        Self::new()
    }
}

impl MtpPendingReplay {
    pub fn new() -> Self {
        Self {
            base_snapshot: None,
            staged_tokens: Vec::new(),
            staged_kv:Vec::new(),
            staged_gdn_states: Vec::new(),
            staged_gdn_convs: Vec::new(),
            staged_ple_hists: Vec::new(),
        }
    }

    pub fn begin(&mut self, base: RecurrentStateSnapshot) {
        self.base_snapshot = Some(base);
        self.staged_tokens.clear();
        self.staged_kv.clear();
        self.staged_gdn_states.clear();
        self.staged_gdn_convs.clear();
        self.staged_ple_hists.clear();
    }

    pub fn record_candidate_step(
        &mut self,
        token_id: i64,
        gdn_state: &[Vec<f32>],
        gdn_conv: &[Vec<f32>],
        ple_hist: &[f32],
        kv:&PagedKvPool,
    ) {
        self.staged_kv.push(RecurrentStateSnapshot::capture(&[],&[],&[],[-1,-1],kv).qsa_tails);
        self.staged_tokens.push(token_id);
        self.staged_gdn_states.push(gdn_state.to_vec());
        self.staged_gdn_convs.push(gdn_conv.to_vec());
        self.staged_ple_hists.push(ple_hist.to_vec());
    }

    /// Commit strictly `accepted_count` (`0..=staged_tokens.len()`) candidate steps.
    /// Returns the committed `last_two_tokens` and restores the exact committed state!
    pub fn commit_accepted(
        &mut self,
        accepted_count: usize,
        gdn_state_f32: &mut [Vec<f32>],
        gdn_conv_f32: &mut [Vec<f32>],
        ple_conv_hist_f32: &mut [f32],
        last_two_tokens: &mut [i64; 2],
        kv_pool: &mut PagedKvPool,
    ) -> Option<usize> {
        let base = self.base_snapshot.take()?;
        let k = accepted_count.min(self.staged_tokens.len());
        if k == 0 {
            base.restore_into(
                gdn_state_f32,
                gdn_conv_f32,
                ple_conv_hist_f32,
                last_two_tokens,
                kv_pool,
            );
        } else {
            let idx = k - 1;
            for (dst, src) in gdn_state_f32.iter_mut().zip(&self.staged_gdn_states[idx]) {
                dst.copy_from_slice(src);
            }
            for (dst, src) in gdn_conv_f32.iter_mut().zip(&self.staged_gdn_convs[idx]) {
                dst.copy_from_slice(src);
            }
            ple_conv_hist_f32.copy_from_slice(&self.staged_ple_hists[idx]);
            let mut prev = base.last_two_tokens;
            for &tok in &self.staged_tokens[..k] {
                prev = [prev[1], tok];
            }
            *last_two_tokens = prev;
            for (layer, snap) in kv_pool.layers.iter_mut().zip(self.staged_kv.swap_remove(idx)) {
                layer.restore_view(snap.pages, snap.total_tokens, snap.pooled_k, snap.tail_raw_k_idx);
            }
        }
        self.staged_tokens.clear();
        self.staged_kv.clear();
        self.staged_gdn_states.clear();
        self.staged_gdn_convs.clear();
        self.staged_ple_hists.clear();
        Some(k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn revised_anchor_replaces_equal_length_and_discards_descendants() {
        let mut pool = AnchorPool::default();
        let make = |len, id| {
            let mut snap = RecurrentStateSnapshot::empty(0, 0, 0, 0, 0);
            snap.seq_len = len;
            snap.last_two_tokens = [id - 1, id];
            snap
        };
        pool.set_static_prefix(make(8, 1));
        pool.push_turn_anchor(make(14, 2));
        pool.push_turn_anchor(make(21, 3));
        pool.push_turn_anchor(make(14, 4));
        let last = pool.best_anchor_at_or_before(21).unwrap();
        assert_eq!(last.seq_len, 14);
        assert_eq!(last.last_two_tokens, [3, 4]);
        pool.discard_after(8);
        assert_eq!(pool.best_anchor_at_or_before(21).unwrap().seq_len, 8);
        pool.discard_after(7);
        assert!(pool.is_empty());
    }

    #[test]
    fn canonical_snapshot_size_matches_doc04() {
        // 63.09375 MiB
        assert_eq!(QWEN4_35B_RECURRENT_SNAPSHOT_BYTES, 66_158_592);
    }

    #[test]
    fn mtp_pending_replay_commits_only_accepted_prefix() {
        let mut gdn_s = vec![vec![1.0f32; 4]];
        let mut gdn_c = vec![vec![0.1f32; 3]];
        let mut ple_h = vec![0.2f32; 9];
        let mut last2 = [10i64, 20];
        let mut kv = PagedKvPool::new(1, 2, 4, 4);

        let base = RecurrentStateSnapshot::capture(&gdn_s, &gdn_c, &ple_h, last2, &kv);
        let mut replay = MtpPendingReplay::new();
        replay.begin(base);

        for _ in 0..3 {kv.layers[0].append_token(&[0.;8],&[0.;8],&[0.;4],|_,_|vec![0.;4]).unwrap();}
        // Candidate 0 (accepted)
        replay.record_candidate_step(30, &[vec![2.0; 4]], &[vec![0.2; 3]], &[0.3;9],&kv);
        kv.layers[0].append_token(&[1.;8],&[1.;8],&[1.;4],|_,_|vec![1.;4]).unwrap();
        // Candidate 1 (rejected!)
        replay.record_candidate_step(40, &[vec![9.9; 4]], &[vec![9.9; 3]], &[9.9;9],&kv);

        let committed = replay
            .commit_accepted(1, &mut gdn_s, &mut gdn_c, &mut ple_h, &mut last2, &mut kv)
            .unwrap();
        assert_eq!(committed, 1);
        assert_eq!(kv.total_tokens(),3);
        assert_eq!(kv.layers[0].tail_raw_k_idx.len(),3);
        assert!(kv.layers[0].pooled_k.is_empty());
        assert_eq!(gdn_s[0][0], 2.0);
        assert_eq!(gdn_c[0][0], 0.2);
        assert_eq!(ple_h[0], 0.3);
        assert_eq!(last2, [20, 30]);
    }
}
