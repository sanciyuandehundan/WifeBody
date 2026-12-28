//! Exact FP16 `PagedKvPool` with Zero-Copy Prefix Branch & tail-page COW.
//!
//! - `PAGE_TOKENS = 16`
//! - Exact FP16 K/V pages (NEVER quantized!)
//! - Compressed `pooled_k` index storage (completed 4-token raw `k_idx` groups are dropped immediately)
//! - Single-organism design: auxiliary branches (`listen / act / reflect / subtitle`)
//!   borrow immutable prefix pages from the main `LivingStream` at zero copy cost and
//!   perform Copy-on-Write only if mutating a shared partial tail page.

use std::sync::Arc;

use anyhow::{bail, Result};

use crate::codec::{f16_to_f32, f32_to_f16};

pub const PAGE_TOKENS: usize = 16;
pub const QSA_COMPRESS_RATIO: usize = 4;

#[derive(Clone, Debug)]
pub struct KvPage {
    /// Exact FP16 keys `[PAGE_TOKENS, n_kv_heads, head_dim]`
    pub k_f16: Vec<u16>,
    /// Exact FP16 values `[PAGE_TOKENS, n_kv_heads, head_dim]`
    pub v_f16: Vec<u16>,
    pub valid_tokens: usize,
}

impl KvPage {
    pub fn new(n_kv_heads: usize, head_dim: usize) -> Self {
        let elems = PAGE_TOKENS * n_kv_heads * head_dim;
        Self {
            k_f16: vec![0u16; elems],
            v_f16: vec![0u16; elems],
            valid_tokens: 0,
        }
    }

    #[inline]
    pub fn write_token_f32(
        &mut self,
        slot: usize,
        k: &[f32],
        v: &[f32],
        n_kv_heads: usize,
        head_dim: usize,
    ) {
        let stride = n_kv_heads * head_dim;
        let off = slot * stride;
        for i in 0..stride {
            self.k_f16[off + i] = f32_to_f16(k[i]);
            self.v_f16[off + i] = f32_to_f16(v[i]);
        }
        if slot + 1 > self.valid_tokens {
            self.valid_tokens = slot + 1;
        }
    }

    #[inline]
    pub fn read_token_f32(&self, slot: usize, n_kv_heads: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
        let stride = n_kv_heads * head_dim;
        let off = slot * stride;
        let k = self.k_f16[off..off + stride].iter().map(|&h| f16_to_f32(h)).collect();
        let v = self.v_f16[off..off + stride].iter().map(|&h| f16_to_f32(h)).collect();
        (k, v)
    }
}

/// Logical KV view for one QSA layer supporting Zero-Copy Prefix Branch & tail-page COW.
#[derive(Clone)]
pub struct LayerPagedKv {
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub idx_dim: usize,
    pub pages: Vec<Arc<KvPage>>,
    pub total_tokens: usize,
    /// Completed 4-token pooled indexer keys (`[n_pool, idx_dim]`).
    pub pooled_k: Vec<Arc<Vec<f32>>>,
    /// Incomplete tail raw indexer keys (`0..3` vectors of length `idx_dim`).
    pub tail_raw_k_idx: Vec<Vec<f32>>,
}

impl LayerPagedKv {
    pub fn new(n_kv_heads: usize, head_dim: usize, idx_dim: usize) -> Self {
        Self {
            n_kv_heads,
            head_dim,
            idx_dim,
            pages: Vec::new(),
            total_tokens: 0,
            pooled_k: Vec::new(),
            tail_raw_k_idx: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.pages.clear();
        self.total_tokens = 0;
        self.pooled_k.clear();
        self.tail_raw_k_idx.clear();
    }

    /// Create a zero-copy prefix branch sharing every `Arc<KvPage>` immutably.
    /// Any subsequent append to a shared partial tail page triggers `Arc::make_mut` COW!
    pub fn fork_prefix_branch(&self) -> Self {
        self.clone()
    }

    /// Append one token's K, V, and raw `k_idx`.
    /// When the tail reaches 4 raw keys, `pool_fn` computes the normalized+M-RoPE `pooled_k`
    /// and discards the 4 raw keys immediately (net saving ~630 MiB at 144K!).
    pub fn append_token(
        &mut self,
        k: &[f32],
        v: &[f32],
        raw_k_idx: &[f32],
        mut pool_fn: impl FnMut(&[Vec<f32>], usize) -> Vec<f32>,
    ) -> Result<()> {
        let stride = self.n_kv_heads * self.head_dim;
        if k.len() != stride || v.len() != stride || raw_k_idx.len() != self.idx_dim {
            bail!("KV append shape mismatch");
        }
        let slot = self.total_tokens % PAGE_TOKENS;
        if slot == 0 {
            let mut page = KvPage::new(self.n_kv_heads, self.head_dim);
            page.write_token_f32(0, k, v, self.n_kv_heads, self.head_dim);
            self.pages.push(Arc::new(page));
        } else {
            // COW happens automatically ONLY when Arc strong_count > 1!
            let page_arc = self.pages.last_mut().expect("tail page must exist");
            let page = Arc::make_mut(page_arc);
            page.write_token_f32(slot, k, v, self.n_kv_heads, self.head_dim);
        }
        let tok_pos = self.total_tokens;
        self.total_tokens += 1;

        self.tail_raw_k_idx.push(raw_k_idx.to_vec());
        if self.tail_raw_k_idx.len() == QSA_COMPRESS_RATIO {
            let first_tok_pos = tok_pos + 1 - QSA_COMPRESS_RATIO;
            let pooled = pool_fn(&self.tail_raw_k_idx, first_tok_pos);
            self.pooled_k.push(Arc::new(pooled));
            self.tail_raw_k_idx.clear();
        }
        Ok(())
    }

    /// Rewind a reusable anchor without copying its shared pages or allocating
    /// new page/index vectors on each restore.
    pub(crate) fn restore_anchor(&mut self, saved: &crate::state::QsaLayerTailSnapshot) {
        self.pages.clone_from(&saved.pages);
        self.pooled_k.clone_from(&saved.pooled_k);
        self.tail_raw_k_idx.clone_from(&saved.tail_raw_k_idx);
        self.total_tokens = saved.total_tokens;
    }

    /// Truncate strictly back to `new_len` tokens using a saved tail snapshot.
    pub fn restore_view(
        &mut self,
        pages: Vec<Arc<KvPage>>,
        total_tokens: usize,
        pooled_k: Vec<Arc<Vec<f32>>>,
        tail_raw_k_idx: Vec<Vec<f32>>,
    ) {
        self.pages = pages;
        self.total_tokens = total_tokens;
        self.pooled_k = pooled_k;
        self.tail_raw_k_idx = tail_raw_k_idx;
    }

    pub fn is_tail_page_shared(&self) -> bool {
        self.pages.last().is_some_and(|p| Arc::strong_count(p) > 1)
    }

    pub fn read_token_f32(&self, tok: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        if tok >= self.total_tokens {
            bail!("KV token index {tok} >= total_tokens {}", self.total_tokens);
        }
        let p = tok / PAGE_TOKENS;
        let slot = tok % PAGE_TOKENS;
        Ok(self.pages[p].read_token_f32(slot, self.n_kv_heads, self.head_dim))
    }

    pub fn cow_pointer_eq(&self, other: &Self, page_idx: usize) -> bool {
        Arc::ptr_eq(&self.pages[page_idx], &other.pages[page_idx])
    }
}

/// Multi-layer exact FP16 paged KV pool (10 trunk QSA layers + optional blk.40 MTP layer).
#[derive(Clone)]
pub struct PagedKvPool {
    pub layers: Vec<LayerPagedKv>,
}

impl PagedKvPool {
    pub fn new(num_qsa_layers: usize, n_kv_heads: usize, head_dim: usize, idx_dim: usize) -> Self {
        Self {
            layers: (0..num_qsa_layers)
                .map(|_| LayerPagedKv::new(n_kv_heads, head_dim, idx_dim))
                .collect(),
        }
    }

    pub fn total_tokens(&self) -> usize {
        self.layers.first().map(|l| l.total_tokens).unwrap_or(0)
    }

    pub fn clear(&mut self) {
        for l in &mut self.layers {
            l.clear();
        }
    }

    /// Create a Zero-Copy Prefix Branch sharing all existing pages.
    pub fn fork_prefix_branch(&self) -> Self {
        Self {
            layers: self.layers.iter().map(|l| l.fork_prefix_branch()).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_copy_prefix_branch_and_tail_cow() {
        let mut main = LayerPagedKv::new(2, 4, 4);
        let dummy_pool = |raws: &[Vec<f32>], _pos: usize| {
            let mut m = vec![0.0f32; 4];
            for r in raws {
                for i in 0..4 {
                    m[i] += r[i] * 0.25;
                }
            }
            m
        };
        // Write 19 tokens (1 full page of 16 + partial tail page of 3)
        for t in 0..19 {
            let k = vec![t as f32; 8];
            let v = vec![(t * 2) as f32; 8];
            let idx = vec![t as f32 * 0.1; 4];
            main.append_token(&k, &v, &idx, dummy_pool).unwrap();
        }
        assert_eq!(main.pages.len(), 2);
        assert_eq!(main.pooled_k.len(), 4);
        assert_eq!(main.tail_raw_k_idx.len(), 3); // 19 % 4 == 3

        let mut branch = main.fork_prefix_branch();
        assert!(main.cow_pointer_eq(&branch, 0));
        assert!(main.cow_pointer_eq(&branch, 1));
        assert!(main.is_tail_page_shared());

        // Appending on branch triggers COW ONLY on tail page (page 1); page 0 stays zero-copy shared!
        branch
            .append_token(&[99.0; 8], &[199.0; 8], &[9.9; 4], dummy_pool)
            .unwrap();
        assert!(main.cow_pointer_eq(&branch, 0));
        assert!(!main.cow_pointer_eq(&branch, 1));
        assert_eq!(main.total_tokens, 19);
        assert_eq!(branch.total_tokens, 20);
        assert_eq!(main.tail_raw_k_idx.len(), 3);
        assert_eq!(branch.tail_raw_k_idx.len(), 0);
        assert_eq!(branch.pooled_k.len(), 5);

        let (k19_b, v19_b) = branch.read_token_f32(19).unwrap();
        assert_eq!(k19_b[0], 99.0);
        assert_eq!(v19_b[0], 199.0);
        let (k18_m, _) = main.read_token_f32(18).unwrap();
        assert_eq!(k18_m[0], 18.0);

        let saved = crate::state::QsaLayerTailSnapshot {
            pages: main.pages.clone(), total_tokens: main.total_tokens,
            pooled_k: main.pooled_k.clone(), tail_raw_k_idx: main.tail_raw_k_idx.clone(),
        };
        let allocation = branch.pages.as_ptr();
        branch.restore_anchor(&saved);
        assert_eq!(branch.pages.as_ptr(), allocation);
        assert!(main.cow_pointer_eq(&branch, 1));
        assert!(branch.read_token_f32(19).is_err());
        assert_eq!(branch.tail_raw_k_idx, main.tail_raw_k_idx);
        assert_eq!(branch.pooled_k, main.pooled_k);
        branch.append_token(&[7.0; 8], &[8.0; 8], &[1.0; 4], dummy_pool).unwrap();
        assert_eq!(branch.pooled_k.len(), 5);
        assert_eq!(branch.read_token_f32(19).unwrap().0, [7.0; 8]);
        assert_eq!(saved.pages.last().unwrap().valid_tokens, 3);
    }
}
