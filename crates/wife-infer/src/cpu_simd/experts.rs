//! Batched BF16 experts. The routing order is independent of the execution
//! order. Every output uses the two-accumulator reduction of the BF16 GEMV.

use super::{gemv_bf16_f32_simd, ECoreThreadPool};
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) struct ExpertRows {
    pub expert: usize,
    pub range: std::ops::Range<usize>,
}

pub(crate) struct ExpertProjection<'a> {
    pub weights: &'a [u16],
    pub input: &'a [f32],
    pub cols: usize,
    pub rows: usize,
}

impl ExpertProjection<'_> {
    pub(crate) fn run(
        &self, groups: &[ExpertRows], out: &mut [f32],
        pool: Option<&ECoreThreadPool>, cancel: &AtomicBool,
    ) {
        let stride = self.rows.checked_mul(self.cols).unwrap();
        assert!(stride > 0);
        let mut end = 0;
        for group in groups {
            assert!(group.expert < self.weights.len() / stride);
            assert_eq!(group.range.start, end);
            assert!(!group.range.is_empty());
            end = group.range.end;
        }
        assert_eq!(self.input.len(), end.checked_mul(self.cols).unwrap());
        assert_eq!(out.len(), end.checked_mul(self.rows).unwrap());
        let tile = if self.cols > 512 { 16 } else { 64 };
        let tiles = self.rows.div_ceil(tile);
        let ptr = out.as_mut_ptr() as usize;
        let jobs = groups.len() * tiles;
        let project = |first: usize, last: usize| {
            for task in first..last {
                if cancel.load(Ordering::Relaxed) { return; }
                let group = &groups[task / tiles];
                let j = task % tiles * tile;
                let count = tile.min(self.rows - j);
                let start = group.expert * stride + j * self.cols;
                let w = &self.weights[start..start + count * self.cols];
                let mut token = group.range.start;
                // SAFETY: groups partition the tokens, and jobs within a
                // group partition the output channels. Input and output
                // extents were checked before publishing any borrowed work.
                #[cfg(target_arch = "x86_64")]
                if self.cols >= 16 && super::has_avx2_fma() {
                    while token + 4 <= group.range.end {
                        unsafe { self.tile::<4>(w, token, (ptr as *mut f32).add(token * self.rows + j)); }
                        token += 4;
                    }
                    if token + 2 <= group.range.end {
                        unsafe { self.tile::<2>(w, token, (ptr as *mut f32).add(token * self.rows + j)); }
                        token += 2;
                    }
                }
                for t in token..group.range.end {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((ptr as *mut f32).add(t * self.rows + j), count)
                    };
                    gemv_bf16_f32_simd(w, &self.input[t * self.cols..], dst, count, self.cols);
                }
            }
        };
        if let Some(pool) = pool {
            pool.parallel_for(jobs, 1, project);
        } else {
            project(0, jobs);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn tile<const N: usize>(&self, weights: &[u16], token: usize, dst: *mut f32) {
        use std::arch::x86_64::*;
        let load = |ptr: *const u16| {
            let words = _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr.cast()));
            _mm256_castsi256_ps(_mm256_slli_epi32(words, 16))
        };
        let x = self.input.as_ptr().add(token * self.cols);
        for (row, w) in weights.chunks_exact(self.cols).enumerate() {
            let mut lo = [_mm256_setzero_ps(); N];
            let mut hi = [_mm256_setzero_ps(); N];
            let mut k = 0;
            while k + 16 <= self.cols {
                let a = load(w.as_ptr().add(k));
                let b = load(w.as_ptr().add(k + 8));
                for t in 0..N {
                    let src = x.add(t * self.cols + k);
                    lo[t] = _mm256_fmadd_ps(a, _mm256_loadu_ps(src), lo[t]);
                    hi[t] = _mm256_fmadd_ps(b, _mm256_loadu_ps(src.add(8)), hi[t]);
                }
                k += 16;
            }
            if k + 8 <= self.cols {
                let a = load(w.as_ptr().add(k));
                for t in 0..N {
                    lo[t] = _mm256_fmadd_ps(a, _mm256_loadu_ps(x.add(t * self.cols + k)), lo[t]);
                }
                k += 8;
            }
            for t in 0..N {
                let mut sum = super::hsum_ps_avx2(_mm256_add_ps(lo[t], hi[t]));
                for i in k..self.cols {
                    sum += super::bf16_to_f32(w[i]) * *x.add(t * self.cols + i);
                }
                dst.add(t * self.rows + row).write(sum);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arbitrary_expert_groups_match_individual_bf16_gemv() {
        let pool = ECoreThreadPool::new(Some(4));
        let cancel = AtomicBool::new(false);
        let groups = [
            ExpertRows { expert: 2, range: 0..1 },
            ExpertRows { expert: 0, range: 1..8 },
            ExpertRows { expert: 1, range: 8..19 },
        ];
        for (rows, cols) in [(31, 7), (65, 57), (67, 256), (33, 1536)] {
            let weights: Vec<_> = super::super::tests::inputs(3 * rows * cols).iter()
                .map(|x| (x.to_bits() >> 16) as u16).collect();
            let input = super::super::tests::inputs(19 * cols);
            let layer = ExpertProjection { weights: &weights, input: &input, cols, rows };
            let mut output = vec![f32::NAN; 19 * rows];
            layer.run(&groups, &mut output, Some(&pool), &cancel);
            for group in &groups {
                for t in group.range.clone() {
                    let mut expected = vec![0.0; rows];
                    gemv_bf16_f32_simd(&weights[group.expert * rows * cols..],
                        &input[t * cols..], &mut expected, rows, cols);
                    for (j, v) in expected.iter().enumerate() {
                        assert_eq!(v.to_bits(), output[t * rows + j].to_bits());
                    }
                }
            }
        }
    }
}
