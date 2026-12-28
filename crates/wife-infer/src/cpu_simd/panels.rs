//! Row-major AVX2 GEMM. A job owns a strip of output columns and a
//! disjoint range of rows. Only the current depth panel needs to fit in L1.

use super::{axpy_f32_avx2, ECoreThreadPool};
use std::arch::x86_64::*;

const WIDTH: usize = 16;
const DEPTH: usize = 192;

#[repr(align(64))]
struct Panel([[f32; WIDTH]; DEPTH]);

pub(super) struct Product<'a> {
    pub a: &'a [f32],
    pub b: &'a [f32],
    pub m: usize,
    pub k: usize,
    pub n: usize,
}

impl Product<'_> {
    /// The checked caller guarantees AVX2 and FMA. Keep the original K
    /// order, carrying the exact FP32 accumulator between depth panels.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn run<const FUSED: bool>(
        &self, output: &mut [f32], pool: Option<&ECoreThreadPool>, bias: Option<&[f32]>,
    ) {
        let columns = self.n.div_ceil(WIDTH);
        let workers = pool.map_or(1, ECoreThreadPool::worker_count);
        let strips = (workers * 2).div_ceil(columns);
        let rows = self.m.div_ceil(strips).next_multiple_of(12).min(self.m);
        let jobs = columns * self.m.div_ceil(rows);
        let ptr = output.as_mut_ptr() as usize;
        let work = |start: usize, end: usize| {
            let mut panel = Panel([[0.0; WIDTH]; DEPTH]);
            for job in start..end {
                let col = job % columns * WIDTH;
                let row = job / columns * rows;
                let stop = (row + rows).min(self.m);
                let dst = (ptr as *mut f32).add(col);
                if col + WIDTH > self.n {
                    self.fringe::<FUSED>(dst, row..stop, col, bias);
                    continue;
                }
                for base in (0..self.k).step_by(DEPTH) {
                    let len = (self.k - base).min(DEPTH);
                    for (p, line) in panel.0[..len].iter_mut().enumerate() {
                        let source = self.b.as_ptr().add((base + p) * self.n + col);
                        std::ptr::copy_nonoverlapping(source, line.as_mut_ptr(), WIDTH);
                    }
                    let mut i = row;
                    let dense = stop.min(self.m / 4 * 4);
                    while i + 6 <= dense {
                        self.tile::<6, FUSED>(dst.add(i * self.n), i * self.k + base, &panel.0[..len], base, bias);
                        i += 6;
                    }
                    if i + 4 <= dense {
                        self.tile::<4, FUSED>(dst.add(i * self.n), i * self.k + base, &panel.0[..len], base, bias);
                        i += 4;
                    }
                    while i < stop {
                        self.tile::<1, FUSED>(dst.add(i * self.n), i * self.k + base, &panel.0[..len], base, bias);
                        i += 1;
                    }
                }
            }
        };
        if let Some(p) = pool.filter(|_| workers > 1 && self.m * self.n * self.k >= 65_536) {
            p.parallel_for(jobs, 1, work);
        } else {
            work(0, jobs);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn tile<const ROWS: usize, const FUSED: bool>(
        &self, dst: *mut f32, offset: usize, weights: &[[f32; WIDTH]], base: usize, bias: Option<&[f32]>,
    ) {
        let mut sums = [[_mm256_setzero_ps(); 2]; ROWS];
        if base != 0 {
            for (r, sum) in sums.iter_mut().enumerate() {
                let y = dst.add(r * self.n);
                *sum = [_mm256_loadu_ps(y), _mm256_loadu_ps(y.add(8))];
            }
        } else if let Some(bias) = bias {
            for (r, sum) in sums.iter_mut().enumerate() {
                *sum = [_mm256_set1_ps(bias[offset / self.k + r]); 2];
            }
        }
        for (p, line) in weights.iter().enumerate() {
            let lo = _mm256_loadu_ps(line.as_ptr());
            let hi = _mm256_loadu_ps(line.as_ptr().add(8));
            for (r, sum) in sums.iter_mut().enumerate() {
                let value = *self.a.as_ptr().add(offset + r * self.k + p);
                // The incomplete four-row group in the reference skips
                // zero coefficients, even when the source is non-finite.
                if FUSED && ROWS == 1 && offset / self.k >= self.m / 4 * 4 && value == 0.0 {
                    continue;
                }
                let a = _mm256_set1_ps(value);
                if FUSED {
                    sum[0] = _mm256_fmadd_ps(a, lo, sum[0]);
                    sum[1] = _mm256_fmadd_ps(a, hi, sum[1]);
                } else {
                    sum[0] = _mm256_add_ps(sum[0], _mm256_mul_ps(lo, a));
                    sum[1] = _mm256_add_ps(sum[1], _mm256_mul_ps(hi, a));
                }
            }
        }
        for (r, sum) in sums.iter().enumerate() {
            let y = dst.add(r * self.n);
            _mm256_storeu_ps(y, sum[0]);
            _mm256_storeu_ps(y.add(8), sum[1]);
        }
    }

    /// Channel-last codec projections use transposed weights. Keep the
    /// same two independent sums and final lane reduction as dot_f32_avx2.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn transposed(&self, output: &mut [f32], alpha: f32, pool: Option<&ECoreThreadPool>) {
        const CHANNELS: usize = 48;
        const FRAMES: usize = 16;
        let columns = self.n.div_ceil(CHANNELS);
        let jobs = columns * self.m.div_ceil(FRAMES);
        let ptr = output.as_mut_ptr() as usize;
        let run = |start: usize, end: usize| {
            for job in start..end {
                let row = job / columns * FRAMES;
                let col = job % columns * CHANNELS;
                let end_row = (row + FRAMES).min(self.m);
                let end_col = (col + CHANNELS).min(self.n);
                let mut i = row;
                while i < end_row {
                    let mut j = col;
                    if i + 2 <= end_row {
                        while j + 3 <= end_col {
                            self.dot_tile(i, j, ptr as *mut f32, alpha);
                            j += 3;
                        }
                    }
                    let next = (i + 2).min(end_row);
                    for t in i..next {
                        for c in j..end_col {
                            let a = self.a.as_ptr().add(t * self.k);
                            let b = self.b.as_ptr().add(c * self.k);
                            let dot = super::dot_f32_avx2(a, b, self.k);
                            (ptr as *mut f32).add(t * self.n + c).write(dot * alpha);
                        }
                    }
                    i = next;
                }
            }
        };
        if let Some(p) = pool.filter(|_| self.m * self.n * self.k >= 65_536) {
            p.parallel_for(jobs, 1, run);
        } else {
            run(0, jobs);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_tile(&self, row: usize, col: usize, dst: *mut f32, alpha: f32) {
        let mut sums = [[[_mm256_setzero_ps(); 3]; 2]; 2];
        let a = self.a.as_ptr().add(row * self.k);
        let b = self.b.as_ptr().add(col * self.k);
        let mut p = 0;
        while p + 16 <= self.k {
            for (lane, acc) in sums.iter_mut().enumerate() {
                let k = p + lane * 8;
                let x = _mm256_loadu_ps(a.add(k));
                let y = _mm256_loadu_ps(a.add(self.k + k));
                for j in 0..3 {
                    let w = _mm256_loadu_ps(b.add(j * self.k + k));
                    acc[0][j] = _mm256_fmadd_ps(x, w, acc[0][j]);
                    acc[1][j] = _mm256_fmadd_ps(y, w, acc[1][j]);
                }
            }
            p += 16;
        }
        if p + 8 <= self.k {
            for r in 0..2 {
                for j in 0..3 {
                    let x = _mm256_loadu_ps(a.add(r * self.k + p));
                    let w = _mm256_loadu_ps(b.add(j * self.k + p));
                    sums[0][r][j] = _mm256_fmadd_ps(x, w, sums[0][r][j]);
                }
            }
            p += 8;
        }
        for r in 0..2 {
            for j in 0..3 {
                let mut dot = super::hsum_ps_avx2(_mm256_add_ps(sums[0][r][j], sums[1][r][j]));
                for k in p..self.k {
                    dot += *a.add(r * self.k + k) * *b.add(j * self.k + k);
                }
                dst.add((row + r) * self.n + col + j).write(dot * alpha);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn fringe<const FUSED: bool>(
        &self, dst: *mut f32, rows: std::ops::Range<usize>, col: usize, bias: Option<&[f32]>,
    ) {
        let width = self.n - col;
        for i in rows {
            let y = dst.add(i * self.n);
            let tail = std::slice::from_raw_parts_mut(y, width);
            tail.fill(bias.map_or(0.0, |b| b[i]));
            for p in 0..self.k {
                let a = self.a[i * self.k + p];
                let x = self.b.as_ptr().add(p * self.n + col);
                if !FUSED {
                    for (j, value) in tail.iter_mut().enumerate() {
                        *value += *x.add(j) * a;
                    }
                } else if a != 0.0 {
                    axpy_f32_avx2(a, x, tail.as_mut_ptr(), width);
                }
            }
        }
    }
}
