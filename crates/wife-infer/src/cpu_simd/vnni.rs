//! Static MatMulInteger weights in the lane order of VPDPBUSD.
//! The non-saturating instruction retains the ONNX wrapping i32 dot.
//! Unsigned weights are translated by 128. Zero-point correction is
//! applied once per output using column and centered row sums.

use super::ECoreThreadPool;
use std::arch::x86_64::*;

const WIDTH: usize = 16;

#[repr(align(64))]
#[derive(Clone, Copy, Debug)]
struct Quad([i8; 64]);

#[derive(Debug)]
pub(crate) struct PackedInt8 {
    k: usize,
    n: usize,
    shift: i32,
    panels: Vec<Quad>,
    sums: Vec<[i32; WIDTH]>,
}

pub(crate) struct ZeroPoints<'a> {
    pub input: i32,
    pub weight: i32,
    pub columns: Option<&'a [i32]>,
}

struct Corrections<'a> {
    input: i32,
    rows: &'a [i32],
    weights: &'a [i32],
}

impl PackedInt8 {
    pub(crate) fn new(data: &[u8], k: usize, unsigned: bool, pool: &ECoreThreadPool) -> Option<Self> {
        if !is_x86_feature_detected!("avxvnni") || !is_x86_feature_detected!("avx2")
            || k == 0 || k % 4 != 0 || data.len() % k != 0
        {
            return None;
        }
        let n = data.len() / k;
        if n < WIDTH { return None; }
        let shift = if unsigned { 128 } else { 0 };
        let count = n.div_ceil(WIDTH);
        let mut panels = vec![Quad([0; 64]); count * (k / 4)];
        let mut sums = vec![[0i32; WIDTH]; count];
        let ptr = sums.as_mut_ptr() as usize;
        pool.for_chunks_mut(&mut panels, k / 4, |start, part| {
            for (offset, panel) in part.chunks_exact_mut(k / 4).enumerate() {
                let j = start / (k / 4) + offset;
                // SAFETY: each panel exclusively owns one sums row.
                // The last partial column group is padded with signed zero.
                unsafe {
                    let dst = &mut *(ptr as *mut [i32; WIDTH]).add(j);
                    Self::pack(panel, dst, &data[j * WIDTH..], n, shift as u8);
                }
            }
        });
        Some(Self { k, n, shift, panels, sums })
    }

    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn pack(panel: &mut [Quad], sums: &mut [i32; WIDTH], b: &[u8], n: usize, shift: u8) {
        let mut lo = _mm256_setzero_si256();
        let mut hi = _mm256_setzero_si256();
        let one = _mm256_set1_epi8(1);
        let delta = _mm_set1_epi8(shift as i8);
        let width = (b.len() - (panel.len() * 4 - 1) * n).min(WIDTH);
        for (p, quad) in panel.iter_mut().enumerate() {
            let src = b.as_ptr().add(p * 4 * n);
            if width == WIDTH {
                let read = |i: usize| _mm_xor_si128(_mm_loadu_si128(src.add(i * n).cast()), delta);
                let (a, b, c, d) = (read(0), read(1), read(2), read(3));
                let ab0 = _mm_unpacklo_epi8(a, b);
                let ab1 = _mm_unpackhi_epi8(a, b);
                let cd0 = _mm_unpacklo_epi8(c, d);
                let cd1 = _mm_unpackhi_epi8(c, d);
                let dst = quad.0.as_mut_ptr().cast::<__m128i>();
                _mm_store_si128(dst, _mm_unpacklo_epi16(ab0, cd0));
                _mm_store_si128(dst.add(1), _mm_unpackhi_epi16(ab0, cd0));
                _mm_store_si128(dst.add(2), _mm_unpacklo_epi16(ab1, cd1));
                _mm_store_si128(dst.add(3), _mm_unpackhi_epi16(ab1, cd1));
            } else {
                for j in 0..width {
                    for i in 0..4 {
                        quad.0[j * 4 + i] = (*src.add(i * n + j) ^ shift) as i8;
                    }
                }
            }
            let w = quad.0.as_ptr().cast::<__m256i>();
            lo = _mm256_dpbusd_avx_epi32(lo, one, _mm256_load_si256(w));
            hi = _mm256_dpbusd_avx_epi32(hi, one, _mm256_load_si256(w.add(1)));
        }
        _mm256_storeu_si256(sums.as_mut_ptr().cast(), lo);
        _mm256_storeu_si256(sums.as_mut_ptr().add(8).cast(), hi);
    }

    pub(crate) fn multiply(
        &self, a: &[u8], zero: ZeroPoints<'_>, out: &mut [i32], pool: &ECoreThreadPool,
    ) {
        let m = a.len() / self.k;
        assert_eq!(m * self.k, a.len());
        assert_eq!(m.checked_mul(self.n), Some(out.len()));
        if m == 0 { return; }
        let mut weights = vec![0; self.sums.len() * WIDTH];
        for (j, w) in weights[..self.n].iter_mut().enumerate() {
            *w = zero.columns.map_or(zero.weight, |v| v[j]).wrapping_sub(self.shift);
        }
        let rows = if weights.iter().any(|&w| w != 0) {
            let base = zero.input.wrapping_mul(self.k as i32);
            a.chunks_exact(self.k).map(|row| {
                row.iter().fold(0i32, |sum, &x| sum.wrapping_add(x as i32)).wrapping_sub(base)
            }).collect::<Vec<_>>()
        } else {
            vec![0; m]
        };
        let corr = Corrections { input: zero.input, rows: &rows, weights: &weights };
        let ptr = out.as_mut_ptr() as usize;
        let work = |start: usize, end: usize| {
            for panel in start..end {
                // SAFETY: construction verified CPU features. A and output
                // lengths were checked above. Different panels never overlap.
                unsafe { self.compute(a, &corr, ptr as *mut i32, panel); }
            }
        };
        if a.len().saturating_mul(self.n) >= 65_536 {
            pool.parallel_for(self.sums.len(), 1, work);
        } else {
            work(0, self.sums.len());
        }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn compute(&self, a: &[u8], corr: &Corrections<'_>, out: *mut i32, panel: usize) {
        let col = panel * WIDTH;
        let mut r = 0;
        let m = corr.rows.len();
        let w = &self.panels[panel * (self.k / 4)..(panel + 1) * (self.k / 4)];
        let mut fix = [_mm256_setzero_si256(); 2];
        let mut zp = fix;
        for l in 0..2 {
            let sum = _mm256_loadu_si256(self.sums[panel].as_ptr().add(l * 8).cast());
            fix[l] = _mm256_mullo_epi32(_mm256_set1_epi32(corr.input.wrapping_neg()), sum);
            zp[l] = _mm256_loadu_si256(corr.weights.as_ptr().add(col + l * 8).cast());
        }
        let width = WIDTH.min(self.n - col);
        macro_rules! rows {
            ($count:literal) => {{
                let mut acc = [fix; $count];
                let x = a.as_ptr().add(r * self.k);
                for (p, quad) in w.iter().enumerate() {
                    let b = quad.0.as_ptr().cast::<__m256i>();
                    let lo = _mm256_load_si256(b);
                    let hi = _mm256_load_si256(b.add(1));
                    for (i, v) in acc.iter_mut().enumerate() {
                        let bytes = x.add(i * self.k + p * 4).cast::<i32>().read_unaligned();
                        let u = _mm256_set1_epi32(bytes);
                        v[0] = _mm256_dpbusd_avx_epi32(v[0], u, lo);
                        v[1] = _mm256_dpbusd_avx_epi32(v[1], u, hi);
                    }
                }
                for (i, v) in acc.iter_mut().enumerate() {
                    let sum = _mm256_set1_epi32(corr.rows[r + i]);
                    for l in 0..2 {
                        v[l] = _mm256_sub_epi32(v[l], _mm256_mullo_epi32(zp[l], sum));
                    }
                    let dst = out.add((r + i) * self.n + col);
                    if width == WIDTH {
                        _mm256_storeu_si256(dst.cast(), v[0]);
                        _mm256_storeu_si256(dst.add(8).cast(), v[1]);
                    } else {
                        std::ptr::copy_nonoverlapping(v.as_ptr().cast::<i32>(), dst, width);
                    }
                }
                r += $count;
            }};
        }
        while r + 6 <= m { rows!(6); }
        if r + 3 <= m { rows!(3); }
        while r < m { rows!(1); }
    }
}
