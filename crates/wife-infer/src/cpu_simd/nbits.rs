//! MatMulNBits on static four-bit ONNX weights. Eight output channels
//! share a packed byte load at each K pair. The sums below deliberately
//! use separate multiply and add instructions, including the scale step.

use super::ECoreThreadPool;
use std::arch::x86_64::*;

const LANES: usize = 8;
const ROWS: usize = 128;

#[derive(Clone, Copy, Debug, Default)]
struct Block {
    scales: [f32; LANES],
    zeros: [u8; LANES],
}

#[derive(Debug)]
pub(crate) struct PackedQ4 {
    k: usize,
    n: usize,
    block: usize,
    bytes: Vec<[u8; LANES]>,
    meta: Vec<Block>,
}

pub(crate) struct Q4Weights<'a> {
    pub data: &'a [u8],
    pub scales: &'a [f32],
    pub zeros: Option<&'a [u8]>,
}

impl PackedQ4 {
    pub(crate) fn new(
        weights: Q4Weights<'_>, k: usize, n: usize, block: usize, pool: &ECoreThreadPool,
    ) -> Option<Self> {
        if !is_x86_feature_detected!("avx2") || k == 0 || n == 0 || n % LANES != 0
            || !matches!(block, 32 | 64 | 128) || k % block != 0
        {
            return None;
        }
        let blocks = k / block;
        let size = n.checked_mul(k / 2)?;
        if weights.data.len() < size || weights.scales.len() < n.checked_mul(blocks)?
            || weights.zeros.is_some_and(|z| z.len() < n * blocks.div_ceil(2))
        {
            return None;
        }
        let mut bytes = vec![[0; LANES]; size / LANES];
        let mut meta = vec![Block::default(); n / LANES * blocks];
        let ptr = meta.as_mut_ptr() as usize;
        pool.for_chunks_mut(&mut bytes, k / 2, |start, part| {
            for (index, panel) in part.chunks_exact_mut(k / 2).enumerate() {
                let group = start / (k / 2) + index;
                let col = group * LANES;
                // SAFETY: each group writes its own distinct block range.
                let headers = unsafe {
                    std::slice::from_raw_parts_mut((ptr as *mut Block).add(group * blocks), blocks)
                };
                for (b, header) in headers.iter_mut().enumerate() {
                    for l in 0..LANES {
                        header.scales[l] = weights.scales[(col + l) * blocks + b];
                        header.zeros[l] = weights.zeros.map_or(8, |z| {
                            let byte = z[(col + l) * blocks.div_ceil(2) + b / 2];
                            (byte >> (4 * (b % 2))) & 15
                        });
                    }
                }
                let src = &weights.data[col * (k / 2)..(col + LANES) * (k / 2)];
                for (i, dst) in panel.iter_mut().enumerate() {
                    for l in 0..LANES {
                        dst[l] = src[l * (k / 2) + i];
                    }
                }
            }
        });
        Some(Self { k, n, block, bytes, meta })
    }

    pub(crate) fn multiply(
        &self, a: &[f32], bias: Option<&[f32]>, out: &mut [f32], pool: &ECoreThreadPool,
    ) {
        assert_eq!(a.len() % self.k, 0);
        let m = a.len() / self.k;
        assert_eq!(m.checked_mul(self.n), Some(out.len()));
        assert!(bias.is_none_or(|v| v.len() >= self.n));
        if m == 0 { return; }
        let ptr = out.as_mut_ptr() as usize;
        pool.parallel_for(self.n / LANES, 2, |lo, hi| {
            for group in lo..hi {
                // SAFETY: the constructor verified AVX2, full blocks and
                // complete column groups. Each job owns disjoint lanes.
                unsafe {
                    let dst = (ptr as *mut f32).add(group * LANES);
                    if m == 1 {
                        self.vector(a, bias, group, dst);
                    } else {
                        self.matrix(a, bias, group, dst);
                    }
                }
            }
        });
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn decode(bytes: &[u8; LANES], zero: __m256i) -> [__m256; 2] {
        let raw = _mm256_cvtepu8_epi32(_mm_loadl_epi64(bytes.as_ptr().cast()));
        let lo = _mm256_and_si256(raw, _mm256_set1_epi32(15));
        let hi = _mm256_srli_epi32(raw, 4);
        [
            _mm256_cvtepi32_ps(_mm256_sub_epi32(lo, zero)),
            _mm256_cvtepi32_ps(_mm256_sub_epi32(hi, zero)),
        ]
    }

    #[target_feature(enable = "avx2")]
    unsafe fn vector(&self, a: &[f32], bias: Option<&[f32]>, group: usize, dst: *mut f32) {
        let mut total = bias.map_or(_mm256_setzero_ps(), |v| _mm256_loadu_ps(v.as_ptr().add(group * LANES)));
        let pairs = self.block / 2;
        let blocks = self.k / self.block;
        let bytes = self.bytes.as_ptr().add(group * (self.k / 2));
        for b in 0..blocks {
            let header = self.meta.get_unchecked(group * blocks + b);
            let scale = _mm256_loadu_ps(header.scales.as_ptr());
            let zero = _mm256_cvtepu8_epi32(_mm_loadl_epi64(header.zeros.as_ptr().cast()));
            let mut sum = _mm256_setzero_ps();
            let row = a.as_ptr().add(b * self.block);
            for p in 0..pairs {
                let [lo, hi] = Self::decode(&*bytes.add(b * pairs + p), zero);
                let x = _mm256_mul_ps(lo, _mm256_set1_ps(*row.add(2 * p)));
                let y = _mm256_mul_ps(hi, _mm256_set1_ps(*row.add(2 * p + 1)));
                sum = _mm256_add_ps(sum, _mm256_add_ps(x, y));
            }
            total = _mm256_add_ps(total, _mm256_mul_ps(sum, scale));
        }
        _mm256_storeu_ps(dst, total);
    }

    #[target_feature(enable = "avx2")]
    unsafe fn matrix(&self, a: &[f32], bias: Option<&[f32]>, group: usize, dst: *mut f32) {
        let initial = bias.map_or(_mm256_setzero_ps(), |v| _mm256_loadu_ps(v.as_ptr().add(group * LANES)));
        let pairs = self.block / 2;
        let blocks = self.k / self.block;
        let m = a.len() / self.k;
        let bytes = self.bytes.as_ptr().add(group * (self.k / 2));
        let mut weights = [[_mm256_setzero_ps(); 2]; 64];
        for base in (0..m).step_by(ROWS) {
            let rows = ROWS.min(m - base);
            let mut totals = [initial; ROWS];
            for b in 0..blocks {
                let header = self.meta.get_unchecked(group * blocks + b);
                let scale = _mm256_loadu_ps(header.scales.as_ptr());
                let zero = _mm256_cvtepu8_epi32(_mm_loadl_epi64(header.zeros.as_ptr().cast()));
                for (p, pair) in weights[..pairs].iter_mut().enumerate() {
                    *pair = Self::decode(&*bytes.add(b * pairs + p), zero);
                }
                let mut i = 0;
                macro_rules! tile {
                    ($size:literal) => {{
                        let mut sums = [_mm256_setzero_ps(); $size];
                        let src = a.as_ptr().add((base + i) * self.k + b * self.block);
                        for (p, pair) in weights[..pairs].iter().enumerate() {
                            for (r, sum) in sums.iter_mut().enumerate() {
                                let row = src.add(r * self.k + 2 * p);
                                let x = _mm256_mul_ps(pair[0], _mm256_set1_ps(*row));
                                let y = _mm256_mul_ps(pair[1], _mm256_set1_ps(*row.add(1)));
                                *sum = _mm256_add_ps(*sum, _mm256_add_ps(x, y));
                            }
                        }
                        for (r, sum) in sums.iter().enumerate() {
                            totals[i + r] = _mm256_add_ps(totals[i + r], _mm256_mul_ps(*sum, scale));
                        }
                        i += $size;
                    }};
                }
                while i + 8 <= rows { tile!(8); }
                if i + 4 <= rows { tile!(4); }
                while i < rows { tile!(1); }
            }
            for (r, &v) in totals[..rows].iter().enumerate() {
                _mm256_storeu_ps(dst.add((base + r) * self.n), v);
            }
        }
    }
}
