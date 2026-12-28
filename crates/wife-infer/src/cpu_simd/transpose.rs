//! Transpose independent FP32 matrices in attention and FSMN layers.

use super::ECoreThreadPool;
use std::arch::x86_64::*;

pub(crate) fn matrices(
    src: &[f32], dst: &mut [f32], rows: usize, cols: usize, pool: &ECoreThreadPool,
) {
    assert_eq!(src.len(), dst.len());
    let stride = rows.checked_mul(cols).expect("transpose extent");
    assert!(stride > 0 && src.len() % stride == 0 && is_x86_feature_detected!("avx2"));
    let run = |start: usize, part: &mut [f32]| {
        let mut first = start / cols;
        let mut output = part;
        while !output.is_empty() {
            let row = first % rows;
            let n = (rows - row).min(output.len() / cols);
            let base = (first / rows) * stride;
            let input = &src[base..base + stride];
            let (block, rest) = output.split_at_mut(n * cols);
            // SAFETY: the source is a complete [cols, rows] matrix.
            // Workers own distinct destination rows and row + n <= rows.
            unsafe { tile(input, block, rows, cols, row); }
            first += n;
            output = rest;
        }
    };
    if dst.len() >= 32_768 {
        let grain = 2048usize.div_ceil(cols).next_multiple_of(8) * cols;
        pool.for_chunks_mut(dst, grain, run);
    } else {
        run(0, dst);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn tile(src: &[f32], dst: &mut [f32], rows: usize, cols: usize, first: usize) {
    let count = dst.len() / cols;
    let mut r = 0;
    while r + 8 <= count {
        let mut c = 0;
        while c + 8 <= cols {
            let p = src.as_ptr().add(c * rows + first + r);
            let load = |j: usize| _mm256_loadu_ps(p.add(j * rows));
            let (a, b, c0, d) = (load(0), load(1), load(2), load(3));
            let (e, f, g, h) = (load(4), load(5), load(6), load(7));
            let pair = |a, b, c, d| {
                let p = _mm256_unpacklo_ps(a, b);
                let q = _mm256_unpackhi_ps(a, b);
                let s = _mm256_unpacklo_ps(c, d);
                let t = _mm256_unpackhi_ps(c, d);
                [_mm256_shuffle_ps::<0x44>(p, s), _mm256_shuffle_ps::<0xee>(p, s),
                 _mm256_shuffle_ps::<0x44>(q, t), _mm256_shuffle_ps::<0xee>(q, t)]
            };
            let low = pair(a, b, c0, d);
            let high = pair(e, f, g, h);
            for i in 0..4 {
                let out = dst.as_mut_ptr().add((r + i) * cols + c);
                _mm256_storeu_ps(out, _mm256_permute2f128_ps::<0x20>(low[i], high[i]));
                _mm256_storeu_ps(out.add(4 * cols), _mm256_permute2f128_ps::<0x31>(low[i], high[i]));
            }
            c += 8;
        }
        for j in c..cols {
            for i in r..r + 8 { dst[i * cols + j] = src[j * rows + first + i]; }
        }
        r += 8;
    }
    for j in 0..cols {
        for i in r..count { dst[i * cols + j] = src[j * rows + first + i]; }
    }
}
