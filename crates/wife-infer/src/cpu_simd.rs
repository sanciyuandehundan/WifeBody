//! Generic CPU AVX2/FMA/F16C SIMD operator kernels + Windows E-core affinity-pinned thread pool.
//!
//! Built for Wave E1 (T7 binaural real-time DSP, T3 in-process Embedding, T5 mel features and voiceprint cosine)
//! and Wave E2 (E4B / ONNX CPU engines) with zero-dependency, zero-overhead dispatch:
//! - Runtime check via `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`
//!   selects `#[target_feature(enable = "avx2,fma")]` hot paths, falling back to scalar otherwise;
//! - `FftPlanF32` / `FftPlanF64` precompute bit-reversal tables and twiddle factors for zero heap allocations on real-time callbacks;
//! - `ECoreThreadPool` uses Windows `GetLogicalProcessorInformationEx` to detect hybrid topologies and pin workers to E-cores,
//!   pure CPU / 0 VRAM without preempting foreground P-cores or the GPU.

use std::f32::consts::PI as PI_F32;
use std::f64::consts::PI as PI_F64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};

use parking_lot::{Condvar, Mutex};

pub(crate) mod delta;
pub(crate) mod experts;

#[cfg(target_arch = "x86_64")]
mod panels;
#[cfg(target_arch = "x86_64")]
pub(crate) mod nbits;
#[cfg(target_arch = "x86_64")]
pub(crate) mod vnni;
#[cfg(target_arch = "x86_64")]
pub(crate) mod transpose;

/// Runtime check for combined AVX2 and FMA support (cached).
#[inline]
pub fn has_avx2_fma() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            false
        }
    })
}

/// Runtime check for combined AVX2 + FMA + F16C support (cached).
#[inline]
pub fn has_avx2_fma_f16c() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            false
        }
    })
}

// -- Scalar BF16 / F16 conversion (zero external dependencies) --

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // subnormal
        let mut e = 127 - 14;
        let mut m = mant;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        f32::from_bits(sign | (e << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    crate::codec::f32_to_f16(val)
}

// -- Basic vector operators --

#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut sum = 0.0f32;
    for i in 0..n {
        sum += a[i] * b[i];
    }
    sum
}

#[inline]
pub fn dot_f32_simd(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx2_fma() && n >= 8 {
            return unsafe { dot_f32_avx2(a.as_ptr(), b.as_ptr(), n) };
        }
    }
    dot_f32_scalar(&a[..n], &b[..n])
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let va0 = _mm256_loadu_ps(a.add(i));
        let vb0 = _mm256_loadu_ps(b.add(i));
        let va1 = _mm256_loadu_ps(a.add(i + 8));
        let vb1 = _mm256_loadu_ps(b.add(i + 8));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.add(i));
        let vb = _mm256_loadu_ps(b.add(i));
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let mut sum = hsum_ps_avx2(acc);
    while i < n {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_ps_avx2(v: std::arch::x86_64::__m256) -> f32 {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_movehl_ps(sum2, sum2);
    let sum1 = _mm_add_ss(sum2, shuf2);
    _mm_cvtss_f32(sum1)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_pd_avx2(v: std::arch::x86_64::__m256d) -> f64 {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_pd(v, 1);
    let lo = _mm256_castpd256_pd128(v);
    let sum2 = _mm_add_pd(lo, hi);
    let shuf = _mm_unpackhi_pd(sum2, sum2);
    _mm_cvtsd_f64(_mm_add_sd(sum2, shuf))
}

#[inline]
pub fn dot_f64_scalar(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut sum = 0.0f64;
    for i in 0..n {
        sum += a[i] * b[i];
    }
    sum
}

#[inline]
pub fn dot_f64_simd(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && n >= 4 {
            return unsafe { dot_f64_avx2(a.as_ptr(), b.as_ptr(), n) };
        }
    }
    dot_f64_scalar(&a[..n], &b[..n])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f64_avx2(a: *const f64, b: *const f64, n: usize) -> f64 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= n {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a.add(i)), _mm256_loadu_pd(b.add(i)), acc0);
        acc1 = _mm256_fmadd_pd(
            _mm256_loadu_pd(a.add(i + 4)),
            _mm256_loadu_pd(b.add(i + 4)),
            acc1,
        );
        i += 8;
    }
    while i + 4 <= n {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a.add(i)), _mm256_loadu_pd(b.add(i)), acc0);
        i += 4;
    }
    let mut sum = hsum_pd_avx2(_mm256_add_pd(acc0, acc1));
    while i < n {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

#[inline]
fn sum_sq_f32_f64(a: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for &x in a {
        let xd = x as f64;
        sum += xd * xd;
    }
    sum
}

#[inline]
pub fn sum_sq_f32_simd(a: &[f32]) -> f32 {
    sum_sq_f32_f64(a) as f32
}

#[inline]
pub fn l2_norm_f32_simd(a: &[f32]) -> f32 {
    if a.is_empty() {
        return 0.0;
    }
    sum_sq_f32_f64(a).max(0.0).sqrt() as f32
}

/// In-place L2 normalization (`f64` accumulation avoids overflow/underflow for extreme finite values), returning the pre-normalization L2 norm;
/// leaves the vector untouched if the norm is `0` or non-finite.
#[inline]
pub fn l2_normalize_f32_inplace(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let norm = sum_sq_f32_f64(v).max(0.0).sqrt();
    if !norm.is_finite() || norm == 0.0 {
        return norm as f32;
    }
    let inv = 1.0f64 / norm;
    for x in v.iter_mut() {
        *x = ((*x as f64) * inv) as f32;
    }
    norm as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scale_f32_inplace_avx2(dst: &mut [f32], s: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let vs = _mm256_set1_ps(s);
    let mut i = 0usize;
    let ptr = dst.as_mut_ptr();
    while i + 8 <= n {
        let v = _mm256_loadu_ps(ptr.add(i));
        _mm256_storeu_ps(ptr.add(i), _mm256_mul_ps(v, vs));
        i += 8;
    }
    while i < n {
        *ptr.add(i) *= s;
        i += 1;
    }
}

#[inline]
pub fn scale_f32_inplace(dst: &mut [f32], s: f32) {
    let n = dst.len();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && n >= 8 {
            unsafe { scale_f32_inplace_avx2(dst, s) };
            return;
        }
    }
    for x in dst {
        *x *= s;
    }
}

/// Computes cosine similarity of two `f32` vectors (`f64` accumulation avoids squaring overflow and tiny-value underflow);
/// returns `0.0` for empty vectors, length mismatch, non-finite values, or either norm being zero.
pub fn cosine_similarity_f32_simd(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    if n == 0 || n != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if !dot.is_finite() || !na.is_finite() || !nb.is_finite() || na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    let norm_a = na.sqrt();
    let norm_b = nb.sqrt();
    if norm_a == 0.0 || norm_b == 0.0 || !norm_a.is_finite() || !norm_b.is_finite() {
        return 0.0;
    }
    ((dot / norm_a) / norm_b).clamp(-1.0, 1.0) as f32
}

/// `y[i] += alpha * x[i]`
#[inline]
pub fn axpy_f32_simd(alpha: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && n >= 8 {
            unsafe { axpy_f32_avx2(alpha, x.as_ptr(), y.as_mut_ptr(), n) };
            return;
        }
    }
    for i in 0..n {
        y[i] += alpha * x[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(alpha: f32, x: *const f32, y: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(x.add(i));
        let vy = _mm256_loadu_ps(y.add(i));
        _mm256_storeu_ps(y.add(i), _mm256_fmadd_ps(va, vx, vy));
        i += 8;
    }
    while i < n {
        *y.add(i) += alpha * *x.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_inplace_f32_avx2(dst: &mut [f32], src: &[f32], n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    while i + 8 <= n {
        let a = _mm256_loadu_ps(dp.add(i));
        let b = _mm256_loadu_ps(sp.add(i));
        _mm256_storeu_ps(dp.add(i), _mm256_add_ps(a, b));
        i += 8;
    }
    while i < n {
        *dp.add(i) += *sp.add(i);
        i += 1;
    }
}

#[inline]
pub fn add_inplace_f32_simd(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && n >= 8 {
            unsafe { add_inplace_f32_avx2(dst, src, n) };
            return;
        }
    }
    for i in 0..n {
        dst[i] += src[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mul_vec_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(va, vb));
        i += 8;
    }
    while i < n {
        *out.as_mut_ptr().add(i) = *a.as_ptr().add(i) * *b.as_ptr().add(i);
        i += 1;
    }
}

#[inline]
pub fn mul_vec_f32_simd(a: &[f32], b: &[f32], out: &mut [f32]) {
    let n = a.len().min(b.len()).min(out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && n >= 8 {
            unsafe { mul_vec_f32_avx2(a, b, out, n) };
            return;
        }
    }
    for i in 0..n {
        out[i] = a[i] * b[i];
    }
}

// -- Quantized / half-precision GEMV (row-sliced, ideal for ECoreThreadPool row parallelism) --

/// `out[r] = dot(w[r*cols..(r+1)*cols], x)` with `f32` weights.
pub fn gemv_f32_f32_simd(w: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    assert!(w.len() >= rows * cols && x.len() >= cols && out.len() >= rows);
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        out[r] = dot_f32_simd(row, &x[..cols]);
    }
}

/// `out[r] = dot(bf16_to_f32(w_bf16[r*cols..]), x)`, consuming BF16 `u16` slices directly.
pub fn gemv_bf16_f32_simd(w_bf16: &[u16], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    assert!(w_bf16.len() >= rows * cols && x.len() >= cols && out.len() >= rows);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && cols >= 8 {
            unsafe {
                gemv_bf16_rows_avx2(w_bf16.as_ptr(), x.as_ptr(), out.as_mut_ptr(), rows, cols);
            }
            return;
        }
    }
    for r in 0..rows {
        let base = r * cols;
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += bf16_to_f32(w_bf16[base + c]) * x[c];
        }
        out[r] = acc;
    }
}

/// Multi-token X[seq,cols] times transposed BF16 W[rows,cols].
pub fn gemm_bf16_f32_par(
    w_bf16: &[u16],
    x: &[f32],
    out: &mut [f32],
    seq: usize,
    rows: usize,
    cols: usize,
    pool: Option<&ECoreThreadPool>,
) {
    gemm_half::<false>(w_bf16, x, out, seq, rows, cols, pool);
}

fn gemm_half<const F16: bool>(
    w: &[u16], x: &[f32], out: &mut [f32], seq: usize, rows: usize, cols: usize,
    pool: Option<&ECoreThreadPool>,
) {
    assert!(w.len() >= rows.checked_mul(cols).unwrap());
    assert!(x.len() >= seq.checked_mul(cols).unwrap());
    assert!(out.len() >= seq.checked_mul(rows).unwrap());
    if seq == 0 || rows == 0 {
        return;
    }
    if seq == 1 {
        if F16 {
            gemv_f16_f32_par(w, x, out, rows, cols, pool);
        } else {
            gemv_bf16_f32_par(w, x, out, rows, cols, pool);
        }
        return;
    }
    let ptr = out.as_mut_ptr() as usize;
    let work = |r0: usize, r1: usize| {
        let weights = &w[r0 * cols..r1 * cols];
        let mut t = 0;
        while t + 4 <= seq {
            // Dispatch partitions columns of the output, including all token tails.
            let dst = unsafe { (ptr as *mut f32).add(t * rows + r0) };
            let input = &x[t * cols..(t + 4) * cols];
            #[cfg(target_arch = "x86_64")]
            if cols >= 8 && (if F16 { has_avx2_fma_f16c() } else { has_avx2_fma() }) {
                unsafe {
                    if F16 {
                        f16_tile_avx2(weights.as_ptr(), input.as_ptr(), dst, rows, cols, r1 - r0);
                    } else {
                        bf16_tile_avx2(weights.as_ptr(), input.as_ptr(), dst, rows, cols, r1 - r0);
                    }
                }
                t += 4;
                continue;
            }
            for r in 0..r1 - r0 {
                let mut sums = [0.0; 4];
                for c in 0..cols {
                    let bits = weights[r * cols + c];
                    let v = if F16 { f16_to_f32(bits) } else { bf16_to_f32(bits) };
                    for l in 0..4 {
                        sums[l] += v * input[l * cols + c];
                    }
                }
                for l in 0..4 {
                    unsafe { *dst.add(l * rows + r) = sums[l] };
                }
            }
            t += 4;
        }
        for i in t..seq {
            let input = &x[i * cols..(i + 1) * cols];
            let dst = unsafe {
                std::slice::from_raw_parts_mut((ptr as *mut f32).add(i * rows + r0), r1 - r0)
            };
            if F16 {
                gemv_f16_f32_simd(weights, input, dst, r1 - r0, cols);
            } else {
                gemv_bf16_f32_simd(weights, input, dst, r1 - r0, cols);
            }
        }
    };
    if let Some(p) = pool {
        if rows >= 32 && seq.saturating_mul(rows).saturating_mul(cols) >= 65_536 {
            return p.parallel_for(rows, 16, work);
        }
    }
    work(0, rows);
}

// Two weight rows share each activation load. Keep the original four-token
// reduction order, including a single FMA chain per token and output.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bf16_tile_avx2(
    w: *const u16, x: *const f32, out: *mut f32, rows: usize, cols: usize, count: usize,
) {
    use std::arch::x86_64::*;
    for r in (0..count).step_by(2) {
        let mut acc = [[_mm256_setzero_ps(); 4]; 2];
        let w0 = w.add(r * cols);
        let w1 = w.add((r + 1).min(count - 1) * cols);
        let mut c = 0;
        while c + 8 <= cols {
            let a = _mm256_cvtepu16_epi32(_mm_loadu_si128(w0.add(c).cast()));
            let b = _mm256_cvtepu16_epi32(_mm_loadu_si128(w1.add(c).cast()));
            let v0 = _mm256_castsi256_ps(_mm256_slli_epi32(a, 16));
            let v1 = _mm256_castsi256_ps(_mm256_slli_epi32(b, 16));
            for l in 0..4 {
                let v = _mm256_loadu_ps(x.add(l * cols + c));
                acc[0][l] = _mm256_fmadd_ps(v0, v, acc[0][l]);
                acc[1][l] = _mm256_fmadd_ps(v1, v, acc[1][l]);
            }
            c += 8;
        }
        for h in 0..(count - r).min(2) {
            for l in 0..4 {
                let mut sum = hsum_ps_avx2(acc[h][l]);
                for j in c..cols {
                    sum += bf16_to_f32(*w.add((r + h) * cols + j)) * *x.add(l * cols + j);
                }
                *out.add(l * rows + r + h) = sum;
            }
        }
    }
}

// Share each F16C conversion across four tokens. The two partial sums
// correspond exactly to the even and odd vectors in gemv_f16_rows_avx2_f16c.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn f16_tile_avx2(
    w: *const u16, x: *const f32, out: *mut f32, rows: usize, cols: usize, count: usize,
) {
    use std::arch::x86_64::*;
    for r in 0..count {
        let mut acc = [[_mm256_setzero_ps(); 4]; 2];
        let row = w.add(r * cols);
        let mut c = 0;
        while c + 16 <= cols {
            for h in 0..2 {
                let offset = c + h * 8;
                let v = _mm256_cvtph_ps(_mm_loadu_si128(row.add(offset).cast()));
                for l in 0..4 {
                    let input = _mm256_loadu_ps(x.add(l * cols + offset));
                    acc[h][l] = _mm256_fmadd_ps(v, input, acc[h][l]);
                }
            }
            c += 16;
        }
        if c + 8 <= cols {
            let v = _mm256_cvtph_ps(_mm_loadu_si128(row.add(c).cast()));
            for l in 0..4 {
                acc[0][l] = _mm256_fmadd_ps(v, _mm256_loadu_ps(x.add(l * cols + c)), acc[0][l]);
            }
            c += 8;
        }
        for l in 0..4 {
            let mut sum = hsum_ps_avx2(_mm256_add_ps(acc[0][l], acc[1][l]));
            for j in c..cols {
                sum += f16_to_f32(*row.add(j)) * *x.add(l * cols + j);
            }
            *out.add(l * rows + r) = sum;
        }
    }
}

/// Decode Q8_0 blocks across output columns for batched input.
pub fn gemm_q8_0_f32_par(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    seq: usize,
    rows: usize,
    cols: usize,
    pool: Option<&ECoreThreadPool>,
) {
    assert!(cols % 32 == 0, "Q8_0 cols must be multiple of 32");
    let blocks_per_row = cols / 32;
    let row_stride = blocks_per_row.checked_mul(34).expect("Q8_0 row_stride overflow");
    let w_need = rows.checked_mul(row_stride).expect("Q8_0 weight len overflow");
    let x_need = seq.checked_mul(cols).expect("Q8_0 x len overflow");
    let o_need = seq.checked_mul(rows).expect("Q8_0 out len overflow");
    assert!(w_bytes.len() >= w_need && x.len() >= x_need && out.len() >= o_need);
    if seq == 0 || rows == 0 {
        return;
    }
    if seq == 1 {
        gemv_q8_0_f32_par(w_bytes, &x[..cols], &mut out[..rows], rows, cols, pool);
        return;
    }
    let out_ptr = out.as_mut_ptr() as usize;
    let work = |r0: usize, r1: usize| {
        let mut t = 0usize;
        let mut first = r0;
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() && seq >= 12 && r1 - r0 >= 8 {
            first += (r1 - r0) / 8 * 8;
            // Eight complete output columns for each group. As in the
            // four-token path, the final 1..3 tokens retain GEMV order.
            unsafe {
                q8_columns_avx2(
                    x, w_bytes, out_ptr as *mut f32, seq / 4 * 4, rows, cols, r0, first,
                );
            }
        }
        while t + 4 <= seq {
            let x0 = &x[t * cols..(t + 1) * cols];
            let x1 = &x[(t + 1) * cols..(t + 2) * cols];
            let x2 = &x[(t + 2) * cols..(t + 3) * cols];
            let x3 = &x[(t + 3) * cols..(t + 4) * cols];
            for r in first..r1 {
                let row = &w_bytes[r * row_stride..(r + 1) * row_stride];
                let (s0, s1, s2, s3) = dot4_q8_0_f32(row, x0, x1, x2, x3, blocks_per_row);
                unsafe {
                    let base = out_ptr as *mut f32;
                    *base.add(t * rows + r) = s0;
                    *base.add((t + 1) * rows + r) = s1;
                    *base.add((t + 2) * rows + r) = s2;
                    *base.add((t + 3) * rows + r) = s3;
                }
            }
            t += 4;
        }
        while t < seq {
            let xt = &x[t * cols..(t + 1) * cols];
            for r in r0..r1 {
                let row = &w_bytes[r * row_stride..(r + 1) * row_stride];
                let mut o = 0.0f32;
                gemv_q8_0_f32_simd(row, xt, std::slice::from_mut(&mut o), 1, cols);
                unsafe {
                    *(out_ptr as *mut f32).add(t * rows + r) = o;
                }
            }
            t += 1;
        }
    };
    if let Some(p) = pool {
        if rows >= 64 && seq * rows * cols >= 65_536 && p.worker_count() > 1 {
            p.parallel_for(rows, 32, work);
            return;
        }
    }
    work(0, rows);
}

#[inline]
fn dot4_q8_0_f32(
    row: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    blocks_per_row: usize,
) -> (f32, f32, f32, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe {
                dot4_q8_0_f32_avx2(row.as_ptr(), x0.as_ptr(), x1.as_ptr(), x2.as_ptr(), x3.as_ptr(), blocks_per_row)
            };
        }
    }
    let (mut t0, mut t1, mut t2, mut t3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for b in 0..blocks_per_row {
        let blk = &row[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let o = b * 32;
        for i in 0..32 {
            let q = (blk[2 + i] as i8) as f32;
            s0 += q * x0[o + i];
            s1 += q * x1[o + i];
            s2 += q * x2[o + i];
            s3 += q * x3[o + i];
        }
        t0 += s0 * d;
        t1 += s1 * d;
        t2 += s2 * d;
        t3 += s3 * d;
    }
    (t0, t1, t2, t3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4_q8_0_f32_avx2(
    row: *const u8,
    x0: *const f32,
    x1: *const f32,
    x2: *const f32,
    x3: *const f32,
    blocks_per_row: usize,
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;
    let (mut t0, mut t1, mut t2, mut t3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for b in 0..blocks_per_row {
        let blk = row.add(b * 34);
        let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = blk.add(2);
        let off_x = b * 32;
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        for chunk in 0..4 {
            let o = chunk * 8;
            let q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                qs.add(o) as *const __m128i
            )));
            a0 = _mm256_fmadd_ps(q, _mm256_loadu_ps(x0.add(off_x + o)), a0);
            a1 = _mm256_fmadd_ps(q, _mm256_loadu_ps(x1.add(off_x + o)), a1);
            a2 = _mm256_fmadd_ps(q, _mm256_loadu_ps(x2.add(off_x + o)), a2);
            a3 = _mm256_fmadd_ps(q, _mm256_loadu_ps(x3.add(off_x + o)), a3);
        }
        t0 += hsum_ps_avx2(a0) * d;
        t1 += hsum_ps_avx2(a1) * d;
        t2 += hsum_ps_avx2(a2) * d;
        t3 += hsum_ps_avx2(a3) * d;
    }
    (t0, t1, t2, t3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q8_columns_avx2(
    x: &[f32], w: &[u8], out: *mut f32, seq: usize, rows: usize, cols: usize,
    r0: usize, r1: usize,
) {
    use std::arch::x86_64::*;
    let stride = cols / 32 * 34;
    for r in (r0..r1).step_by(8) {
        for t in 0..seq {
            _mm256_storeu_ps(out.add(t * rows + r), _mm256_setzero_ps());
        }
        for b in 0..cols / 32 {
            let offset = r * stride + b * 34;
            let scale: [f32; 8] = std::array::from_fn(|l| {
                let pos = offset + l * stride;
                f16_to_f32(u16::from_le_bytes([w[pos], w[pos + 1]]))
            });
            let d = _mm256_loadu_ps(scale.as_ptr());
            let mut weights = [_mm256_setzero_ps(); 32];
            for p in 0..32 {
                let bytes: [u8; 8] = std::array::from_fn(|l| w[offset + l * stride + 2 + p]);
                let raw = _mm_loadl_epi64(bytes.as_ptr().cast());
                weights[p] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
            }
            for t in 0..seq {
                let input = x.as_ptr().add(t * cols + b * 32);
                let mut acc = [_mm256_setzero_ps(); 8];
                for chunk in 0..4 {
                    for l in 0..8 {
                        let p = chunk * 8 + l;
                        let v = _mm256_set1_ps(*input.add(p));
                        acc[l] = _mm256_fmadd_ps(weights[p], v, acc[l]);
                    }
                }
                // Match dot4_q8_0_f32_avx2 and hsum_ps_avx2 lane for lane.
                for l in 0..4 {
                    acc[l] = _mm256_add_ps(acc[l], acc[l + 4]);
                }
                let left = _mm256_add_ps(acc[0], acc[1]);
                let right = _mm256_add_ps(acc[2], acc[3]);
                let sum = _mm256_add_ps(left, right);
                let dst = out.add(t * rows + r);
                let total = _mm256_add_ps(_mm256_loadu_ps(dst), _mm256_mul_ps(sum, d));
                _mm256_storeu_ps(dst, total);
            }
        }
    }
}

/// Parallel BF16 GEMV (output rows partitioned across the pool).
pub fn gemv_bf16_f32_par(
    w_bf16: &[u16],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    pool: Option<&ECoreThreadPool>,
) {
    assert!(w_bf16.len() >= rows * cols && x.len() >= cols && out.len() >= rows);
    if let Some(p) = pool {
        if rows >= 32 && rows * cols >= 16_384 && p.worker_count() > 1 {
            let out_ptr = out.as_mut_ptr() as usize;
            p.parallel_for(rows, 16, |r0, r1| {
                let n = r1 - r0;
                let w_slice = &w_bf16[r0 * cols..r1 * cols];
                let o_slice = unsafe {
                    std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(r0), n)
                };
                gemv_bf16_f32_simd(w_slice, &x[..cols], o_slice, n, cols);
            });
            return;
        }
    }
    gemv_bf16_f32_simd(w_bf16, x, out, rows, cols);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_f32_avx2(w: *const u16, x: *const f32, cols: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut c = 0usize;
    while c + 16 <= cols {
        let w0_i16 = _mm_loadu_si128(w.add(c) as *const __m128i);
        let w0_i32 = _mm256_cvtepu16_epi32(w0_i16);
        let w0_ps = _mm256_castsi256_ps(_mm256_slli_epi32(w0_i32, 16));
        let x0 = _mm256_loadu_ps(x.add(c));
        acc0 = _mm256_fmadd_ps(w0_ps, x0, acc0);

        let w1_i16 = _mm_loadu_si128(w.add(c + 8) as *const __m128i);
        let w1_i32 = _mm256_cvtepu16_epi32(w1_i16);
        let w1_ps = _mm256_castsi256_ps(_mm256_slli_epi32(w1_i32, 16));
        let x1 = _mm256_loadu_ps(x.add(c + 8));
        acc1 = _mm256_fmadd_ps(w1_ps, x1, acc1);
        c += 16;
    }
    while c + 8 <= cols {
        let w0_i16 = _mm_loadu_si128(w.add(c) as *const __m128i);
        let w0_i32 = _mm256_cvtepu16_epi32(w0_i16);
        let w0_ps = _mm256_castsi256_ps(_mm256_slli_epi32(w0_i32, 16));
        let x0 = _mm256_loadu_ps(x.add(c));
        acc0 = _mm256_fmadd_ps(w0_ps, x0, acc0);
        c += 8;
    }
    let mut sum = hsum_ps_avx2(_mm256_add_ps(acc0, acc1));
    while c < cols {
        sum += bf16_to_f32(*w.add(c)) * *x.add(c);
        c += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_bf16_rows_avx2(
    w: *const u16,
    x: *const f32,
    out: *mut f32,
    rows: usize,
    cols: usize,
) {
    for r in 0..rows {
        *out.add(r) = dot_bf16_f32_avx2(w.add(r * cols), x, cols);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dequant_bf16_row_avx2(src: &[u16], dst: &mut [f32], n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        let wi16 = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
        let wi32 = _mm256_cvtepu16_epi32(wi16);
        let wps = _mm256_castsi256_ps(_mm256_slli_epi32(wi32, 16));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), wps);
        i += 8;
    }
    while i < n {
        *dst.as_mut_ptr().add(i) = bf16_to_f32(*src.as_ptr().add(i));
        i += 1;
    }
}

/// Decodes a full BF16 row into `dst` (shared by embedding lookup).
#[inline]
pub fn dequant_bf16_row_simd(src: &[u16], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && n >= 8 {
            unsafe { dequant_bf16_row_avx2(src, dst, n) };
            return;
        }
    }
    for i in 0..n {
        dst[i] = bf16_to_f32(src[i]);
    }
}

/// `out[r] = dot(f16_to_f32(w_f16[r*cols..]), x)` with hardware F16C AVX2+FMA support.
pub fn gemv_f16_f32_simd(w_f16: &[u16], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    assert!(w_f16.len() >= rows * cols && x.len() >= cols && out.len() >= rows);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() && cols >= 8 {
            unsafe {
                gemv_f16_rows_avx2_f16c(w_f16.as_ptr(), x.as_ptr(), out.as_mut_ptr(), rows, cols);
            }
            return;
        }
    }
    for r in 0..rows {
        let base = r * cols;
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += f16_to_f32(w_f16[base + c]) * x[c];
        }
        out[r] = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_f16_rows_avx2_f16c(
    w: *const u16,
    x: *const f32,
    out: *mut f32,
    rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::*;
    for r in 0..rows {
        let row = w.add(r * cols);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 16 <= cols {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(row.add(c) as *const __m128i));
            let x0 = _mm256_loadu_ps(x.add(c));
            acc0 = _mm256_fmadd_ps(w0, x0, acc0);

            let w1 = _mm256_cvtph_ps(_mm_loadu_si128(row.add(c + 8) as *const __m128i));
            let x1 = _mm256_loadu_ps(x.add(c + 8));
            acc1 = _mm256_fmadd_ps(w1, x1, acc1);
            c += 16;
        }
        while c + 8 <= cols {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(row.add(c) as *const __m128i));
            let x0 = _mm256_loadu_ps(x.add(c));
            acc0 = _mm256_fmadd_ps(w0, x0, acc0);
            c += 8;
        }
        let mut sum = hsum_ps_avx2(_mm256_add_ps(acc0, acc1));
        while c < cols {
            sum += f16_to_f32(*row.add(c)) * *x.add(c);
            c += 1;
        }
        *out.add(r) = sum;
    }
}

/// Decodes a single GGML Q8_0 row (34 bytes/block: `f16 d` + `32 * i8 qs`).
pub fn dequant_q8_0_row_simd(row_bytes: &[u8], dst: &mut [f32]) {
    assert!(dst.len() % 32 == 0, "Q8_0 dst len must be multiple of 32, got {}", dst.len());
    let n_blocks = dst.len() / 32;
    let need = n_blocks.checked_mul(34).expect("Q8_0 byte len overflow");
    assert!(
        row_bytes.len() == need,
        "Q8_0 row_bytes len {} != expected {need}",
        row_bytes.len()
    );
    for b in 0..n_blocks {
        let blk = &row_bytes[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let o = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..32 {
            o[i] = (qs[i] as i8) as f32 * d;
        }
    }
}

/// GGML Q8_0 GEMV: `w_bytes` holds row-major packed blocks (`cols/32` blocks per row, 34 bytes/block).
pub fn gemv_q8_0_f32_simd(w_bytes: &[u8], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    assert!(cols % 32 == 0, "Q8_0 cols must be multiple of 32");
    let blocks_per_row = cols / 32;
    let row_stride = blocks_per_row.checked_mul(34).expect("Q8_0 row_stride overflow");
    let w_need = rows.checked_mul(row_stride).expect("Q8_0 weight len overflow");
    assert!(w_bytes.len() >= w_need && x.len() >= cols && out.len() >= rows);

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            unsafe {
                gemv_q8_0_rows_avx2(
                    w_bytes.as_ptr(),
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    rows,
                    blocks_per_row,
                    row_stride,
                );
            }
            return;
        }
    }

    for r in 0..rows {
        let row = &w_bytes[r * row_stride..(r + 1) * row_stride];
        let mut total = 0.0f32;
        for b in 0..blocks_per_row {
            let blk = &row[b * 34..(b + 1) * 34];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let xs = &x[b * 32..(b + 1) * 32];
            let mut sum = 0.0f32;
            for i in 0..32 {
                sum += (blk[2 + i] as i8) as f32 * xs[i];
            }
            total += sum * d;
        }
        out[r] = total;
    }
}

pub fn gemv_q8_0_f32_par(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    pool: Option<&ECoreThreadPool>,
) {
    assert!(cols % 32 == 0, "Q8_0 cols must be multiple of 32");
    let row_stride = (cols / 32).checked_mul(34).expect("Q8_0 row_stride overflow");
    let w_need = rows.checked_mul(row_stride).expect("Q8_0 weight len overflow");
    assert!(w_bytes.len() >= w_need && x.len() >= cols && out.len() >= rows);
    if let Some(p) = pool {
        if rows >= 32 && rows * cols >= 16_384 && p.worker_count() > 1 {
            let out_ptr = out.as_mut_ptr() as usize;
            p.parallel_for(rows, 16, |r0, r1| {
                let n = r1 - r0;
                let w_slice = &w_bytes[r0 * row_stride..r1 * row_stride];
                let o_slice = unsafe {
                    std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(r0), n)
                };
                gemv_q8_0_f32_simd(w_slice, &x[..cols], o_slice, n, cols);
            });
            return;
        }
    }
    gemv_q8_0_f32_simd(w_bytes, x, out, rows, cols);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_q8_0_rows_avx2(
    w: *const u8,
    x: *const f32,
    out: *mut f32,
    rows: usize,
    blocks_per_row: usize,
    row_stride: usize,
) {
    use std::arch::x86_64::*;
    for r in 0..rows {
        let row = w.add(r * row_stride);
        let mut total = 0.0f32;
        for b in 0..blocks_per_row {
            let blk = row.add(b * 34);
            let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
            let qs = blk.add(2);
            let xs = x.add(b * 32);

            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            for chunk in 0..2 {
                let off = chunk * 16;
                let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    qs.add(off) as *const __m128i
                )));
                let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    qs.add(off + 8) as *const __m128i
                )));
                acc0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(xs.add(off)), acc0);
                acc1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xs.add(off + 8)), acc1);
            }
            total += hsum_ps_avx2(_mm256_add_ps(acc0, acc1)) * d;
        }
        *out.add(r) = total;
    }
}

/// GGML Q4_0 GEMV (18 bytes/block: `f16 d` + `16 * u8 qs`; low nibble maps to 0..15, high nibble to 16..31, both minus 8).
pub fn gemv_q4_0_f32_simd(w_bytes: &[u8], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    assert!(cols % 32 == 0, "Q4_0 cols must be multiple of 32");
    let blocks_per_row = cols / 32;
    let row_stride = blocks_per_row.checked_mul(18).expect("Q4_0 row_stride overflow");
    let w_need = rows.checked_mul(row_stride).expect("Q4_0 weight len overflow");
    assert!(w_bytes.len() >= w_need && x.len() >= cols && out.len() >= rows);

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            unsafe {
                gemv_q4_0_rows_avx2::<1>(
                    w_bytes.as_ptr(),
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    rows,
                    rows,
                    blocks_per_row,
                    row_stride,
                );
            }
            return;
        }
    }

    for r in 0..rows {
        let row = &w_bytes[r * row_stride..(r + 1) * row_stride];
        let mut total = 0.0f32;
        for b in 0..blocks_per_row {
            let blk = &row[b * 18..(b + 1) * 18];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let xs = &x[b * 32..(b + 1) * 32];
            let mut sum = 0.0f32;
            for i in 0..16 {
                let byte = blk[2 + i];
                let q0 = (byte & 0x0F) as i32 - 8;
                let q1 = (byte >> 4) as i32 - 8;
                sum += q0 as f32 * xs[i] + q1 as f32 * xs[i + 16];
            }
            total += sum * d;
        }
        out[r] = total;
    }
}

pub fn gemv_q4_0_f32_par(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    pool: Option<&ECoreThreadPool>,
) {
    assert!(cols % 32 == 0, "Q4_0 cols must be multiple of 32");
    let row_stride = (cols / 32).checked_mul(18).expect("Q4_0 row_stride overflow");
    let w_need = rows.checked_mul(row_stride).expect("Q4_0 weight len overflow");
    assert!(w_bytes.len() >= w_need && x.len() >= cols && out.len() >= rows);
    if let Some(p) = pool {
        if rows >= 32 && rows * cols >= 16_384 && p.worker_count() > 1 {
            let out_ptr = out.as_mut_ptr() as usize;
            p.parallel_for(rows, 16, |r0, r1| {
                let n = r1 - r0;
                let w_slice = &w_bytes[r0 * row_stride..r1 * row_stride];
                let o_slice = unsafe {
                    std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(r0), n)
                };
                gemv_q4_0_f32_simd(w_slice, &x[..cols], o_slice, n, cols);
            });
            return;
        }
    }
    gemv_q4_0_f32_simd(w_bytes, x, out, rows, cols);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_q4_0_rows_avx2<const M: usize>(
    w: *const u8,
    x: *const f32,
    out: *mut f32,
    rows: usize,
    out_stride: usize,
    blocks_per_row: usize,
    row_stride: usize,
) {
    use std::arch::x86_64::*;
    let mask_lo = _mm_set1_epi8(0x0F);
    let offset8 = _mm_set1_epi8(8);
    for r in 0..rows {
        let row = w.add(r * row_stride);
        let mut total = [0.0f32; M];
        for b in 0..blocks_per_row {
            let blk = row.add(b * 18);
            let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
            let raw = _mm_loadu_si128(blk.add(2) as *const __m128i);
            let lo = _mm_sub_epi8(_mm_and_si128(raw, mask_lo), offset8);
            let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo), offset8);
            let xs = x.add(b * 32);

            let q_lo0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            let q_lo1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
            let q_hi0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            let q_hi1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));

            // Share a decoded block across the short final group. Each token
            // keeps the GEMV FMA and horizontal reduction order.
            for t in 0..M {
                let pt = xs.add(t * blocks_per_row * 32);
                let a0 = _mm256_mul_ps(q_lo0, _mm256_loadu_ps(pt));
                let a1 = _mm256_mul_ps(q_lo1, _mm256_loadu_ps(pt.add(8)));
                let b0 = _mm256_fmadd_ps(q_hi0, _mm256_loadu_ps(pt.add(16)), a0);
                let b1 = _mm256_fmadd_ps(q_hi1, _mm256_loadu_ps(pt.add(24)), a1);
                total[t] += hsum_ps_avx2(_mm256_add_ps(b0, b1)) * d;
            }
        }
        for t in 0..M {
            *out.add(t * out_stride + r) = total[t];
        }
    }
}

// -- Normalization and activation operators --

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm_weighted_avx2(x: &[f32], w: &[f32], inv: f32, inv_f64: f64, out: &mut [f32], n: usize) {
    use std::arch::x86_64::*;
    let vinv = _mm256_set1_ps(inv);
    let mut i = 0usize;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(x.as_ptr().add(i));
        let vw = _mm256_loadu_ps(w.as_ptr().add(i));
        let res = _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), res);
        i += 8;
    }
    while i < n {
        out[i] = ((x[i] as f64) * inv_f64) as f32 * w[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm_unweighted_avx2(x: &[f32], inv: f32, inv_f64: f64, out: &mut [f32], n: usize) {
    use std::arch::x86_64::*;
    let vinv = _mm256_set1_ps(inv);
    let mut i = 0usize;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(x.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(vx, vinv));
        i += 8;
    }
    while i < n {
        out[i] = ((x[i] as f64) * inv_f64) as f32;
        i += 1;
    }
}

/// RMSNorm: `out[i] = x[i] * inv_rms * weight[i]` (or unweighted `v_norm` when `weight` is `None`).
pub fn rms_norm_f32_simd(x: &[f32], weight: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let n = x.len();
    assert!(out.len() >= n);
    if n == 0 {
        return;
    }
    let mean_sq = sum_sq_f32_f64(x) / (n as f64);
    let inv_f64 = 1.0f64 / (mean_sq + eps as f64).sqrt();
    let inv = inv_f64 as f32;
    let use_f64_scale = !inv.is_finite() || (inv == 0.0 && inv_f64 != 0.0);
    match weight {
        Some(w) => {
            assert!(w.len() >= n);
            #[cfg(target_arch = "x86_64")]
            {
                if !use_f64_scale && has_avx2_fma() && n >= 8 {
                    unsafe { rms_norm_weighted_avx2(x, w, inv, inv_f64, out, n) };
                    return;
                }
            }
            for i in 0..n {
                out[i] = ((x[i] as f64) * inv_f64) as f32 * w[i];
            }
        }
        None => {
            #[cfg(target_arch = "x86_64")]
            {
                if !use_f64_scale && has_avx2_fma() && n >= 8 {
                    unsafe { rms_norm_unweighted_avx2(x, inv, inv_f64, out, n) };
                    return;
                }
            }
            for i in 0..n {
                out[i] = ((x[i] as f64) * inv_f64) as f32;
            }
        }
    }
}

/// Standard LayerNorm: `out[i] = (x[i] - mean) * inv_std * weight[i] + bias[i]`.
pub fn layer_norm_f32_simd(
    x: &[f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) {
    let n = x.len();
    assert!(out.len() >= n);
    if n == 0 {
        return;
    }
    let inv_n = 1.0f64 / (n as f64);
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() * inv_n;
    let var = x
        .iter()
        .map(|&v| {
            let d = (v as f64) - mean;
            d * d
        })
        .sum::<f64>()
        * inv_n;
    let inv_std = 1.0f64 / (var + eps as f64).sqrt();
    for i in 0..n {
        let mut v = (((x[i] as f64) - mean) * inv_std) as f32;
        if let Some(w) = weight {
            v *= w[i];
        }
        if let Some(b) = bias {
            v += b[i];
        }
        out[i] = v;
    }
}

/// Numerically stable in-place Softmax (all-`-inf` row yields all `0.0`, `NaN` propagates to all `NaN`, `+inf` splits uniformly across `+inf` entries).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_neg_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    // Valid for all x <= 0.0 (exact full-precision f32 exp for softmax & erf).
    let vmin = _mm256_set1_ps(-87.336_54);
    let mask = _mm256_cmp_ps(x, vmin, _CMP_GT_OQ);
    let xc = _mm256_max_ps(x, vmin);
    let log2e = _mm256_set1_ps(1.442_695_04);
    let ln2_hi = _mm256_set1_ps(0.693_359_375);
    let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4);
    let fx = _mm256_round_ps(_mm256_mul_ps(xc, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, xc));
    let mut p = _mm256_set1_ps(1.388_888_9e-3);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333_334e-3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.166_666_8e-2));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.666_666_7e-1));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    let emm = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    _mm256_and_ps(_mm256_mul_ps(p, _mm256_castsi256_ps(emm)), mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_f32_avx2(x: &mut [f32], max_v: f32) -> f32 {
    use std::arch::x86_64::*;
    let vmax = _mm256_set1_ps(max_v);
    let mut vsum = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= x.len() {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        let e = exp_neg_avx2(_mm256_sub_ps(v, vmax));
        _mm256_storeu_ps(x.as_mut_ptr().add(i), e);
        vsum = _mm256_add_ps(vsum, e);
        i += 8;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), vsum);
    let mut sum: f32 = tmp.iter().sum();
    while i < x.len() {
        let e = (x[i] - max_v).exp();
        x[i] = e;
        sum += e;
        i += 1;
    }
    sum
}

pub fn softmax_f32_simd(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v.is_nan() {
            x.fill(f32::NAN);
            return;
        }
        if v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        if max_v == f32::NEG_INFINITY {
            x.fill(0.0);
        } else {
            let inf_cnt = x.iter().filter(|&&v| v == f32::INFINITY).count();
            let p = 1.0f32 / (inf_cnt as f32);
            for v in x.iter_mut() {
                *v = if *v == f32::INFINITY { p } else { 0.0 };
            }
        }
        return;
    }
    let sum = {
        #[cfg(target_arch = "x86_64")]
        {
            if x.len() >= 16 && has_avx2_fma() {
                unsafe { softmax_f32_avx2(x, max_v) }
            } else {
                let mut s = 0.0f32;
                for v in x.iter_mut() {
                    let e = (*v - max_v).exp();
                    *v = e;
                    s += e;
                }
                s
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut s = 0.0f32;
            for v in x.iter_mut() {
                let e = (*v - max_v).exp();
                *v = e;
                s += e;
            }
            s
        }
    };
    if sum > 0.0 && sum.is_finite() {
        scale_f32_inplace(x, 1.0 / sum);
    }
}

/// In-place PyTorch `gelu(approximate='tanh')`.
#[inline]
pub fn gelu_tanh_f32_scalar(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEF: f32 = 0.044_715;
    let inner = SQRT_2_OVER_PI * (x + COEF * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

pub fn gelu_tanh_f32_simd(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = gelu_tanh_f32_scalar(*v);
    }
}

/// In-place SiLU (`x * sigmoid(x)`).
pub fn silu_f32_simd(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = *v / (1.0 + (-*v).exp());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn relu_f32_avx2(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let z = _mm256_setzero_ps();
    let ptr = x.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= x.len() {
        let v = _mm256_loadu_ps(ptr.add(i));
        // MAXPS returns the second operand when unordered or equal, matching scalar `if v < 0.0 { 0.0 }`.
        _mm256_storeu_ps(ptr.add(i), _mm256_max_ps(z, v));
        i += 8;
    }
    while i < x.len() {
        if *ptr.add(i) < 0.0 {
            *ptr.add(i) = 0.0;
        }
        i += 1;
    }
}

/// In-place ReLU activation (AVX2).
pub fn relu_f32_simd(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && x.len() >= 8 {
            unsafe { relu_f32_avx2(x) };
            return;
        }
    }
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

/// Scalar sigmoid activation.
#[inline]
pub fn sigmoid_f32_scalar(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

pub fn sigmoid_f32_simd(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = sigmoid_f32_scalar(*v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hard_sigmoid_f32_avx2(x: &mut [f32], alpha: f32, beta: f32) {
    use std::arch::x86_64::*;
    let va = _mm256_set1_ps(alpha);
    let vb = _mm256_set1_ps(beta);
    let z = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let ptr = x.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= x.len() {
        let v = _mm256_loadu_ps(ptr.add(i));
        let y = _mm256_min_ps(one, _mm256_max_ps(z, _mm256_fmadd_ps(va, v, vb)));
        _mm256_storeu_ps(ptr.add(i), y);
        i += 8;
    }
    while i < x.len() {
        let y = (alpha * *ptr.add(i) + beta).clamp(0.0, 1.0);
        *ptr.add(i) = y;
        i += 1;
    }
}

/// In-place HardSigmoid (`clamp(alpha * x + beta, 0, 1)`).
pub fn hard_sigmoid_f32_simd(x: &mut [f32], alpha: f32, beta: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && x.len() >= 8 {
            unsafe { hard_sigmoid_f32_avx2(x, alpha, beta) };
            return;
        }
    }
    for v in x.iter_mut() {
        *v = (alpha * *v + beta).clamp(0.0, 1.0);
    }
}

/// Abramowitz-Stegun 7.1.26 high-precision `erf(x)` approximation (max absolute error `< 1.5e-7`).
#[inline]
pub fn erf_f32_scalar(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152) * t) + 1.421_413_7) * t - 0.284_496_74) * t
            + 0.254_829_6)
            * t
            * (-ax * ax).exp();
    sign * y
}

/// Vectorized AVX2+FMA Abramowitz & Stegun `erf(x)` matching `erf_f32_scalar` within `< 2e-7`.
pub fn erf_f32_slice_simd(src: &[f32], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if src.len() >= 8 && has_avx2_fma() {
        unsafe {
            erf_f32_avx2(src, dst);
        }
        return;
    }
    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        *d = erf_f32_scalar(v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn erf_f32_avx2(src: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(-0.0);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let one = _mm256_set1_ps(1.0);
    let p_c = _mm256_set1_ps(0.327_591_1);
    let a5 = _mm256_set1_ps(1.061_405_4);
    let a4 = _mm256_set1_ps(-1.453_152);
    let a3 = _mm256_set1_ps(1.421_413_7);
    let a2 = _mm256_set1_ps(-0.284_496_74);
    let a1 = _mm256_set1_ps(0.254_829_6);
    let mut i = 0usize;
    while i + 8 <= src.len() {
        let x = _mm256_loadu_ps(src.as_ptr().add(i));
        let sign = _mm256_and_ps(x, sign_mask);
        let ax = _mm256_and_ps(x, abs_mask);
        let t = _mm256_div_ps(one, _mm256_fmadd_ps(p_c, ax, one));
        let poly = _mm256_fmadd_ps(a5, t, a4);
        let poly = _mm256_fmadd_ps(poly, t, a3);
        let poly = _mm256_fmadd_ps(poly, t, a2);
        let poly = _mm256_fmadd_ps(poly, t, a1);
        let neg_ax2 = _mm256_xor_ps(_mm256_mul_ps(ax, ax), sign_mask);
        let e = exp_neg_avx2(neg_ax2);
        let y = _mm256_fnmadd_ps(_mm256_mul_ps(poly, t), e, one);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_or_ps(y, sign));
        i += 8;
    }
    while i < src.len() {
        dst[i] = erf_f32_scalar(src[i]);
        i += 1;
    }
}

/// In-place exact `gelu(approximate='none')`.
pub fn gelu_erf_f32_simd(x: &mut [f32]) {
    const INV_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    for v in x.iter_mut() {
        *v = 0.5 * *v * (1.0 + erf_f32_scalar(*v * INV_SQRT_2));
    }
}

// -- GGML Q6_K (210 bytes / 256 elems) decode and GEMV --

/// Decodes a single GGML Q6_K row: `ql[128] + qh[64] + scales[16] i8 + d f16`.
pub fn dequant_q6_k_row_simd(row_bytes: &[u8], dst: &mut [f32]) {
    assert!(dst.len() % 256 == 0, "Q6_K cols must be multiple of 256, got {}", dst.len());
    let n_blocks = dst.len() / 256;
    let need = n_blocks.checked_mul(210).expect("Q6_K byte len overflow");
    assert!(
        row_bytes.len() == need,
        "Q6_K row_bytes len {} != expected {need}",
        row_bytes.len()
    );
    for b in 0..n_blocks {
        let blk = &row_bytes[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let y = &mut dst[b * 256..(b + 1) * 256];
        for n in 0..2 {
            let ql_s = &ql[n * 64..(n + 1) * 64];
            let qh_s = &qh[n * 32..(n + 1) * 32];
            let sc_s = &sc[n * 8..(n + 1) * 8];
            let y_s = &mut y[n * 128..(n + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql_s[l] & 0x0F) | ((qh_s[l] & 0x03) << 4)) as i8 - 32;
                let q2 = ((ql_s[l + 32] & 0x0F) | (((qh_s[l] >> 2) & 0x03) << 4)) as i8 - 32;
                let q3 = ((ql_s[l] >> 4) | (((qh_s[l] >> 4) & 0x03) << 4)) as i8 - 32;
                let q4 = ((ql_s[l + 32] >> 4) | (((qh_s[l] >> 6) & 0x03) << 4)) as i8 - 32;
                y_s[l] = d * (sc_s[is] as i8) as f32 * q1 as f32;
                y_s[l + 32] = d * (sc_s[is + 2] as i8) as f32 * q2 as f32;
                y_s[l + 64] = d * (sc_s[is + 4] as i8) as f32 * q3 as f32;
                y_s[l + 96] = d * (sc_s[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

/// Single-row GGML Q6_K dot product, also the ordered reference for a full head.
pub fn dot_q6_k_f32_simd(row_bytes: &[u8], x: &[f32]) -> f32 {
    let cols = x.len();
    assert!(cols % 256 == 0, "Q6_K cols must be multiple of 256, got {cols}");
    let n_blocks = cols / 256;
    let need = n_blocks.checked_mul(210).expect("Q6_K byte len overflow");
    assert!(
        row_bytes.len() == need,
        "Q6_K row_bytes len {} != expected {need}",
        row_bytes.len()
    );
    let mut total = 0.0f32;
    for b in 0..n_blocks {
        let blk = &row_bytes[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let xs = &x[b * 256..(b + 1) * 256];
        let mut blk_sum = 0.0f32;
        for n in 0..2 {
            let ql_s = &ql[n * 64..(n + 1) * 64];
            let qh_s = &qh[n * 32..(n + 1) * 32];
            let sc_s = &sc[n * 8..(n + 1) * 8];
            let x_s = &xs[n * 128..(n + 1) * 128];
            for half in 0..2 {
                let s0 = (sc_s[half] as i8) as f32;
                let s1 = (sc_s[half + 2] as i8) as f32;
                let s2 = (sc_s[half + 4] as i8) as f32;
                let s3 = (sc_s[half + 6] as i8) as f32;
                let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let base = half * 16;
                for l in base..base + 16 {
                    let q1 = (((ql_s[l] & 0x0F) | ((qh_s[l] & 0x03) << 4)) as i8 - 32) as f32;
                    let q2 = (((ql_s[l + 32] & 0x0F) | (((qh_s[l] >> 2) & 0x03) << 4)) as i8 - 32) as f32;
                    let q3 = (((ql_s[l] >> 4) | (((qh_s[l] >> 4) & 0x03) << 4)) as i8 - 32) as f32;
                    let q4 = (((ql_s[l + 32] >> 4) | (((qh_s[l] >> 6) & 0x03) << 4)) as i8 - 32) as f32;
                    a0 += q1 * x_s[l];
                    a1 += q2 * x_s[l + 32];
                    a2 += q3 * x_s[l + 64];
                    a3 += q4 * x_s[l + 96];
                }
                blk_sum += a0 * s0 + a1 * s1 + a2 * s2 + a3 * s3;
            }
        }
        total += blk_sum * d;
    }
    total
}

// A Q6_K sub-block has eight independent 16-term dot products. Each AVX
// lane sums one of them in order. Transpose the single activation row
// once, then use it for the entire vocabulary without a weight copy.
#[cfg(target_arch = "x86_64")]
fn q6k_lanes(x: &[f32]) -> Vec<f32> {
    let mut lanes = Vec::with_capacity(x.len());
    for x in x.chunks_exact(128) {
        for i in 0..16 {
            for half in [0, 16] {
                for group in [0, 32, 64, 96] {
                    lanes.push(x[half + group + i]);
                }
            }
        }
    }
    lanes
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q6k_lanes(w: &[u8], lanes: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    debug_assert_eq!(w.len(), lanes.len() / 256 * 210);
    let low = _mm256_set1_epi8(15);
    let high = _mm256_set1_epi8(48);
    let bias = _mm256_set1_epi8(32);
    let mut sum = 0.0;
    for (block, x) in w.chunks_exact(210).zip(lanes.chunks_exact(256)) {
        let mut group_sum = 0.0;
        for n in 0..2 {
            let p = block.as_ptr().add(n * 64);
            let a = _mm256_loadu_si256(p.cast());
            let b = _mm256_loadu_si256(p.add(32).cast());
            let h = _mm256_loadu_si256(block.as_ptr().add(128 + n * 32).cast());
            let join = |lo, hi| _mm256_sub_epi8(_mm256_or_si256(
                _mm256_and_si256(lo, low), _mm256_and_si256(hi, high)), bias);
            let q0 = join(a, _mm256_slli_epi16::<4>(h));
            let q1 = join(b, _mm256_slli_epi16::<2>(h));
            let q2 = join(_mm256_srli_epi16::<4>(a), h);
            let q3 = join(_mm256_srli_epi16::<4>(b), _mm256_srli_epi16::<2>(h));
            let ab = [_mm256_unpacklo_epi8(q0,q1), _mm256_unpackhi_epi8(q0,q1)];
            let cd = [_mm256_unpacklo_epi8(q2,q3), _mm256_unpackhi_epi8(q2,q3)];
            let mut acc = _mm256_setzero_ps();
            let mut src = x.as_ptr().add(n * 128);
            for j in 0..2 {
                for z in [_mm256_unpacklo_epi16(ab[j], cd[j]), _mm256_unpackhi_epi16(ab[j], cd[j])] {
                    let l = _mm256_castsi256_si128(z);
                    let r = _mm256_extracti128_si256::<1>(z);
                    for two in [_mm_unpacklo_epi32(l,r), _mm_unpackhi_epi32(l,r)] {
                        for pack in [two, _mm_srli_si128::<8>(two)] {
                            let q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(pack));
                            acc = _mm256_add_ps(acc, _mm256_mul_ps(q, _mm256_loadu_ps(src)));
                            src = src.add(8);
                        }
                    }
                }
            }
            let mut vec = [0.0; 8];
            _mm256_storeu_ps(vec.as_mut_ptr(), acc);
            let sc = &block[192+n*8..200+n*8];
            for half in 0..2 {
                let a = &vec[half*4..];
                let s = &sc[half..];
                group_sum += a[0] * (s[0] as i8 as f32) + a[1] * (s[2] as i8 as f32)
                    + a[2] * (s[4] as i8 as f32) + a[3] * (s[6] as i8 as f32);
            }
        }
        sum += group_sum * f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
    }
    sum
}

/// Parallel GGML Q6_K GEMV (output rows partitioned across `ECoreThreadPool`).
pub fn gemv_q6_k_f32_par(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    pool: Option<&ECoreThreadPool>,
) {
    assert!(cols % 256 == 0, "Q6_K cols must be multiple of 256, got {cols}");
    let row_stride = (cols / 256).checked_mul(210).expect("Q6_K row_stride overflow");
    let w_need = rows.checked_mul(row_stride).expect("Q6_K weight len overflow");
    assert!(w_bytes.len() >= w_need && x.len() >= cols && out.len() >= rows);
    let out_ptr = out.as_mut_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    let lanes = (rows >= 8 && has_avx2_fma()).then(|| q6k_lanes(&x[..cols]));
    let work = |r0: usize, r1: usize| {
        for r in r0..r1 {
            let row = &w_bytes[r * row_stride..(r + 1) * row_stride];
            #[cfg(target_arch = "x86_64")]
            let v = if let Some(ref lanes) = lanes {
                // Both slices contain exactly cols / 256 complete blocks.
                unsafe { dot_q6k_lanes(row, lanes) }
            } else { dot_q6_k_f32_simd(row, &x[..cols]) };
            #[cfg(not(target_arch = "x86_64"))]
            let v = dot_q6_k_f32_simd(row, &x[..cols]);
            unsafe {
                *(out_ptr as *mut f32).add(r) = v;
            }
        }
    };
    if let Some(p) = pool {
        if rows >= 64 && rows * cols >= 65_536 && p.worker_count() > 1 {
            p.parallel_for(rows, 32, work);
            return;
        }
    }
    work(0, rows);
}

// -- Parallel F16 / Q4_0 multi-token GEMM --

pub fn gemv_f16_f32_par(
    w_f16: &[u16],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    pool: Option<&ECoreThreadPool>,
) {
    assert!(w_f16.len() >= rows * cols && x.len() >= cols && out.len() >= rows);
    if let Some(p) = pool {
        if rows >= 32 && rows * cols >= 16_384 && p.worker_count() > 1 {
            let out_ptr = out.as_mut_ptr() as usize;
            p.parallel_for(rows, 16, |r0, r1| {
                let n = r1 - r0;
                let w_slice = &w_f16[r0 * cols..r1 * cols];
                let o_slice = unsafe {
                    std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(r0), n)
                };
                gemv_f16_f32_simd(w_slice, &x[..cols], o_slice, n, cols);
            });
            return;
        }
    }
    gemv_f16_f32_simd(w_f16, x, out, rows, cols);
}

pub fn gemm_f16_f32_par(
    w_f16: &[u16],
    x: &[f32],
    out: &mut [f32],
    seq: usize,
    rows: usize,
    cols: usize,
    pool: Option<&ECoreThreadPool>,
) {
    gemm_half::<true>(w_f16, x, out, seq, rows, cols, pool);
}

// The contiguous activation panel is [blocks, tokens, 32]. Each worker
// owns a disjoint run of complete eight-column output groups.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn gguf_q4_panel_avx2(
    w: &[u8],
    a: &[f32],
    y: *mut f32,
    r0: usize,
    r1: usize,
    rows: usize,
    cols: usize,
    m: usize,
) {
    use std::arch::x86_64::*;
    const P: usize = 4;
    debug_assert!(m <= 64 && m % P == 0 && (r1 - r0) % 8 == 0);
    let stride = cols / 32;
    let zero = _mm256_setzero_ps();
    let kbytes = stride * 18;
    let mask = _mm256_set1_epi32(15);
    let zp = _mm256_set1_epi32(8);
    let mut sums = [zero; 64];
    for r in (r0..r1).step_by(8) {
        sums[..m].fill(zero);
        for k in 0..stride {
            let base = w.as_ptr().add(r * kbytes + k * 18);
            let scales: [u16; 8] =
                std::array::from_fn(|i| std::ptr::read_unaligned(base.add(i * kbytes).cast()));
            let sc = _mm256_cvtph_ps(_mm_loadu_si128(scales.as_ptr().cast()));
            let mut q = [[zero; 2]; 16];
            let packed: [__m128i; 8] =
                std::array::from_fn(|i| _mm_loadu_si128(base.add(i * kbytes + 2).cast()));
            // Transpose the eight 16-byte payloads without a gather.
            for h in 0..2 {
                let pairs: [__m128i; 4] = std::array::from_fn(|i| {
                    if h == 0 {
                        _mm_unpacklo_epi8(packed[i * 2], packed[i * 2 + 1])
                    } else {
                        _mm_unpackhi_epi8(packed[i * 2], packed[i * 2 + 1])
                    }
                });
                for j in 0..2 {
                    let quad: [__m128i; 2] = std::array::from_fn(|i| {
                        if j == 0 {
                            _mm_unpacklo_epi16(pairs[i * 2], pairs[i * 2 + 1])
                        } else {
                            _mm_unpackhi_epi16(pairs[i * 2], pairs[i * 2 + 1])
                        }
                    });
                    for (l, u) in [
                        _mm_unpacklo_epi32(quad[0], quad[1]),
                        _mm_unpackhi_epi32(quad[0], quad[1]),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        for (r, bytes) in [u, _mm_srli_si128::<8>(u)].into_iter().enumerate() {
                            let t = _mm256_cvtepu8_epi32(bytes);
                            q[h * 8 + j * 4 + l * 2 + r] = [
                                _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(t, mask), zp)),
                                _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(t, 4), zp)),
                            ];
                        }
                    }
                }
            }
            // Retain the scalar reference pair and block reduction order.
            for t in (0..m).step_by(P) {
                let mut b = [zero; P];
                let p = a.as_ptr().add((k * m + t) * 32);
                for j in 0..16 {
                    let [lo, hi] = q[j];
                    for z in 0..P {
                        let u = _mm256_mul_ps(lo, _mm256_set1_ps(*p.add(z * 32 + j)));
                        let v = _mm256_mul_ps(hi, _mm256_set1_ps(*p.add(z * 32 + j + 16)));
                        b[z] = _mm256_add_ps(b[z], _mm256_add_ps(u, v));
                    }
                }
                for z in 0..P {
                    sums[t + z] = _mm256_add_ps(sums[t + z], _mm256_mul_ps(b[z], sc));
                }
            }
        }
        for i in 0..m {
            _mm256_storeu_ps(y.add(i * rows + r), sums[i]);
        }
    }
}

pub fn gemm_q4_0_f32_par(
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    seq: usize,
    rows: usize,
    cols: usize,
    pool: Option<&ECoreThreadPool>,
) {
    assert!(cols % 32 == 0, "Q4_0 cols must be multiple of 32");
    let blocks_per_row = cols / 32;
    let row_stride = blocks_per_row.checked_mul(18).expect("Q4_0 row_stride overflow");
    let w_need = rows.checked_mul(row_stride).expect("Q4_0 weight len overflow");
    let x_need = seq.checked_mul(cols).expect("Q4_0 x len overflow");
    let o_need = seq.checked_mul(rows).expect("Q4_0 out len overflow");
    assert!(w_bytes.len() >= w_need && x.len() >= x_need && out.len() >= o_need);
    if seq == 0 || rows == 0 {
        return;
    }
    if seq == 1 {
        gemv_q4_0_f32_par(w_bytes, &x[..cols], &mut out[..rows], rows, cols, pool);
        return;
    }
    let out_ptr = out.as_mut_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    let panel = (has_avx2_fma_f16c() && (4..=64).contains(&seq) && rows >= 8 && cols > 0).then(|| {
        let m = seq / 4 * 4;
        let mut packed = vec![0.0; m * cols];
        for (k, block) in packed.chunks_exact_mut(m * 32).enumerate() {
            for (t, dst) in block.chunks_exact_mut(32).enumerate() {
                let src = t * cols + k * 32;
                dst.copy_from_slice(&x[src..src + 32]);
            }
        }
        packed
    });
    let work = |r0: usize, r1: usize| {
        let mut t = 0usize;
        let mut first = r0;
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() && r1 - r0 >= 8 && seq >= 4 {
            first += (r1 - r0) / 8 * 8;
            // Retain the GEMV reduction on the last one to three tokens.
            unsafe {
                if let Some(packed) = &panel {
                    gguf_q4_panel_avx2(w_bytes, packed, out_ptr as *mut f32,
                        r0, first, rows, cols, seq / 4 * 4);
                } else {
                    q4_columns_avx2::<true>(
                        x, w_bytes, &[], None, None, out_ptr as *mut f32, seq / 4 * 4,
                        cols, rows, 32, r0, first,
                    );
                }
            }
        }
        while t + 4 <= seq {
            let x0 = &x[t * cols..(t + 1) * cols];
            let x1 = &x[(t + 1) * cols..(t + 2) * cols];
            let x2 = &x[(t + 2) * cols..(t + 3) * cols];
            let x3 = &x[(t + 3) * cols..(t + 4) * cols];
            for r in first..r1 {
                let row = &w_bytes[r * row_stride..(r + 1) * row_stride];
                let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for b in 0..blocks_per_row {
                    let blk = &row[b * 18..(b + 1) * 18];
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let o = b * 32;
                    let (mut b0, mut b1, mut b2, mut b3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for i in 0..16 {
                        let byte = blk[2 + i];
                        let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                        let q1 = ((byte >> 4) as i32 - 8) as f32;
                        b0 += q0 * x0[o + i] + q1 * x0[o + i + 16];
                        b1 += q0 * x1[o + i] + q1 * x1[o + i + 16];
                        b2 += q0 * x2[o + i] + q1 * x2[o + i + 16];
                        b3 += q0 * x3[o + i] + q1 * x3[o + i + 16];
                    }
                    s0 += b0 * d;
                    s1 += b1 * d;
                    s2 += b2 * d;
                    s3 += b3 * d;
                }
                unsafe {
                    let base = out_ptr as *mut f32;
                    *base.add(t * rows + r) = s0;
                    *base.add((t + 1) * rows + r) = s1;
                    *base.add((t + 2) * rows + r) = s2;
                    *base.add((t + 3) * rows + r) = s3;
                }
            }
            t += 4;
        }
        #[cfg(target_arch = "x86_64")]
        if t < seq && has_avx2_fma() {
            // SAFETY: r0..r1 is disjoint for workers and the checked slice
            // lengths cover all M remaining inputs and row-major outputs.
            let tail = match seq - t {
                1 => gemv_q4_0_rows_avx2::<1>,
                2 => gemv_q4_0_rows_avx2::<2>,
                3 => gemv_q4_0_rows_avx2::<3>,
                _ => unreachable!(),
            };
            unsafe {
                tail(
                    w_bytes.as_ptr().add(r0 * row_stride),
                    x.as_ptr().add(t * cols),
                    (out_ptr as *mut f32).add(t * rows + r0),
                    r1 - r0, rows, blocks_per_row, row_stride,
                );
            }
            return;
        }
        while t < seq {
            let xt = &x[t * cols..(t + 1) * cols];
            for r in r0..r1 {
                let row = &w_bytes[r * row_stride..(r + 1) * row_stride];
                let mut o = 0.0f32;
                gemv_q4_0_f32_simd(row, xt, std::slice::from_mut(&mut o), 1, cols);
                unsafe {
                    *(out_ptr as *mut f32).add(t * rows + r) = o;
                }
            }
            t += 1;
        }
    };
    if let Some(p) = pool {
        if rows >= 64 && seq * rows * cols >= 65_536 && p.worker_count() > 1 {
            p.parallel_for(rows, 32, work);
            return;
        }
    }
    work(0, rows);
}

// -- Generic ONNX AVX2 GEMM / MatMulInteger / MatMulNBits (shared with onnx_simd) --

// Convolution lowers weights and im2col to contiguous [M,K] and [K,N].
// Keep the same K order, alpha placement, zero skip and non-fused fringe
// as axpy_f32_simd, with four output rows resident in registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn conv_rows_avx2(
    a: &[f32], b: &[f32], dst: *mut f32, k: usize, n: usize, alpha: f32,
) {
    use std::arch::x86_64::*;
    let mut j = 0;
    while j + 16 <= n {
        let mut acc = [[_mm256_setzero_ps(); 2]; 4];
        for p in 0..k {
            let w = b.as_ptr().add(p * n + j);
            let lo = _mm256_loadu_ps(w);
            let hi = _mm256_loadu_ps(w.add(8));
            for r in 0..4 {
                let x = *a.as_ptr().add(r * k + p) * alpha;
                let v = _mm256_set1_ps(x);
                acc[r][0] = _mm256_fmadd_ps(v, lo, acc[r][0]);
                acc[r][1] = _mm256_fmadd_ps(v, hi, acc[r][1]);
            }
        }
        for r in 0..4 {
            let out = dst.add(r * n + j);
            _mm256_storeu_ps(out, acc[r][0]);
            _mm256_storeu_ps(out.add(8), acc[r][1]);
        }
        j += 16;
    }
    if j != n {
        for r in 0..4 {
            let out = std::slice::from_raw_parts_mut(dst.add(r * n + j), n - j);
            out.fill(0.0);
            for p in 0..k {
                let x = a[r * k + p] * alpha;
                if x != 0.0 {
                    axpy_f32_avx2(x, b.as_ptr().add(p * n + j), out.as_mut_ptr(), n - j);
                }
            }
        }
    }
}

/// Channels-first projection with the reference speaker encoder's
/// bias-first accumulation and separate rounded FP32 multiply and add.
pub(crate) fn project_channels(
    x: &[f32], weights: &[f32], bias: Option<&[f32]>, samples: usize, pool: &ECoreThreadPool,
) -> Vec<f32> {
    assert!(samples > 0 && !x.is_empty() && x.len() % samples == 0);
    let k = x.len() / samples;
    assert_eq!(weights.len() % k, 0);
    let m = weights.len() / k;
    assert!(bias.is_none_or(|v| v.len() == m));
    let mut out = vec![0.0; m.checked_mul(samples).expect("speaker output size")];
    #[cfg(target_arch = "x86_64")]
    if m >= 4 && samples >= 16 && has_avx2_fma() {
        let product = panels::Product { a: weights, b: x, m, k, n: samples };
        // SAFETY: the input, coefficients and bias have complete rows,
        // and the output has exactly m * samples elements.
        unsafe { product.run::<false>(&mut out, Some(pool), bias); }
        return out;
    }
    pool.for_chunks_mut(&mut out, samples, |start, dst| {
        for (i, row) in dst.chunks_exact_mut(samples).enumerate() {
            let r = start / samples + i;
            row.fill(bias.map_or(0.0, |b| b[r]));
            for (&w, source) in weights[r * k..(r + 1) * k].iter().zip(x.chunks_exact(samples)) {
                for (v, &s) in row.iter_mut().zip(source) { *v += s * w; }
            }
        }
    });
    out
}

/// C[M,N] = alpha * op(A)[M,K] @ op(B)[K,N].
pub fn gemm_f32_f32_par(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
    pool: Option<&ECoreThreadPool>,
) {
    let mn = m.checked_mul(n).expect("gemm_f32 out size overflow");
    let mk = m.checked_mul(k).expect("gemm_f32 A size overflow");
    let kn = k.checked_mul(n).expect("gemm_f32 B size overflow");
    assert!(
        a.len() >= mk,
        "gemm_f32 A buffer too short: {} < {mk}",
        a.len()
    );
    assert!(
        b.len() >= kn,
        "gemm_f32 B buffer too short: {} < {kn}",
        b.len()
    );
    assert!(
        c.len() >= mn,
        "gemm_f32 C buffer too short: {} < {mn}",
        c.len()
    );
    if m == 0 || n == 0 {
        return;
    }
    let a = &a[..mk];
    let b = &b[..kn];
    let c = &mut c[..mn];
    if k == 0 {
        c.fill(0.0);
        return;
    }
    let c_ptr = c.as_mut_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    if !trans_a && !trans_b && alpha == 1.0 && m >= 4 && n >= 16 && k >= 8 && has_avx2_fma() {
        // SAFETY: all matrix extents are checked above. Column strips own disjoint outputs.
        unsafe { panels::Product { a, b, m, k, n }.run::<true>(c, pool, None); }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if !trans_a && trans_b && k >= 16 && has_avx2_fma() {
        // SAFETY: checked row-major A, transposed B and disjoint output tiles.
        unsafe { panels::Product { a, b, m, k, n }.transposed(c, alpha, pool); }
        return;
    }
    let work = |i0: usize, i1: usize| {
        let mut first = i0;
        #[cfg(target_arch = "x86_64")]
        if !trans_a && !trans_b && n >= 16 && has_avx2_fma() {
            while first + 4 <= i1 {
                // Both buffers have been checked above. Each chunk owns full rows.
                unsafe {
                    conv_rows_avx2(&a[first * k..], b, (c_ptr as *mut f32).add(first * n), k, n, alpha);
                }
                first += 4;
            }
        }
        for i in first..i1 {
            let out_row = unsafe { std::slice::from_raw_parts_mut((c_ptr as *mut f32).add(i * n), n) };
            if !trans_a && !trans_b {
                out_row.fill(0.0);
                let a_row = &a[i * k..(i + 1) * k];
                for p in 0..k {
                    let av = a_row[p] * alpha;
                    if av == 0.0 {
                        continue;
                    }
                    let b_row = &b[p * n..(p + 1) * n];
                    axpy_f32_simd(av, b_row, out_row);
                }
            } else if !trans_a && trans_b {
                let a_row = &a[i * k..(i + 1) * k];
                for j in 0..n {
                    let b_row = &b[j * k..(j + 1) * k];
                    out_row[j] = dot_f32_simd(a_row, b_row) * alpha;
                }
            } else if trans_a && !trans_b {
                out_row.fill(0.0);
                for p in 0..k {
                    let av = a[p * m + i] * alpha;
                    if av == 0.0 {
                        continue;
                    }
                    let b_row = &b[p * n..(p + 1) * n];
                    axpy_f32_simd(av, b_row, out_row);
                }
            } else {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for p in 0..k {
                        sum += a[p * m + i] * b[j * k + p];
                    }
                    out_row[j] = sum * alpha;
                }
            }
        }
    };
    if let Some(p) = pool {
        if m >= 16 && m.saturating_mul(k).saturating_mul(n) >= 65_536 && p.worker_count() > 1 {
            p.parallel_for(m, 8, work);
            return;
        }
    }
    work(0, m);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_i8_row_avx2(ap: i32, b_row: &[i8], o_row: &mut [i32], n: usize) {
    use std::arch::x86_64::*;
    let vap = _mm256_set1_epi32(ap);
    let mut j = 0usize;
    while j + 8 <= n {
        let vb = _mm256_cvtepi8_epi32(_mm_loadl_epi64(b_row.as_ptr().add(j) as *const __m128i));
        let vo = _mm256_loadu_si256(o_row.as_ptr().add(j) as *const __m256i);
        let res = _mm256_add_epi32(vo, _mm256_mullo_epi32(vap, vb));
        _mm256_storeu_si256(o_row.as_mut_ptr().add(j) as *mut __m256i, res);
        j += 8;
    }
    while j < n {
        o_row[j] = o_row[j].wrapping_add(ap.wrapping_mul(b_row[j] as i32));
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_u8_row_avx2(ap: i32, b_row: &[u8], o_row: &mut [i32], n: usize) {
    use std::arch::x86_64::*;
    let vap = _mm256_set1_epi32(ap);
    let mut j = 0usize;
    while j + 8 <= n {
        let vb = _mm256_cvtepu8_epi32(_mm_loadl_epi64(b_row.as_ptr().add(j) as *const __m128i));
        let vo = _mm256_loadu_si256(o_row.as_ptr().add(j) as *const __m256i);
        let res = _mm256_add_epi32(vo, _mm256_mullo_epi32(vap, vb));
        _mm256_storeu_si256(o_row.as_mut_ptr().add(j) as *mut __m256i, res);
        j += 8;
    }
    while j < n {
        o_row[j] = o_row[j].wrapping_add(ap.wrapping_mul(b_row[j] as i32));
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scale_f64_pair_avx2(re: &mut [f64], im: &mut [f64], inv: f64, n: usize) {
    use std::arch::x86_64::*;
    let vinv = _mm256_set1_pd(inv);
    let mut i = 0usize;
    while i + 4 <= n {
        _mm256_storeu_pd(re.as_mut_ptr().add(i), _mm256_mul_pd(_mm256_loadu_pd(re.as_ptr().add(i)), vinv));
        _mm256_storeu_pd(im.as_mut_ptr().add(i), _mm256_mul_pd(_mm256_loadu_pd(im.as_ptr().add(i)), vinv));
        i += 4;
    }
    while i < n {
        re[i] *= inv;
        im[i] *= inv;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn preconvert_u8_to_i16_avx2(a: &[u8], az: i16, dst: &mut [i16]) {
    use std::arch::x86_64::*;
    let za = _mm256_set1_epi16(az);
    let mut i = 0usize;
    while i + 16 <= a.len() {
        let v = _mm256_cvtepu8_epi16(_mm_loadu_si128(a.as_ptr().add(i).cast()));
        _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), _mm256_sub_epi16(v, za));
        i += 16;
    }
    while i < a.len() {
        dst[i] = a[i] as i16 - az;
        i += 1;
    }
}

// Pack consecutive K pairs as signed words. Pre-converted `a_i16` (`a - az`) lets the
// 6x16 inner loop broadcast each K-pair with a single `vpbroadcastd` into 12 YMM accumulators.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn int8_panel<const SIGNED: bool>(
    a_i16: &[i16], b: &[u8], bz: Option<&[i32]>, scalar: i32,
    out: *mut i32, m: usize, k: usize, n: usize, j: usize,
) {
    use std::arch::x86_64::*;
    let mut packed = [[_mm256_setzero_si256(); 2]; 128];
    let mut z = [scalar as i16; 16];
    if let Some(zp) = bz {
        for l in 0..16 {
            z[l] = zp[j + l] as i16;
        }
    }
    let zeros = _mm256_loadu_si256(z.as_ptr().cast());
    let lo = _mm256_unpacklo_epi16(zeros, zeros);
    let hi = _mm256_unpackhi_epi16(zeros, zeros);
    let zb = [
        _mm256_permute2x128_si256(lo, hi, 0x20),
        _mm256_permute2x128_si256(lo, hi, 0x31),
    ];
    for base in (0..k).step_by(256) {
        let len = (k - base).min(256);
        let pairs = len / 2;
        for (p, slot) in packed[..pairs].iter_mut().enumerate() {
            let ptr = b.as_ptr().add((base + 2 * p) * n + j);
            let x = _mm_loadu_si128(ptr.cast());
            let y = _mm_loadu_si128(ptr.add(n).cast());
            let words = [_mm_unpacklo_epi8(x, y), _mm_unpackhi_epi8(x, y)];
            for l in 0..2 {
                let v = if SIGNED {
                    _mm256_cvtepi8_epi16(words[l])
                } else {
                    _mm256_cvtepu8_epi16(words[l])
                };
                slot[l] = _mm256_sub_epi16(v, zb[l]);
            }
        }
        let mut i = 0usize;
        while i + 6 <= m {
            let mut acc00 = _mm256_setzero_si256();
            let mut acc01 = _mm256_setzero_si256();
            let mut acc10 = _mm256_setzero_si256();
            let mut acc11 = _mm256_setzero_si256();
            let mut acc20 = _mm256_setzero_si256();
            let mut acc21 = _mm256_setzero_si256();
            let mut acc30 = _mm256_setzero_si256();
            let mut acc31 = _mm256_setzero_si256();
            let mut acc40 = _mm256_setzero_si256();
            let mut acc41 = _mm256_setzero_si256();
            let mut acc50 = _mm256_setzero_si256();
            let mut acc51 = _mm256_setzero_si256();
            let a0 = a_i16.as_ptr().add(i * k + base);
            let a1 = a0.add(k);
            let a2 = a1.add(k);
            let a3 = a2.add(k);
            let a4 = a3.add(k);
            let a5 = a4.add(k);
            for (p, weights) in packed[..pairs].iter().enumerate() {
                let off = p * 2;
                let w0 = weights[0];
                let w1 = weights[1];
                let x0 = _mm256_set1_epi32(a0.add(off).cast::<i32>().read_unaligned());
                acc00 = _mm256_add_epi32(acc00, _mm256_madd_epi16(x0, w0));
                acc01 = _mm256_add_epi32(acc01, _mm256_madd_epi16(x0, w1));
                let x1 = _mm256_set1_epi32(a1.add(off).cast::<i32>().read_unaligned());
                acc10 = _mm256_add_epi32(acc10, _mm256_madd_epi16(x1, w0));
                acc11 = _mm256_add_epi32(acc11, _mm256_madd_epi16(x1, w1));
                let x2 = _mm256_set1_epi32(a2.add(off).cast::<i32>().read_unaligned());
                acc20 = _mm256_add_epi32(acc20, _mm256_madd_epi16(x2, w0));
                acc21 = _mm256_add_epi32(acc21, _mm256_madd_epi16(x2, w1));
                let x3 = _mm256_set1_epi32(a3.add(off).cast::<i32>().read_unaligned());
                acc30 = _mm256_add_epi32(acc30, _mm256_madd_epi16(x3, w0));
                acc31 = _mm256_add_epi32(acc31, _mm256_madd_epi16(x3, w1));
                let x4 = _mm256_set1_epi32(a4.add(off).cast::<i32>().read_unaligned());
                acc40 = _mm256_add_epi32(acc40, _mm256_madd_epi16(x4, w0));
                acc41 = _mm256_add_epi32(acc41, _mm256_madd_epi16(x4, w1));
                let x5 = _mm256_set1_epi32(a5.add(off).cast::<i32>().read_unaligned());
                acc50 = _mm256_add_epi32(acc50, _mm256_madd_epi16(x5, w0));
                acc51 = _mm256_add_epi32(acc51, _mm256_madd_epi16(x5, w1));
            }
            let accs = [
                [acc00, acc01],
                [acc10, acc11],
                [acc20, acc21],
                [acc30, acc31],
                [acc40, acc41],
                [acc50, acc51],
            ];
            for r in 0..6 {
                let dst = out.add((i + r) * n + j);
                for l in 0..2 {
                    let ptr = dst.add(l * 8).cast();
                    let mut v = accs[r][l];
                    if base != 0 {
                        v = _mm256_add_epi32(v, _mm256_loadu_si256(ptr));
                    }
                    _mm256_storeu_si256(ptr, v);
                }
                if len % 2 != 0 {
                    let x = a_i16[(i + r) * k + k - 1] as i32;
                    for l in 0..16 {
                        let byte = b[(k - 1) * n + j + l];
                        let w = if SIGNED { byte as i8 as i32 } else { byte as i32 };
                        *dst.add(l) = (*dst.add(l)).wrapping_add(x * (w - z[l] as i32));
                    }
                }
            }
            i += 6;
        }
        while i < m {
            let rows = (m - i).min(4);
            let mut acc = [[_mm256_setzero_si256(); 2]; 4];
            for (p, weights) in packed[..pairs].iter().enumerate() {
                let off = p * 2;
                for r in 0..rows {
                    let ptr = a_i16.as_ptr().add((i + r) * k + base + off);
                    let x = _mm256_set1_epi32(ptr.cast::<i32>().read_unaligned());
                    acc[r][0] = _mm256_add_epi32(acc[r][0], _mm256_madd_epi16(x, weights[0]));
                    acc[r][1] = _mm256_add_epi32(acc[r][1], _mm256_madd_epi16(x, weights[1]));
                }
            }
            for r in 0..rows {
                let dst = out.add((i + r) * n + j);
                for l in 0..2 {
                    let ptr = dst.add(l * 8).cast();
                    let mut v = acc[r][l];
                    if base != 0 {
                        v = _mm256_add_epi32(v, _mm256_loadu_si256(ptr));
                    }
                    _mm256_storeu_si256(ptr, v);
                }
                if len % 2 != 0 {
                    let x = a_i16[(i + r) * k + k - 1] as i32;
                    for l in 0..16 {
                        let byte = b[(k - 1) * n + j + l];
                        let w = if SIGNED { byte as i8 as i32 } else { byte as i32 };
                        *dst.add(l) = (*dst.add(l)).wrapping_add(x * (w - z[l] as i32));
                    }
                }
            }
            i += rows;
        }
    }
}

#[cfg(target_arch = "x86_64")]
thread_local! {
    static A_I16_SCRATCH: std::cell::RefCell<Vec<i16>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn gemm_bytes<const SIGNED: bool>(
    a: &[u8], b: &[u8], az: i32, bz: Option<&[i32]>, scalar: i32,
    out: &mut [i32], m: usize, k: usize, n: usize, pool: Option<&ECoreThreadPool>,
) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out[..m * n].fill(0);
        return;
    }
    let ptr = out.as_mut_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    let packed = m >= 4 && n >= 16 && has_avx2_fma() && (0..=255).contains(&az) && {
        let range = if SIGNED { -128..=127 } else { 0..=255 };
        bz.map_or_else(|| range.contains(&scalar), |z| z[..n].iter().all(|v| range.contains(v)))
    };
    #[cfg(target_arch = "x86_64")]
    let mut a_i16_buf: Vec<i16> = if packed {
        let mut v = A_I16_SCRATCH.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        let need = m * k;
        if v.len() < need {
            v.resize(need, 0);
        }
        unsafe {
            preconvert_u8_to_i16_avx2(&a[..need], az as i16, &mut v[..need]);
        }
        v
    } else {
        Vec::new()
    };
    #[cfg(target_arch = "x86_64")]
    let a_i16_slice: &[i16] = &a_i16_buf[..if packed { m * k } else { 0 }];
    let work = |i0: usize, i1: usize, j0: usize, j1: usize| {
        let mut j = j0;
        #[cfg(target_arch = "x86_64")]
        if packed {
            while j + 16 <= j1 {
                // Disjoint rectangles, each with 16 complete output columns.
                unsafe {
                    int8_panel::<SIGNED>(
                        &a_i16_slice[i0 * k..i1 * k], b, bz, scalar, (ptr as *mut i32).add(i0 * n),
                        i1 - i0, k, n, j,
                    );
                }
                j += 16;
            }
        }
        if j == j1 {
            return;
        }
        // Matrix-vector cases, column fringes and scalar reference.
        let width = j1 - j;
        for i in i0..i1 {
            let dst = unsafe { std::slice::from_raw_parts_mut((ptr as *mut i32).add(i * n + j), width) };
            dst.fill(0);
            let mut sum = 0i32;
            for p in 0..k {
                let x = (a[i * k + p] as i32).wrapping_sub(az);
                if x == 0 {
                    continue;
                }
                sum = sum.wrapping_add(x);
                let w = &b[p * n + j..p * n + j1];
                #[cfg(target_arch = "x86_64")]
                if has_avx2_fma() && width >= 8 {
                    unsafe {
                        if SIGNED {
                            axpy_i8_row_avx2(x, bytemuck::cast_slice(w), dst, width);
                        } else {
                            axpy_u8_row_avx2(x, w, dst, width);
                        }
                    }
                    continue;
                }
                for l in 0..width {
                    let y = if SIGNED { w[l] as i8 as i32 } else { w[l] as i32 };
                    dst[l] = dst[l].wrapping_add(x.wrapping_mul(y));
                }
            }
            for l in 0..width {
                dst[l] = dst[l].wrapping_sub(sum.wrapping_mul(bz.map_or(scalar, |z| z[j + l])));
            }
        }
    };
    let ran_par = if let Some(pool) = pool {
        if m.saturating_mul(k).saturating_mul(n) >= 65_536 {
            if n >= 32 {
                pool.parallel_for(n, 16, |j0, j1| work(0, m, j0, j1));
                true
            } else if m >= 16 {
                pool.parallel_for(m, 8, |i0, i1| work(i0, i1, 0, n));
                true
            } else {
                false
            }
        } else {
            false
        }
    } else {
        false
    };
    if !ran_par {
        work(0, m, 0, n);
    }
    #[cfg(target_arch = "x86_64")]
    if packed && !a_i16_buf.is_empty() {
        a_i16_buf.clear();
        A_I16_SCRATCH.with(|cell| {
            let mut slot = cell.borrow_mut();
            if a_i16_buf.capacity() > slot.capacity() {
                *slot = a_i16_buf;
            }
        });
    }
}

/// ONNX MatMulInteger with signed weights.
pub fn gemm_u8_i8_par(
    a: &[u8],
    b: &[i8],
    a_zp: i32,
    b_zp_per_col: Option<&[i32]>,
    b_zp_scalar: i32,
    out: &mut [i32],
    m: usize,
    k: usize,
    n: usize,
    pool: Option<&ECoreThreadPool>,
) {
    let mn = m.checked_mul(n).expect("gemm_u8_i8 out size overflow");
    let mk = m.checked_mul(k).expect("gemm_u8_i8 A size overflow");
    let kn = k.checked_mul(n).expect("gemm_u8_i8 B size overflow");
    assert!(
        a.len() >= mk,
        "gemm_u8_i8 A buffer too short: {} < {mk}",
        a.len()
    );
    assert!(
        b.len() >= kn,
        "gemm_u8_i8 B buffer too short: {} < {kn}",
        b.len()
    );
    assert!(
        out.len() >= mn,
        "gemm_u8_i8 out buffer too short: {} < {mn}",
        out.len()
    );
    if let Some(zv) = b_zp_per_col {
        assert!(
            zv.len() >= n,
            "gemm_u8_i8 b_zp_per_col too short: {} < {n}",
            zv.len()
        );
    }
    gemm_bytes::<true>(a, bytemuck::cast_slice(b), a_zp, b_zp_per_col, b_zp_scalar, out, m, k, n, pool);
}

/// ONNX `MatMulInteger(u8[M,K], u8[K,N]) -> i32[M,N]` (SenseVoice UINT8 kernel, E-core row-parallel).
pub fn gemm_u8_u8_par(
    a: &[u8],
    b: &[u8],
    a_zp: i32,
    b_zp_per_col: Option<&[i32]>,
    b_zp_scalar: i32,
    out: &mut [i32],
    m: usize,
    k: usize,
    n: usize,
    pool: Option<&ECoreThreadPool>,
) {
    let mn = m.checked_mul(n).expect("gemm_u8_u8 out size overflow");
    let mk = m.checked_mul(k).expect("gemm_u8_u8 A size overflow");
    let kn = k.checked_mul(n).expect("gemm_u8_u8 B size overflow");
    assert!(
        a.len() >= mk,
        "gemm_u8_u8 A buffer too short: {} < {mk}",
        a.len()
    );
    assert!(
        b.len() >= kn,
        "gemm_u8_u8 B buffer too short: {} < {kn}",
        b.len()
    );
    assert!(
        out.len() >= mn,
        "gemm_u8_u8 out buffer too short: {} < {mn}",
        out.len()
    );
    if let Some(zv) = b_zp_per_col {
        assert!(
            zv.len() >= n,
            "gemm_u8_u8 b_zp_per_col too short: {} < {n}",
            zv.len()
        );
    }
    gemm_bytes::<false>(a, b, a_zp, b_zp_per_col, b_zp_scalar, out, m, k, n, pool);
}

// Eight independent output columns keep the reference pairwise sum in
// exactly the same order. NBits pairs adjacent inputs, GGUF Q4_0 pairs
// opposite halves. Decode each packed byte once for the entire batch.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4_columns_avx2<const GGUF: bool>(
    a: &[f32], b: &[u8], scales: &[f32], zeros: Option<&[u8]>, bias: Option<&[f32]>,
    out: *mut f32, m: usize, k: usize, n: usize, block: usize, j0: usize, j1: usize,
) {
    use std::arch::x86_64::*;
    let blocks = k.div_ceil(block);
    let stride = if GGUF { 18 } else { block.div_ceil(2) };
    // The usual 32/64/128-wide blocks need no heap scratch. Larger blocks
    // use one reusable buffer for the entire column range.
    let pairs = block.min(k).div_ceil(2);
    let zero_pair = [_mm256_setzero_ps(); 2];
    let mut local = [zero_pair; 64];
    let mut large;
    let weights = if pairs <= local.len() {
        &mut local[..pairs]
    } else {
        large = vec![zero_pair; pairs];
        &mut large[..]
    };
    let mask = _mm256_set1_epi32(15);
    for j in (j0..j1).step_by(8) {
        let init = bias.map_or(_mm256_setzero_ps(), |v| _mm256_loadu_ps(v.as_ptr().add(j)));
        for i in 0..m {
            _mm256_storeu_ps(out.add(i * n + j), init);
        }
        for blk in 0..blocks {
            let start = blk * block;
            let len = block.min(k - start);
            let mut scale = [0.0; 8];
            let mut zp = [8i32; 8];
            for l in 0..8 {
                let offset = (j + l) * blocks + blk;
                if GGUF {
                    let pos = offset * stride;
                    scale[l] = f16_to_f32(u16::from_le_bytes([b[pos], b[pos + 1]]));
                } else {
                    scale[l] = scales[offset];
                    if let Some(z) = zeros {
                        let byte = z[(j + l) * blocks.div_ceil(2) + blk / 2];
                        zp[l] = ((byte >> ((blk % 2) * 4)) & 15) as i32;
                    }
                }
            }
            let d = _mm256_loadu_ps(scale.as_ptr());
            let zero = _mm256_loadu_si256(zp.as_ptr().cast());
            let src = (j * blocks + blk) * stride + if GGUF { 2 } else { 0 };
            for p in 0..len.div_ceil(2) {
                let bytes: [u8; 8] = std::array::from_fn(|l| b[src + l * blocks * stride + p]);
                let raw = _mm256_cvtepu8_epi32(_mm_loadl_epi64(bytes.as_ptr().cast()));
                let lo = _mm256_and_si256(raw, mask);
                let hi = _mm256_srli_epi32(raw, 4);
                weights[p] = [
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(lo, zero)),
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(hi, zero)),
                ];
            }
            for i in (0..m).step_by(4) {
                let rows = (m - i).min(4);
                let mut sums = [_mm256_setzero_ps(); 4];
                for (p, pair) in weights[..len / 2].iter().enumerate() {
                    let lo = if GGUF { p } else { 2 * p };
                    let hi = if GGUF { p + 16 } else { 2 * p + 1 };
                    for r in 0..4 {
                        let x = a.as_ptr().add((i + r.min(rows - 1)) * k + start);
                        let u = _mm256_mul_ps(pair[0], _mm256_set1_ps(*x.add(lo)));
                        let v = _mm256_mul_ps(pair[1], _mm256_set1_ps(*x.add(hi)));
                        sums[r] = _mm256_add_ps(sums[r], _mm256_add_ps(u, v));
                    }
                }
                for r in 0..rows {
                    if len % 2 != 0 {
                        let x = _mm256_set1_ps(a[(i + r) * k + start + len - 1]);
                        sums[r] = _mm256_add_ps(sums[r], _mm256_mul_ps(weights[len / 2][0], x));
                    }
                    let dst = out.add((i + r) * n + j);
                    let y = _mm256_add_ps(_mm256_loadu_ps(dst), _mm256_mul_ps(sums[r], d));
                    _mm256_storeu_ps(dst, y);
                }
            }
        }
    }
}

struct Q4MatVecArgs<'a> {
    a: &'a [f32],
    b: &'a [u8],
    scales: &'a [f32],
    zeros: Option<&'a [u8]>,
    bias: Option<&'a [f32]>,
    k: usize,
    block: usize,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4_matvec_avx2(args: &Q4MatVecArgs<'_>, out: *mut f32, j0: usize, j1: usize) {
    use std::arch::x86_64::*;
    let (a, b, scales, zeros, bias, k, block) = (
        args.a,
        args.b,
        args.scales,
        args.zeros,
        args.bias,
        args.k,
        args.block,
    );
    let blocks = k.div_ceil(block);
    let stride = block.div_ceil(2);
    let zp_row = blocks.div_ceil(2);
    let mask = _mm256_set1_epi32(15);
    for j in (j0..j1).step_by(8) {
        let mut acc = bias.map_or(_mm256_setzero_ps(), |v| _mm256_loadu_ps(v.as_ptr().add(j)));
        for blk in 0..blocks {
            let start = blk * block;
            let len = block.min(k - start);
            let mut scale = [0.0f32; 8];
            let mut zp = [8i32; 8];
            for l in 0..8 {
                let offset = (j + l) * blocks + blk;
                scale[l] = scales[offset];
                if let Some(z) = zeros {
                    let byte = z[(j + l) * zp_row + blk / 2];
                    zp[l] = ((byte >> ((blk % 2) * 4)) & 15) as i32;
                }
            }
            let d = _mm256_loadu_ps(scale.as_ptr());
            let zero = _mm256_loadu_si256(zp.as_ptr().cast());
            let src = (j * blocks + blk) * stride;
            let mut bsum = _mm256_setzero_ps();
            let pairs = len / 2;
            let x_base = a.as_ptr().add(start);
            for p in 0..pairs {
                let bytes: [u8; 8] = std::array::from_fn(|l| *b.get_unchecked(src + l * blocks * stride + p));
                let raw = _mm256_cvtepu8_epi32(_mm_loadl_epi64(bytes.as_ptr().cast()));
                let w_lo = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(raw, mask), zero));
                let w_hi = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(raw, 4), zero));
                let u = _mm256_mul_ps(w_lo, _mm256_set1_ps(*x_base.add(2 * p)));
                let v = _mm256_mul_ps(w_hi, _mm256_set1_ps(*x_base.add(2 * p + 1)));
                bsum = _mm256_add_ps(bsum, _mm256_add_ps(u, v));
            }
            if len % 2 != 0 {
                let bytes: [u8; 8] = std::array::from_fn(|l| *b.get_unchecked(src + l * blocks * stride + pairs));
                let raw = _mm256_cvtepu8_epi32(_mm_loadl_epi64(bytes.as_ptr().cast()));
                let w_lo = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(raw, mask), zero));
                bsum = _mm256_add_ps(bsum, _mm256_mul_ps(w_lo, _mm256_set1_ps(*x_base.add(len - 1))));
            }
            acc = _mm256_add_ps(acc, _mm256_mul_ps(bsum, d));
        }
        _mm256_storeu_ps(out.add(j), acc);
    }
}

/// ONNX Runtime MatMulNBits (bits=4).
/// - `a`: `[M, K]` F32
/// - `b`: `[N, n_blocks, blob_size]` U8 (`blob_size = block_size / 2`; low nibble even, high nibble odd)
/// - `scales`: `[N * n_blocks]` F32
/// - `zero_points`: optional packed U8 (low/high nibble per byte, default symmetric zp=8)
/// - `bias`: optional `[N]` F32
/// - `out`: `[M, N]` F32
pub fn gemm_nbits_q4_par(
    a: &[f32],
    b: &[u8],
    scales: &[f32],
    zero_points: Option<&[u8]>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    block_size: usize,
    pool: Option<&ECoreThreadPool>,
) {
    assert!(block_size > 0, "gemm_nbits_q4 block_size must be > 0");
    let mn = m.checked_mul(n).expect("gemm_nbits_q4 out size overflow");
    let mk = m.checked_mul(k).expect("gemm_nbits_q4 A size overflow");
    let n_blocks = k
        .checked_add(block_size - 1)
        .expect("gemm_nbits_q4 n_blocks overflow")
        / block_size;
    let blob_size = block_size
        .checked_add(1)
        .expect("gemm_nbits_q4 blob_size overflow")
        / 2;
    let row_bytes = n_blocks
        .checked_mul(blob_size)
        .expect("gemm_nbits_q4 row_bytes overflow");
    let b_need = n
        .checked_mul(row_bytes)
        .expect("gemm_nbits_q4 B size overflow");
    let s_need = n
        .checked_mul(n_blocks)
        .expect("gemm_nbits_q4 scales size overflow");
    let zp_row_bytes = n_blocks
        .checked_add(1)
        .expect("gemm_nbits_q4 zp_row_bytes overflow")
        / 2;
    assert!(
        a.len() >= mk,
        "gemm_nbits_q4 A buffer too short: {} < {mk}",
        a.len()
    );
    assert!(
        b.len() >= b_need,
        "gemm_nbits_q4 B buffer too short: {} < {b_need}",
        b.len()
    );
    assert!(
        scales.len() >= s_need,
        "gemm_nbits_q4 scales buffer too short: {} < {s_need}",
        scales.len()
    );
    assert!(
        out.len() >= mn,
        "gemm_nbits_q4 out buffer too short: {} < {mn}",
        out.len()
    );
    if let Some(bs) = bias {
        assert!(
            bs.len() >= n,
            "gemm_nbits_q4 bias buffer too short: {} < {n}",
            bs.len()
        );
    }
    if let Some(zp_data) = zero_points {
        let z_need = n
            .checked_mul(zp_row_bytes)
            .expect("gemm_nbits_q4 zero_points size overflow");
        assert!(
            zp_data.len() >= z_need,
            "gemm_nbits_q4 zero_points buffer too short: {} < {z_need}",
            zp_data.len()
        );
    }
    if m == 0 || n == 0 {
        return;
    }
    let a = &a[..mk];
    let b = &b[..b_need];
    let scales = &scales[..s_need];
    let out = &mut out[..mn];
    let out_ptr = out.as_mut_ptr() as usize;

    let work = |j0: usize, j1: usize| {
        let mut first = j0;
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() && j1 - j0 >= 8 {
            if m == 1 {
                first += (j1 - j0) / 8 * 8;
                let args = Q4MatVecArgs {
                    a,
                    b,
                    scales,
                    zeros: zero_points,
                    bias,
                    k,
                    block: block_size,
                };
                unsafe {
                    q4_matvec_avx2(&args, out_ptr as *mut f32, j0, first);
                }
            } else if m >= 4 {
                first += (j1 - j0) / 8 * 8;
                // Validated packed rows and complete, disjoint groups of 8 columns.
                unsafe {
                    q4_columns_avx2::<false>(
                        a, b, scales, zero_points, bias, out_ptr as *mut f32, m, k, n,
                        block_size, j0, first,
                    );
                }
            }
        }
        for j in first..j1 {
            let b_col = &b[j * row_bytes..(j + 1) * row_bytes];
            let s_col = &scales[j * n_blocks..(j + 1) * n_blocks];
            let bias_j = bias.map(|bs| bs[j]).unwrap_or(0.0);
            for i in 0..m {
                let a_row = &a[i * k..(i + 1) * k];
                let mut total = bias_j;
                for blk in 0..n_blocks {
                    let k_start = blk * block_size;
                    let k_end = (k_start + block_size).min(k);
                    let len = k_end - k_start;
                    let scale = s_col[blk];
                    let zp: f32 = if let Some(zp_data) = zero_points {
                        let byte_idx = j * zp_row_bytes + (blk / 2);
                        let bv = zp_data[byte_idx];
                        if blk % 2 == 0 {
                            (bv & 0x0F) as f32
                        } else {
                            (bv >> 4) as f32
                        }
                    } else {
                        8.0
                    };
                    let blob = &b_col[blk * blob_size..(blk + 1) * blob_size];
                    let mut acc = 0.0f32;
                    let pairs = len / 2;
                    for p in 0..pairs {
                        let bv = blob[p];
                        let q0 = (bv & 0x0F) as f32 - zp;
                        let q1 = (bv >> 4) as f32 - zp;
                        acc += q0 * a_row[k_start + 2 * p] + q1 * a_row[k_start + 2 * p + 1];
                    }
                    if len % 2 == 1 {
                        let bv = blob[pairs];
                        acc += ((bv & 0x0F) as f32 - zp) * a_row[k_start + 2 * pairs];
                    }
                    total += acc * scale;
                }
                unsafe {
                    *(out_ptr as *mut f32).add(i * n + j) = total;
                }
            }
        }
    };
    if let Some(p) = pool {
        if n >= 32 && m.saturating_mul(k).saturating_mul(n) >= 65_536 && p.worker_count() > 1 {
            p.parallel_for(n, 16, work);
            return;
        }
    }
    work(0, n);
}

// -- Precomputed Radix-2 FFT + AVX2 complex butterfly --

/// Precomputed bit-reversal and twiddle table `f32` Radix-2 FFT plan (0 trig calls and 0 heap allocations at runtime).
#[derive(Debug, Clone)]
pub struct FftPlanF32 {
    n: usize,
    bit_rev: Vec<u32>,
    tw_fwd_re: Vec<f32>,
    tw_fwd_im: Vec<f32>,
    tw_inv_re: Vec<f32>,
    tw_inv_im: Vec<f32>,
    stage_offsets: Vec<usize>,
    inv_n: f32,
}

impl FftPlanF32 {
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 2, "FFT size must be power of two >= 2");
        let bits = n.trailing_zeros();
        let mut bit_rev = Vec::with_capacity(n);
        for i in 0..n {
            let r = (i as u32).reverse_bits() >> (32 - bits);
            bit_rev.push(r);
        }
        let mut tw_fwd_re = Vec::with_capacity(n);
        let mut tw_fwd_im = Vec::with_capacity(n);
        let mut tw_inv_re = Vec::with_capacity(n);
        let mut tw_inv_im = Vec::with_capacity(n);
        let mut stage_offsets = Vec::new();
        let mut len = 2usize;
        while len <= n {
            stage_offsets.push(tw_fwd_re.len());
            let half = len >> 1;
            let step = 2.0 * (PI_F32 as f64) / (len as f64);
            for k in 0..half {
                let ang = step * (k as f64);
                let c = ang.cos() as f32;
                let s = ang.sin() as f32;
                tw_fwd_re.push(c);
                tw_fwd_im.push(-s);
                tw_inv_re.push(c);
                tw_inv_im.push(s);
            }
            len <<= 1;
        }
        Self {
            n,
            bit_rev,
            tw_fwd_re,
            tw_fwd_im,
            tw_inv_re,
            tw_inv_im,
            stage_offsets,
            inv_n: 1.0 / (n as f32),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    #[inline]
    pub fn forward_inplace(&self, re: &mut [f32], im: &mut [f32]) {
        self.exec_inplace(re, im, false);
    }

    #[inline]
    pub fn inverse_inplace(&self, re: &mut [f32], im: &mut [f32]) {
        self.exec_inplace(re, im, true);
    }

    fn exec_inplace(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = self.n;
        debug_assert_eq!(re.len(), n);
        debug_assert_eq!(im.len(), n);
        for i in 0..n {
            let j = self.bit_rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let (tw_re, tw_im) = if inverse {
            (self.tw_inv_re.as_slice(), self.tw_inv_im.as_slice())
        } else {
            (self.tw_fwd_re.as_slice(), self.tw_fwd_im.as_slice())
        };
        #[cfg(target_arch = "x86_64")]
        let use_avx = has_avx2_fma();
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx = false;

        let mut len = 2usize;
        let mut stage = 0usize;
        while len <= n {
            let half = len >> 1;
            let tw_off = self.stage_offsets[stage];
            let wre = &tw_re[tw_off..tw_off + half];
            let wim = &tw_im[tw_off..tw_off + half];
            let mut i = 0usize;
            if use_avx && half >= 8 {
                unsafe {
                    fft_f32_stage_avx2(re.as_mut_ptr(), im.as_mut_ptr(), wre.as_ptr(), wim.as_ptr(), n, len, half);
                }
            } else {
                while i < n {
                    for k in 0..half {
                        let a = i + k;
                        let b = a + half;
                        let ur = re[a];
                        let ui = im[a];
                        let xr = re[b];
                        let xi = im[b];
                        let cr = wre[k];
                        let ci = wim[k];
                        let vr = xr * cr - xi * ci;
                        let vi = xr * ci + xi * cr;
                        re[a] = ur + vr;
                        im[a] = ui + vi;
                        re[b] = ur - vr;
                        im[b] = ui - vi;
                    }
                    i += len;
                }
            }
            len <<= 1;
            stage += 1;
        }
        if inverse {
            scale_f32_inplace(re, self.inv_n);
            scale_f32_inplace(im, self.inv_n);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fft_f32_stage_avx2(
    re: *mut f32,
    im: *mut f32,
    wre: *const f32,
    wim: *const f32,
    n: usize,
    len: usize,
    half: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i < n {
        let mut k = 0usize;
        while k + 8 <= half {
            let a = i + k;
            let b = a + half;
            let ur = _mm256_loadu_ps(re.add(a));
            let ui = _mm256_loadu_ps(im.add(a));
            let xr = _mm256_loadu_ps(re.add(b));
            let xi = _mm256_loadu_ps(im.add(b));
            let cr = _mm256_loadu_ps(wre.add(k));
            let ci = _mm256_loadu_ps(wim.add(k));
            let vr = _mm256_fmsub_ps(xr, cr, _mm256_mul_ps(xi, ci));
            let vi = _mm256_fmadd_ps(xr, ci, _mm256_mul_ps(xi, cr));
            _mm256_storeu_ps(re.add(a), _mm256_add_ps(ur, vr));
            _mm256_storeu_ps(im.add(a), _mm256_add_ps(ui, vi));
            _mm256_storeu_ps(re.add(b), _mm256_sub_ps(ur, vr));
            _mm256_storeu_ps(im.add(b), _mm256_sub_ps(ui, vi));
            k += 8;
        }
        i += len;
    }
}

/// Convenience in-place FFT (constructs a plan internally; use `FftPlanF32` directly on hot paths).
pub fn fft_radix2_inplace_simd(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let plan = FftPlanF32::new(re.len());
    plan.exec_inplace(re, im, inverse);
}

/// Precomputed bit-reversal and twiddle table `f64` Radix-2 FFT plan (for T7 binaural 2048-pt zero-alloc STFT).
#[derive(Debug, Clone)]
pub struct FftPlanF64 {
    n: usize,
    bit_rev: Vec<u32>,
    tw_fwd_re: Vec<f64>,
    tw_fwd_im: Vec<f64>,
    tw_inv_re: Vec<f64>,
    tw_inv_im: Vec<f64>,
    stage_offsets: Vec<usize>,
    inv_n: f64,
}

impl FftPlanF64 {
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 2, "FFT size must be power of two >= 2");
        let bits = n.trailing_zeros();
        let mut bit_rev = Vec::with_capacity(n);
        for i in 0..n {
            let r = (i as u32).reverse_bits() >> (32 - bits);
            bit_rev.push(r);
        }
        let mut tw_fwd_re = Vec::with_capacity(n);
        let mut tw_fwd_im = Vec::with_capacity(n);
        let mut tw_inv_re = Vec::with_capacity(n);
        let mut tw_inv_im = Vec::with_capacity(n);
        let mut stage_offsets = Vec::new();
        let mut len = 2usize;
        while len <= n {
            stage_offsets.push(tw_fwd_re.len());
            let half = len >> 1;
            let step = 2.0 * PI_F64 / (len as f64);
            for k in 0..half {
                let ang = step * (k as f64);
                let c = ang.cos();
                let s = ang.sin();
                tw_fwd_re.push(c);
                tw_fwd_im.push(-s);
                tw_inv_re.push(c);
                tw_inv_im.push(s);
            }
            len <<= 1;
        }
        Self {
            n,
            bit_rev,
            tw_fwd_re,
            tw_fwd_im,
            tw_inv_re,
            tw_inv_im,
            stage_offsets,
            inv_n: 1.0 / (n as f64),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    #[inline]
    pub fn forward_inplace(&self, re: &mut [f64], im: &mut [f64]) {
        self.exec_inplace(re, im, false);
    }

    #[inline]
    pub fn inverse_inplace(&self, re: &mut [f64], im: &mut [f64]) {
        self.exec_inplace(re, im, true);
    }

    fn exec_inplace(&self, re: &mut [f64], im: &mut [f64], inverse: bool) {
        let n = self.n;
        debug_assert_eq!(re.len(), n);
        debug_assert_eq!(im.len(), n);
        for i in 0..n {
            let j = self.bit_rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let (tw_re, tw_im) = if inverse {
            (self.tw_inv_re.as_slice(), self.tw_inv_im.as_slice())
        } else {
            (self.tw_fwd_re.as_slice(), self.tw_fwd_im.as_slice())
        };
        #[cfg(target_arch = "x86_64")]
        let use_avx = has_avx2_fma();
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx = false;

        let mut len = 2usize;
        let mut stage = 0usize;
        while len <= n {
            let half = len >> 1;
            let tw_off = self.stage_offsets[stage];
            let wre = &tw_re[tw_off..tw_off + half];
            let wim = &tw_im[tw_off..tw_off + half];
            if use_avx && half >= 4 {
                unsafe {
                    fft_f64_stage_avx2(re.as_mut_ptr(), im.as_mut_ptr(), wre.as_ptr(), wim.as_ptr(), n, len, half);
                }
            } else {
                let mut i = 0usize;
                while i < n {
                    for k in 0..half {
                        let a = i + k;
                        let b = a + half;
                        let ur = re[a];
                        let ui = im[a];
                        let xr = re[b];
                        let xi = im[b];
                        let cr = wre[k];
                        let ci = wim[k];
                        let vr = xr * cr - xi * ci;
                        let vi = xr * ci + xi * cr;
                        re[a] = ur + vr;
                        im[a] = ui + vi;
                        re[b] = ur - vr;
                        im[b] = ui - vi;
                    }
                    i += len;
                }
            }
            len <<= 1;
            stage += 1;
        }
        if inverse {
            let inv = self.inv_n;
            #[cfg(target_arch = "x86_64")]
            {
                if use_avx && n >= 4 {
                    unsafe { scale_f64_pair_avx2(re, im, inv, n) };
                    return;
                }
            }
            for i in 0..n {
                re[i] *= inv;
                im[i] *= inv;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fft_f64_stage_avx2(
    re: *mut f64,
    im: *mut f64,
    wre: *const f64,
    wim: *const f64,
    n: usize,
    len: usize,
    half: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i < n {
        let mut k = 0usize;
        while k + 4 <= half {
            let a = i + k;
            let b = a + half;
            let ur = _mm256_loadu_pd(re.add(a));
            let ui = _mm256_loadu_pd(im.add(a));
            let xr = _mm256_loadu_pd(re.add(b));
            let xi = _mm256_loadu_pd(im.add(b));
            let cr = _mm256_loadu_pd(wre.add(k));
            let ci = _mm256_loadu_pd(wim.add(k));
            let vr = _mm256_fmsub_pd(xr, cr, _mm256_mul_pd(xi, ci));
            let vi = _mm256_fmadd_pd(xr, ci, _mm256_mul_pd(xi, cr));
            _mm256_storeu_pd(re.add(a), _mm256_add_pd(ur, vr));
            _mm256_storeu_pd(im.add(a), _mm256_add_pd(ui, vi));
            _mm256_storeu_pd(re.add(b), _mm256_sub_pd(ur, vr));
            _mm256_storeu_pd(im.add(b), _mm256_sub_pd(ui, vi));
            k += 4;
        }
        i += len;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn complex_mul_acc_f32_avx2(
    a_re: &[f32], a_im: &[f32], b_re: &[f32], b_im: &[f32],
    out_re: &mut [f32], out_im: &mut [f32], n: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        let ar = _mm256_loadu_ps(a_re.as_ptr().add(i));
        let ai = _mm256_loadu_ps(a_im.as_ptr().add(i));
        let br = _mm256_loadu_ps(b_re.as_ptr().add(i));
        let bi = _mm256_loadu_ps(b_im.as_ptr().add(i));
        let mut or_v = _mm256_loadu_ps(out_re.as_ptr().add(i));
        let mut oi_v = _mm256_loadu_ps(out_im.as_ptr().add(i));
        or_v = _mm256_fmadd_ps(ar, br, or_v);
        or_v = _mm256_fnmadd_ps(ai, bi, or_v);
        oi_v = _mm256_fmadd_ps(ar, bi, oi_v);
        oi_v = _mm256_fmadd_ps(ai, br, oi_v);
        _mm256_storeu_ps(out_re.as_mut_ptr().add(i), or_v);
        _mm256_storeu_ps(out_im.as_mut_ptr().add(i), oi_v);
        i += 8;
    }
    while i < n {
        out_re[i] += a_re[i] * b_re[i] - a_im[i] * b_im[i];
        out_im[i] += a_re[i] * b_im[i] + a_im[i] * b_re[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn complex_mul_acc_f64_avx2(
    a_re: &[f64], a_im: &[f64], b_re: &[f64], b_im: &[f64],
    out_re: &mut [f64], out_im: &mut [f64], n: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 4 <= n {
        let ar = _mm256_loadu_pd(a_re.as_ptr().add(i));
        let ai = _mm256_loadu_pd(a_im.as_ptr().add(i));
        let br = _mm256_loadu_pd(b_re.as_ptr().add(i));
        let bi = _mm256_loadu_pd(b_im.as_ptr().add(i));
        let mut or_v = _mm256_loadu_pd(out_re.as_ptr().add(i));
        let mut oi_v = _mm256_loadu_pd(out_im.as_ptr().add(i));
        or_v = _mm256_fmadd_pd(ar, br, or_v);
        or_v = _mm256_fnmadd_pd(ai, bi, or_v);
        oi_v = _mm256_fmadd_pd(ar, bi, oi_v);
        oi_v = _mm256_fmadd_pd(ai, br, oi_v);
        _mm256_storeu_pd(out_re.as_mut_ptr().add(i), or_v);
        _mm256_storeu_pd(out_im.as_mut_ptr().add(i), oi_v);
        i += 4;
    }
    while i < n {
        out_re[i] += a_re[i] * b_re[i] - a_im[i] * b_im[i];
        out_im[i] += a_re[i] * b_im[i] + a_im[i] * b_re[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn complex_mul_f64_avx2(
    a_re: &[f64], a_im: &[f64], b_re: &[f64], b_im: &[f64],
    out_re: &mut [f64], out_im: &mut [f64], n: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 4 <= n {
        let ar = _mm256_loadu_pd(a_re.as_ptr().add(i));
        let ai = _mm256_loadu_pd(a_im.as_ptr().add(i));
        let br = _mm256_loadu_pd(b_re.as_ptr().add(i));
        let bi = _mm256_loadu_pd(b_im.as_ptr().add(i));
        let or_v = _mm256_fmsub_pd(ar, br, _mm256_mul_pd(ai, bi));
        let oi_v = _mm256_fmadd_pd(ar, bi, _mm256_mul_pd(ai, br));
        _mm256_storeu_pd(out_re.as_mut_ptr().add(i), or_v);
        _mm256_storeu_pd(out_im.as_mut_ptr().add(i), oi_v);
        i += 4;
    }
    while i < n {
        out_re[i] = a_re[i] * b_re[i] - a_im[i] * b_im[i];
        out_im[i] = a_re[i] * b_im[i] + a_im[i] * b_re[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn power_spectrum_f32_avx2(re: &[f32], im: &[f32], out: &mut [f32], n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        let r = _mm256_loadu_ps(re.as_ptr().add(i));
        let m = _mm256_loadu_ps(im.as_ptr().add(i));
        let p = _mm256_fmadd_ps(r, r, _mm256_mul_ps(m, m));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), p);
        i += 8;
    }
    while i < n {
        out[i] = re[i] * re[i] + im[i] * im[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn window_mul_f64_avx2(src: &[f64], win: &[f64], dst: &mut [f64], n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 4 <= n {
        let a = _mm256_loadu_pd(src.as_ptr().add(i));
        let w = _mm256_loadu_pd(win.as_ptr().add(i));
        _mm256_storeu_pd(dst.as_mut_ptr().add(i), _mm256_mul_pd(a, w));
        i += 4;
    }
    while i < n {
        dst[i] = src[i] * win[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ola_add_f64_avx2(dst: &mut [f64], src: &[f64], n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 4 <= n {
        let a = _mm256_loadu_pd(dst.as_ptr().add(i));
        let b = _mm256_loadu_pd(src.as_ptr().add(i));
        _mm256_storeu_pd(dst.as_mut_ptr().add(i), _mm256_add_pd(a, b));
        i += 4;
    }
    while i < n {
        dst[i] += src[i];
        i += 1;
    }
}

/// Complex multiply-accumulate `out += a * b` (`f32`).
pub fn complex_mul_acc_simd(
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
) {
    let n = a_re
        .len()
        .min(a_im.len())
        .min(b_re.len())
        .min(b_im.len())
        .min(out_re.len())
        .min(out_im.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && n >= 8 {
            unsafe { complex_mul_acc_f32_avx2(a_re, a_im, b_re, b_im, out_re, out_im, n) };
            return;
        }
    }
    for i in 0..n {
        out_re[i] += a_re[i] * b_re[i] - a_im[i] * b_im[i];
        out_im[i] += a_re[i] * b_im[i] + a_im[i] * b_re[i];
    }
}

/// Complex multiply-accumulate `out += a * b` (`f64`, used by frequency-domain HRTF convolution).
pub fn complex_mul_acc_f64_simd(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
) {
    let n = a_re
        .len()
        .min(a_im.len())
        .min(b_re.len())
        .min(b_im.len())
        .min(out_re.len())
        .min(out_im.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && n >= 4 {
            unsafe { complex_mul_acc_f64_avx2(a_re, a_im, b_re, b_im, out_re, out_im, n) };
            return;
        }
    }
    for i in 0..n {
        out_re[i] += a_re[i] * b_re[i] - a_im[i] * b_im[i];
        out_im[i] += a_re[i] * b_im[i] + a_im[i] * b_re[i];
    }
}

/// Complex multiply `out = a * b` (`f64`, used by frequency-domain HRTF convolution).
pub fn complex_mul_f64_simd(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
) {
    let n = a_re
        .len()
        .min(a_im.len())
        .min(b_re.len())
        .min(b_im.len())
        .min(out_re.len())
        .min(out_im.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && n >= 4 {
            unsafe { complex_mul_f64_avx2(a_re, a_im, b_re, b_im, out_re, out_im, n) };
            return;
        }
    }
    for i in 0..n {
        out_re[i] = a_re[i] * b_re[i] - a_im[i] * b_im[i];
        out_im[i] = a_re[i] * b_im[i] + a_im[i] * b_re[i];
    }
}

/// Power spectrum `out[k] = re[k]^2 + im[k]^2`.
pub fn power_spectrum_f32_simd(re: &[f32], im: &[f32], out: &mut [f32]) {
    let n = re.len().min(im.len()).min(out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && n >= 8 {
            unsafe { power_spectrum_f32_avx2(re, im, out, n) };
            return;
        }
    }
    for i in 0..n {
        out[i] = re[i] * re[i] + im[i] * im[i];
    }
}

/// Window multiply `dst[i] = src[i] * win[i]` (`f64`).
pub fn window_mul_f64_simd(src: &[f64], win: &[f64], dst: &mut [f64]) {
    let n = src.len().min(win.len()).min(dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && n >= 4 {
            unsafe { window_mul_f64_avx2(src, win, dst, n) };
            return;
        }
    }
    for i in 0..n {
        dst[i] = src[i] * win[i];
    }
}

/// Overlap-add `dst[i] += src[i]` (`f64`).
pub fn ola_add_f64_simd(dst: &mut [f64], src: &[f64]) {
    let n = dst.len().min(src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && n >= 4 {
            unsafe { ola_add_f64_avx2(dst, src, n) };
            return;
        }
    }
    for i in 0..n {
        dst[i] += src[i];
    }
}

// -- Windows hybrid P-core / E-core topology detection and lane-aware thread pool --

/// Scheduling lane for worker pool affinity and OS thread priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorkerLane {
    /// Latency-critical real-time voice/TTS path: P-cores + `THREAD_PRIORITY_ABOVE_NORMAL`.
    Realtime,
    /// Background perception/memory/refinement path: E-cores + `THREAD_PRIORITY_BELOW_NORMAL`.
    Background,
}

/// Group-0 bitmasks and physical/logical counts parsed from hybrid Windows CPU topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridCoreMasks {
    pub p_mask: usize,
    pub e_mask: usize,
    pub physical_p_cores: usize,
    pub logical_e_cores: usize,
}

/// Full multi-group hybrid Windows CPU topology parsed from `GetSystemCpuSetInformation`.
///
/// Tracks Windows CPU Set IDs across ALL processor groups (`>64` logical CPUs supported) so worker
/// pools can bind via `SetThreadSelectedCpuSets` without single-core hard-pinning or Group-0 truncation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HybridTopology {
    pub p_cpu_set_ids: Vec<u32>,
    pub e_cpu_set_ids: Vec<u32>,
    pub p_mask_group0: Option<usize>,
    pub e_mask_group0: Option<usize>,
    pub physical_p_cores: usize,
    pub logical_e_cores: usize,
}

/// Parses raw Windows `GetSystemCpuSetInformation` bytes (`SYSTEM_CPU_SET_INFORMATION`) into
/// a full multi-group `HybridTopology` (highest `EfficiencyClass` = P-cores, lower = E-cores).
/// Returns `None` on homogeneous CPUs or malformed/empty buffers.
pub fn parse_hybrid_topology_from_cpu_sets(buf: &[u8]) -> Option<HybridTopology> {
    const CPU_SET_INFO_TYPE: u32 = 0;
    const MIN_RECORD_BYTES: usize = 32;
    let max_bits = usize::BITS as usize;

    let mut entries: Vec<(u8, u32, u16, u8, u8)> = Vec::new();
    let mut offset = 0usize;
    while offset + 8 <= buf.len() {
        let size = u32::from_le_bytes([
            buf[offset],
            buf[offset + 1],
            buf[offset + 2],
            buf[offset + 3],
        ]) as usize;
        let info_type = u32::from_le_bytes([
            buf[offset + 4],
            buf[offset + 5],
            buf[offset + 6],
            buf[offset + 7],
        ]);
        if size < 8 || offset.saturating_add(size) > buf.len() {
            break;
        }
        if info_type == CPU_SET_INFO_TYPE && size >= MIN_RECORD_BYTES {
            let id = u32::from_le_bytes([
                buf[offset + 8],
                buf[offset + 9],
                buf[offset + 10],
                buf[offset + 11],
            ]);
            let group = u16::from_le_bytes([buf[offset + 12], buf[offset + 13]]);
            let lpi = buf[offset + 14];
            let core_index = buf[offset + 15];
            let eff_class = buf[offset + 18];
            entries.push((eff_class, id, group, lpi, core_index));
        }
        offset += size;
    }

    if entries.is_empty() {
        return None;
    }
    let min_eff = entries.iter().map(|(e, _, _, _, _)| *e).min()?;
    let max_eff = entries.iter().map(|(e, _, _, _, _)| *e).max()?;
    if max_eff <= min_eff {
        return None;
    }

    let mut p_cpu_set_ids = Vec::new();
    let mut e_cpu_set_ids = Vec::new();
    let mut p_mask = 0usize;
    let mut e_mask = 0usize;
    let mut p_cores_unique: Vec<(u16, u8)> = Vec::new();

    for (eff, id, group, lpi, core_idx) in entries {
        let bit = if group == 0 && (lpi as usize) < max_bits {
            1usize << (lpi as usize)
        } else {
            0
        };
        if eff == max_eff {
            p_cpu_set_ids.push(id);
            p_mask |= bit;
            let key = (group, core_idx);
            if !p_cores_unique.contains(&key) {
                p_cores_unique.push(key);
            }
        } else {
            e_cpu_set_ids.push(id);
            e_mask |= bit;
        }
    }

    if p_cpu_set_ids.is_empty() || e_cpu_set_ids.is_empty() {
        return None;
    }

    let logical_e_cores = e_cpu_set_ids.len().max(1);
    Some(HybridTopology {
        p_cpu_set_ids,
        e_cpu_set_ids,
        p_mask_group0: (p_mask != 0).then_some(p_mask),
        e_mask_group0: (e_mask != 0).then_some(e_mask),
        physical_p_cores: p_cores_unique.len().max(1),
        logical_e_cores,
    })
}

/// Parses raw Windows `GetSystemCpuSetInformation` bytes (`SYSTEM_CPU_SET_INFORMATION`) into
/// hybrid P-core (highest `EfficiencyClass`) and E-core (lower `EfficiencyClass`) Group-0 masks.
/// Returns `None` on homogeneous CPUs, multi-group splits lacking a Group-0 mask, or malformed buffers.
pub fn parse_hybrid_masks_from_cpu_sets(buf: &[u8]) -> Option<HybridCoreMasks> {
    let topo = parse_hybrid_topology_from_cpu_sets(buf)?;
    Some(HybridCoreMasks {
        p_mask: topo.p_mask_group0?,
        e_mask: topo.e_mask_group0?,
        physical_p_cores: topo.physical_p_cores,
        logical_e_cores: topo.logical_e_cores,
    })
}

/// Deterministic lane worker count selection for hybrid and symmetric topologies.
pub fn select_lane_worker_count(
    lane: WorkerLane,
    hybrid: Option<HybridCoreMasks>,
    total_logical: usize,
    max_threads: Option<usize>,
) -> usize {
    let detected = match (lane, hybrid) {
        (WorkerLane::Realtime, Some(h)) => h.physical_p_cores.clamp(1, 8),
        (WorkerLane::Background, Some(h)) => h.logical_e_cores.max(1),
        (_, None) => (total_logical.max(1) / 2).clamp(1, 8),
    };
    match max_threads {
        Some(req) => req.clamp(1, detected.max(1)),
        None => detected,
    }
}

/// Deterministic lane worker count selection supporting multi-group `HybridTopology` and
/// legacy Group-0 `fallback_e_mask` without oversubscribing fallback masks.
pub fn select_lane_worker_count_from_topology(
    lane: WorkerLane,
    hybrid: Option<&HybridTopology>,
    fallback_e_mask: Option<usize>,
    total_logical: usize,
    max_threads: Option<usize>,
) -> usize {
    let detected = match (lane, hybrid) {
        (WorkerLane::Realtime, Some(h)) => h.physical_p_cores.clamp(1, 8),
        (WorkerLane::Background, Some(h)) => h.logical_e_cores.max(1),
        (WorkerLane::Background, None) => match fallback_e_mask {
            Some(mask) if mask != 0 => (mask.count_ones() as usize).max(1),
            _ => (total_logical.max(1) / 2).clamp(1, 8),
        },
        (WorkerLane::Realtime, None) => (total_logical.max(1) / 2).clamp(1, 8),
    };
    match max_threads {
        Some(req) => req.clamp(1, detected.max(1)),
        None => detected,
    }
}

/// Parses raw Windows `GetLogicalProcessorInformationEx(RelationProcessorCore)` bytes,
/// returning the Group 0 E-core bitmask on hybrid CPUs (distinct higher and lower `EfficiencyClass` values);
/// returns `None` on homogeneous CPUs to avoid mis-pinning and starving cores.
pub fn parse_e_core_mask_from_sysinfo(buf: &[u8]) -> Option<usize> {
    const RELATION_PROCESSOR_CORE: i32 = 0;
    let ptr_bytes = std::mem::size_of::<usize>();
    let min_record = 32 + ptr_bytes + 8;
    let mut offset = 0usize;
    let mut entries: Vec<(u8, usize)> = Vec::new();

    while offset + 8 <= buf.len() {
        let rel = i32::from_le_bytes([
            buf[offset],
            buf[offset + 1],
            buf[offset + 2],
            buf[offset + 3],
        ]);
        let size = u32::from_le_bytes([
            buf[offset + 4],
            buf[offset + 5],
            buf[offset + 6],
            buf[offset + 7],
        ]) as usize;
        if size < 8 || offset + size > buf.len() {
            break;
        }
        if rel == RELATION_PROCESSOR_CORE && size >= min_record {
            let eff_class = buf[offset + 9];
            let group_count = u16::from_le_bytes([buf[offset + 30], buf[offset + 31]]) as usize;
            let group_stride = ptr_bytes + 8;
            for g in 0..group_count {
                let g_off = offset + 32 + g * group_stride;
                if g_off + group_stride > offset + size {
                    break;
                }
                let mask = if ptr_bytes == 8 {
                    let mut arr = [0u8; 8];
                    arr.copy_from_slice(&buf[g_off..g_off + 8]);
                    u64::from_le_bytes(arr) as usize
                } else {
                    let mut arr = [0u8; 4];
                    arr.copy_from_slice(&buf[g_off..g_off + 4]);
                    u32::from_le_bytes(arr) as usize
                };
                let group_id =
                    u16::from_le_bytes([buf[g_off + ptr_bytes], buf[g_off + ptr_bytes + 1]]);
                if group_id == 0 && mask != 0 {
                    entries.push((eff_class, mask));
                }
            }
        }
        offset += size;
    }

    if entries.is_empty() {
        return None;
    }
    let min_eff = entries.iter().map(|(e, _)| *e).min()?;
    let max_eff = entries.iter().map(|(e, _)| *e).max()?;
    if max_eff <= min_eff {
        return None;
    }
    let mut e_mask = 0usize;
    for (eff, mask) in entries {
        if eff == min_eff {
            e_mask |= mask;
        }
    }
    (e_mask != 0).then_some(e_mask)
}

#[cfg(windows)]
pub fn detect_windows_hybrid_topology() -> Option<&'static HybridTopology> {
    static CACHED: OnceLock<Option<HybridTopology>> = OnceLock::new();
    CACHED
        .get_or_init(|| {
            #[link(name = "kernel32")]
            extern "system" {
                fn GetSystemCpuSetInformation(
                    information: *mut u8,
                    buffer_length: u32,
                    returned_length: *mut u32,
                    process: isize,
                    flags: u32,
                ) -> i32;
            }

            unsafe {
                let mut needed: u32 = 0;
                let _ = GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut needed, 0, 0);
                if needed == 0 || needed > 4 * 1024 * 1024 {
                    return None;
                }
                let words = (needed as usize).div_ceil(std::mem::size_of::<u64>());
                let mut aligned = vec![0u64; words];
                let mut returned: u32 = 0;
                let ok = GetSystemCpuSetInformation(
                    aligned.as_mut_ptr() as *mut u8,
                    (words * std::mem::size_of::<u64>()) as u32,
                    &mut returned,
                    0,
                    0,
                );
                if ok == 0 || returned == 0 {
                    return None;
                }
                let byte_len = (returned as usize).min(words * std::mem::size_of::<u64>());
                let bytes = std::slice::from_raw_parts(aligned.as_ptr() as *const u8, byte_len);
                parse_hybrid_topology_from_cpu_sets(bytes)
            }
        })
        .as_ref()
}

#[cfg(not(windows))]
pub fn detect_windows_hybrid_topology() -> Option<&'static HybridTopology> {
    None
}

#[cfg(windows)]
pub fn detect_windows_hybrid_masks() -> Option<HybridCoreMasks> {
    let topo = detect_windows_hybrid_topology()?;
    Some(HybridCoreMasks {
        p_mask: topo.p_mask_group0?,
        e_mask: topo.e_mask_group0?,
        physical_p_cores: topo.physical_p_cores,
        logical_e_cores: topo.logical_e_cores,
    })
}

#[cfg(not(windows))]
pub fn detect_windows_hybrid_masks() -> Option<HybridCoreMasks> {
    None
}

#[cfg(windows)]
pub fn detect_windows_p_core_mask() -> Option<usize> {
    detect_windows_hybrid_topology().and_then(|h| h.p_mask_group0)
}

#[cfg(not(windows))]
pub fn detect_windows_p_core_mask() -> Option<usize> {
    None
}

#[cfg(windows)]
pub fn detect_windows_e_core_mask() -> Option<usize> {
    static CACHED: OnceLock<Option<usize>> = OnceLock::new();
    *CACHED.get_or_init(|| {
        if let Some(mask) = detect_windows_hybrid_topology().and_then(|h| h.e_mask_group0) {
            return Some(mask);
        }

        #[link(name = "kernel32")]
        extern "system" {
            fn GetLogicalProcessorInformationEx(
                relationship_type: i32,
                buffer: *mut u8,
                returned_length: *mut u32,
            ) -> i32;
        }

        unsafe {
            let mut len: u32 = 0;
            let _ = GetLogicalProcessorInformationEx(0, std::ptr::null_mut(), &mut len);
            if len == 0 || len > 1024 * 1024 {
                return None;
            }
            let mut buf = vec![0u8; len as usize];
            if GetLogicalProcessorInformationEx(0, buf.as_mut_ptr(), &mut len) == 0 {
                return None;
            }
            buf.truncate(len as usize);
            parse_e_core_mask_from_sysinfo(&buf)
        }
    })
}

#[cfg(not(windows))]
pub fn detect_windows_e_core_mask() -> Option<usize> {
    None
}

#[cfg(windows)]
fn apply_worker_thread_policy(
    lane: WorkerLane,
    cpu_set_ids: &[u32],
    fallback_mask: Option<usize>,
) -> bool {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadAffinityMask(thread: isize, affinity_mask: usize) -> usize;
        fn SetThreadPriority(thread: isize, priority: i32) -> i32;
        fn SetThreadSelectedCpuSets(
            thread: isize,
            cpu_set_ids: *const u32,
            cpu_set_id_count: u32,
        ) -> i32;
    }
    const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
    const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;

    let priority = match lane {
        WorkerLane::Realtime => THREAD_PRIORITY_ABOVE_NORMAL,
        WorkerLane::Background => THREAD_PRIORITY_BELOW_NORMAL,
    };
    unsafe {
        let th = GetCurrentThread();
        let prio_ok = SetThreadPriority(th, priority) != 0;
        // Bind to the full lane CPU Set list (supports >64 CPUs / multi-group and lets Windows
        // Thread Director migrate across all cores in the lane instead of single-core pinning).
        let aff_ok = if !cpu_set_ids.is_empty() {
            if SetThreadSelectedCpuSets(th, cpu_set_ids.as_ptr(), cpu_set_ids.len() as u32) != 0 {
                true
            } else if let Some(m) = fallback_mask.filter(|&m| m != 0) {
                SetThreadAffinityMask(th, m) != 0
            } else {
                false
            }
        } else if let Some(m) = fallback_mask.filter(|&m| m != 0) {
            SetThreadAffinityMask(th, m) != 0
        } else {
            true
        };
        prio_ok && aff_ok
    }
}

#[cfg(not(windows))]
fn apply_worker_thread_policy(
    _lane: WorkerLane,
    _cpu_set_ids: &[u32],
    _fallback_mask: Option<usize>,
) -> bool {
    false
}

struct PoolTask {
    total: usize,
    grain: usize,
    next: AtomicUsize,
    active: AtomicUsize,
    join: Mutex<()>,
    drained: Condvar,
    panics: Mutex<Vec<Box<dyn std::any::Any + Send>>>,
    invoke: unsafe fn(usize, usize, usize),
    ctx: usize,
}

impl PoolTask {
    fn claim(&self) -> Option<usize> {
        self.next.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |i| {
            (i < self.total).then(|| i.saturating_add(self.grain))
        }).ok()
    }

    fn run(&self, mut start: usize) {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
            let end = start.saturating_add(self.grain).min(self.total);
            // SAFETY: the caller holds Publication, or a worker holds a Claim
            // acquired before Publication could withdraw this task.
            unsafe { (self.invoke)(self.ctx, start, end) };
            let Some(next) = self.claim() else { break };
            start = next;
        }));
        if let Err(payload) = result {
            self.next.store(self.total, Ordering::Relaxed);
            // Defer destruction of secondary payloads to the caller after joining.
            self.panics.lock().push(payload);
        }
    }
}

struct Claim(Arc<PoolTask>);

impl Drop for Claim {
    fn drop(&mut self) {
        if self.0.active.fetch_sub(1, Ordering::Release) == 1 {
            let _join = self.0.join.lock();
            self.0.drained.notify_one();
        }
    }
}

#[derive(Default)]
struct PoolState {
    tasks: Vec<Arc<PoolTask>>,
    shutdown: bool,
}

#[derive(Default)]
struct PoolShared {
    state: parking_lot::RwLock<PoolState>,
    idle: Mutex<()>,
    work: Condvar,
    // A completed task can still be published while the caller joins it.
    // Watch for a new publication instead of parking on that stale entry.
    generation: AtomicUsize,
}

impl PoolShared {
    fn worker(&self) {
        let mut observed = None;
        loop {
            if let Some(previous) = observed {
                // Keep helpers available across the serial shape and
                // normalization work between neural network projections.
                // The bounded spin ends in a blocking wait when idle.
                for _ in 0..131_072 {
                    if self.generation.load(Ordering::Acquire) != previous { break; }
                    std::hint::spin_loop();
                }
                if self.generation.load(Ordering::Acquire) == previous {
                    let mut idle = self.idle.lock();
                    while self.generation.load(Ordering::Acquire) == previous {
                        self.work.wait(&mut idle);
                    }
                }
            }
            let job = {
                // Registrations can proceed concurrently. Withdrawal takes
                // the write lock, so it sees every helper that could run.
                let state = self.state.read();
                if state.shutdown { return; }
                let current = self.generation.load(Ordering::Relaxed);
                let job = state.tasks.iter().find_map(|task| {
                    task.claim().map(|start| {
                        task.active.fetch_add(1, Ordering::Relaxed);
                        (Claim(Arc::clone(task)), start)
                    })
                });
                // Look for work from a sibling caller before waiting.
                observed = (job.is_none() || state.tasks.len() == 1).then_some(current);
                job
            };
            if let Some((claim, start)) = job {
                claim.0.run(start);
            }
        }
    }

    fn wake(&self) {
        // Only parked workers use this mutex. Recheck the generation under
        // it so a publication cannot be lost between testing and waiting.
        let _idle = self.idle.lock();
        self.work.notify_all();
    }
}

// The borrow keeps the closure in place through withdrawal, including unwind.
// Only registered workers may still invoke it after removal from the queue.
struct Publication<'a, F> {
    shared: &'a PoolShared,
    task: &'a Arc<PoolTask>,
    _borrow: &'a F,
}

impl<F> Drop for Publication<'_, F> {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.write();
            st.tasks.retain(|t| !Arc::ptr_eq(t, self.task));
        }
        // Withdrawal under the queue lock prevents any new claim. A short
        // tail rarely needs a kernel wait. The release sequence on active
        // publishes every helper's writes before the caller can reuse them.
        for _ in 0..256 {
            if self.task.active.load(Ordering::Acquire) == 0 { return; }
            std::hint::spin_loop();
        }
        let mut join = self.task.join.lock();
        while self.task.active.load(Ordering::Acquire) != 0 {
            self.task.drained.wait(&mut join);
        }
    }
}

/// Caller-assisted CPU pool with persistent, lane-aware P-core / E-core workers.
pub struct ECoreThreadPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
    lane: WorkerLane,
    affinity_mask: Option<usize>,
    e_core_mask: Option<usize>,
}

impl ECoreThreadPool {
    /// Creates a background E-core-pinned thread pool; when `max_threads` is `None`, uses all
    /// detected E-cores (or half logical cores, capped at 8, on non-hybrid CPUs).
    pub fn new(max_threads: Option<usize>) -> Self {
        Self::new_for_lane(WorkerLane::Background, max_threads)
    }

    /// Creates a lane-aware thread pool bound to P-cores (`WorkerLane::Realtime`,
    /// `THREAD_PRIORITY_ABOVE_NORMAL`) or E-cores (`WorkerLane::Background`,
    /// `THREAD_PRIORITY_BELOW_NORMAL`) via Windows CPU Sets (falling back to full lane mask on
    /// older APIs and deterministic symmetric sizing on homogeneous CPUs).
    pub fn new_for_lane(lane: WorkerLane, max_threads: Option<usize>) -> Self {
        let hybrid = detect_windows_hybrid_topology();
        let e_mask = hybrid
            .and_then(|h| h.e_mask_group0)
            .or_else(detect_windows_e_core_mask);
        let lane_mask = match lane {
            WorkerLane::Realtime => hybrid.and_then(|h| h.p_mask_group0),
            WorkerLane::Background => e_mask,
        };
        let lane_cpu_set_ids: Vec<u32> = match (lane, hybrid) {
            (WorkerLane::Realtime, Some(h)) => h.p_cpu_set_ids.clone(),
            (WorkerLane::Background, Some(h)) => h.e_cpu_set_ids.clone(),
            _ => Vec::new(),
        };
        let total_logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        let n_threads = select_lane_worker_count_from_topology(
            lane,
            hybrid,
            e_mask,
            total_logical,
            max_threads,
        );
        let thread_prefix = match lane {
            WorkerLane::Realtime => "wife-pcore",
            WorkerLane::Background => "wife-ecore",
        };

        // Construct the owner first so a partial spawn failure joins prior workers.
        let mut pool = Self {
            shared: Arc::new(PoolShared::default()),
            workers: Vec::with_capacity(n_threads.saturating_sub(1)),
            lane,
            affinity_mask: lane_mask,
            e_core_mask: e_mask,
        };
        for wid in 0..n_threads.saturating_sub(1) {
            let shared = Arc::clone(&pool.shared);
            let cpu_set_ids = lane_cpu_set_ids.clone();
            let handle = thread::Builder::new()
                .name(format!("{thread_prefix}-{wid}"))
                .spawn(move || {
                    apply_worker_thread_policy(lane, &cpu_set_ids, lane_mask);
                    shared.worker();
                })
                .unwrap();
            pool.workers.push(handle);
        }
        pool
    }

    /// Global shared background E-core thread pool (lazy singleton for background CPU inference).
    pub fn global() -> &'static Arc<ECoreThreadPool> {
        Self::global_for_lane(WorkerLane::Background)
    }

    /// Global shared real-time P-core thread pool (lazy singleton for latency-critical audio/TTS).
    pub fn global_realtime() -> &'static Arc<ECoreThreadPool> {
        Self::global_for_lane(WorkerLane::Realtime)
    }

    /// Global shared thread pool for the specified `WorkerLane`.
    pub fn global_for_lane(lane: WorkerLane) -> &'static Arc<ECoreThreadPool> {
        match lane {
            WorkerLane::Realtime => {
                static GLOBAL_RT: OnceLock<Arc<ECoreThreadPool>> = OnceLock::new();
                GLOBAL_RT.get_or_init(|| Arc::new(ECoreThreadPool::new_for_lane(WorkerLane::Realtime, None)))
            }
            WorkerLane::Background => {
                static GLOBAL_BG: OnceLock<Arc<ECoreThreadPool>> = OnceLock::new();
                GLOBAL_BG.get_or_init(|| Arc::new(ECoreThreadPool::new_for_lane(WorkerLane::Background, None)))
            }
        }
    }

    #[inline]
    pub fn worker_count(&self) -> usize {
        self.workers.len() + 1
    }

    #[inline]
    pub fn lane(&self) -> WorkerLane {
        self.lane
    }

    #[inline]
    pub fn affinity_mask(&self) -> Option<usize> {
        self.affinity_mask
    }

    #[inline]
    pub fn e_core_mask(&self) -> Option<usize> {
        self.e_core_mask
    }

    /// Split a mutable buffer into disjoint contiguous jobs, including the
    /// final partial chunk. The callback receives the starting element index.
    pub fn for_chunks_mut<T: Send, F>(&self, data: &mut [T], chunk: usize, f: F)
    where
        F: Fn(usize, &mut [T]) + Sync,
    {
        let ptr = data.as_mut_ptr() as usize;
        self.parallel_for(data.len(), chunk, |start, end| {
            // SAFETY: parallel_for claims each index once and joins every
            // borrower before returning, including when a callback panics.
            let part = unsafe {
                std::slice::from_raw_parts_mut((ptr as *mut T).add(start), end - start)
            };
            f(start, part);
        });
    }

    /// Run disjoint chunks synchronously. Each caller drains its own work,
    /// even if every worker is busy with another (possibly enclosing) call.
    pub fn parallel_for<F>(&self, total: usize, min_grain: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total == 0 {
            return;
        }
        let grain = min_grain.max(1);
        if self.workers.is_empty() || total <= grain {
            f(0, total);
            return;
        }
        unsafe fn invoke<F: Fn(usize, usize) + Sync>(ctx: usize, start: usize, end: usize) {
            // SAFETY: Publication borrows exactly this F until every claim exits.
            unsafe { (&*(ctx as *const F))(start, end) }
        }

        let task = Arc::new(PoolTask {
            total,
            grain,
            next: AtomicUsize::new(grain), // first chunk belongs to the caller
            active: AtomicUsize::new(0),
            join: Mutex::new(()),
            drained: Condvar::new(),
            panics: Mutex::new(Vec::new()),
            invoke: invoke::<F>,
            ctx: (&f as *const F) as usize,
        });
        let publication = Publication { shared: &self.shared, task: &task, _borrow: &f };
        {
            let mut st = self.shared.state.write();
            st.tasks.push(Arc::clone(&task));
            self.shared.generation.fetch_add(1, Ordering::Release);
        }
        self.shared.wake();
        task.run(0);
        drop(publication);
        let panic = std::mem::take(&mut *task.panics.lock()).into_iter().next();
        if let Some(payload) = panic {
            std::panic::resume_unwind(payload);
        }
    }
}

impl Drop for ECoreThreadPool {
    fn drop(&mut self) {
        self.shared.state.write().shutdown = true;
        self.shared.generation.fetch_add(1, Ordering::Release);
        self.shared.wake();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_and_long_transposed_tiles_match_every_dot() {
        let pool = ECoreThreadPool::new(Some(4));
        for (m, n, k) in [(1, 131, 17), (3, 127, 25), (4, 128, 80), (5, 129, 511),
                          (11, 261, 768), (32, 64, 151), (17, 128, 129)] {
            let a: Vec<f32> = (0..m*k).map(|i| (i as f32 * 0.017).sin()).collect();
            let b: Vec<f32> = (0..n*k).map(|i| (i as f32 * 0.021).cos()).collect();
            let mut out = vec![f32::NAN; m*n];
            gemm_f32_f32_par(&a, &b, &mut out, m, k, n, false, true, 0.7, Some(&pool));
            for i in 0..m {
                for j in 0..n {
                    let expect = dot_f32_simd(&a[i*k..(i+1)*k], &b[j*k..(j+1)*k]) * 0.7;
                    assert_eq!(out[i*n+j].to_bits(), expect.to_bits());
                }
            }
        }
    }

    #[test]
    fn test_dot_norm_cosine_and_axpy_accuracy() {
        let n = 1027usize; // intentionally not a multiple of 8 to cover tail lanes
        let a: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).sin()).collect();
        let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017 + 0.5).cos()).collect();
        let d_ref = dot_f32_scalar(&a, &b);
        let d_simd = dot_f32_simd(&a, &b);
        let rel = (d_ref - d_simd).abs() / d_ref.abs().max(1.0);
        assert!(rel < 1e-5, "dot diff: {} vs {} (rel={})", d_ref, d_simd, rel);

        let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((l2_norm_f32_simd(&a) - na).abs() < 1e-4);

        let cos_self = cosine_similarity_f32_simd(&a, &a);
        assert!((cos_self - 1.0).abs() < 1e-5);
        assert_eq!(cosine_similarity_f32_simd(&[0.0; 16], &a[..16]), 0.0);
        assert_eq!(cosine_similarity_f32_simd(&[f32::NAN; 16], &a[..16]), 0.0);

        let mut y = b.clone();
        axpy_f32_simd(2.5, &a, &mut y);
        for i in 0..n {
            assert!((y[i] - (b[i] + 2.5 * a[i])).abs() < 1e-5);
        }
    }

    #[test]
    fn q6k_parallel_head_matches_ordered_sparse_rows_bitwise() {
        for cols in [256, 768, 2560] {
            let rows = 73;
            let stride = cols / 256 * 210;
            let mut w: Vec<u8> = (0..stride * rows).map(|i| (i * 173 + i / 3 + i / 73) as u8).collect();
            for (i, b) in w.chunks_exact_mut(210).enumerate() {
                let d = f32_to_f16(0.007 * (i as f32 * 0.8).sin());
                b[208..].copy_from_slice(&d.to_le_bytes());
            }
            let x: Vec<_> = (0..cols).map(|i| ((i as f32) * 0.32).cos()).collect();
            let mut result = vec![0.0; rows];
            let pool = ECoreThreadPool::new(Some(3));
            gemv_q6_k_f32_par(&w, &x, &mut result, rows, cols, Some(&pool));
            for (&y, row) in result.iter().zip(w.chunks_exact(stride)) {
                assert_eq!(y.to_bits(), dot_q6_k_f32_simd(row, &x).to_bits());
            }
        }
    }

    #[test]
    fn test_gemv_bf16_f16_q8_0_q4_0_accuracy() {
        let rows = 37usize;
        let cols = 128usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).sin()).collect();

        // BF16
        let w_bf16: Vec<u16> = (0..rows * cols)
            .map(|i| ((((i as f32) * 0.011).cos()).to_bits() >> 16) as u16)
            .collect();
        let mut out_bf16 = vec![0.0f32; rows];
        gemv_bf16_f32_simd(&w_bf16, &x, &mut out_bf16, rows, cols);
        for r in 0..rows {
            let mut ref_v = 0.0f32;
            for c in 0..cols {
                ref_v += bf16_to_f32(w_bf16[r * cols + c]) * x[c];
            }
            assert!((out_bf16[r] - ref_v).abs() < 1e-4);
        }

        // F16
        let w_f16: Vec<u16> = (0..rows * cols)
            .map(|i| f32_to_f16(((i as f32) * 0.019).sin()))
            .collect();
        let mut out_f16 = vec![0.0f32; rows];
        gemv_f16_f32_simd(&w_f16, &x, &mut out_f16, rows, cols);
        for r in 0..rows {
            let mut ref_v = 0.0f32;
            for c in 0..cols {
                ref_v += f16_to_f32(w_f16[r * cols + c]) * x[c];
            }
            assert!((out_f16[r] - ref_v).abs() < 1e-4);
        }

        // Q8_0
        let blocks = cols / 32;
        let mut w_q8 = Vec::with_capacity(rows * blocks * 34);
        for r in 0..rows {
            for b in 0..blocks {
                let d = f32_to_f16(0.025 + ((r + b) % 5) as f32 * 0.01);
                w_q8.extend_from_slice(&d.to_le_bytes());
                for i in 0..32 {
                    let q = (((r * 13 + b * 7 + i * 3) % 255) as i32 - 127) as i8;
                    w_q8.push(q as u8);
                }
            }
        }
        let mut out_q8 = vec![0.0f32; rows];
        gemv_q8_0_f32_simd(&w_q8, &x, &mut out_q8, rows, cols);
        for r in 0..rows {
            let mut ref_v = 0.0f32;
            for b in 0..blocks {
                let off = (r * blocks + b) * 34;
                let d = f16_to_f32(u16::from_le_bytes([w_q8[off], w_q8[off + 1]]));
                for i in 0..32 {
                    ref_v += (w_q8[off + 2 + i] as i8) as f32 * d * x[b * 32 + i];
                }
            }
            assert!((out_q8[r] - ref_v).abs() < 1e-3, "q8 row {r}: {} vs {}", out_q8[r], ref_v);
        }

        // Q4_0
        let mut w_q4 = Vec::with_capacity(rows * blocks * 18);
        for r in 0..rows {
            for b in 0..blocks {
                let d = f32_to_f16(0.05 + ((r + b) % 4) as f32 * 0.015);
                w_q4.extend_from_slice(&d.to_le_bytes());
                for i in 0..16 {
                    let lo = ((r * 3 + i) % 16) as u8;
                    let hi = ((b * 5 + i * 7) % 16) as u8;
                    w_q4.push(lo | (hi << 4));
                }
            }
        }
        let mut out_q4 = vec![0.0f32; rows];
        gemv_q4_0_f32_simd(&w_q4, &x, &mut out_q4, rows, cols);
        for r in 0..rows {
            let mut ref_v = 0.0f32;
            for b in 0..blocks {
                let off = (r * blocks + b) * 18;
                let d = f16_to_f32(u16::from_le_bytes([w_q4[off], w_q4[off + 1]]));
                for i in 0..16 {
                    let byte = w_q4[off + 2 + i];
                    ref_v += ((byte & 0x0F) as i32 - 8) as f32 * d * x[b * 32 + i];
                    ref_v += ((byte >> 4) as i32 - 8) as f32 * d * x[b * 32 + i + 16];
                }
            }
            assert!((out_q4[r] - ref_v).abs() < 1e-3, "q4 row {r}: {} vs {}", out_q4[r], ref_v);
        }
    }

    #[test]
    fn test_fft_roundtrip_f32_and_f64() {
        let n = 2048usize;
        let orig_f64: Vec<f64> = (0..n).map(|i| (i as f64 * 0.05).sin() + 0.3 * (i as f64 * 0.13).cos()).collect();
        let mut re = orig_f64.clone();
        let mut im = vec![0.0f64; n];
        let plan64 = FftPlanF64::new(n);
        plan64.forward_inplace(&mut re, &mut im);
        plan64.inverse_inplace(&mut re, &mut im);
        let max_err64 = orig_f64
            .iter()
            .zip(re.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err64 < 1e-12, "FFT f64 roundtrip err={max_err64}");

        let n32 = 512usize;
        let orig_f32: Vec<f32> = (0..n32).map(|i| (i as f32 * 0.09).sin()).collect();
        let mut re32 = orig_f32.clone();
        let mut im32 = vec![0.0f32; n32];
        let plan32 = FftPlanF32::new(n32);
        plan32.forward_inplace(&mut re32, &mut im32);
        plan32.inverse_inplace(&mut re32, &mut im32);
        let max_err32 = orig_f32
            .iter()
            .zip(re32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err32 < 1e-5, "FFT f32 roundtrip err={max_err32}");
    }

    #[test]
    fn dispatch_drains_without_an_available_worker() {
        let pool = ECoreThreadPool::new(Some(2));
        if pool.worker_count() == 1 {
            return;
        }
        let entered = std::sync::Barrier::new(2);
        let release = std::sync::Barrier::new(2);
        let hits = AtomicUsize::new(0);
        pool.parallel_for(2, 1, |start, _| {
            entered.wait();
            if start == 0 {
                for _ in 0..1024 {
                    pool.parallel_for(3, 1, |i, j| {
                        hits.fetch_add(j - i, Ordering::Relaxed);
                    });
                }
            }
            release.wait();
        });
        assert_eq!(hits.into_inner(), 3072);
    }

    #[test]
    fn dispatch_concurrent_borrows_and_restart() {
        for _ in 0..8 {
            let pool = ECoreThreadPool::new(Some(4));
            thread::scope(|scope| {
                for id in 0..4 {
                    let pool = &pool;
                    scope.spawn(move || {
                        for round in 0..128 {
                            let n = (round * 73 + id) % 259;
                            let hits: Vec<_> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                            pool.parallel_for(n, round % 17, |lo, hi| {
                                for hit in &hits[lo..hi] {
                                    hit.fetch_add(1, Ordering::Relaxed);
                                }
                            });
                            assert!(hits.into_iter().all(|v| v.into_inner() == 1));
                        }
                    });
                }
            });
            let count = AtomicUsize::new(0);
            pool.parallel_for(usize::MAX, usize::MAX - 1, |i, j| {
                count.fetch_add(j - i, Ordering::Relaxed);
            });
            assert_eq!(count.into_inner(), usize::MAX);
        }
    }

    #[test]
    fn dispatch_joins_borrowers_before_resuming_panic() {
        use std::panic::{catch_unwind, panic_any, AssertUnwindSafe};
        let pool = ECoreThreadPool::new(Some(2));
        if pool.worker_count() == 1 {
            return;
        }
        for panic_chunk in [0usize, 1] {
            let entered = std::sync::Barrier::new(2);
            let completed = AtomicUsize::new(0);
            let result = catch_unwind(AssertUnwindSafe(|| {
                pool.parallel_for(2, 1, |start, _| {
                    entered.wait();
                    if start == panic_chunk {
                        panic_any(start);
                    }
                    completed.fetch_add(1, Ordering::Relaxed);
                });
            }));
            assert_eq!(*result.unwrap_err().downcast::<usize>().unwrap(), panic_chunk);
            assert_eq!(completed.into_inner(), 1);
        }
        let hits = AtomicUsize::new(0);
        pool.parallel_for(13, 1, |i, j| { hits.fetch_add(j - i, Ordering::Relaxed); });
        assert_eq!(hits.into_inner(), 13);
    }

    #[test]
    #[ignore]
    fn synthetic_cpu_kernel_timings() {
        use std::hint::black_box;
        fn measure(name: &str, mut run: impl FnMut()) {
            run();
            let mut times = [0u128; 9];
            for t in &mut times {
                let start = std::time::Instant::now();
                run();
                *t = start.elapsed().as_micros();
            }
            times.sort_unstable();
            println!("{name} us {times:?}");
        }
        let (m, k, n) = (96, 512, 512);
        let a: Vec<_> = (0..m*k).map(|i| (i * 37) as u8).collect();
        let b: Vec<_> = (0..k*n).map(|i| (i * 59) as i8).collect();
        let x: Vec<_> = a.iter().map(|&v| v as f32 / 171.0 - 0.5).collect();
        let w: Vec<_> = b.iter().map(|&v| v as f32 / 101.0).collect();
        let h: Vec<_> = w.iter().map(|&v| f32_to_f16(v)).collect();
        let mut out = vec![0.0; m*n];
        let mut ints = vec![0; m*n];
        let mut packed = vec![0x3cu8; k*n*34/32];
        for (i, v) in packed.iter_mut().enumerate() { *v = (i % 60) as u8; }
        let scales = vec![0.125; n*k/32];
        measure("int8", || gemm_u8_i8_par(&a, &b, 131, None, 0, black_box(&mut ints), m, k, n, None));
        measure("nbits", || gemm_nbits_q4_par(&x, &packed, &scales, None, None, black_box(&mut out), m, k, n, 32, None));
        measure("conv", || gemm_f32_f32_par(&x, &w, black_box(&mut out), m, k, n, false, false, 1.0, None));
        measure("bf16", || gemm_bf16_f32_par(&h, &x, black_box(&mut out), m, n, k, None));
        measure("fp16", || gemm_f16_f32_par(&h, &x, black_box(&mut out), m, n, k, None));
        measure("q4", || gemm_q4_0_f32_par(&packed, &x, black_box(&mut out), m, n, k, None));
        measure("q8", || gemm_q8_0_f32_par(&packed, &x, black_box(&mut out), m, n, k, None));
    }

    #[test]
    fn integer_panels_match_centered_products() {
        let pool = ECoreThreadPool::new(Some(4));
        for (m, k, n) in [(1, 37, 17), (4, 0, 33), (5, 1, 18), (7, 19, 31),
                          (13, 513, 79), (8, 256, 64), (19, 257, 25), (4, 33029, 17),
                          (1, 4, 16), (13, 132, 17), (14, 64, 63), (10, 260, 65), (4, 33032, 17)] {
            let a: Vec<_> = (0..m * k).map(|i| if k > 1000 { 255 } else { (i * 73) as u8 }).collect();
            let b: Vec<_> = (0..k * n).map(|i| if k > 1000 { 255 } else { (i * 127) as u8 }).collect();
            for signed in [false, true] {
                let value = |v: u8| if signed { v as i8 as i32 } else { v as i32 };
                let z: Vec<_> = (0..n).map(|i| value((i * 37) as u8)).collect();
                for (az, bz, scalar) in [(0, None, 0), (255, None, value(128)), (131, Some(&z[..]), 93)] {
                    let mut actual = vec![i32::MIN; m * n + 1];
                    if signed {
                        gemm_u8_i8_par(&a, bytemuck::cast_slice(&b), az, bz, scalar,
                            &mut actual, m, k, n, Some(&pool));
                    } else {
                        gemm_u8_u8_par(&a, &b, az, bz, scalar, &mut actual, m, k, n, Some(&pool));
                    }
                    for i in 0..m {
                        for j in 0..n {
                            let zero = bz.map_or(scalar, |v| v[j]);
                            let expected: i64 = (0..k).map(|p| {
                                let x = a[i * k + p] as i32 - az;
                                let y = value(b[p * n + j]) - zero;
                                i64::from(x) * i64::from(y)
                            }).sum();
                            assert_eq!(actual[i * n + j], expected as i32);
                        }
                    }
                    assert_eq!(actual[m * n], i32::MIN);
                    #[cfg(target_arch = "x86_64")]
                    if is_x86_feature_detected!("avxvnni") && k > 0 && k % 4 == 0 {
                        let packed = vnni::PackedInt8::new(&b, k, !signed, &pool).unwrap();
                        let mut result = vec![i32::MIN; m * n + 1];
                        let zeros = vnni::ZeroPoints { input: az, weight: scalar, columns: bz };
                        packed.multiply(&a, zeros, &mut result[..m * n], &pool);
                        assert_eq!(result, actual);
                    }
                }
            }
        }
    }

    pub(super) fn inputs(len: usize) -> Vec<f32> {
        (0..len).map(|i| ((i * 137 + i / 19) % 379) as f32 / 143.0 - 1.3).collect()
    }

    #[test]
    fn nbits_panels_preserve_scalar_pair_order() {
        let pool = ECoreThreadPool::new(Some(4));
        for (m, k, n, block) in [(4, 0usize, 9, 32usize), (5, 1, 8, 1), (7, 67, 19, 15),
                                 (9, 135, 23, 32), (13, 519, 41, 128), (5, 512, 17, 257), (8, 256, 32, 16),
                                 (1, 192, 24, 64), (2, 128, 8, 32), (7, 384, 32, 128),
                                 (13, 192, 40, 32), (137, 320, 24, 64), (196, 128, 16, 32)] {
            let blocks = k.div_ceil(block);
            let x = inputs(m * k);
            let b: Vec<_> = (0..n * blocks * block.div_ceil(2)).map(|i| (i * 119) as u8).collect();
            let scales = inputs(n * blocks);
            let bias = inputs(n);
            let zp: Vec<_> = (0..n * blocks.div_ceil(2)).map(|i| (i * 61) as u8).collect();
            for (zeros, add) in [(None, None), (Some(&zp[..]), Some(&bias[..]))] {
                let mut expected = vec![0.0; m * n];
                for i in 0..m {
                    gemm_nbits_q4_par(&x[i * k..], &b, &scales, zeros, add,
                        &mut expected[i * n..], 1, k, n, block, None);
                }
                #[cfg(target_arch = "x86_64")]
                if has_avx2_fma() && k != 0 && k % block == 0 && n % 8 == 0 && block >= 32 {
                    let weights = nbits::Q4Weights { data: &b, scales: &scales, zeros };
                    let packed = nbits::PackedQ4::new(weights, k, n, block, &pool).unwrap();
                    let mut got = vec![f32::NAN; m * n + 1];
                    packed.multiply(&x, add, &mut got[..m * n], &pool);
                    assert!(got[m * n].is_nan());
                    for (a, b) in got.iter().zip(&expected) {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                }
                for p in [None, Some(&pool)] {
                    let mut got = vec![f32::NAN; m * n + 1];
                    gemm_nbits_q4_par(&x, &b, &scales, zeros, add, &mut got, m, k, n, block, p);
                    assert!(got[m * n].is_nan());
                    for (a, b) in got.iter().zip(&expected) {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn speaker_channels_preserve_separate_rounding_with_initial_bias() {
        let pool = ECoreThreadPool::new(Some(4));
        for (m, k, n) in [(2, 3, 4), (7, 9, 15), (13, 16, 17), (16, 192, 32),
                          (17, 193, 75), (64, 256, 178), (9, 2560, 89)] {
            let x = inputs(k * n);
            let w = inputs(m * k);
            let b = inputs(m);
            for bias in [None, Some(b.as_slice())] {
                let actual = project_channels(&x, &w, bias, n, &pool);
                for row in 0..m {
                    for time in 0..n {
                        let mut value = bias.map_or(0.0, |b| b[row]);
                        for i in 0..k { value += x[i * n + time] * w[row * k + i]; }
                        assert_eq!(actual[row * n + time].to_bits(), value.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn convolution_matches_row_axpy_including_scalar_fringe() {
        let pool = ECoreThreadPool::new(Some(4));
        for (m, k, n) in [(4, 19, 16), (7, 29, 31), (19, 129, 75), (16, 64, 64),
                          (32, 288, 664), (13, 193, 16), (29, 389, 27), (9, 411, 128)] {
            for alpha in [1.0, -0.37] {
                let mut a = inputs(m * k);
                let b = inputs(k * n);
                for v in a.iter_mut().step_by(5) {
                    *v = -0.0;
                }
                let mut got = vec![f32::NAN; m * n];
                gemm_f32_f32_par(&a, &b, &mut got, m, k, n, false, false, alpha, Some(&pool));
                for i in 0..m {
                    let mut expected = vec![0.0; n];
                    for p in 0..k {
                        let v = a[i * k + p] * alpha;
                        if v != 0.0 {
                            axpy_f32_simd(v, &b[p * n..(p + 1) * n], &mut expected);
                        }
                    }
                    for j in 0..n {
                        assert_eq!(got[i * n + j].to_bits(), expected[j].to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn half_tiles_keep_token_reductions() {
        let pool = ECoreThreadPool::new(Some(4));
        let (seq, rows) = (11, 67);
        for cols in [0, 7, 8, 17, 31, 129] {
            let x = inputs(seq * cols);
            let weights = inputs(rows * cols);
            let half: Vec<_> = weights.iter().copied().map(f32_to_f16).collect();
            let bf: Vec<_> = weights.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
            let mut result = vec![f32::NAN; seq * rows];
            let mut expected = vec![0.0; rows];
            gemm_f16_f32_par(&half, &x, &mut result, seq, rows, cols, Some(&pool));
            for t in 0..seq {
                gemv_f16_f32_simd(&half, &x[t * cols..], &mut expected, rows, cols);
                assert_eq!(&result[t * rows..(t + 1) * rows], &expected);
            }
            gemm_bf16_f32_par(&bf, &x, &mut result, seq, rows, cols, Some(&pool));
            for t in 0..seq {
                let input = &x[t * cols..(t + 1) * cols];
                gemv_bf16_f32_simd(&bf, input, &mut expected, rows, cols);
                if cfg!(target_arch = "x86_64") && has_avx2_fma() && t < seq / 4 * 4 && cols >= 8 {
                    for r in 0..rows {
                        let mut v = [0.0; 8];
                        for c in 0..cols / 8 * 8 {
                            v[c % 8] = bf16_to_f32(bf[r * cols + c]).mul_add(input[c], v[c % 8]);
                        }
                        let mut sum = ((v[0] + v[4]) + (v[1] + v[5]))
                            + ((v[2] + v[6]) + (v[3] + v[7]));
                        for c in cols / 8 * 8..cols {
                            sum += bf16_to_f32(bf[r * cols + c]) * input[c];
                        }
                        expected[r] = sum;
                    }
                }
                assert_eq!(&result[t * rows..(t + 1) * rows], &expected);
            }
        }
    }

    #[test]
    fn short_q4_batches_match_independent_gemv_in_every_tail() {
        let pool = ECoreThreadPool::new(Some(4));
        let (rows, cols) = (101, 352);
        let x = inputs(11 * cols);
        let mut w: Vec<_> = (0..rows * (cols / 32) * 18).map(|i| (i * 37) as u8).collect();
        for (i, block) in w.chunks_exact_mut(18).enumerate() {
            block[..2].copy_from_slice(&f32_to_f16((i % 17) as f32 / 41.0 - 0.14).to_le_bytes());
        }
        for seq in 1..=11 {
            let mut y = vec![f32::NAN; seq * rows];
            gemm_q4_0_f32_par(&w, &x, &mut y, seq, rows, cols, Some(&pool));
            for t in (seq / 4 * 4)..seq {
                let mut expected = vec![0.0; rows];
                gemv_q4_0_f32_simd(&w, &x[t * cols..], &mut expected, rows, cols);
                assert_eq!(&y[t * rows..(t + 1) * rows], &expected);
            }
        }
    }

    #[test]
    fn gguf_tiles_match_four_token_and_gemv_references() {
        let pool = ECoreThreadPool::new(Some(4));
        let (seq, rows, cols) = (15, 67, 96);
        let x = inputs(seq * cols);
        for stride in [18, 34] {
            let row_bytes = stride * (cols / 32);
            let mut w: Vec<_> = (0..rows * row_bytes).map(|i| (i * 73) as u8).collect();
            for (i, block) in w.chunks_exact_mut(stride).enumerate() {
                block[..2].copy_from_slice(&f32_to_f16((i % 13) as f32 / 39.0 - 0.12).to_le_bytes());
            }
            let mut got = vec![f32::NAN; seq * rows];
            let kernel = if stride == 18 { gemm_q4_0_f32_par } else { gemm_q8_0_f32_par };
            kernel(&w, &x, &mut got, seq, rows, cols, Some(&pool));
            for r in 0..rows {
                let row = &w[r * row_bytes..(r + 1) * row_bytes];
                for t in (0..seq).step_by(4) {
                    let count = (seq - t).min(4);
                    let mut expected = [0.0; 4];
                    kernel(row, &x[t * cols..], &mut expected, count, 1, cols, None);
                    for l in 0..count {
                        assert_eq!(got[(t + l) * rows + r].to_bits(), expected[l].to_bits());
                    }
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn synthetic_dispatch_timings() {
        let pool = ECoreThreadPool::new(None);
        let workers = pool.worker_count();
        let measure = |name: &str| {
            let hits = AtomicUsize::new(0);
            let mut ns = [0u128; 4096];
            for value in &mut ns {
                let start = std::time::Instant::now();
                pool.parallel_for(2, 1, |lo, hi| {
                    hits.fetch_add(hi - lo, Ordering::Relaxed);
                });
                *value = start.elapsed().as_nanos();
            }
            assert_eq!(hits.into_inner(), ns.len() * 2);
            ns.sort_unstable();
            println!("{name} workers={workers} ns p50={} p99={} max={}",
                ns[ns.len() / 2], ns[ns.len() * 99 / 100], ns[ns.len() - 1]);
        };
        measure("available");
        let barrier = std::sync::Barrier::new(workers);
        pool.parallel_for(workers, 1, |lo, _| {
            barrier.wait();
            if lo == 0 {
                measure("occupied");
            }
            barrier.wait();
        });
    }

    #[test]
    fn test_ecore_thread_pool_parallel_for_and_mask() {
        let mask = detect_windows_e_core_mask();
        let pool = ECoreThreadPool::new(Some(4));
        println!(
            "[cpu_simd] avx2_fma={} f16c={} e_core_mask={:?} workers={}",
            has_avx2_fma(),
            has_avx2_fma_f16c(),
            mask.map(|m| format!("0x{m:x} ({} logical)", m.count_ones())),
            pool.worker_count()
        );
        let total = 1000usize;
        let sum = AtomicUsize::new(0);
        pool.parallel_for(total, 17, |s, e| {
            let mut local = 0usize;
            for i in s..e {
                local += i;
            }
            sum.fetch_add(local, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), total * (total - 1) / 2);
    }

    #[test]
    fn test_hybrid_cpu_set_mask_parsing_and_lane_pools() {
        fn rec(lpi: u8, core_idx: u8, eff: u8) -> [u8; 32] {
            let mut r = [0u8; 32];
            r[0..4].copy_from_slice(&32u32.to_le_bytes());
            r[8..12].copy_from_slice(&(256u32 + lpi as u32).to_le_bytes());
            r[14] = lpi;
            r[15] = core_idx;
            r[18] = eff;
            r
        }

        // Hybrid 8P (16 HT threads) + 16E (16 threads)
        let mut raw_hybrid = Vec::new();
        for p in 0u8..8 {
            raw_hybrid.extend_from_slice(&rec(p * 2, p, 1));
            raw_hybrid.extend_from_slice(&rec(p * 2 + 1, p, 1));
        }
        for e in 0u8..16 {
            raw_hybrid.extend_from_slice(&rec(16 + e, 8 + e, 0));
        }
        let masks = parse_hybrid_masks_from_cpu_sets(&raw_hybrid).expect("hybrid masks");
        assert_eq!(masks.p_mask, 0x0000_FFFF);
        assert_eq!(masks.e_mask, 0xFFFF_0000);
        assert_eq!(masks.physical_p_cores, 8);
        assert_eq!(masks.logical_e_cores, 16);
        assert_eq!(
            select_lane_worker_count(WorkerLane::Realtime, Some(masks), 32, None),
            8
        );
        assert_eq!(
            select_lane_worker_count(WorkerLane::Background, Some(masks), 32, None),
            16
        );
        assert_eq!(
            select_lane_worker_count(WorkerLane::Realtime, Some(masks), 32, Some(3)),
            3
        );

        // Symmetric 16-thread CPU -> None hybrid masks, balanced half-logical fallback
        let mut raw_sym = Vec::new();
        for i in 0u8..16 {
            raw_sym.extend_from_slice(&rec(i, i / 2, 0));
        }
        assert_eq!(parse_hybrid_masks_from_cpu_sets(&raw_sym), None);
        assert_eq!(
            select_lane_worker_count(WorkerLane::Realtime, None, 16, None),
            8
        );
        assert_eq!(
            select_lane_worker_count(WorkerLane::Background, None, 16, None),
            8
        );

        // Multi-group (>64 logical CPUs): P-cores in Group 0, E-cores in Group 1
        fn rec_group(id: u32, group: u16, lpi: u8, core_idx: u8, eff: u8) -> [u8; 32] {
            let mut r = [0u8; 32];
            r[0..4].copy_from_slice(&32u32.to_le_bytes());
            r[8..12].copy_from_slice(&id.to_le_bytes());
            r[12..14].copy_from_slice(&group.to_le_bytes());
            r[14] = lpi;
            r[15] = core_idx;
            r[18] = eff;
            r
        }
        let mut raw_multigroup = Vec::new();
        for p in 0u8..8 {
            raw_multigroup.extend_from_slice(&rec_group(100 + p as u32, 0, p, p, 1));
        }
        for e in 0u8..12 {
            raw_multigroup.extend_from_slice(&rec_group(200 + e as u32, 1, e, e, 0));
        }
        let mg_topo = parse_hybrid_topology_from_cpu_sets(&raw_multigroup)
            .expect("multi-group hybrid topology must parse cleanly");
        assert_eq!(mg_topo.p_cpu_set_ids.len(), 8);
        assert_eq!(mg_topo.e_cpu_set_ids.len(), 12);
        assert_eq!(mg_topo.p_mask_group0, Some(0xFF));
        assert_eq!(mg_topo.e_mask_group0, None);
        assert_eq!(
            select_lane_worker_count_from_topology(
                WorkerLane::Realtime,
                Some(&mg_topo),
                None,
                80,
                None,
            ),
            8
        );
        assert_eq!(
            select_lane_worker_count_from_topology(
                WorkerLane::Background,
                Some(&mg_topo),
                None,
                80,
                None,
            ),
            12
        );

        // Fallback Group-0 E-core mask (when CPU Set topology is unavailable) never oversubscribes
        assert_eq!(
            select_lane_worker_count_from_topology(
                WorkerLane::Background,
                None,
                Some(0b1111_0000),
                32,
                None,
            ),
            4
        );

        // Exercise both Realtime and Background lane pools concurrently with zero deadlocks
        let rt_pool = ECoreThreadPool::new_for_lane(WorkerLane::Realtime, Some(2));
        let bg_pool = ECoreThreadPool::new_for_lane(WorkerLane::Background, Some(2));
        assert_eq!(rt_pool.lane(), WorkerLane::Realtime);
        assert_eq!(bg_pool.lane(), WorkerLane::Background);
        let rt_sum = AtomicUsize::new(0);
        let bg_sum = AtomicUsize::new(0);
        thread::scope(|s| {
            s.spawn(|| {
                rt_pool.parallel_for(256, 8, |lo, hi| {
                    rt_sum.fetch_add((lo..hi).sum::<usize>(), Ordering::Relaxed);
                });
            });
            s.spawn(|| {
                bg_pool.parallel_for(256, 8, |lo, hi| {
                    bg_sum.fetch_add((lo..hi).sum::<usize>(), Ordering::Relaxed);
                });
            });
        });
        assert_eq!(rt_sum.into_inner(), 256 * 255 / 2);
        assert_eq!(bg_sum.into_inner(), 256 * 255 / 2);
    }
}
