//! Pure Rust codecs & verifiers matching `w4m_format.py` bit-for-bit:
//!   - IEEE-754 f16 <-> f32 helpers (zero extra dependency)
//!   - GGML `Q6_K` (256 elems -> 210B) & `Q8_0` (32 elems -> 34B)
//!   - Bounded 7-bit canonical Huffman `HuffQ3`, `HuffQ4`, & `HuffQ5MagSign` (128B LUT + 16B sentinel)

use anyhow::{bail, Result};
use bytemuck::pod_read_unaligned;

use crate::w4m::{
    align_up_usize, ExpertSlabHeader, WeightCodec, GROUP_SIZE, HUFF_LUT_SIZE, HUFF_MAX_LEN,
    QUANT_GUARD_BYTES,
};

pub const Q6_K_BLOCK_SIZE: usize = 256;
pub const Q6_K_BLOCK_BYTES: usize = 210;
pub const Q8_0_BLOCK_SIZE: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) >> 15) & 1;
    let exp = ((bits as u32) >> 10) & 0x1F;
    let mant = (bits as u32) & 0x3FF;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            (sign << 31) | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | 0x7F80_0000 | (mant << 13)
    } else {
        (sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let b = val.to_bits();
    let sign = ((b >> 31) & 1) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x7F_FFFF;
    if exp == 255 {
        return (sign << 15) | 0x7C00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return (sign << 15) | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign << 15;
        }
        let shift = (14 - e) as u32;
        let m = mant | 0x80_0000;
        let rounded = (m + ((1 << (shift - 1)) - 1) + ((m >> shift) & 1)) >> shift;
        return (sign << 15) | rounded as u16;
    }
    let rounded = mant + 0xfff + ((mant >> 13) & 1);
    let (e_out, m_out) = if rounded >= 0x80_0000 {
        (e + 1, 0)
    } else {
        (e, rounded >> 13)
    };
    if e_out >= 31 {
        (sign << 15) | 0x7C00
    } else {
        (sign << 15) | ((e_out as u16) << 10) | (m_out as u16)
    }
}

pub fn dequantize_q8_0(raw: &[u8], numel: usize) -> Result<Vec<f32>> {
    validate_q8_0(raw, numel)?;
    let mut out = vec![0.0f32; numel];
    decode_q8_0_blocks(raw, &mut out);
    Ok(out)
}

fn validate_q8_0(raw: &[u8], numel: usize) -> Result<()> {
    if numel % Q8_0_BLOCK_SIZE != 0 {
        bail!("Q8_0 numel ({numel}) must be divisible by {Q8_0_BLOCK_SIZE}");
    }
    let n_blocks = numel / Q8_0_BLOCK_SIZE;
    if raw.len() != n_blocks * Q8_0_BLOCK_BYTES {
        bail!(
            "Q8_0 byte len mismatch: got {}, expected {}",
            raw.len(),
            n_blocks * Q8_0_BLOCK_BYTES
        );
    }
    Ok(())
}

pub(crate) fn decode_q8_0_blocks(raw: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % Q8_0_BLOCK_SIZE, 0);
    debug_assert_eq!(raw.len(), (out.len() / Q8_0_BLOCK_SIZE) * Q8_0_BLOCK_BYTES);
    for b in 0..out.len() / Q8_0_BLOCK_SIZE {
        let blk = &raw[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for i in 0..Q8_0_BLOCK_SIZE {
            out[b * Q8_0_BLOCK_SIZE + i] = d * (blk[2 + i] as i8 as f32);
        }
    }
}

pub fn dequantize_q6_k(raw: &[u8], numel: usize) -> Result<Vec<f32>> {
    validate_q6_k(raw, numel)?;
    let mut out = vec![0.0f32; numel];
    decode_q6_k_blocks(raw, &mut out);
    Ok(out)
}

fn validate_q6_k(raw: &[u8], numel: usize) -> Result<()> {
    if numel % Q6_K_BLOCK_SIZE != 0 {
        bail!("Q6_K numel ({numel}) must be divisible by {Q6_K_BLOCK_SIZE}");
    }
    let n_blocks = numel / Q6_K_BLOCK_SIZE;
    if raw.len() != n_blocks * Q6_K_BLOCK_BYTES {
        bail!(
            "Q6_K byte len mismatch: got {}, expected {}",
            raw.len(),
            n_blocks * Q6_K_BLOCK_BYTES
        );
    }
    Ok(())
}

pub(crate) fn decode_q6_k_blocks(raw: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % Q6_K_BLOCK_SIZE, 0);
    debug_assert_eq!(raw.len(), (out.len() / Q6_K_BLOCK_SIZE) * Q6_K_BLOCK_BYTES);
    for b in 0..out.len() / Q6_K_BLOCK_SIZE {
        let blk = &raw[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let dst = &mut out[b * Q6_K_BLOCK_SIZE..(b + 1) * Q6_K_BLOCK_SIZE];

        for half in 0..2 {
            let ql_l = &ql[half * 64..half * 64 + 32];
            let ql_h = &ql[half * 64 + 32..half * 64 + 64];
            let qh_h = &qh[half * 32..half * 32 + 32];
            let sc_base = half * 8;
            let dst_h = &mut dst[half * 128..(half + 1) * 128];
            for l in 0..32 {
                let is_idx = l / 16;
                let q1 = ((ql_l[l] & 0x0F) | (((qh_h[l]) & 0x03) << 4)) as i32 - 32;
                let q2 = ((ql_h[l] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)) as i32 - 32;
                let q3 = ((ql_l[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i32 - 32;
                let q4 = ((ql_h[l] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i32 - 32;

                dst_h[l] = d * (scales[sc_base + is_idx] as i8 as f32) * (q1 as f32);
                dst_h[32 + l] = d * (scales[sc_base + is_idx + 2] as i8 as f32) * (q2 as f32);
                dst_h[64 + l] = d * (scales[sc_base + is_idx + 4] as i8 as f32) * (q3 as f32);
                dst_h[96 + l] = d * (scales[sc_base + is_idx + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }
}

pub fn dequantize_with_group_scales(q: &[i8], scales_f16: &[u16], rows: usize, cols: usize) -> Result<Vec<f32>> {
    if cols % GROUP_SIZE != 0 {
        bail!("cols ({cols}) must be divisible by {GROUP_SIZE}");
    }
    let n_groups = cols / GROUP_SIZE;
    if q.len() != rows * cols || scales_f16.len() != rows * n_groups {
        bail!("group scale shape mismatch");
    }
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for g in 0..n_groups {
            let sc = f16_to_f32(scales_f16[r * n_groups + g]);
            let base = r * cols + g * GROUP_SIZE;
            for i in 0..GROUP_SIZE {
                out[base + i] = (q[base + i] as f32) * sc;
            }
        }
    }
    Ok(out)
}

/// Validate a 128-byte bounded 7-bit canonical Huffman LUT (every entry length in 1..=7).
pub fn validate_huff_lut(lut: &[u8]) -> Result<()> {
    if lut.len() != HUFF_LUT_SIZE {
        bail!("Huffman LUT must be {HUFF_LUT_SIZE} bytes, got {}", lut.len());
    }
    for (i, &entry) in lut.iter().enumerate() {
        let clen = (entry >> 4) as usize;
        if !(1..=HUFF_MAX_LEN).contains(&clen) {
            bail!("invalid Huffman LUT code length {clen} at slot {i}");
        }
    }
    Ok(())
}

/// Decode MSB-first bounded 7-bit Huffman symbol stream using 128B LUT.
pub fn decode_huff_symbols(
    huff_bytes: &[u8],
    lut: &[u8],
    row_offsets: &[u32],
    rows: usize,
    cols: usize,
    strict_uint4_guard: bool,
) -> Result<Vec<u8>> {
    validate_huff_lut(lut)?;
    if rows == 0 || cols == 0 || row_offsets.len() != rows {
        bail!("row_offsets len ({}) != rows ({rows})", row_offsets.len());
    }
    if huff_bytes.len() < QUANT_GUARD_BYTES {
        bail!("huff_bytes missing 16B trailing zero guard");
    }
    if strict_uint4_guard {
        if huff_bytes.len() % QUANT_GUARD_BYTES != 0 {
            bail!("huff_bytes must be 16B aligned");
        }
        if huff_bytes[huff_bytes.len() - QUANT_GUARD_BYTES..].iter().any(|&b| b != 0) {
            bail!("huff_bytes trailing 16B sentinel must be all zeros");
        }
    }

    let limit = (huff_bytes.len() - QUANT_GUARD_BYTES) * 8;
    let count = rows.checked_mul(cols).filter(|&n| n <= limit).ok_or_else(|| anyhow::anyhow!("short Huffman payload"))?;
    let mut out = vec![0u8; count];
    for r in 0..rows {
        let start_bit = row_offsets[r] as usize;
        let end = row_offsets.get(r+1).map_or(limit,|&v| v as usize);
        if start_bit >= end || end > limit { bail!("invalid Huffman row {r}"); }
        let mut byte_pos = start_bit / 8;
        let bit_pos = start_bit & 7;
        if strict_uint4_guard && byte_pos + QUANT_GUARD_BYTES > huff_bytes.len() {
            bail!("uint4 start out of bounds at row {r}");
        }
        let mut bitbuf = 0u32;
        let mut nbits = 0usize;
        if bit_pos != 0 {
            bitbuf = (huff_bytes[byte_pos] as u32) & ((1u32 << (8 - bit_pos)) - 1);
            nbits = 8 - bit_pos;
            byte_pos += 1;
        }
        let dst = &mut out[r * cols..(r + 1) * cols];
        for slot in dst.iter_mut() {
            while nbits < HUFF_MAX_LEN {
                let next_b = huff_bytes[byte_pos] as u32;
                bitbuf = (bitbuf << 8) | next_b;
                nbits += 8;
                byte_pos += 1;
            }
            let peek = ((bitbuf >> (nbits - HUFF_MAX_LEN)) & 0x7F) as usize;
            let entry = lut[peek];
            let clen = (entry >> 4) as usize;
            let sym = entry & 0x0F;
            *slot = sym;
            nbits -= clen;
            if byte_pos * 8 - nbits > end { bail!("Huffman row {r} crosses boundary"); }
            bitbuf &= (1u32 << nbits) - 1;
        }
    }
    Ok(out)
}

pub fn decode_huff_q4_i8(
    huff_bytes: &[u8],
    lut: &[u8],
    row_offsets: &[u32],
    rows: usize,
    cols: usize,
) -> Result<Vec<i8>> {
    let syms = decode_huff_symbols(huff_bytes, lut, row_offsets, rows, cols, true)?;
    Ok(syms.into_iter().map(|s| (s as i8) - 8).collect())
}

/// Decode `HuffQ3` (codec=32) symmetric 3-bit quantized weights (`q in [-3..+3]`,
/// stored as symbols `sym = q + 4` in `0..=7`, decoded via `(sym as i8) - 4`).
pub fn decode_huff_q3_i8(
    huff_bytes: &[u8],
    lut: &[u8],
    row_offsets: &[u32],
    rows: usize,
    cols: usize,
) -> Result<Vec<i8>> {
    let syms = decode_huff_symbols(huff_bytes, lut, row_offsets, rows, cols, true)?;
    for &s in &syms {
        if s > 7 {
            bail!("HuffQ3 symbol {s} out of 3-bit range 0..=7");
        }
    }
    Ok(syms.into_iter().map(|s| (s as i8) - 4).collect())
}

/// Fixed 3-bit uniform canonical Huffman LUT (128B) mapping 3-bit codes `000..111` to symbols `0..7`.
pub fn fixed_uniform_huff_q3_lut() -> [u8; HUFF_LUT_SIZE] {
    let mut lut = [0u8; HUFF_LUT_SIZE];
    for peek in 0..HUFF_LUT_SIZE {
        let sym = (peek >> 4) as u8; // top 3 bits of 7-bit peek
        lut[peek] = (3u8 << 4) | (sym & 0x07);
    }
    lut
}

/// Encode `HuffQ3` (`q in [-4..+3]`, typically `[-3..+3]`) with a 3-bit uniform LUT
/// into `(huff_bytes_with_16b_zero_guard, row_bit_offsets)` matching `w4m_format.py`.
pub fn encode_huff_q3_uniform(
    q_i8: &[i8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u32>)> {
    if rows == 0 || cols == 0 || q_i8.len() != rows * cols {
        bail!("encode_huff_q3_uniform shape mismatch: len={}, rows={rows}, cols={cols}", q_i8.len());
    }
    let mut row_offsets = Vec::with_capacity(rows);
    let mut out = Vec::new();
    let mut cur_byte = 0u8;
    let mut used_bits = 0u8;
    let mut total_bits = 0u32;

    for r in 0..rows {
        row_offsets.push(total_bits);
        for c in 0..cols {
            let q = q_i8[r * cols + c];
            if !(-4..=3).contains(&q) {
                bail!("HuffQ3 value {q} outside [-4..=3]");
            }
            let sym = (q + 4) as u8;
            for b in (0..3).rev() {
                cur_byte = (cur_byte << 1) | ((sym >> b) & 1);
                used_bits += 1;
                total_bits += 1;
                if used_bits == 8 {
                    out.push(cur_byte);
                    cur_byte = 0;
                    used_bits = 0;
                }
            }
        }
    }
    if used_bits > 0 {
        out.push(cur_byte << (8 - used_bits));
    }
    let padded = align_up_usize(out.len(), QUANT_GUARD_BYTES);
    out.resize(padded + QUANT_GUARD_BYTES, 0);
    Ok((out, row_offsets))
}

/// Pack a complete `HuffQ3` (codec=32) `ExpertSlab` with `residence_tier` in `_reserved[0]`.
pub fn pack_huff_q3_expert_slab(
    gu_q: &[i8],
    gu_scales_f16: &[u16],
    dn_q: &[i8],
    dn_scales_f16: &[u16],
    meta: HuffQ3SlabMeta,
) -> Result<Vec<u8>> {
    let gu_rows = 2 * meta.inter;
    let gu_cols = meta.hidden;
    let dn_rows = meta.hidden;
    let dn_cols = meta.inter;
    if gu_cols % GROUP_SIZE != 0 || dn_cols % GROUP_SIZE != 0 {
        bail!("HuffQ3 dimensions must be divisible by {GROUP_SIZE}");
    }
    if gu_scales_f16.len() != gu_rows * (gu_cols / GROUP_SIZE)
        || dn_scales_f16.len() != dn_rows * (dn_cols / GROUP_SIZE)
    {
        bail!("HuffQ3 scale count mismatch");
    }
    let (gu_huff, gu_offs) = encode_huff_q3_uniform(gu_q, gu_rows, gu_cols)?;
    let (dn_huff, dn_offs) = encode_huff_q3_uniform(dn_q, dn_rows, dn_cols)?;

    let mut slab = vec![0u8; 64];
    let push_aligned_16 = |buf: &mut Vec<u8>, bytes: &[u8]| -> u32 {
        let off = buf.len() as u32;
        buf.extend_from_slice(bytes);
        let next = align_up_usize(buf.len(), 16);
        buf.resize(next, 0);
        off
    };

    let gu_sc_bytes: Vec<u8> = gu_scales_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let gu_off_bytes: Vec<u8> = gu_offs.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dn_sc_bytes: Vec<u8> = dn_scales_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dn_off_bytes: Vec<u8> = dn_offs.iter().flat_map(|v| v.to_le_bytes()).collect();

    let gate_up_scales_off = push_aligned_16(&mut slab, &gu_sc_bytes);
    let gate_up_tile_offs_off = push_aligned_16(&mut slab, &gu_off_bytes);
    let gate_up_huff_off = push_aligned_16(&mut slab, &gu_huff);
    let down_scales_off = push_aligned_16(&mut slab, &dn_sc_bytes);
    let down_tile_offs_off = push_aligned_16(&mut slab, &dn_off_bytes);
    let down_huff_off = push_aligned_16(&mut slab, &dn_huff);
    slab.extend_from_slice(&[0u8; QUANT_GUARD_BYTES]);

    let hdr = ExpertSlabHeader {
        gate_up_scales_off,
        gate_up_tile_offs_off,
        gate_up_huff_off,
        gate_up_sign_off: 0,
        down_scales_off,
        down_tile_offs_off,
        down_huff_off,
        down_sign_off: 0,
        gate_up_words: (gu_huff.len() / 4) as u32,
        down_words: (dn_huff.len() / 4) as u32,
        codebook_id: meta.codebook_id,
        codec: WeightCodec::HuffQ3 as u16,
        _reserved: [meta.residence_tier as u32, 0, 0, 0, 0],
    };
    slab[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
    Ok(slab)
}

/// Typed geometry & header metadata for uniform Huffman slab packers (keeps parameter count <= 5).
#[derive(Clone, Copy, Debug)]
pub struct HuffQ3SlabMeta {
    pub hidden: usize,
    pub inter: usize,
    pub codebook_id: u16,
    pub residence_tier: u8,
}

/// Fixed 4-bit uniform canonical Huffman LUT (128B) mapping 4-bit codes `0000..1111` to symbols `0..15`.
/// Used for deterministic synthetic `HuffQ4` and `HuffQ5MagSign` slabs in tests.
pub fn fixed_uniform_huff_4bit_lut() -> [u8; HUFF_LUT_SIZE] {
    let mut lut = [0u8; HUFF_LUT_SIZE];
    for (peek, slot) in lut.iter_mut().enumerate() {
        let sym = (peek >> 3) as u8;
        *slot = (4u8 << 4) | (sym & 0x0F);
    }
    lut
}

fn encode_huff_q4_uniform(q_i8: &[i8], rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<u32>)> {
    if rows == 0 || cols == 0 || cols % 2 != 0 || q_i8.len() != rows * cols {
        bail!("encode_huff_q4_uniform shape mismatch: len={}, rows={rows}, cols={cols}", q_i8.len());
    }
    let mut row_offsets = Vec::with_capacity(rows);
    let mut out = Vec::with_capacity(rows * (cols / 2) + 2 * QUANT_GUARD_BYTES);
    let mut total_bits = 0u32;
    for r in 0..rows {
        row_offsets.push(total_bits);
        for c in (0..cols).step_by(2) {
            let q0 = q_i8[r * cols + c];
            let q1 = q_i8[r * cols + c + 1];
            if !(-8..=7).contains(&q0) || !(-8..=7).contains(&q1) {
                bail!("HuffQ4 value ({q0}, {q1}) outside [-8..=7]");
            }
            let s0 = (q0 + 8) as u8;
            let s1 = (q1 + 8) as u8;
            out.push((s0 << 4) | (s1 & 0x0F));
            total_bits += 8;
        }
    }
    let padded = align_up_usize(out.len(), QUANT_GUARD_BYTES);
    out.resize(padded + QUANT_GUARD_BYTES, 0);
    Ok((out, row_offsets))
}

fn encode_huff_q5_magsign_uniform(
    q_i8: &[i8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u32>, Vec<u32>)> {
    if rows == 0 || cols == 0 || cols % 2 != 0 || q_i8.len() != rows * cols {
        bail!("encode_huff_q5_magsign_uniform shape mismatch: len={}, rows={rows}, cols={cols}", q_i8.len());
    }
    let mut huff_offs = Vec::with_capacity(rows);
    let mut sign_offs = Vec::with_capacity(rows);
    let mut huff = Vec::with_capacity(rows * (cols / 2) + 2 * QUANT_GUARD_BYTES);
    let mut sign = Vec::new();
    let mut huff_bits = 0u32;
    let mut sign_bits = 0u32;
    let mut cur_sign = 0u8;
    let mut sign_used = 0u8;

    for r in 0..rows {
        huff_offs.push(huff_bits);
        sign_offs.push(sign_bits);
        for c in (0..cols).step_by(2) {
            let pair = [q_i8[r * cols + c], q_i8[r * cols + c + 1]];
            for &q in &pair {
                if !(-15..=15).contains(&q) {
                    bail!("HuffQ5MagSign value {q} outside [-15..=15]");
                }
                if q != 0 {
                    cur_sign = (cur_sign << 1) | u8::from(q < 0);
                    sign_used += 1;
                    sign_bits += 1;
                    if sign_used == 8 {
                        sign.push(cur_sign);
                        cur_sign = 0;
                        sign_used = 0;
                    }
                }
            }
            let m0 = pair[0].unsigned_abs();
            let m1 = pair[1].unsigned_abs();
            huff.push((m0 << 4) | (m1 & 0x0F));
            huff_bits += 8;
        }
    }
    if sign_used > 0 {
        sign.push(cur_sign << (8 - sign_used));
    }
    let h_padded = align_up_usize(huff.len(), QUANT_GUARD_BYTES);
    huff.resize(h_padded + QUANT_GUARD_BYTES, 0);
    let s_padded = align_up_usize(sign.len(), QUANT_GUARD_BYTES);
    sign.resize(s_padded + QUANT_GUARD_BYTES, 0);
    Ok((huff, sign, huff_offs, sign_offs))
}

/// Pack a complete `HuffQ4` (codec=30) `ExpertSlab` using the 4-bit uniform canonical LUT.
pub fn pack_huff_q4_uniform_expert_slab(
    gu_q: &[i8],
    gu_scales_f16: &[u16],
    dn_q: &[i8],
    dn_scales_f16: &[u16],
    meta: HuffQ3SlabMeta,
) -> Result<Vec<u8>> {
    let gu_rows = 2 * meta.inter;
    let gu_cols = meta.hidden;
    let dn_rows = meta.hidden;
    let dn_cols = meta.inter;
    if gu_cols % GROUP_SIZE != 0 || dn_cols % GROUP_SIZE != 0 {
        bail!("HuffQ4 dimensions must be divisible by {GROUP_SIZE}");
    }
    if gu_scales_f16.len() != gu_rows * (gu_cols / GROUP_SIZE)
        || dn_scales_f16.len() != dn_rows * (dn_cols / GROUP_SIZE)
    {
        bail!("HuffQ4 scale count mismatch");
    }
    let (gu_huff, gu_offs) = encode_huff_q4_uniform(gu_q, gu_rows, gu_cols)?;
    let (dn_huff, dn_offs) = encode_huff_q4_uniform(dn_q, dn_rows, dn_cols)?;

    let mut slab = vec![0u8; 64];
    let push_aligned_16 = |buf: &mut Vec<u8>, bytes: &[u8]| -> u32 {
        let off = buf.len() as u32;
        buf.extend_from_slice(bytes);
        let next = align_up_usize(buf.len(), 16);
        buf.resize(next, 0);
        off
    };

    let gu_sc_bytes: Vec<u8> = gu_scales_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let gu_off_bytes: Vec<u8> = gu_offs.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dn_sc_bytes: Vec<u8> = dn_scales_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dn_off_bytes: Vec<u8> = dn_offs.iter().flat_map(|v| v.to_le_bytes()).collect();

    let gate_up_scales_off = push_aligned_16(&mut slab, &gu_sc_bytes);
    let gate_up_tile_offs_off = push_aligned_16(&mut slab, &gu_off_bytes);
    let gate_up_huff_off = push_aligned_16(&mut slab, &gu_huff);
    let down_scales_off = push_aligned_16(&mut slab, &dn_sc_bytes);
    let down_tile_offs_off = push_aligned_16(&mut slab, &dn_off_bytes);
    let down_huff_off = push_aligned_16(&mut slab, &dn_huff);
    slab.extend_from_slice(&[0u8; QUANT_GUARD_BYTES]);

    let hdr = ExpertSlabHeader {
        gate_up_scales_off,
        gate_up_tile_offs_off,
        gate_up_huff_off,
        gate_up_sign_off: 0,
        down_scales_off,
        down_tile_offs_off,
        down_huff_off,
        down_sign_off: 0,
        gate_up_words: (gu_huff.len() / 4) as u32,
        down_words: (dn_huff.len() / 4) as u32,
        codebook_id: meta.codebook_id,
        codec: WeightCodec::HuffQ4 as u16,
        _reserved: [meta.residence_tier as u32, 0, 0, 0, 0],
    };
    slab[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
    Ok(slab)
}

/// Pack a complete `HuffQ5MagSign` (codec=31) `ExpertSlab` using the 4-bit uniform canonical LUT.
pub fn pack_huff_q5_magsign_uniform_expert_slab(
    gu_q: &[i8],
    gu_scales_f16: &[u16],
    dn_q: &[i8],
    dn_scales_f16: &[u16],
    meta: HuffQ3SlabMeta,
) -> Result<Vec<u8>> {
    let gu_rows = 2 * meta.inter;
    let gu_cols = meta.hidden;
    let dn_rows = meta.hidden;
    let dn_cols = meta.inter;
    if gu_cols % GROUP_SIZE != 0 || dn_cols % GROUP_SIZE != 0 {
        bail!("HuffQ5MagSign dimensions must be divisible by {GROUP_SIZE}");
    }
    if gu_scales_f16.len() != gu_rows * (gu_cols / GROUP_SIZE)
        || dn_scales_f16.len() != dn_rows * (dn_cols / GROUP_SIZE)
    {
        bail!("HuffQ5MagSign scale count mismatch");
    }
    let (gu_huff, gu_sign, gu_h_offs, gu_s_offs) =
        encode_huff_q5_magsign_uniform(gu_q, gu_rows, gu_cols)?;
    let (dn_huff, dn_sign, dn_h_offs, dn_s_offs) =
        encode_huff_q5_magsign_uniform(dn_q, dn_rows, dn_cols)?;

    let mut slab = vec![0u8; 64];
    let push_aligned_16 = |buf: &mut Vec<u8>, bytes: &[u8]| -> u32 {
        let off = buf.len() as u32;
        buf.extend_from_slice(bytes);
        let next = align_up_usize(buf.len(), 16);
        buf.resize(next, 0);
        off
    };

    let gu_sc_bytes: Vec<u8> = gu_scales_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let gu_off_bytes: Vec<u8> = gu_h_offs
        .iter()
        .chain(gu_s_offs.iter())
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let dn_sc_bytes: Vec<u8> = dn_scales_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dn_off_bytes: Vec<u8> = dn_h_offs
        .iter()
        .chain(dn_s_offs.iter())
        .flat_map(|v| v.to_le_bytes())
        .collect();

    let gate_up_scales_off = push_aligned_16(&mut slab, &gu_sc_bytes);
    let gate_up_tile_offs_off = push_aligned_16(&mut slab, &gu_off_bytes);
    let gate_up_huff_off = push_aligned_16(&mut slab, &gu_huff);
    let gate_up_sign_off = push_aligned_16(&mut slab, &gu_sign);
    let down_scales_off = push_aligned_16(&mut slab, &dn_sc_bytes);
    let down_tile_offs_off = push_aligned_16(&mut slab, &dn_off_bytes);
    let down_huff_off = push_aligned_16(&mut slab, &dn_huff);
    let down_sign_off = push_aligned_16(&mut slab, &dn_sign);
    slab.extend_from_slice(&[0u8; QUANT_GUARD_BYTES]);

    let hdr = ExpertSlabHeader {
        gate_up_scales_off,
        gate_up_tile_offs_off,
        gate_up_huff_off,
        gate_up_sign_off,
        down_scales_off,
        down_tile_offs_off,
        down_huff_off,
        down_sign_off,
        gate_up_words: (gu_huff.len() / 4) as u32,
        down_words: (dn_huff.len() / 4) as u32,
        codebook_id: meta.codebook_id,
        codec: WeightCodec::HuffQ5MagSign as u16,
        _reserved: [meta.residence_tier as u32, 0, 0, 0, 0],
    };
    slab[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
    Ok(slab)
}

pub fn decode_huff_q5_magsign_i8(
    huff_bytes: &[u8],
    sign_bytes: &[u8],
    lut: &[u8],
    row_huff_offs: &[u32],
    row_sign_offs: &[u32],
    rows: usize,
    cols: usize,
) -> Result<Vec<i8>> {
    if row_sign_offs.len() != rows {
        bail!("row_sign_offs len ({}) != rows ({rows})", row_sign_offs.len());
    }
    if sign_bytes.len() % 16 != 0 || sign_bytes.len() < QUANT_GUARD_BYTES
        || sign_bytes[sign_bytes.len() - QUANT_GUARD_BYTES..].iter().any(|&b| b != 0)
    {
        bail!("sign_bytes missing valid 16B zero sentinel");
    }
    let mags = decode_huff_symbols(huff_bytes, lut, row_huff_offs, rows, cols, true)?;
    let mut out = vec![0i8; rows * cols];
    for r in 0..rows {
        let limit = (sign_bytes.len() - QUANT_GUARD_BYTES) * 8;
        let end = row_sign_offs.get(r+1).map_or(limit,|&v| v as usize);
        if row_sign_offs[r] as usize > end || end > limit { bail!("invalid sign row {r}"); }
        let mut byte_pos = (row_sign_offs[r] as usize) / 8;
        let mut bit_off = (row_sign_offs[r] as usize) & 7;
        for c in 0..cols {
            let mag = mags[r * cols + c] as i8;
            if mag != 0 {
                if byte_pos * 8 + bit_off >= end { bail!("sign row {r} crosses boundary"); }
                let sgn = ((sign_bytes[byte_pos] >> (7 - bit_off)) & 1) as i8;
                out[r * cols + c] = if sgn != 0 { -mag } else { mag };
                bit_off += 1;
                if bit_off == 8 {
                    bit_off = 0;
                    byte_pos += 1;
                }
            }
        }
    }
    Ok(out)
}

/// Validate the exact section layout before deriving pointers for CUDA or the reference decoder.
pub(crate) fn slab_layout(slab: &[u8], hidden: usize, inter: usize, lut_bytes: usize) -> Result<ExpertSlabHeader> {
    if slab.len() < 80 || slab.len() % 16 != 0 || !slab.ends_with(&[0;16])
        || hidden == 0 || inter == 0 || hidden % GROUP_SIZE != 0 || inter % GROUP_SIZE != 0
        || hidden.checked_mul(inter).is_none_or(|n| n > u32::MAX as usize) {
        bail!("invalid expert dimensions or guard");
    }
    let h: ExpertSlabHeader = pod_read_unaligned(&slab[..64]);
    let codec = WeightCodec::from_u16(h.codec)?;
    if codec.is_retired() {
        bail!("unsupported retired expert codec {:?}", codec);
    }
    let signed = codec == WeightCodec::HuffQ5MagSign;
    if h.gate_up_scales_off != 64 { bail!("invalid gate scales"); }
    for (rows, cols, sc, offsets, data, signs, words, end) in [
        (2*inter,hidden,h.gate_up_scales_off,h.gate_up_tile_offs_off,h.gate_up_huff_off,h.gate_up_sign_off,h.gate_up_words,h.down_scales_off as usize),
        (hidden,inter,h.down_scales_off,h.down_tile_offs_off,h.down_huff_off,h.down_sign_off,h.down_words,slab.len()-16),
    ] {
        let after_sc = align_up_usize(sc as usize + rows*cols/GROUP_SIZE*2,16);
        let stop = data as usize + words as usize*4;
        if end > slab.len()-16 || end%16 != 0 || stop > end { bail!("invalid expert section end"); }
        match codec {
            WeightCodec::HuffQ3 | WeightCodec::HuffQ4 | WeightCodec::HuffQ5MagSign => {
                if (h.codebook_id as usize+1)*HUFF_LUT_SIZE > lut_bytes || offsets as usize != after_sc
                    || data as usize != align_up_usize(after_sc + rows * if signed {8} else {4},16)
                    || words < 4 || words%4 != 0 || !slab[..stop].ends_with(&[0;16])
                    || (signed && (signs as usize != stop || stop+16 > end || !slab[..end].ends_with(&[0;16])))
                    || (!signed && (signs != 0 || stop != end)) { bail!("invalid Huffman slab sections"); }
            }
            _ => bail!("invalid expert codec"),
        }
    }
    Ok(h)
}

/// Unpack a complete `ExpertSlab` (`HuffQ3`, `HuffQ4`, or `HuffQ5MagSign`)
/// into exact `(gate_up_i8, gate_up_scales_f16, down_i8, down_scales_f16)`.
pub fn unpack_expert_slab_exact(
    slab: &[u8],
    codebooks_lut: &[u8],
    hidden: usize,
    inter: usize,
) -> Result<(ExpertSlabHeader, Vec<i8>, Vec<u16>, Vec<i8>, Vec<u16>)> {
    let hdr = slab_layout(slab,hidden,inter,codebooks_lut.len())?;
    let codec = WeightCodec::from_u16(hdr.codec)?;
    let gu_rows = 2 * inter;
    let gu_cols = hidden;
    let dn_rows = hidden;
    let dn_cols = inter;
    let gu_sc_n = gu_rows * (gu_cols / GROUP_SIZE);
    let dn_sc_n = dn_rows * (dn_cols / GROUP_SIZE);

    let read_scales = |off: usize, count: usize| -> Result<Vec<u16>> {
        let end = off + count * 2;
        if end > slab.len() {
            bail!("scales out of bounds");
        }
        Ok((0..count)
            .map(|i| u16::from_le_bytes([slab[off + 2 * i], slab[off + 2 * i + 1]]))
            .collect())
    };
    let read_u32s = |off: usize, count: usize| -> Result<Vec<u32>> {
        let end = off + count * 4;
        if end > slab.len() {
            bail!("row offsets out of bounds");
        }
        Ok((0..count)
            .map(|i| {
                let s = off + 4 * i;
                u32::from_le_bytes(slab[s..s + 4].try_into().unwrap())
            })
            .collect())
    };

    let gu_sc = read_scales(hdr.gate_up_scales_off as usize, gu_sc_n)?;
    let dn_sc = read_scales(hdr.down_scales_off as usize, dn_sc_n)?;

    let (gu_q, dn_q) = match codec {
        WeightCodec::MarlinW4 | WeightCodec::MarlinW5 => {
            bail!("unsupported retired expert codec {:?}", codec);
        }
        WeightCodec::HuffQ3 => {
            let cb_off = (hdr.codebook_id as usize) * HUFF_LUT_SIZE;
            let lut = &codebooks_lut[cb_off..cb_off + HUFF_LUT_SIZE];
            let gu_offs = read_u32s(hdr.gate_up_tile_offs_off as usize, gu_rows)?;
            let dn_offs = read_u32s(hdr.down_tile_offs_off as usize, dn_rows)?;
            let gu_h = &slab[hdr.gate_up_huff_off as usize..hdr.gate_up_huff_off as usize + (hdr.gate_up_words as usize) * 4];
            let dn_h = &slab[hdr.down_huff_off as usize..hdr.down_huff_off as usize + (hdr.down_words as usize) * 4];
            (
                decode_huff_q3_i8(gu_h, lut, &gu_offs, gu_rows, gu_cols)?,
                decode_huff_q3_i8(dn_h, lut, &dn_offs, dn_rows, dn_cols)?,
            )
        }
        WeightCodec::HuffQ4 => {
            let cb_off = (hdr.codebook_id as usize) * HUFF_LUT_SIZE;
            let lut = &codebooks_lut[cb_off..cb_off + HUFF_LUT_SIZE];
            let gu_offs = read_u32s(hdr.gate_up_tile_offs_off as usize, gu_rows)?;
            let dn_offs = read_u32s(hdr.down_tile_offs_off as usize, dn_rows)?;
            let gu_h = &slab[hdr.gate_up_huff_off as usize..hdr.gate_up_huff_off as usize + (hdr.gate_up_words as usize) * 4];
            let dn_h = &slab[hdr.down_huff_off as usize..hdr.down_huff_off as usize + (hdr.down_words as usize) * 4];
            (
                decode_huff_q4_i8(gu_h, lut, &gu_offs, gu_rows, gu_cols)?,
                decode_huff_q4_i8(dn_h, lut, &dn_offs, dn_rows, dn_cols)?,
            )
        }
        WeightCodec::HuffQ5MagSign => {
            let cb_off = (hdr.codebook_id as usize) * HUFF_LUT_SIZE;
            let lut = &codebooks_lut[cb_off..cb_off + HUFF_LUT_SIZE];
            let gu_h_offs = read_u32s(hdr.gate_up_tile_offs_off as usize, gu_rows)?;
            let gu_s_offs = read_u32s(hdr.gate_up_tile_offs_off as usize + gu_rows * 4, gu_rows)?;
            let dn_h_offs = read_u32s(hdr.down_tile_offs_off as usize, dn_rows)?;
            let dn_s_offs = read_u32s(hdr.down_tile_offs_off as usize + dn_rows * 4, dn_rows)?;
            let gu_h = &slab[hdr.gate_up_huff_off as usize..hdr.gate_up_huff_off as usize + (hdr.gate_up_words as usize) * 4];
            let gu_s = &slab[hdr.gate_up_sign_off as usize..hdr.down_scales_off as usize];
            let dn_h = &slab[hdr.down_huff_off as usize..hdr.down_huff_off as usize + (hdr.down_words as usize) * 4];
            let dn_s = &slab[hdr.down_sign_off as usize..slab.len() - QUANT_GUARD_BYTES];
            (
                decode_huff_q5_magsign_i8(gu_h, gu_s, lut, &gu_h_offs, &gu_s_offs, gu_rows, gu_cols)?,
                decode_huff_q5_magsign_i8(dn_h, dn_s, lut, &dn_h_offs, &dn_s_offs, dn_rows, dn_cols)?,
            )
        }
        other => bail!("unsupported ExpertSlab codec: {other:?}"),
    };
    Ok((hdr, gu_q, gu_sc, dn_q, dn_sc))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_round_even_and_row_boundaries() {
        assert_eq!(f32_to_f16(1.0 + 1.0/2048.0),0x3c00);
        assert_eq!(f32_to_f16(2f32.powi(-25)),0);
        let lut = [0x11;128];
        let buf = [0;32];
        assert!(decode_huff_symbols(&buf,&lut,&[0,3],2,4,true).is_err());
        assert!(decode_huff_symbols(&buf,&lut,&[u32::MAX],1,1,false).is_err());
        assert!(decode_huff_q5_magsign_i8(&buf,&buf,&lut,&[0,8],&[0,1],2,4).is_err());
        assert!(decode_huff_q5_magsign_i8(&buf,&[0;16],&[0x10;128],&[0,8],&[0,0],2,4).is_ok());
        assert!(unpack_expert_slab_exact(&[0;80],&[],usize::MAX,128).is_err());
    }

    #[test]
    fn f16_roundtrip_common_values() {
        for v in [0.0f32, -0.0, 1.0, -1.0, 0.5, 3.140625, 1024.0, -0.0009765625] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((back - v).abs() <= 1e-3, "v={v}, back={back}");
        }
    }

    #[test]
    fn cross_verify_q6k_q80_huff_against_python() {
        let tools_dir = match std::env::var("WIFE_BRAIN_TOOLS_DIR")
            .ok()
            .filter(|s| !s.is_empty() && std::path::Path::new(s).is_dir())
        {
            Some(d) => d,
            None => return,
        };
        let Some(py) = crate::w4m::find_python_with_imports(&["numpy"]) else {
            return;
        };
        let script = r#"
import os, sys, json, numpy as np
sys.path.insert(0, os.environ['WIFE_BRAIN_TOOLS_DIR'])
from qwen4_engine import w4m_format as wf
rng = np.random.default_rng(7)
w256 = (rng.normal(0, 0.4, (2, 256))).astype(np.float32)
q6 = wf.quantize_q6_k(w256)
q6_dec = wf.dequantize_q6_k(q6, w256.shape)
q8 = wf.quantize_q8_0(w256)
q8_dec = wf.dequantize_q8_0(q8, w256.shape)

# Expert slab sizes: hidden=128, inter=128
gu = rng.normal(0, 0.3, (256, 128)).astype(np.float32)
dn = rng.normal(0, 0.3, (128, 128)).astype(np.float32)

h4_gu_q, h4_gu_s = wf._compute_group_scales(gu, 7)
h4_dn_q, h4_dn_s = wf._compute_group_scales(dn, 7)
h4_gu = wf.encode_huff_q4_from_quantized(h4_gu_q, h4_gu_s)
h4_dn = wf.encode_huff_q4_from_quantized(h4_dn_q, h4_dn_s, codebook=h4_gu.codebook)
h4_slab, _ = wf.pack_expert_slab(h4_gu, h4_dn, codebook_id=0)

h5_gu_q, h5_gu_s = wf._compute_group_scales(gu, 15)
h5_dn_q, h5_dn_s = wf._compute_group_scales(dn, 15)
h5_gu = wf.encode_huff_q5_magsign_from_quantized(h5_gu_q, h5_gu_s)
h5_dn = wf.encode_huff_q5_magsign_from_quantized(h5_dn_q, h5_dn_s, codebook=h5_gu.codebook)
h5_slab, _ = wf.pack_expert_slab(h5_gu, h5_dn, codebook_id=1)

payload = {
    "q6": q6.hex(),
    "q6_dec": q6_dec.ravel().tolist(),
    "q8": q8.hex(),
    "q8_dec": q8_dec.ravel().tolist(),
    "h4_slab": h4_slab.hex(),
    "h4_gu_q": h4_gu_q.ravel().tolist(),
    "h5_slab": h5_slab.hex(),
    "h5_gu_q": h5_gu_q.ravel().tolist(),
    "luts": (h4_gu.codebook.lut + h5_gu.codebook.lut).hex(),
}
if hasattr(wf, "encode_huff_q3"):
    h3_gu = wf.encode_huff_q3(gu)
    h3_dn = wf.encode_huff_q3(dn, codebook=h3_gu.codebook)
    h3_slab, _ = wf.pack_expert_slab(h3_gu, h3_dn, codebook_id=2, residence_tier=2)
    h3_gu_q = wf.decode_huff_q3_int8(h3_gu.huff_bytes, h3_gu.codebook.lut, h3_gu.row_huff_bit_offs, 256, 128)
    payload["h3_slab"] = h3_slab.hex()
    payload["h3_gu_q"] = h3_gu_q.ravel().tolist()
    payload["luts"] = (h4_gu.codebook.lut + h5_gu.codebook.lut + h3_gu.codebook.lut).hex()
print(json.dumps(payload))
"#;
        let out = std::process::Command::new(py)
            .env("WIFE_BRAIN_TOOLS_DIR", &tools_dir)
            .arg("-c")
            .arg(script)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        let unhex = |s: &str| -> Vec<u8> {
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
                .collect()
        };

        let q6_raw = unhex(v["q6"].as_str().unwrap());
        let q6_rs = dequantize_q6_k(&q6_raw, 512).unwrap();
        let q6_py: Vec<f32> = serde_json::from_value(v["q6_dec"].clone()).unwrap();
        let max_q6 = q6_rs.iter().zip(&q6_py).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_q6 < 1e-6, "Q6_K diff={max_q6}");

        let q8_raw = unhex(v["q8"].as_str().unwrap());
        let q8_rs = dequantize_q8_0(&q8_raw, 512).unwrap();
        let q8_py: Vec<f32> = serde_json::from_value(v["q8_dec"].clone()).unwrap();
        let max_q8 = q8_rs.iter().zip(&q8_py).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_q8 < 1e-6, "Q8_0 diff={max_q8}");

        let luts = unhex(v["luts"].as_str().unwrap());
        let h4_q_py: Vec<i8> = serde_json::from_value(v["h4_gu_q"].clone()).unwrap();
        let h5_q_py: Vec<i8> = serde_json::from_value(v["h5_gu_q"].clone()).unwrap();

        let h4_slab = unhex(v["h4_slab"].as_str().unwrap());
        let (_, h4_gu, _, _, _) = unpack_expert_slab_exact(&h4_slab, &luts, 128, 128).unwrap();
        assert_eq!(h4_gu, h4_q_py, "HuffQ4 Python <-> Rust MUST be 0-bit identical");

        let h5_slab = unhex(v["h5_slab"].as_str().unwrap());
        let (_, h5_gu, _, _, _) = unpack_expert_slab_exact(&h5_slab, &luts, 128, 128).unwrap();
        assert_eq!(h5_gu, h5_q_py, "HuffQ5MagSign Python <-> Rust MUST be 0-bit identical");

        // Retired Marlin codecs (20/21) keep reserved enum IDs but must fail with a clear error,
        // even when section offsets are malformed or minimal.
        for retired_id in [WeightCodec::MarlinW4 as u16, WeightCodec::MarlinW5 as u16] {
            let mut retired_slab = h4_slab.clone();
            let mut hdr: ExpertSlabHeader = pod_read_unaligned(&retired_slab[..64]);
            hdr.codec = retired_id;
            retired_slab[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
            let err = unpack_expert_slab_exact(&retired_slab, &luts, 128, 128)
                .expect_err("retired Marlin codec must be rejected");
            assert!(
                err.to_string().contains("retired"),
                "unexpected error for retired codec {retired_id}: {err}"
            );

            let mut malformed = vec![0u8; 80];
            let malformed_hdr = ExpertSlabHeader {
                gate_up_scales_off: 0,
                gate_up_tile_offs_off: 0,
                gate_up_huff_off: 0,
                gate_up_sign_off: 0,
                down_scales_off: 0,
                down_tile_offs_off: 0,
                down_huff_off: 0,
                down_sign_off: 0,
                gate_up_words: 0,
                down_words: 0,
                codebook_id: 0,
                codec: retired_id,
                _reserved: [0; 5],
            };
            malformed[..64].copy_from_slice(bytemuck::bytes_of(&malformed_hdr));
            let err2 = unpack_expert_slab_exact(&malformed, &luts, 128, 128)
                .expect_err("malformed retired Marlin slab must still report retired error");
            assert!(
                err2.to_string().contains("retired"),
                "unexpected error for malformed retired codec {retired_id}: {err2}"
            );
        }

        if let Some(h3_hex) = v.get("h3_slab").and_then(|x| x.as_str()) {
            let h3_q_py: Vec<i8> = serde_json::from_value(v["h3_gu_q"].clone()).unwrap();
            let (h3_hdr, h3_gu, _, _, _) = unpack_expert_slab_exact(&unhex(h3_hex), &luts, 128, 128).unwrap();
            assert_eq!(h3_hdr.codec, WeightCodec::HuffQ3 as u16);
            assert_eq!(h3_hdr.codebook_id, 2);
            assert_eq!(h3_hdr.residence_tier(), 2);
            assert_eq!(h3_gu, h3_q_py, "HuffQ3 Python <-> Rust MUST be 0-bit identical");
        }
    }

    #[test]
    fn huff_q3_pack_unpack_roundtrip_and_residence_tier_exact() {
        let hidden = 128usize;
        let inter = 128usize;
        let gu_rows = 2 * inter;
        let mut gu_q = vec![0i8; gu_rows * hidden];
        let mut dn_q = vec![0i8; hidden * inter];
        for (i, v) in gu_q.iter_mut().enumerate() {
            *v = ((i % 7) as i8) - 3; // exact [-3..=+3] symmetric 3-bit range
        }
        for (i, v) in dn_q.iter_mut().enumerate() {
            *v = (((i * 3 + 1) % 7) as i8) - 3;
        }
        let gu_sc: Vec<u16> = (0..gu_rows * (hidden / GROUP_SIZE))
            .map(|i| f32_to_f16(0.05 + (i % 5) as f32 * 0.01))
            .collect();
        let dn_sc: Vec<u16> = (0..hidden * (inter / GROUP_SIZE))
            .map(|i| f32_to_f16(0.04 + (i % 4) as f32 * 0.01))
            .collect();

        let lut = fixed_uniform_huff_q3_lut();
        let mut codebooks = vec![0x10u8; 3 * HUFF_LUT_SIZE];
        codebooks[2 * HUFF_LUT_SIZE..3 * HUFF_LUT_SIZE].copy_from_slice(&lut);

        let slab = pack_huff_q3_expert_slab(
            &gu_q,
            &gu_sc,
            &dn_q,
            &dn_sc,
            HuffQ3SlabMeta {
                hidden,
                inter,
                codebook_id: 2,
                residence_tier: crate::w4m::TIER_PINNED_RAM_CLEAN_OFFLOAD,
            },
        )
        .unwrap();

        let (hdr, dec_gu, dec_gu_sc, dec_dn, dec_dn_sc) =
            unpack_expert_slab_exact(&slab, &codebooks, hidden, inter).unwrap();
        assert_eq!(hdr.codec, WeightCodec::HuffQ3 as u16);
        assert_eq!(hdr.codebook_id, 2);
        assert_eq!(hdr.residence_tier(), crate::w4m::TIER_PINNED_RAM_CLEAN_OFFLOAD);
        assert_eq!(dec_gu, gu_q);
        assert_eq!(dec_dn, dn_q);
        assert_eq!(dec_gu_sc, gu_sc);
        assert_eq!(dec_dn_sc, dn_sc);

        // Verify FixedQ3 VRAM savings for Qwen4-35B dimensions (hidden=2048, inter=512).
        let q3_vram = crate::vram_guard::fixed_expert_slab_bytes(WeightCodec::HuffQ3, 2048, 512);
        let q4_vram = crate::vram_guard::fixed_expert_slab_bytes(WeightCodec::HuffQ4, 2048, 512);
        let q5_vram = crate::vram_guard::fixed_expert_slab_bytes(WeightCodec::HuffQ5MagSign, 2048, 512);
        assert!(q3_vram < q4_vram && q4_vram < q5_vram);
        assert_eq!(q3_vram, 1_228_864 + 192); // 256B aligned -> 1,229,056 B (~1.17 MiB)
    }
}
