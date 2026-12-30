//! T3 Hippocampus memory Embedding in-process CPU SIMD engine (E-core-only, 0 VRAM, zero external HTTP process).
//!
//! Native support for:
//! 1. `gemma-embedding2` (e.g. `embeddinggemma-2-BF16.gguf`): 24-layer bidirectional Gemma 4 backbone +
//!    interleaved SWA/Global attention + `q_norm`/`k_norm`/weightless `v_norm` + p-RoPE +
//!    `per_layer_model_proj` PLE injection + `layer_output_scale` + Mean Pooling +
//!    `output.weight` (512->768) Dense projection + L2 normalization;
//! 2. Embedded GGUF tokenizer (`gemma4` SentencePiece BPE merges + byte fallback), with zero external tokenizer file dependencies;
//! 3. Zero-copy SQLite BLOB batch SIMD cosine retrieval engine `simd_batch_cosine_top_k()`.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use crate::cpu_simd::{
    add_inplace_f32_simd, axpy_f32_simd, bf16_to_f32, cosine_similarity_f32_simd,
    dequant_bf16_row_simd, dequant_q6_k_row_simd, dequant_q8_0_row_simd, dot_f32_simd,
    f16_to_f32, gelu_tanh_f32_scalar, gemm_bf16_f32_par, gemm_f16_f32_par, gemm_q4_0_f32_par,
    gemm_q8_0_f32_par, gemv_bf16_f32_simd, gemv_f16_f32_simd, gemv_f32_f32_simd,
    gemv_q4_0_f32_simd, gemv_q6_k_f32_par, gemv_q8_0_f32_simd, l2_normalize_f32_inplace,
    rms_norm_f32_simd, scale_f32_inplace, softmax_f32_simd, ECoreThreadPool,
};

// -- Read-only GGUF v2/v3 parser --

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlDtype {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q6K = 14,
    Bf16 = 30,
}

impl GgmlDtype {
    fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            14 => Ok(Self::Q6K),
            30 => Ok(Self::Bf16),
            other => bail!("unsupported GGML tensor dtype id {other}"),
        }
    }

    pub fn byte_size(self, n_elems: usize) -> Result<usize> {
        match self {
            Self::F32 => n_elems.checked_mul(4).ok_or_else(|| anyhow!("size overflow")),
            Self::F16 | Self::Bf16 => n_elems.checked_mul(2).ok_or_else(|| anyhow!("size overflow")),
            Self::Q8_0 => {
                if n_elems % 32 != 0 {
                    bail!("Q8_0 elem count {n_elems} not divisible by 32");
                }
                (n_elems / 32)
                    .checked_mul(34)
                    .ok_or_else(|| anyhow!("size overflow"))
            }
            Self::Q4_0 => {
                if n_elems % 32 != 0 {
                    bail!("Q4_0 elem count {n_elems} not divisible by 32");
                }
                (n_elems / 32)
                    .checked_mul(18)
                    .ok_or_else(|| anyhow!("size overflow"))
            }
            Self::Q6K => {
                if n_elems % 256 != 0 {
                    bail!("Q6_K elem count {n_elems} not divisible by 256");
                }
                (n_elems / 256)
                    .checked_mul(210)
                    .ok_or_else(|| anyhow!("size overflow"))
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensor {
    pub dims: Vec<usize>,
    pub dtype: GgmlDtype,
    pub offset: usize,
    pub byte_len: usize,
}

impl GgufTensor {
    #[inline]
    pub fn ne0(&self) -> usize {
        self.dims.first().copied().unwrap_or(1)
    }

    #[inline]
    pub fn ne1(&self) -> usize {
        self.dims.get(1).copied().unwrap_or(1)
    }

    pub fn num_elems(&self) -> usize {
        self.dims.iter().copied().product()
    }
}

#[derive(Debug, Clone)]
enum MetaValue {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    BoolArray(Vec<bool>),
    I32Array(Vec<i32>),
    StrArray(Vec<String>),
}

impl MetaValue {
    fn as_usize(&self) -> Option<usize> {
        match self {
            Self::U64(v) => usize::try_from(*v).ok(),
            Self::I64(v) if *v >= 0 => usize::try_from(*v as u64).ok(),
            _ => None,
        }
    }
    fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F64(v) => Some(*v as f32),
            Self::U64(v) => Some(*v as f32),
            Self::I64(v) => Some(*v as f32),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            Self::U64(v) => Some(*v != 0),
            Self::I64(v) => Some(*v != 0),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow!("GGUF cursor overflow"))?;
        if end > self.bytes.len() {
            bail!("GGUF unexpected EOF at {} (need {n}, len {})", self.pos, self.bytes.len());
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.read_exact(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16> {
        let b = self.read_exact(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32> {
        let b = self.read_exact(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let b = self.read_exact(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_i64(&mut self) -> Result<i64> {
        let b = self.read_exact(8)?;
        Ok(i64::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_f64(&mut self) -> Result<f64> {
        let b = self.read_exact(8)?;
        Ok(f64::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_str(&mut self) -> Result<&'a str> {
        let len = usize::try_from(self.read_u64()?).context("GGUF string length overflow")?;
        let raw = self.read_exact(len)?;
        Ok(std::str::from_utf8(raw).unwrap_or(""))
    }

    fn read_str_lossy(&mut self) -> Result<String> {
        let len = usize::try_from(self.read_u64()?).context("GGUF string length overflow")?;
        let raw = self.read_exact(len)?;
        Ok(String::from_utf8_lossy(raw).into_owned())
    }

    fn skip_scalar(&mut self, vtype: u32) -> Result<()> {
        match vtype {
            0 | 1 | 7 => {
                self.read_exact(1)?;
            }
            2 | 3 => {
                self.read_exact(2)?;
            }
            4 | 5 | 6 => {
                self.read_exact(4)?;
            }
            8 => {
                let len = usize::try_from(self.read_u64()?)?;
                self.read_exact(len)?;
            }
            10 | 11 | 12 => {
                self.read_exact(8)?;
            }
            9 => {
                let et = self.read_u32()?;
                let cnt = usize::try_from(self.read_u64()?)?;
                match et {
                    0 | 1 | 7 => {
                        self.read_exact(cnt)?;
                    }
                    2 | 3 => {
                        self.read_exact(cnt.checked_mul(2).ok_or_else(|| anyhow!("overflow"))?)?;
                    }
                    4 | 5 | 6 => {
                        self.read_exact(cnt.checked_mul(4).ok_or_else(|| anyhow!("overflow"))?)?;
                    }
                    10 | 11 | 12 => {
                        self.read_exact(cnt.checked_mul(8).ok_or_else(|| anyhow!("overflow"))?)?;
                    }
                    8 => {
                        for _ in 0..cnt {
                            let l = usize::try_from(self.read_u64()?)?;
                            self.read_exact(l)?;
                        }
                    }
                    other => bail!("unsupported nested GGUF array element type {other}"),
                }
            }
            other => bail!("unsupported GGUF metadata type {other}"),
        }
        Ok(())
    }

    fn read_meta_value(&mut self, key: &str, vtype: u32) -> Result<Option<MetaValue>> {
        let keep_big_array = matches!(
            key,
            "tokenizer.ggml.tokens"
                | "tokenizer.ggml.merges"
                | "tokenizer.ggml.scores"
                | "tokenizer.ggml.token_type"
        ) || key.ends_with(".attention.head_count_kv")
            || key.ends_with(".attention.sliding_window_pattern");

        let val = match vtype {
            0 => Some(MetaValue::U64(self.read_u8()? as u64)),
            1 => Some(MetaValue::I64(self.read_u8()? as i8 as i64)),
            2 => Some(MetaValue::U64(self.read_u16()? as u64)),
            3 => Some(MetaValue::I64(self.read_i16()? as i64)),
            4 => Some(MetaValue::U64(self.read_u32()? as u64)),
            5 => Some(MetaValue::I64(self.read_i32()? as i64)),
            6 => Some(MetaValue::F64(self.read_f32()? as f64)),
            7 => Some(MetaValue::Bool(self.read_u8()? != 0)),
            8 => {
                if key == "tokenizer.chat_template" {
                    let l = usize::try_from(self.read_u64()?)?;
                    self.read_exact(l)?;
                    None
                } else {
                    Some(MetaValue::Str(self.read_str_lossy()?))
                }
            }
            10 => Some(MetaValue::U64(self.read_u64()?)),
            11 => Some(MetaValue::I64(self.read_i64()?)),
            12 => Some(MetaValue::F64(self.read_f64()?)),
            9 => {
                let et = self.read_u32()?;
                let cnt = usize::try_from(self.read_u64()?)?;
                if !keep_big_array && cnt > 128 {
                    match et {
                        0 | 1 | 7 => {
                            self.read_exact(cnt)?;
                        }
                        2 | 3 => {
                            let need = cnt.checked_mul(2).ok_or_else(|| anyhow!("GGUF array size overflow"))?;
                            self.read_exact(need)?;
                        }
                        4 | 5 | 6 => {
                            let need = cnt.checked_mul(4).ok_or_else(|| anyhow!("GGUF array size overflow"))?;
                            self.read_exact(need)?;
                        }
                        10 | 11 | 12 => {
                            let need = cnt.checked_mul(8).ok_or_else(|| anyhow!("GGUF array size overflow"))?;
                            self.read_exact(need)?;
                        }
                        8 => {
                            let min_bytes = cnt.checked_mul(8).ok_or_else(|| anyhow!("GGUF string array size overflow"))?;
                            if min_bytes > self.remaining() {
                                bail!("GGUF string array count {cnt} exceeds remaining bytes {}", self.remaining());
                            }
                            for _ in 0..cnt {
                                let l = usize::try_from(self.read_u64()?)?;
                                self.read_exact(l)?;
                            }
                        }
                        other => bail!("unsupported array type {other}"),
                    }
                    None
                } else {
                    match et {
                        7 => {
                            let raw = self.read_exact(cnt)?;
                            Some(MetaValue::BoolArray(raw.iter().map(|&b| b != 0).collect()))
                        }
                        5 => {
                            let need = cnt.checked_mul(4).ok_or_else(|| anyhow!("GGUF i32 array overflow"))?;
                            if need > self.remaining() {
                                bail!("GGUF i32 array count {cnt} exceeds remaining bytes {}", self.remaining());
                            }
                            let mut out = Vec::new();
                            out.try_reserve(cnt).context("GGUF i32 array reserve failed")?;
                            for _ in 0..cnt {
                                out.push(self.read_i32()?);
                            }
                            Some(MetaValue::I32Array(out))
                        }
                        6 => {
                            self.read_exact(cnt.checked_mul(4).ok_or_else(|| anyhow!("overflow"))?)?;
                            None
                        }
                        8 => {
                            let min_bytes = cnt.checked_mul(8).ok_or_else(|| anyhow!("GGUF string array overflow"))?;
                            if min_bytes > self.remaining() {
                                bail!("GGUF string array count {cnt} exceeds remaining bytes {}", self.remaining());
                            }
                            let mut out = Vec::new();
                            out.try_reserve(cnt).context("GGUF string array reserve failed")?;
                            for _ in 0..cnt {
                                out.push(self.read_str_lossy()?);
                            }
                            Some(MetaValue::StrArray(out))
                        }
                        _ => {
                            let min_elem = match et {
                                0 | 1 | 7 => 1usize,
                                2 | 3 => 2,
                                4 | 5 | 6 => 4,
                                10 | 11 | 12 | 8 => 8,
                                other => bail!("unsupported array type {other}"),
                            };
                            let min_bytes = cnt.checked_mul(min_elem).ok_or_else(|| anyhow!("GGUF array overflow"))?;
                            if min_bytes > self.remaining() {
                                bail!("GGUF array count {cnt} exceeds remaining bytes {}", self.remaining());
                            }
                            for _ in 0..cnt {
                                self.skip_scalar(et)?;
                            }
                            None
                        }
                    }
                }
            }
            other => bail!("unsupported GGUF metadata type {other} for key {key}"),
        };
        Ok(val)
    }
}

pub struct GgufModel {
    mmap: Mmap,
    data_start: usize,
    meta: HashMap<String, MetaValue>,
    tensors: HashMap<String, GgufTensor>,
}

impl GgufModel {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let file = File::open(p).with_context(|| format!("open GGUF {}", p.display()))?;
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mmap GGUF {}", p.display()))?;
        if mmap.len() < 24 || &mmap[0..4] != b"GGUF" {
            bail!("invalid GGUF header: {}", p.display());
        }
        let mut cur = Cursor {
            bytes: &mmap,
            pos: 4,
        };
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            bail!("unsupported GGUF version {version} in {}", p.display());
        }
        let n_tensors = usize::try_from(cur.read_u64()?)?;
        let n_kv = usize::try_from(cur.read_u64()?)?;

        let min_kv_bytes = n_kv.checked_mul(12).ok_or_else(|| anyhow!("GGUF n_kv overflow"))?;
        if min_kv_bytes > cur.remaining() {
            bail!(
                "GGUF n_kv ({n_kv}) exceeds remaining bytes ({}) in {}",
                cur.remaining(),
                p.display()
            );
        }
        let mut meta = HashMap::new();
        meta.try_reserve(n_kv).context("GGUF meta HashMap reserve failed")?;
        let mut alignment = 32usize;
        for _ in 0..n_kv {
            let key = cur.read_str()?.to_string();
            let vtype = cur.read_u32()?;
            if let Some(val) = cur.read_meta_value(&key, vtype)? {
                if key == "general.alignment" {
                    if let Some(a) = val.as_usize() {
                        if a > 0 && a.is_power_of_two() {
                            alignment = a;
                        }
                    }
                }
                meta.insert(key, val);
            }
        }

        let min_tensor_bytes = n_tensors
            .checked_mul(24)
            .ok_or_else(|| anyhow!("GGUF n_tensors overflow"))?;
        if min_tensor_bytes > cur.remaining() {
            bail!(
                "GGUF n_tensors ({n_tensors}) exceeds remaining bytes ({}) in {}",
                cur.remaining(),
                p.display()
            );
        }
        let mut tensors = HashMap::new();
        tensors
            .try_reserve(n_tensors)
            .context("GGUF tensors HashMap reserve failed")?;
        for _ in 0..n_tensors {
            let name = cur.read_str()?.to_string();
            let n_dims = cur.read_u32()? as usize;
            let dims_bytes = n_dims
                .checked_mul(8)
                .ok_or_else(|| anyhow!("GGUF n_dims overflow for {name}"))?;
            if dims_bytes > cur.remaining() {
                bail!("GGUF tensor {name} n_dims ({n_dims}) exceeds remaining bytes");
            }
            let mut dims = Vec::new();
            dims.try_reserve(n_dims).context("GGUF dims reserve failed")?;
            for _ in 0..n_dims {
                dims.push(usize::try_from(cur.read_u64()?)?);
            }
            let dtype = GgmlDtype::from_u32(cur.read_u32()?)?;
            let offset = usize::try_from(cur.read_u64()?)?;
            let ne0 = dims.first().copied().unwrap_or(0);
            match dtype {
                GgmlDtype::Q8_0 | GgmlDtype::Q4_0 if ne0 % 32 != 0 => {
                    bail!("GGUF tensor {name} ({dtype:?}) requires ne0 % 32 == 0, got {ne0}");
                }
                GgmlDtype::Q6K if ne0 % 256 != 0 => {
                    bail!("GGUF tensor {name} (Q6K) requires ne0 % 256 == 0, got {ne0}");
                }
                _ => {}
            }
            let n_elems = dims
                .iter()
                .copied()
                .try_fold(1usize, |a, b| a.checked_mul(b))
                .ok_or_else(|| anyhow!("tensor elem overflow for {name}"))?;
            let byte_len = dtype.byte_size(n_elems)?;
            if tensors
                .insert(
                    name.clone(),
                    GgufTensor {
                        dims,
                        dtype,
                        offset,
                        byte_len,
                    },
                )
                .is_some()
            {
                bail!("duplicate GGUF tensor name '{name}' in {}", p.display());
            }
        }

        let data_start = (cur.pos + (alignment - 1)) & !(alignment - 1);
        for (name, t) in &tensors {
            let end = data_start
                .checked_add(t.offset)
                .and_then(|x| x.checked_add(t.byte_len))
                .ok_or_else(|| anyhow!("tensor offset overflow for {name}"))?;
            if end > mmap.len() {
                bail!(
                    "tensor {name} out of bounds: {end} > {} in {}",
                    mmap.len(),
                    p.display()
                );
            }
        }

        Ok(Self {
            mmap,
            data_start,
            meta,
            tensors,
        })
    }

    pub fn arch(&self) -> &str {
        self.meta
            .get("general.architecture")
            .and_then(MetaValue::as_str)
            .unwrap_or("")
    }

    pub fn tensor(&self, name: &str) -> Result<&GgufTensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing GGUF tensor {name}"))
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn meta_usize(&self, key: &str) -> Option<usize> {
        self.meta.get(key).and_then(MetaValue::as_usize)
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        self.meta.get(key).and_then(MetaValue::as_f32)
    }

    pub fn meta_bool(&self, key: &str) -> Option<bool> {
        self.meta.get(key).and_then(MetaValue::as_bool)
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.meta.get(key).and_then(MetaValue::as_str)
    }

    pub fn meta_bool_array(&self, key: &str) -> Option<&[bool]> {
        match self.meta.get(key) {
            Some(MetaValue::BoolArray(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub(crate) fn meta_i32_array(&self, key: &str) -> Option<&[i32]> {
        match self.meta.get(key) {
            Some(MetaValue::I32Array(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn meta_str_array(&self, key: &str) -> Option<&[String]> {
        match self.meta.get(key) {
            Some(MetaValue::StrArray(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn tensor_bytes(&self, t: &GgufTensor) -> &[u8] {
        let start = self.data_start + t.offset;
        &self.mmap[start..start + t.byte_len]
    }

    pub fn load_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        let raw = self.tensor_bytes(t);
        let n = t.num_elems();
        let mut out = vec![0.0f32; n];
        match t.dtype {
            GgmlDtype::F32 => {
                for (i, chunk) in raw.chunks_exact(4).enumerate() {
                    out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
            GgmlDtype::Bf16 => {
                for (i, chunk) in raw.chunks_exact(2).enumerate() {
                    out[i] = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
            GgmlDtype::F16 => {
                for (i, chunk) in raw.chunks_exact(2).enumerate() {
                    out[i] = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
            other => bail!("cannot load tensor {name} of dtype {other:?} into f32 vec"),
        }
        Ok(out)
    }

    /// Zero-copy read of BF16/F16/Q8_0/Q4_0/Q6_K row-major weights with AVX2 multi-token weight-reuse GEMM (E-core row-parallel).
    #[inline]
    pub(crate) fn matmat(&self, t: &GgufTensor, x: &[f32], out: &mut [f32], seq: usize, pool: Option<&ECoreThreadPool>) {
        let cols = t.ne0();
        let rows = t.ne1();
        let raw = self.tensor_bytes(t);
        match t.dtype {
            GgmlDtype::Bf16 => {
                if let Ok(u16_slice) = bytemuck::try_cast_slice::<u8, u16>(raw) {
                    gemm_bf16_f32_par(u16_slice, x, out, seq, rows, cols, pool);
                    return;
                }
            }
            GgmlDtype::F16 => {
                if let Ok(u16_slice) = bytemuck::try_cast_slice::<u8, u16>(raw) {
                    gemm_f16_f32_par(u16_slice, x, out, seq, rows, cols, pool);
                    return;
                }
            }
            GgmlDtype::Q8_0 => {
                gemm_q8_0_f32_par(raw, x, out, seq, rows, cols, pool);
                return;
            }
            GgmlDtype::Q4_0 => {
                gemm_q4_0_f32_par(raw, x, out, seq, rows, cols, pool);
                return;
            }
            GgmlDtype::Q6K => {
                for s in 0..seq {
                    gemv_q6_k_f32_par(raw, &x[s * cols..(s + 1) * cols], &mut out[s * rows..(s + 1) * rows], rows, cols, pool);
                }
                return;
            }
            _ => {}
        }
        for s in 0..seq {
            self.matvec(t, &x[s * cols..(s + 1) * cols], &mut out[s * rows..(s + 1) * rows]);
        }
    }

    /// Zero-copy read of BF16/F16/Q8_0/Q4_0/Q6_K row-major weights with AVX2 GEMV (safely decodes block-by-block if unaligned to 2 bytes).
    #[inline]
    pub(crate) fn matvec(&self, t: &GgufTensor, x: &[f32], out: &mut [f32]) {
        let cols = t.ne0();
        let rows = t.ne1();
        let raw = self.tensor_bytes(t);
        match t.dtype {
            GgmlDtype::Bf16 => {
                if let Ok(u16_slice) = bytemuck::try_cast_slice::<u8, u16>(raw) {
                    gemv_bf16_f32_simd(u16_slice, x, out, rows, cols);
                } else {
                    for r in 0..rows {
                        let base = r * cols * 2;
                        let mut acc = 0.0f32;
                        for c in 0..cols {
                            let bits = u16::from_le_bytes([raw[base + c * 2], raw[base + c * 2 + 1]]);
                            acc += bf16_to_f32(bits) * x[c];
                        }
                        out[r] = acc;
                    }
                }
            }
            GgmlDtype::F16 => {
                if let Ok(u16_slice) = bytemuck::try_cast_slice::<u8, u16>(raw) {
                    gemv_f16_f32_simd(u16_slice, x, out, rows, cols);
                } else {
                    for r in 0..rows {
                        let base = r * cols * 2;
                        let mut acc = 0.0f32;
                        for c in 0..cols {
                            let bits = u16::from_le_bytes([raw[base + c * 2], raw[base + c * 2 + 1]]);
                            acc += f16_to_f32(bits) * x[c];
                        }
                        out[r] = acc;
                    }
                }
            }
            GgmlDtype::Q8_0 => gemv_q8_0_f32_simd(raw, x, out, rows, cols),
            GgmlDtype::Q4_0 => gemv_q4_0_f32_simd(raw, x, out, rows, cols),
            GgmlDtype::Q6K => gemv_q6_k_f32_par(raw, x, out, rows, cols, None),
            GgmlDtype::F32 => {
                if let Ok(f32_slice) = bytemuck::try_cast_slice::<u8, f32>(raw) {
                    gemv_f32_f32_simd(f32_slice, x, out, rows, cols);
                } else {
                    for r in 0..rows {
                        let base = r * cols * 4;
                        let mut acc = 0.0f32;
                        for c in 0..cols {
                            let o = base + c * 4;
                            let v = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
                            acc += v * x[c];
                        }
                        out[r] = acc;
                    }
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn test_f32_storage(values: &[f32]) -> Result<Self> {
        let bytes = bytemuck::cast_slice(values);
        let mut storage = memmap2::MmapMut::map_anon(bytes.len())?;
        storage.copy_from_slice(bytes);
        Ok(Self {
            mmap: storage.make_read_only()?,
            data_start: 0,
            meta: HashMap::new(),
            tensors: HashMap::new(),
        })
    }

    /// Use the same quantized kernel and reduction order as the dense output head.
    pub(crate) fn project_row(&self, t: &GgufTensor, id: usize, x: &[f32]) -> Result<f32> {
        anyhow::ensure!(id < t.ne1() && x.len() == t.ne0(), "invalid output row or width");
        let stride = t.dtype.byte_size(t.ne0())?;
        let row = GgufTensor {
            dims: vec![t.ne0(), 1],
            dtype: t.dtype,
            offset: t.offset + id * stride,
            byte_len: stride,
        };
        let mut score = [0.0];
        self.matmat(&row, x, &mut score, 1, None);
        Ok(score[0])
    }

    #[inline]
    pub(crate) fn embed_row(&self, t: &GgufTensor, token_id: usize, dst: &mut [f32]) {
        let cols = t.ne0();
        let id = token_id.min(t.ne1().saturating_sub(1));
        let raw = self.tensor_bytes(t);
        match t.dtype {
            GgmlDtype::Bf16 => {
                let start = id * cols * 2;
                let row_bytes = &raw[start..start + cols * 2];
                if let Ok(u16s) = bytemuck::try_cast_slice::<u8, u16>(row_bytes) {
                    dequant_bf16_row_simd(u16s, &mut dst[..cols]);
                } else {
                    for c in 0..cols {
                        dst[c] = bf16_to_f32(u16::from_le_bytes([
                            row_bytes[c * 2],
                            row_bytes[c * 2 + 1],
                        ]));
                    }
                }
            }
            GgmlDtype::F16 => {
                let start = id * cols * 2;
                let row_bytes = &raw[start..start + cols * 2];
                for c in 0..cols {
                    dst[c] = f16_to_f32(u16::from_le_bytes([
                        row_bytes[c * 2],
                        row_bytes[c * 2 + 1],
                    ]));
                }
            }
            GgmlDtype::Q8_0 => {
                assert!(cols % 32 == 0, "Q8_0 embed_row cols must be multiple of 32, got {cols}");
                let row_stride = (cols / 32) * 34;
                let start = id * row_stride;
                dequant_q8_0_row_simd(&raw[start..start + row_stride], &mut dst[..cols]);
            }
            GgmlDtype::Q4_0 => {
                assert!(cols % 32 == 0, "Q4_0 embed_row cols must be multiple of 32, got {cols}");
                let row_stride = (cols / 32) * 18;
                let start = id * row_stride;
                let row = &raw[start..start + row_stride];
                for b in 0..cols / 32 {
                    let blk = &row[b * 18..(b + 1) * 18];
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for i in 0..16 {
                        let byte = blk[2 + i];
                        dst[b * 32 + i] = ((byte & 0x0F) as i32 - 8) as f32 * d;
                        dst[b * 32 + i + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
                    }
                }
            }
            GgmlDtype::Q6K => {
                assert!(cols % 256 == 0, "Q6_K embed_row cols must be multiple of 256, got {cols}");
                let row_stride = (cols / 256) * 210;
                let start = id * row_stride;
                dequant_q6_k_row_simd(&raw[start..start + row_stride], &mut dst[..cols]);
            }
            GgmlDtype::F32 => {
                let start = id * cols * 4;
                for c in 0..cols {
                    let o = start + c * 4;
                    dst[c] = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
                }
            }
        }
    }
}

// -- Embedded GGUF tokenizers (gemma4 SPM-BPE & gpt2/qwen2 Byte-Level BPE) --

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokKind {
    Gemma4,
    Gpt2Qwen2,
}

fn build_gpt2_byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    for b in 0u32..=255 {
        let is_direct = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        if is_direct {
            table[b as usize] = char::from_u32(b).unwrap();
        } else {
            table[b as usize] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    table
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EncodeSpecials {
    pub(crate) add_bos: bool,
    pub(crate) add_eos: bool,
}

// Merge table carrying merged_id (exact and zero runtime string allocations).
struct MergeEntry {
    rank: u32,
    merged_id: u32,
}

fn split_merge_pair_ids(
    merge: &str,
    token_to_id: &HashMap<String, u32>,
) -> Option<(u32, u32, u32)> {
    // Common case: single space only.
    if let Some((l, r)) = merge.split_once(' ') {
        if !r.contains(' ') {
            if let (Some(&lid), Some(&rid)) = (token_to_id.get(l), token_to_id.get(r)) {
                let mut merged = String::with_capacity(l.len() + r.len());
                merged.push_str(l);
                merged.push_str(r);
                let mid = *token_to_id.get(&merged)?;
                return Some((lid, rid, mid));
            }
        }
    }
    // Rare token containing spaces: enumerate space split points.
    for (pos, ch) in merge.char_indices() {
        if ch == ' ' {
            let l = &merge[..pos];
            let r = &merge[pos + 1..];
            if let (Some(&lid), Some(&rid)) = (token_to_id.get(l), token_to_id.get(r)) {
                let mut merged = String::with_capacity(l.len() + r.len());
                merged.push_str(l);
                merged.push_str(r);
                if let Some(&mid) = token_to_id.get(&merged) {
                    return Some((lid, rid, mid));
                }
            }
        }
    }
    None
}

pub(crate) struct FastGgufTokenizer {
    kind: TokKind,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<u64, MergeEntry>,
    byte_tokens: [u32; 256],
    byte_to_char: [char; 256],
    pub(crate) bos_id: Option<u32>,
    pub(crate) eos_id: Option<u32>,
    unk_id: u32,
    add_bos: bool,
    add_eos: bool,
    add_space_prefix: bool,
}

impl FastGgufTokenizer {
    pub(crate) fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    pub(crate) fn from_gguf(gguf: &GgufModel) -> Result<Self> {
        let model_type = gguf
            .meta
            .get("tokenizer.ggml.model")
            .and_then(MetaValue::as_str)
            .unwrap_or("gemma4");
        let kind = if model_type.eq_ignore_ascii_case("gpt2") {
            TokKind::Gpt2Qwen2
        } else {
            TokKind::Gemma4
        };

        let tokens = match gguf.meta.get("tokenizer.ggml.tokens") {
            Some(MetaValue::StrArray(arr)) => arr,
            _ => bail!("missing tokenizer.ggml.tokens in GGUF"),
        };

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut byte_tokens = [0u32; 256];
        for (idx, tok) in tokens.iter().enumerate() {
            let id = idx as u32;
            token_to_id.entry(tok.clone()).or_insert(id);
            if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    byte_tokens[b as usize] = id;
                }
            }
        }

        let mut merges = HashMap::new();
        if let Some(MetaValue::StrArray(raw_merges)) = gguf.meta.get("tokenizer.ggml.merges") {
            merges.reserve(raw_merges.len());
            for (rank, m) in raw_merges.iter().enumerate() {
                if let Some((lid, rid, mid)) = split_merge_pair_ids(m, &token_to_id) {
                    let key = ((lid as u64) << 32) | (rid as u64);
                    merges.entry(key).or_insert(MergeEntry {
                        rank: rank as u32,
                        merged_id: mid,
                    });
                }
            }
        }

        let bos_id = gguf
            .meta
            .get("tokenizer.ggml.bos_token_id")
            .and_then(MetaValue::as_usize)
            .map(|x| x as u32);
        let eos_id = gguf
            .meta
            .get("tokenizer.ggml.eos_token_id")
            .and_then(MetaValue::as_usize)
            .map(|x| x as u32);
        let unk_id = gguf
            .meta
            .get("tokenizer.ggml.unknown_token_id")
            .and_then(MetaValue::as_usize)
            .map(|x| x as u32)
            .unwrap_or(0);
        let add_bos = gguf
            .meta
            .get("tokenizer.ggml.add_bos_token")
            .and_then(MetaValue::as_bool)
            .unwrap_or(kind == TokKind::Gemma4);
        let add_eos = gguf
            .meta
            .get("tokenizer.ggml.add_eos_token")
            .and_then(MetaValue::as_bool)
            .unwrap_or(true);
        let add_space_prefix = gguf
            .meta
            .get("tokenizer.ggml.add_space_prefix")
            .and_then(MetaValue::as_bool)
            .unwrap_or(false);

        Ok(Self {
            kind,
            token_to_id,
            merges,
            byte_tokens,
            byte_to_char: build_gpt2_byte_to_char(),
            bos_id,
            eos_id,
            unk_id,
            add_bos,
            add_eos,
            add_space_prefix,
        })
    }

    #[inline]
    fn bpe_merge_inplace(&self, ids: &mut Vec<u32>) {
        if ids.len() < 2 || self.merges.is_empty() {
            return;
        }
        loop {
            let mut best_rank = u32::MAX;
            let mut best_pos = usize::MAX;
            let mut best_merged = 0u32;
            for i in 0..ids.len() - 1 {
                let key = ((ids[i] as u64) << 32) | (ids[i + 1] as u64);
                if let Some(entry) = self.merges.get(&key) {
                    if entry.rank < best_rank {
                        best_rank = entry.rank;
                        best_pos = i;
                        best_merged = entry.merged_id;
                    }
                }
            }
            if best_pos == usize::MAX {
                break;
            }
            ids[best_pos] = best_merged;
            ids.remove(best_pos + 1);
            if ids.len() < 2 {
                break;
            }
        }
    }

    pub(crate) fn encode(&self, text: &str, max_len: usize) -> Vec<u32> {
        self.encode_with_specials(
            text,
            max_len,
            EncodeSpecials {
                add_bos: self.add_bos,
                add_eos: self.add_eos,
            },
        )
    }

    /// Preserve the entire body. The multimodal caller accounts for the
    /// actual number of encoder positions before checking the context.
    pub(crate) fn complete_prompt(&self, text: &str) -> Vec<u32> {
        self.encode(text, usize::MAX)
    }

    pub(crate) fn fragment(&self, text: &str) -> Vec<u32> {
        self.encode_raw(text, usize::MAX)
    }

    pub(crate) fn required_id(&self, piece: &str) -> Result<u32> {
        self.lookup_token(piece).with_context(|| format!("missing GGUF control token {piece}"))
    }

    pub(crate) fn encode_raw(&self, text: &str, max_len: usize) -> Vec<u32> {
        self.encode_with_specials(
            text,
            max_len,
            EncodeSpecials {
                add_bos: false,
                add_eos: false,
            },
        )
    }

    pub(crate) fn encode_with_specials(
        &self,
        text: &str,
        max_len: usize,
        specials: EncodeSpecials,
    ) -> Vec<u32> {
        if max_len == 0 {
            return Vec::new();
        }
        let reserve_bos = usize::from(specials.add_bos && self.bos_id.is_some());
        let reserve_eos = usize::from(specials.add_eos && self.eos_id.is_some());
        if max_len == 1 && reserve_eos > 0 {
            return vec![self.eos_id.unwrap()];
        }
        let mut ids = Vec::with_capacity(text.len().min(max_len).max(4).min(max_len));
        if reserve_bos > 0 && ids.len() < max_len {
            ids.push(self.bos_id.unwrap());
        }

        let body_budget = max_len.saturating_sub(reserve_bos + reserve_eos);
        let body_limit = ids.len() + body_budget;

        let mut char_buf = [0u8; 4];
        match self.kind {
            TokKind::Gemma4 => {
                // SentencePiece: map ASCII space to U+2581, preserving leading-space semantics, and apply BPE merges.
                let mut spm = String::with_capacity(text.len() + 4);
                if self.add_space_prefix && !text.starts_with(' ') && !text.is_empty() {
                    spm.push(crate::tokenizer::SPM_SPACE);
                }
                for ch in text.chars() {
                    if ch == ' ' {
                        spm.push(crate::tokenizer::SPM_SPACE);
                    } else {
                        spm.push(ch);
                    }
                }
                // Split by word marker to speed up long-text BPE (keep each U+2581 prefix on its chunk to avoid cross-word scans).
                let mut seg_ids = Vec::with_capacity(64);
                let mut push_seg = |seg: &str, out: &mut Vec<u32>| {
                    if seg.is_empty() || out.len() >= body_limit {
                        return;
                    }
                    seg_ids.clear();
                    for ch in seg.chars() {
                        let s = ch.encode_utf8(&mut char_buf);
                        if let Some(&id) = self.token_to_id.get(s) {
                            seg_ids.push(id);
                        } else {
                            for &b in s.as_bytes() {
                                let bid = self.byte_tokens[b as usize];
                                seg_ids.push(if bid != 0 { bid } else { self.unk_id });
                            }
                        }
                    }
                    self.bpe_merge_inplace(&mut seg_ids);
                    for &id in &seg_ids {
                        if out.len() >= body_limit {
                            break;
                        }
                        out.push(id);
                    }
                };

                let mut seg_start = 0usize;
                for (i, ch) in spm.char_indices() {
                    if i > seg_start && ch == crate::tokenizer::SPM_SPACE {
                        push_seg(&spm[seg_start..i], &mut ids);
                        seg_start = i;
                        if ids.len() >= body_limit {
                            break;
                        }
                    }
                }
                if ids.len() < body_limit && seg_start < spm.len() {
                    push_seg(&spm[seg_start..], &mut ids);
                }
            }
            TokKind::Gpt2Qwen2 => {
                let mut seg_ids = Vec::with_capacity(32);
                for seg in crate::tokenizer::split_qwen_pretokenize(text) {
                    seg_ids.clear();
                    for &b in seg.as_bytes() {
                        let c = self.byte_to_char[b as usize];
                        let s = c.encode_utf8(&mut char_buf);
                        seg_ids.push(self.token_to_id.get(s).copied().unwrap_or(self.unk_id));
                    }
                    self.bpe_merge_inplace(&mut seg_ids);
                    for &id in &seg_ids {
                        if ids.len() >= body_limit {
                            break;
                        }
                        ids.push(id);
                    }
                    if ids.len() >= body_limit {
                        break;
                    }
                }
            }
        }

        if reserve_eos > 0 && ids.len() < max_len {
            ids.push(self.eos_id.unwrap());
        }
        debug_assert!(ids.len() <= max_len);
        ids
    }
    #[inline]
    pub(crate) fn lookup_token(&self, tok: &str) -> Option<u32> {
        self.token_to_id.get(tok).copied()
    }
}

// -- RoPE (NeoX split-half, supports partial_rotary_factor) --

#[inline]
pub(crate) fn apply_rope_neox_inplace(x: &mut [f32], pos: usize, head_dim: usize, rot_dim: usize, freq_base: f32) {
    apply_rope_neox_with_freqs_inplace(x, pos, head_dim, rot_dim, freq_base, None);
}

#[inline]
pub(crate) fn apply_rope_neox_with_freqs_inplace(
    x: &mut [f32],
    pos: usize,
    head_dim: usize,
    rot_dim: usize,
    freq_base: f32,
    freq_factors: Option<&[f32]>,
) {
    if head_dim < 2 || rot_dim < 2 {
        return;
    }
    let half_rot = (rot_dim / 2).min(head_dim / 2);
    let half_head = head_dim / 2;
    let p = pos as f32;
    let inv_dim = 1.0f32 / (head_dim as f32);
    for i in 0..half_rot {
        let mut freq = freq_base.powf(-((2 * i) as f32) * inv_dim);
        if let Some(factors) = freq_factors {
            if let Some(&factor) = factors.get(i) {
                // Gemma 4 proportional RoPE marks unrotated dimensions with very large factors (e.g. 1e30 or inf).
                if !factor.is_finite() || factor <= 0.0 || factor >= 1e20 {
                    continue;
                }
                freq /= factor;
            }
        }
        let theta = p * freq;
        let (sin_t, cos_t) = theta.sin_cos();
        let a = x[i];
        let b = x[i + half_head];
        x[i] = a * cos_t - b * sin_t;
        x[i + half_head] = a * sin_t + b * cos_t;
    }
}

// -- Layer weight pre-indexing --

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedArch {
    GemmaEmbedding2,
}

struct Gemma2Layer {
    attn_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffw_norm: Vec<f32>,
    post_norm: Vec<f32>,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    layer_output_scale: f32,
    wq: GgufTensor,
    wk: GgufTensor,
    wv: GgufTensor,
    wo: GgufTensor,
    ffn_gate: GgufTensor,
    ffn_up: GgufTensor,
    ffn_down: GgufTensor,
    inp_gate: GgufTensor,
    proj: GgufTensor,
    n_kv_heads: usize,
    head_dim: usize,
    is_swa: bool,
    rope_base: f32,
    rot_dim: usize,
}

enum ModelWeights {
    Gemma2 {
        n_embd: usize,
        n_out: usize,
        n_ff: usize,
        n_heads: usize,
        ple_dim: usize,
        sliding_window: usize,
        rms_eps: f32,
        token_embd: GgufTensor,
        per_layer_model_proj: GgufTensor,
        per_layer_proj_norm: Vec<f32>,
        output_norm: Vec<f32>,
        output_proj: GgufTensor,
        layers: Vec<Gemma2Layer>,
    },
}

/// Default cap applied to `gemma-embedding2.context_length` when no explicit cap is provided.
/// The model metadata reports 262144; 8192 unlocks full 8K long-context memory/document embeddings.
pub const DEFAULT_EMBED_CONTEXT_CAP: usize = 8192;

/// Default soft-token budget for EmbeddingGemma-2 `gemma4v` image encoding.
pub const DEFAULT_GEMMA4V_SOFT_TOKENS: usize = 140;

struct Gemma4VisionLayer {
    ln1: Vec<f32>,
    attn_q: GgufTensor,
    attn_k: GgufTensor,
    attn_v: GgufTensor,
    attn_out: GgufTensor,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    attn_post_norm: Vec<f32>,
    ln2: Vec<f32>,
    ffn_gate: GgufTensor,
    ffn_up: GgufTensor,
    ffn_down: GgufTensor,
    ffn_post_norm: Vec<f32>,
}

/// Pure-Rust AVX2 `gemma4v` multimodal vision encoder (`mmproj-embeddinggemma-2-BF16.gguf`).
/// Exact parity with `llama.cpp/tools/mtmd/models/gemma4v.cpp` (`2*x - 1`, patch conv2d,
/// factorized 2D `position_embd`, 2D NeoX RoPE `theta=100.0`, RMSNorm Q/K/unweighted-V,
/// `kq_scale=1.0`, 3x3 average pool * `sqrt(d)`, unweighted RMSNorm, `mm.input_projection`).
struct Gemma4VisionEncoder {
    gguf: GgufModel,
    patch_size: usize,
    n_merge: usize,
    d_model: usize,
    n_heads: usize,
    n_ff: usize,
    proj_dim: usize,
    eps: f32,
    rope_theta: f32,
    patch_embd_w: Vec<f32>, // [d_model, 3 * patch_size * patch_size]
    pos_embd_x: Vec<f32>,   // [pos_size, d_model]
    pos_embd_y: Vec<f32>,   // [pos_size, d_model]
    pos_size: usize,
    std_bias: Option<Vec<f32>>,
    std_scale: Option<Vec<f32>>,
    mm_input_proj: GgufTensor,
    layers: Vec<Gemma4VisionLayer>,
}

impl Gemma4VisionEncoder {
    fn open(path: impl AsRef<Path>) -> Result<Self> {
        let gguf = GgufModel::open(path)?;
        anyhow::ensure!(
            gguf.meta_bool("clip.has_vision_encoder").unwrap_or(false),
            "mmproj does not contain a vision encoder"
        );
        let patch_size = gguf.meta_usize("clip.vision.patch_size").unwrap_or(16);
        let n_merge = gguf.meta_usize("clip.vision.spatial_merge_size").unwrap_or(3);
        let d_model = gguf.meta_usize("clip.vision.embedding_length").unwrap_or(768);
        let n_heads = gguf.meta_usize("clip.vision.attention.head_count").unwrap_or(12);
        let n_ff = gguf.meta_usize("clip.vision.feed_forward_length").unwrap_or(3072);
        let n_blocks = gguf.meta_usize("clip.vision.block_count").unwrap_or(16);
        let proj_dim = gguf.meta_usize("clip.vision.projection_dim").unwrap_or(512);
        let eps = gguf
            .meta_f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(1e-6);
        let rope_theta = gguf.meta_f32("clip.vision.rope.freq_base").unwrap_or(100.0);
        anyhow::ensure!(
            patch_size > 0 && n_merge > 0 && d_model > 0 && n_heads > 0 && d_model % n_heads == 0,
            "invalid gemma4v config: patch={patch_size} merge={n_merge} d={d_model} heads={n_heads}"
        );
        let head_dim = d_model / n_heads;
        anyhow::ensure!(head_dim % 4 == 0, "gemma4v head_dim {head_dim} must be divisible by 4");

        let patch_dim = 3 * patch_size * patch_size;
        let patch_embd_w = gguf.load_f32_vec("v.patch_embd.weight")?;
        anyhow::ensure!(
            patch_embd_w.len() == d_model * patch_dim,
            "v.patch_embd.weight len {} != {}",
            patch_embd_w.len(),
            d_model * patch_dim
        );

        let pos_t = gguf.tensor("v.position_embd.weight")?;
        anyhow::ensure!(
            pos_t.dims.len() == 3 && pos_t.dims[0] == d_model && pos_t.dims[2] == 2,
            "unexpected v.position_embd.weight shape {:?}",
            pos_t.dims
        );
        let pos_size = pos_t.dims[1];
        let pos_all = gguf.load_f32_vec("v.position_embd.weight")?;
        let half = pos_size * d_model;
        let pos_embd_x = pos_all[..half].to_vec();
        let pos_embd_y = pos_all[half..2 * half].to_vec();

        let std_bias = if gguf.has_tensor("v.std_bias") {
            Some(gguf.load_f32_vec("v.std_bias")?)
        } else {
            None
        };
        let std_scale = if gguf.has_tensor("v.std_scale") {
            Some(gguf.load_f32_vec("v.std_scale")?)
        } else {
            None
        };

        let mm_input_proj = gguf.tensor("mm.input_projection.weight")?.clone();
        anyhow::ensure!(
            mm_input_proj.ne0() == d_model && mm_input_proj.ne1() == proj_dim,
            "mm.input_projection.weight shape {:?} != [{d_model}, {proj_dim}]",
            mm_input_proj.dims
        );

        let mut layers = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            let pfx = format!("v.blk.{i}");
            layers.push(Gemma4VisionLayer {
                ln1: gguf.load_f32_vec(&format!("{pfx}.ln1.weight"))?,
                attn_q: gguf.tensor(&format!("{pfx}.attn_q.weight"))?.clone(),
                attn_k: gguf.tensor(&format!("{pfx}.attn_k.weight"))?.clone(),
                attn_v: gguf.tensor(&format!("{pfx}.attn_v.weight"))?.clone(),
                attn_out: gguf.tensor(&format!("{pfx}.attn_out.weight"))?.clone(),
                attn_q_norm: gguf.load_f32_vec(&format!("{pfx}.attn_q_norm.weight"))?,
                attn_k_norm: gguf.load_f32_vec(&format!("{pfx}.attn_k_norm.weight"))?,
                attn_post_norm: gguf.load_f32_vec(&format!("{pfx}.attn_post_norm.weight"))?,
                ln2: gguf.load_f32_vec(&format!("{pfx}.ln2.weight"))?,
                ffn_gate: gguf.tensor(&format!("{pfx}.ffn_gate.weight"))?.clone(),
                ffn_up: gguf.tensor(&format!("{pfx}.ffn_up.weight"))?.clone(),
                ffn_down: gguf.tensor(&format!("{pfx}.ffn_down.weight"))?.clone(),
                ffn_post_norm: gguf.load_f32_vec(&format!("{pfx}.ffn_post_norm.weight"))?,
            });
        }

        Ok(Self {
            gguf,
            patch_size,
            n_merge,
            d_model,
            n_heads,
            n_ff,
            proj_dim,
            eps,
            rope_theta,
            patch_embd_w,
            pos_embd_x,
            pos_embd_y,
            pos_size,
            std_bias,
            std_scale,
            mm_input_proj,
            layers,
        })
    }

    fn target_grid_hw(&self, width: u32, height: u32, max_soft_tokens: usize) -> (usize, usize) {
        let stride = self.patch_size * self.n_merge;
        let max_tokens = max_soft_tokens.max(1);
        let mut out_w = (width as usize).div_ceil(stride).max(1);
        let mut out_h = (height as usize).div_ceil(stride).max(1);
        if out_w * out_h > max_tokens {
            let scale = ((max_tokens as f64) / ((out_w * out_h) as f64)).sqrt();
            out_w = ((out_w as f64 * scale).floor() as usize).max(1);
            out_h = ((out_h as f64 * scale).floor() as usize).max(1);
            while out_w * out_h > max_tokens {
                if out_w >= out_h && out_w > 1 {
                    out_w -= 1;
                } else if out_h > 1 {
                    out_h -= 1;
                } else {
                    break;
                }
            }
        }
        (out_w * self.n_merge, out_h * self.n_merge)
    }

    fn encode_rgb(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        max_soft_tokens: usize,
        pool: &ECoreThreadPool,
    ) -> Result<(usize, Vec<f32>)> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| anyhow!("image dimensions overflow"))?;
        anyhow::ensure!(
            width > 0 && height > 0 && rgb.len() == expected,
            "invalid RGB image: {}x{} ({} bytes, expected {})",
            width,
            height,
            rgb.len(),
            expected
        );

        let (nx, ny) = self.target_grid_hw(width, height, max_soft_tokens);
        let p = self.patch_size;
        let dst_w = nx * p;
        let dst_h = ny * p;
        let n_patches = nx * ny;
        let patch_dim = 3 * p * p;
        let d = self.d_model;
        let head_dim = d / self.n_heads;

        // 1. Bilinear resize RGB24 to (dst_w, dst_h), scale to [-1, 1], extract patches in GGML [c, py, px] order.
        let mut resized = vec![0.0f32; dst_h * dst_w * 3];
        let sw = width as f32;
        let sh = height as f32;
        for dy in 0..dst_h {
            let sy = (((dy as f32 + 0.5) * sh / dst_h as f32) - 0.5).clamp(0.0, sh - 1.0);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(height as usize - 1);
            let wy = sy - y0 as f32;
            for dx in 0..dst_w {
                let sx = (((dx as f32 + 0.5) * sw / dst_w as f32) - 0.5).clamp(0.0, sw - 1.0);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(width as usize - 1);
                let wx = sx - x0 as f32;
                let i00 = (y0 * width as usize + x0) * 3;
                let i10 = (y0 * width as usize + x1) * 3;
                let i01 = (y1 * width as usize + x0) * 3;
                let i11 = (y1 * width as usize + x1) * 3;
                let dst = (dy * dst_w + dx) * 3;
                for c in 0..3 {
                    let top = rgb[i00 + c] as f32 + (rgb[i10 + c] as f32 - rgb[i00 + c] as f32) * wx;
                    let bot = rgb[i01 + c] as f32 + (rgb[i11 + c] as f32 - rgb[i01 + c] as f32) * wx;
                    let v01 = (top + (bot - top) * wy) / 255.0;
                    resized[dst + c] = 2.0 * v01 - 1.0;
                }
            }
        }

        let mut patches = vec![0.0f32; n_patches * patch_dim];
        for gy in 0..ny {
            for gx in 0..nx {
                let dst = &mut patches[(gy * nx + gx) * patch_dim..(gy * nx + gx + 1) * patch_dim];
                for c in 0..3 {
                    for py in 0..p {
                        let sy = gy * p + py;
                        for px in 0..p {
                            let sx = gx * p + px;
                            dst[(c * p + py) * p + px] = resized[(sy * dst_w + sx) * 3 + c];
                        }
                    }
                }
            }
        }

        // 2. Patch projection + factorized 2D position embeddings (tbl_x[gx] + tbl_y[gy]).
        let mut hidden = vec![0.0f32; n_patches * d];
        for t in 0..n_patches {
            let pt = &patches[t * patch_dim..(t + 1) * patch_dim];
            let out_row = &mut hidden[t * d..(t + 1) * d];
            gemv_f32_f32_simd(&self.patch_embd_w, pt, out_row, d, patch_dim);
            let gx = (t % nx).min(self.pos_size - 1);
            let gy = (t / nx).min(self.pos_size - 1);
            add_inplace_f32_simd(out_row, &self.pos_embd_x[gx * d..(gx + 1) * d]);
            add_inplace_f32_simd(out_row, &self.pos_embd_y[gy * d..(gy + 1) * d]);
        }

        // 3. 16-layer Gemma4V ViT blocks.
        let p_ref = Some(pool);
        let mut norm_buf = vec![0.0f32; n_patches * d];
        let mut q_buf = vec![0.0f32; n_patches * d];
        let mut k_buf = vec![0.0f32; n_patches * d];
        let mut v_buf = vec![0.0f32; n_patches * d];
        let mut attn_ctx = vec![0.0f32; n_patches * d];
        let mut attn_out = vec![0.0f32; n_patches * d];
        let mut gate_buf = vec![0.0f32; n_patches * self.n_ff];
        let mut up_buf = vec![0.0f32; n_patches * self.n_ff];
        let mut ffn_out = vec![0.0f32; n_patches * d];
        let mut norm_tmp = vec![0.0f32; d];
        let mut scores = vec![0.0f32; n_patches];
        let half_hd = head_dim / 2;

        for layer in &self.layers {
            for t in 0..n_patches {
                rms_norm_f32_simd(
                    &hidden[t * d..(t + 1) * d],
                    Some(&layer.ln1),
                    self.eps,
                    &mut norm_buf[t * d..(t + 1) * d],
                );
            }
            self.gguf.matmat(&layer.attn_q, &norm_buf, &mut q_buf, n_patches, p_ref);
            self.gguf.matmat(&layer.attn_k, &norm_buf, &mut k_buf, n_patches, p_ref);
            self.gguf.matmat(&layer.attn_v, &norm_buf, &mut v_buf, n_patches, p_ref);

            for t in 0..n_patches {
                let gx = t % nx;
                let gy = t / nx;
                for h in 0..self.n_heads {
                    let off = t * d + h * head_dim;
                    // Q norm + 2D NeoX RoPE (first half = x, second half = y)
                    rms_norm_f32_simd(
                        &q_buf[off..off + head_dim],
                        Some(&layer.attn_q_norm),
                        self.eps,
                        &mut norm_tmp[..head_dim],
                    );
                    q_buf[off..off + head_dim].copy_from_slice(&norm_tmp[..head_dim]);
                    apply_rope_neox_inplace(&mut q_buf[off..off + half_hd], gx, half_hd, half_hd, self.rope_theta);
                    apply_rope_neox_inplace(&mut q_buf[off + half_hd..off + head_dim], gy, half_hd, half_hd, self.rope_theta);

                    // K norm + 2D NeoX RoPE
                    rms_norm_f32_simd(
                        &k_buf[off..off + head_dim],
                        Some(&layer.attn_k_norm),
                        self.eps,
                        &mut norm_tmp[..head_dim],
                    );
                    k_buf[off..off + head_dim].copy_from_slice(&norm_tmp[..head_dim]);
                    apply_rope_neox_inplace(&mut k_buf[off..off + half_hd], gx, half_hd, half_hd, self.rope_theta);
                    apply_rope_neox_inplace(&mut k_buf[off + half_hd..off + head_dim], gy, half_hd, half_hd, self.rope_theta);

                    // V unweighted RMSNorm (per mtmd-graph.cpp PROJECTOR_TYPE_GEMMA4V)
                    rms_norm_f32_simd(
                        &v_buf[off..off + head_dim],
                        None,
                        self.eps,
                        &mut norm_tmp[..head_dim],
                    );
                    v_buf[off..off + head_dim].copy_from_slice(&norm_tmp[..head_dim]);
                }
            }

            // Bidirectional full attention with kq_scale = 1.0
            for t in 0..n_patches {
                for h in 0..self.n_heads {
                    let ho = h * head_dim;
                    let qh = &q_buf[t * d + ho..t * d + ho + head_dim];
                    for s in 0..n_patches {
                        let kh = &k_buf[s * d + ho..s * d + ho + head_dim];
                        scores[s] = dot_f32_simd(qh, kh);
                    }
                    softmax_f32_simd(&mut scores[..n_patches]);
                    let dst = &mut attn_ctx[t * d + ho..t * d + ho + head_dim];
                    dst.fill(0.0);
                    for s in 0..n_patches {
                        let w = scores[s];
                        if w > 0.0 {
                            axpy_f32_simd(w, &v_buf[s * d + ho..s * d + ho + head_dim], dst);
                        }
                    }
                }
            }

            self.gguf.matmat(&layer.attn_out, &attn_ctx, &mut attn_out, n_patches, p_ref);
            for t in 0..n_patches {
                rms_norm_f32_simd(
                    &attn_out[t * d..(t + 1) * d],
                    Some(&layer.attn_post_norm),
                    self.eps,
                    &mut norm_tmp[..d],
                );
                add_inplace_f32_simd(&mut hidden[t * d..(t + 1) * d], &norm_tmp[..d]);
            }

            for t in 0..n_patches {
                rms_norm_f32_simd(
                    &hidden[t * d..(t + 1) * d],
                    Some(&layer.ln2),
                    self.eps,
                    &mut norm_buf[t * d..(t + 1) * d],
                );
            }
            self.gguf.matmat(&layer.ffn_gate, &norm_buf, &mut gate_buf, n_patches, p_ref);
            self.gguf.matmat(&layer.ffn_up, &norm_buf, &mut up_buf, n_patches, p_ref);
            for i in 0..n_patches * self.n_ff {
                gate_buf[i] = gelu_tanh_f32_scalar(gate_buf[i]) * up_buf[i];
            }
            self.gguf.matmat(&layer.ffn_down, &gate_buf, &mut ffn_out, n_patches, p_ref);
            for t in 0..n_patches {
                rms_norm_f32_simd(
                    &ffn_out[t * d..(t + 1) * d],
                    Some(&layer.ffn_post_norm),
                    self.eps,
                    &mut norm_tmp[..d],
                );
                add_inplace_f32_simd(&mut hidden[t * d..(t + 1) * d], &norm_tmp[..d]);
            }
        }

        // 4. Gemma4VisionPooler: n_merge x n_merge average pool * sqrt(d_model)
        let m = self.n_merge;
        let out_x = nx / m;
        let out_y = ny / m;
        let n_out = out_x * out_y;
        let mut pooled = vec![0.0f32; n_out * d];
        let inv_area = (d as f32).sqrt() / ((m * m) as f32);
        for oy in 0..out_y {
            for ox in 0..out_x {
                let dst = &mut pooled[(oy * out_x + ox) * d..(oy * out_x + ox + 1) * d];
                for ky in 0..m {
                    for kx in 0..m {
                        let py = oy * m + ky;
                        let px = ox * m + kx;
                        add_inplace_f32_simd(dst, &hidden[(py * nx + px) * d..(py * nx + px + 1) * d]);
                    }
                }
                scale_f32_inplace(dst, inv_area);
                if let (Some(bias), Some(scale)) = (&self.std_bias, &self.std_scale) {
                    for i in 0..d {
                        dst[i] = (dst[i] - bias[i]) * scale[i];
                    }
                }
                // Gemma4MultimodalEmbedder: unweighted pre-projection RMSNorm
                rms_norm_f32_simd(dst, None, self.eps, &mut norm_tmp[..d]);
                dst.copy_from_slice(&norm_tmp[..d]);
            }
        }

        // 5. Project into EmbeddingGemma-2 backbone dimension (`proj_dim = 512`)
        let mut projected = vec![0.0f32; n_out * self.proj_dim];
        self.gguf.matmat(&self.mm_input_proj, &pooled, &mut projected, n_out, p_ref);
        Ok((n_out, projected))
    }
}

/// Pure-Rust WAV / PCM decoder returning mono 16 kHz `f32` samples in `[-1.0, 1.0]`.
pub fn decode_audio_to_pcm16k(bytes: &[u8], fmt: &str) -> Result<Vec<f32>> {
    if bytes.is_empty() {
        bail!("empty audio payload");
    }
    let fmt_low = fmt.trim().to_ascii_lowercase();
    if fmt_low == "pcm_f32" || fmt_low == "f32" {
        anyhow::ensure!(bytes.len() % 4 == 0, "pcm_f32 byte length not divisible by 4");
        return Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect());
    }
    if fmt_low == "pcm_i16" || fmt_low == "i16" {
        anyhow::ensure!(bytes.len() % 2 == 0, "pcm_i16 byte length not divisible by 2");
        return Ok(bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect());
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        let mut pos = 12usize;
        let mut audio_format = 1u16;
        let mut channels = 1u16;
        let mut sample_rate = 16_000u32;
        let mut bits_per_sample = 16u16;
        let mut data_slice: Option<&[u8]> = None;
        while pos + 8 <= bytes.len() {
            let id = &bytes[pos..pos + 4];
            let sz = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]) as usize;
            pos += 8;
            let end = pos.saturating_add(sz).min(bytes.len());
            if id == b"fmt " && end - pos >= 16 {
                audio_format = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
                channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]).max(1);
                sample_rate = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]).max(1);
                bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
            } else if id == b"data" {
                data_slice = Some(&bytes[pos..end]);
            }
            pos = end + (sz & 1);
        }
        let raw = data_slice.ok_or_else(|| anyhow!("WAV missing data chunk"))?;
        let ch = channels as usize;
        let mono: Vec<f32> = match (audio_format, bits_per_sample) {
            (1, 16) => {
                let frame_bytes = 2 * ch;
                let frames = raw.len() / frame_bytes;
                let mut out = Vec::with_capacity(frames);
                for f in 0..frames {
                    let mut sum = 0.0f32;
                    for c in 0..ch {
                        let o = f * frame_bytes + c * 2;
                        sum += i16::from_le_bytes([raw[o], raw[o + 1]]) as f32 / 32768.0;
                    }
                    out.push(sum / ch as f32);
                }
                out
            }
            (3, 32) => {
                let frame_bytes = 4 * ch;
                let frames = raw.len() / frame_bytes;
                let mut out = Vec::with_capacity(frames);
                for f in 0..frames {
                    let mut sum = 0.0f32;
                    for c in 0..ch {
                        let o = f * frame_bytes + c * 4;
                        sum += f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
                    }
                    out.push(sum / ch as f32);
                }
                out
            }
            _ => bail!("unsupported WAV format={audio_format} bits={bits_per_sample}"),
        };
        if sample_rate == 16_000 || mono.is_empty() {
            return Ok(mono);
        }
        let dst_len = ((mono.len() as u64 * 16_000) / sample_rate as u64).max(1) as usize;
        let ratio = sample_rate as f64 / 16_000.0;
        let mut resampled = Vec::with_capacity(dst_len);
        for i in 0..dst_len {
            let src_pos = i as f64 * ratio;
            let idx = (src_pos.floor() as usize).min(mono.len() - 1);
            let next = (idx + 1).min(mono.len() - 1);
            let frac = (src_pos - idx as f64) as f32;
            resampled.push(mono[idx] + (mono[next] - mono[idx]) * frac);
        }
        return Ok(resampled);
    }
    bail!("unsupported audio format '{fmt}' (expected WAV RIFF, pcm_f32, or pcm_i16)")
}

/// Apply optional Matryoshka (MRL) dimension truncation + L2 re-normalization.
pub fn apply_mrl_dim(mut vec: Vec<f32>, mrl_dim: Option<usize>) -> Vec<f32> {
    if let Some(dim) = mrl_dim.filter(|&d| d > 0 && d < vec.len()) {
        vec.truncate(dim);
        l2_normalize_f32_inplace(&mut vec);
    }
    vec
}

/// Native in-process CPU SIMD Multimodal Embedding engine (pinned to `ECoreThreadPool`, 0 VRAM, 0 HTTP).
pub struct NativeCpuEmbedder {
    gguf: GgufModel,
    tokenizer: FastGgufTokenizer,
    weights: ModelWeights,
    arch: EmbedArch,
    model_name: String,
    out_dim: usize,
    mrl_dim: Option<usize>,
    max_seq_len: usize,
    pool: Arc<ECoreThreadPool>,
    vision: Option<Gemma4VisionEncoder>,
    audio: Option<crate::audio_llm_cpu::Gemma4AudioEncoder>,
}

impl NativeCpuEmbedder {
    /// Zero-copy mmap loads a local `gemma-embedding2` GGUF file (auto-discovering sibling
    /// `mmproj*.gguf` when present and reading `gemma-embedding2.context_length` from GGUF metadata).
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let mmproj = Self::discover_sibling_mmproj(path.as_ref());
        Self::load_with_pool_and_mmproj(
            path,
            mmproj.as_deref(),
            Arc::clone(ECoreThreadPool::global()),
            None,
        )
    }

    pub fn load_with_pool(
        path: impl AsRef<Path>,
        pool: Arc<ECoreThreadPool>,
        max_seq_len_cap: usize,
    ) -> Result<Self> {
        let mmproj = Self::discover_sibling_mmproj(path.as_ref());
        let cap = if max_seq_len_cap == 0 {
            None
        } else {
            Some(max_seq_len_cap)
        };
        Self::load_with_pool_and_mmproj(path, mmproj.as_deref(), pool, cap)
    }

    pub fn load_with_pool_and_mmproj(
        path: impl AsRef<Path>,
        mmproj_path: Option<&Path>,
        pool: Arc<ECoreThreadPool>,
        max_seq_len_cap: Option<usize>,
    ) -> Result<Self> {
        let p = path.as_ref();
        let gguf = GgufModel::open(p)?;
        let tokenizer = FastGgufTokenizer::from_gguf(&gguf)?;
        let model_name = gguf
            .meta
            .get("general.name")
            .and_then(MetaValue::as_str)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| {
                p.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("native-embed")
                    .to_string()
            });

        let gguf_ctx_len = gguf
            .meta
            .get("gemma-embedding2.context_length")
            .and_then(MetaValue::as_usize)
            .unwrap_or(DEFAULT_EMBED_CONTEXT_CAP);
        let effective_max_seq = gguf_ctx_len
            .min(max_seq_len_cap.unwrap_or(DEFAULT_EMBED_CONTEXT_CAP))
            .max(16);

        let (arch, out_dim, weights) = match gguf.arch() {
            "gemma-embedding2" => {
                let n_layers = gguf
                    .meta
                    .get("gemma-embedding2.block_count")
                    .and_then(MetaValue::as_usize)
                    .ok_or_else(|| anyhow!("missing gemma-embedding2.block_count"))?;
                let n_embd = gguf
                    .meta
                    .get("gemma-embedding2.embedding_length")
                    .and_then(MetaValue::as_usize)
                    .ok_or_else(|| anyhow!("missing embedding_length"))?;
                let n_ff = gguf
                    .meta
                    .get("gemma-embedding2.feed_forward_length")
                    .and_then(MetaValue::as_usize)
                    .unwrap_or(n_embd * 4);
                let n_heads = gguf
                    .meta
                    .get("gemma-embedding2.attention.head_count")
                    .and_then(MetaValue::as_usize)
                    .unwrap_or(4);
                let n_out = gguf
                    .meta
                    .get("gemma-embedding2.embedding_length_out")
                    .and_then(MetaValue::as_usize)
                    .unwrap_or(768);
                let ple_dim = gguf
                    .meta
                    .get("gemma-embedding2.embedding_length_per_layer_input")
                    .and_then(MetaValue::as_usize)
                    .unwrap_or(n_embd);
                let sliding_window = gguf
                    .meta
                    .get("gemma-embedding2.attention.sliding_window")
                    .and_then(MetaValue::as_usize)
                    .unwrap_or(1024);
                let rope_base_full = gguf
                    .meta
                    .get("gemma-embedding2.rope.freq_base")
                    .and_then(MetaValue::as_f32)
                    .unwrap_or(1_000_000.0);
                let rope_base_swa = gguf
                    .meta
                    .get("gemma-embedding2.rope.freq_base_swa")
                    .and_then(MetaValue::as_f32)
                    .unwrap_or(10_000.0);
                let rms_eps = gguf
                    .meta
                    .get("gemma-embedding2.attention.layer_norm_rms_epsilon")
                    .and_then(MetaValue::as_f32)
                    .unwrap_or(1e-6);
                let head_dim_full = gguf
                    .meta
                    .get("gemma-embedding2.attention.key_length")
                    .and_then(MetaValue::as_usize)
                    .unwrap_or(512);
                let head_dim_swa = gguf
                    .meta
                    .get("gemma-embedding2.attention.key_length_swa")
                    .and_then(MetaValue::as_usize)
                    .unwrap_or(256);

                let kv_counts = match gguf.meta.get("gemma-embedding2.attention.head_count_kv") {
                    Some(MetaValue::I32Array(arr)) => arr.clone(),
                    _ => vec![2; n_layers],
                };
                let swa_pattern = match gguf.meta.get("gemma-embedding2.attention.sliding_window_pattern") {
                    Some(MetaValue::BoolArray(arr)) => arr.clone(),
                    _ => vec![true; n_layers],
                };

                let mut layers = Vec::with_capacity(n_layers);
                if n_layers == 0 || n_embd == 0 || n_heads == 0 || head_dim_full == 0 || head_dim_swa == 0 {
                    bail!("invalid Gemma2 dimensions: n_layers={n_layers}, n_embd={n_embd}, n_heads={n_heads}, hd_full={head_dim_full}, hd_swa={head_dim_swa}");
                }
                for i in 0..n_layers {
                    let is_swa = swa_pattern.get(i).copied().unwrap_or(true);
                    let raw_n_kv = kv_counts.get(i).copied().unwrap_or(if is_swa { 2 } else { 1 });
                    if raw_n_kv <= 0 {
                        bail!("Gemma2 layer {i} has non-positive head_count_kv={raw_n_kv}");
                    }
                    let n_kv = raw_n_kv as usize;
                    if n_heads % n_kv != 0 {
                        bail!("Gemma2 layer {i} n_heads ({n_heads}) not divisible by n_kv ({n_kv})");
                    }
                    let head_dim = if is_swa { head_dim_swa } else { head_dim_full };
                    let rope_base = if is_swa { rope_base_swa } else { rope_base_full };
                    // Gemma 4: full RoPE on SWA layers, proportional RoPE (partial_rotary_factor = 0.25) on Global layers.
                    let rot_dim = if is_swa { head_dim } else { head_dim / 4 };
                    let q_dim = n_heads
                        .checked_mul(head_dim)
                        .ok_or_else(|| anyhow!("Gemma2 layer {i} q_dim overflow"))?;
                    let kv_dim = n_kv
                        .checked_mul(head_dim)
                        .ok_or_else(|| anyhow!("Gemma2 layer {i} kv_dim overflow"))?;
                    let wq = gguf.tensor(&format!("blk.{i}.attn_q.weight"))?.clone();
                    let wk = gguf.tensor(&format!("blk.{i}.attn_k.weight"))?.clone();
                    let wv = gguf.tensor(&format!("blk.{i}.attn_v.weight"))?.clone();
                    let wo = gguf.tensor(&format!("blk.{i}.attn_output.weight"))?.clone();
                    if (wq.ne0(), wq.ne1()) != (n_embd, q_dim) {
                        bail!("Gemma2 layer {i} wq shape {:?} != [{n_embd}, {q_dim}]", wq.dims);
                    }
                    if (wk.ne0(), wk.ne1()) != (n_embd, kv_dim)
                        || (wv.ne0(), wv.ne1()) != (n_embd, kv_dim)
                    {
                        bail!("Gemma2 layer {i} wk/wv shape mismatch for kv_dim={kv_dim}");
                    }
                    if (wo.ne0(), wo.ne1()) != (q_dim, n_embd) {
                        bail!("Gemma2 layer {i} wo shape {:?} != [{q_dim}, {n_embd}]", wo.dims);
                    }
                    let scale_vec = gguf.load_f32_vec(&format!("blk.{i}.layer_output_scale.weight"))?;
                    layers.push(Gemma2Layer {
                        attn_norm: gguf.load_f32_vec(&format!("blk.{i}.attn_norm.weight"))?,
                        post_attention_norm: gguf.load_f32_vec(&format!("blk.{i}.post_attention_norm.weight"))?,
                        ffn_norm: gguf.load_f32_vec(&format!("blk.{i}.ffn_norm.weight"))?,
                        post_ffw_norm: gguf.load_f32_vec(&format!("blk.{i}.post_ffw_norm.weight"))?,
                        post_norm: gguf.load_f32_vec(&format!("blk.{i}.post_norm.weight"))?,
                        attn_q_norm: gguf.load_f32_vec(&format!("blk.{i}.attn_q_norm.weight"))?,
                        attn_k_norm: gguf.load_f32_vec(&format!("blk.{i}.attn_k_norm.weight"))?,
                        layer_output_scale: scale_vec.first().copied().unwrap_or(1.0),
                        wq,
                        wk,
                        wv,
                        wo,
                        ffn_gate: gguf.tensor(&format!("blk.{i}.ffn_gate.weight"))?.clone(),
                        ffn_up: gguf.tensor(&format!("blk.{i}.ffn_up.weight"))?.clone(),
                        ffn_down: gguf.tensor(&format!("blk.{i}.ffn_down.weight"))?.clone(),
                        inp_gate: gguf.tensor(&format!("blk.{i}.inp_gate.weight"))?.clone(),
                        proj: gguf.tensor(&format!("blk.{i}.proj.weight"))?.clone(),
                        n_kv_heads: n_kv,
                        head_dim,
                        is_swa,
                        rope_base,
                        rot_dim,
                    });
                }

                (
                    EmbedArch::GemmaEmbedding2,
                    n_out,
                    ModelWeights::Gemma2 {
                        n_embd,
                        n_out,
                        n_ff,
                        n_heads,
                        ple_dim,
                        sliding_window,
                        rms_eps,
                        token_embd: gguf.tensor("token_embd.weight")?.clone(),
                        per_layer_model_proj: gguf.tensor("per_layer_model_proj.weight")?.clone(),
                        per_layer_proj_norm: gguf.load_f32_vec("per_layer_proj_norm.weight")?,
                        output_norm: gguf.load_f32_vec("output_norm.weight")?,
                        output_proj: gguf.tensor("output.weight")?.clone(),
                        layers,
                    },
                )
            }
            other => bail!("unsupported GGUF embedding architecture '{other}'"),
        };

        let mut vision = None;
        let mut audio = None;
        if let Some(mp) = mmproj_path.filter(|mp| mp.is_file()) {
            let probe = GgufModel::open(mp)?;
            if probe.meta_bool("clip.has_vision_encoder").unwrap_or(false) {
                vision = Some(Gemma4VisionEncoder::open(mp)?);
            }
            if probe.meta_bool("clip.has_audio_encoder").unwrap_or(false) {
                audio = Some(crate::audio_llm_cpu::Gemma4AudioEncoder::open(mp, &pool)?);
            }
        }

        Ok(Self {
            gguf,
            tokenizer,
            weights,
            arch,
            model_name,
            out_dim,
            mrl_dim: None,
            max_seq_len: effective_max_seq,
            pool,
            vision,
            audio,
        })
    }

    fn discover_sibling_mmproj(main_gguf: &Path) -> Option<std::path::PathBuf> {
        let dir = main_gguf.parent()?;
        let entries = std::fs::read_dir(dir).ok()?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    let low = name.to_ascii_lowercase();
                    if low.contains("mmproj") && low.ends_with(".gguf") {
                        return Some(p);
                    }
                }
            }
        }
        None
    }

    pub fn arch(&self) -> EmbedArch {
        self.arch
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn dim(&self) -> usize {
        self.mrl_dim.unwrap_or(self.out_dim)
    }

    pub fn full_dim(&self) -> usize {
        self.out_dim
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn supports_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn supports_audio(&self) -> bool {
        self.audio.is_some()
    }

    /// Configure optional Matryoshka Representation Learning (MRL) output dimension truncation
    /// (e.g. `Some(256)` or `Some(512)`), re-normalizing L2 unit length after truncation.
    pub fn set_mrl_dim(&mut self, dim: Option<usize>) {
        self.mrl_dim = dim.filter(|&d| d > 0 && d < self.out_dim);
    }

    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text, self.max_seq_len)
    }

    pub fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        let ids = self.tokenizer.encode(text, self.max_seq_len);
        self.forward_gemma2(&ids, &[0..ids.len()])?.pop().context("missing embedding")
    }

    /// Embed one text with an explicit Matryoshka (MRL) output dimension override.
    pub fn embed_one_mrl(&self, text: &str, mrl_dim: usize) -> Result<Vec<f32>> {
        let v = self.embed_one(text)?;
        Ok(apply_mrl_dim(v, Some(mrl_dim)))
    }

    /// Pack contiguous independent sequences without padding. Matrix
    /// projections reuse weights across requests. Positions, attention
    /// windows and pooling are local to each sequence.
    pub fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut results = Vec::with_capacity(texts.len());
        let mut ids = Vec::new();
        let mut spans = Vec::new();
        for text in texts {
            let part = self.tokenizer.encode(text, self.max_seq_len);
            if !spans.is_empty() && ids.len() + part.len() > self.max_seq_len {
                results.extend(self.forward_gemma2(&ids, &spans)?);
                ids.clear();
                spans.clear();
            }
            let start = ids.len();
            ids.extend_from_slice(&part);
            spans.push(start..ids.len());
        }
        if !spans.is_empty() {
            results.extend(self.forward_gemma2(&ids, &spans)?);
        }
        Ok(results)
    }

    /// Embed raw RGB24 image pixels directly into the unified EmbeddingGemma-2 vector space
    /// via `gemma4v` (`mmproj-embeddinggemma-2-BF16.gguf`) -> 24L bidirectional Gemma backbone.
    pub fn embed_image_rgb(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        max_soft_tokens: usize,
    ) -> Result<Vec<f32>> {
        let vis = self
            .vision
            .as_ref()
            .ok_or_else(|| anyhow!("vision mmproj not loaded for {}", self.model_name))?;
        let (n_vis, vis_embeds) = vis.encode_rgb(rgb, width, height, max_soft_tokens, &self.pool)?;
        let ModelWeights::Gemma2 { n_embd, token_embd, .. } = &self.weights;
        let d = *n_embd;
        anyhow::ensure!(
            vis.proj_dim == d,
            "vision projector dim {} != backbone dim {d}",
            vis.proj_dim
        );
        let emb_scale = (d as f32).sqrt();
        let mut prefix_ids = Vec::with_capacity(2);
        if let Some(bos) = self.tokenizer.bos_id {
            prefix_ids.push(bos);
        }
        if let Some(boi) = self.tokenizer.token_id("<|image>") {
            prefix_ids.push(boi);
        }
        let mut suffix_ids = Vec::with_capacity(2);
        if let Some(eoi) = self.tokenizer.token_id("<image|>") {
            suffix_ids.push(eoi);
        }
        if let Some(eos) = self.tokenizer.eos_id {
            suffix_ids.push(eos);
        }

        let seq = prefix_ids.len() + n_vis + suffix_ids.len();
        let mut hidden = vec![0.0f32; seq * d];
        let mut cursor = 0usize;
        for &tok_id in &prefix_ids {
            let row = &mut hidden[cursor * d..(cursor + 1) * d];
            self.gguf.embed_row(token_embd, tok_id as usize, row);
            scale_f32_inplace(row, emb_scale);
            cursor += 1;
        }
        hidden[cursor * d..(cursor + n_vis) * d].copy_from_slice(&vis_embeds);
        cursor += n_vis;
        for &tok_id in &suffix_ids {
            let row = &mut hidden[cursor * d..(cursor + 1) * d];
            self.gguf.embed_row(token_embd, tok_id as usize, row);
            scale_f32_inplace(row, emb_scale);
            cursor += 1;
        }
        self.forward_gemma2_hidden(hidden, &[0..seq])?
            .pop()
            .context("missing image embedding")
    }

    /// Embed mono 16 kHz `f32` PCM audio directly into the unified EmbeddingGemma-2 vector space
    /// via `gemma4a` Conformer (`mmproj-embeddinggemma-2-BF16.gguf`) -> 24L bidirectional backbone.
    pub fn embed_audio_pcm16k(&self, pcm_16k: &[f32]) -> Result<Vec<f32>> {
        let aud = self
            .audio
            .as_ref()
            .ok_or_else(|| anyhow!("audio mmproj not loaded for {}", self.model_name))?;
        anyhow::ensure!(!pcm_16k.is_empty(), "empty PCM audio for embedding");
        let (n_frames, mel) = aud.mel.compute(pcm_16k)?;
        anyhow::ensure!(n_frames > 0, "audio clip too short for 128-mel frame extraction");
        let (n_aud, aud_embeds) = aud.encode(&mel, n_frames, &self.pool, &|| false)?;
        anyhow::ensure!(n_aud > 0, "gemma4a produced zero audio tokens");

        let ModelWeights::Gemma2 { n_embd, token_embd, .. } = &self.weights;
        let d = *n_embd;
        anyhow::ensure!(
            aud.proj_dim == d,
            "audio projector dim {} != backbone dim {d}",
            aud.proj_dim
        );
        let emb_scale = (d as f32).sqrt();
        let mut prefix_ids = Vec::with_capacity(2);
        if let Some(bos) = self.tokenizer.bos_id {
            prefix_ids.push(bos);
        }
        if let Some(boa) = self.tokenizer.token_id("<|audio>") {
            prefix_ids.push(boa);
        }
        let mut suffix_ids = Vec::with_capacity(2);
        if let Some(eoa) = self.tokenizer.token_id("<audio|>") {
            suffix_ids.push(eoa);
        }
        if let Some(eos) = self.tokenizer.eos_id {
            suffix_ids.push(eos);
        }

        let max_aud_tokens = self
            .max_seq_len
            .saturating_sub(prefix_ids.len() + suffix_ids.len())
            .max(1);
        let use_aud = n_aud.min(max_aud_tokens);
        let seq = prefix_ids.len() + use_aud + suffix_ids.len();
        let mut hidden = vec![0.0f32; seq * d];
        let mut cursor = 0usize;
        for &tok_id in &prefix_ids {
            let row = &mut hidden[cursor * d..(cursor + 1) * d];
            self.gguf.embed_row(token_embd, tok_id as usize, row);
            scale_f32_inplace(row, emb_scale);
            cursor += 1;
        }
        hidden[cursor * d..(cursor + use_aud) * d].copy_from_slice(&aud_embeds[..use_aud * d]);
        cursor += use_aud;
        for &tok_id in &suffix_ids {
            let row = &mut hidden[cursor * d..(cursor + 1) * d];
            self.gguf.embed_row(token_embd, tok_id as usize, row);
            scale_f32_inplace(row, emb_scale);
            cursor += 1;
        }
        self.forward_gemma2_hidden(hidden, &[0..seq])?
            .pop()
            .context("missing audio embedding")
    }

    /// Decode WAV / PCM bytes and embed directly via `gemma4a` -> EmbeddingGemma-2.
    pub fn embed_audio_bytes(&self, bytes: &[u8], fmt: &str) -> Result<Vec<f32>> {
        let pcm = decode_audio_to_pcm16k(bytes, fmt)?;
        self.embed_audio_pcm16k(&pcm)
    }

    fn forward_gemma2(&self, ids: &[u32], spans: &[std::ops::Range<usize>]) -> Result<Vec<Vec<f32>>> {
        if ids.is_empty() {
            return Ok(vec![vec![0.; self.dim()]; spans.len()]);
        }
        let ModelWeights::Gemma2 { n_embd, token_embd, .. } = &self.weights;
        let seq = ids.len();
        let d = *n_embd;
        let emb_scale = (d as f32).sqrt();
        let mut hidden = vec![0.0f32; seq * d];
        for (t, &tok_id) in ids.iter().enumerate() {
            let row = &mut hidden[t * d..(t + 1) * d];
            self.gguf.embed_row(token_embd, tok_id as usize, row);
            scale_f32_inplace(row, emb_scale);
        }
        self.forward_gemma2_hidden(hidden, spans)
    }

    fn forward_gemma2_hidden(
        &self,
        mut hidden: Vec<f32>,
        spans: &[std::ops::Range<usize>],
    ) -> Result<Vec<Vec<f32>>> {
        let ModelWeights::Gemma2 {
            n_embd,
            n_out,
            n_ff,
            n_heads,
            ple_dim,
            sliding_window,
            rms_eps,
            token_embd: _,
            per_layer_model_proj,
            per_layer_proj_norm,
            output_norm,
            output_proj,
            layers,
        } = &self.weights;

        let d = *n_embd;
        let seq = hidden.len() / d;
        if seq == 0 {
            return Ok(vec![vec![0.; self.dim()]; spans.len()]);
        }
        let mut bounds = Vec::with_capacity(seq);
        for span in spans {
            bounds.extend(std::iter::repeat_n((span.start, span.end), span.len()));
        }
        let n_layers = layers.len();
        let ff = *n_ff;
        let pd = *ple_dim;
        let emb_scale = (d as f32).sqrt();
        let inv_emb_scale = 1.0 / emb_scale;
        let pool = Some(self.pool.as_ref());

        // 2. Per-layer inputs: single cache-tiled parallel GEMM over all tokens
        let ple_total = n_layers * pd;
        let mut ple_inputs = vec![0.0f32; seq * ple_total];
        self.gguf
            .matmat(per_layer_model_proj, &hidden, &mut ple_inputs, seq, pool);
        let mut ple_normed = vec![0.0f32; pd];
        for t in 0..seq {
            let p_t = &mut ple_inputs[t * ple_total..(t + 1) * ple_total];
            scale_f32_inplace(p_t, inv_emb_scale);
            for l in 0..n_layers {
                let slice = &mut p_t[l * pd..(l + 1) * pd];
                rms_norm_f32_simd(slice, Some(per_layer_proj_norm), *rms_eps, &mut ple_normed);
                slice.copy_from_slice(&ple_normed);
            }
        }

        // 3. Preallocate reusable scratch buffers (sized to actual per-layer max Q/KV/head_dim, avoiding hardcoded bounds).
        let max_q_dim = layers
            .iter()
            .map(|l| (*n_heads) * l.head_dim)
            .max()
            .unwrap_or(0);
        let max_kv_dim = layers
            .iter()
            .map(|l| l.n_kv_heads * l.head_dim)
            .max()
            .unwrap_or(0);
        let max_hd = layers.iter().map(|l| l.head_dim).max().unwrap_or(0);
        let mut norm_buf = vec![0.0f32; seq * d];
        let mut q_buf = vec![0.0f32; seq * max_q_dim];
        let mut k_buf = vec![0.0f32; seq * max_kv_dim];
        let mut v_buf = vec![0.0f32; seq * max_kv_dim];
        let mut attn_ctx_all = vec![0.0f32; seq * max_q_dim];
        let mut attn_out_all = vec![0.0f32; seq * d];
        let mut gate_all = vec![0.0f32; seq * ff];
        let mut up_all = vec![0.0f32; seq * ff];
        let mut ffn_out_all = vec![0.0f32; seq * d];
        let mut ple_gate_all = vec![0.0f32; seq * pd];
        let mut ple_proj_all = vec![0.0f32; seq * d];
        let mut norm_tmp = vec![0.0f32; d.max(max_hd)];
        let mut scores = vec![0.0f32; seq];

        for (l_idx, layer) in layers.iter().enumerate() {
            let hd = layer.head_dim;
            let q_dim = (*n_heads) * hd;
            let kv_dim = layer.n_kv_heads * hd;
            let group_size = (*n_heads) / layer.n_kv_heads;

            // -- Attention block --
            for t in 0..seq {
                rms_norm_f32_simd(
                    &hidden[t * d..(t + 1) * d],
                    Some(&layer.attn_norm),
                    *rms_eps,
                    &mut norm_buf[t * d..(t + 1) * d],
                );
            }
            self.gguf
                .matmat(&layer.wq, &norm_buf, &mut q_buf[..seq * q_dim], seq, pool);
            self.gguf
                .matmat(&layer.wk, &norm_buf, &mut k_buf[..seq * kv_dim], seq, pool);
            self.gguf
                .matmat(&layer.wv, &norm_buf, &mut v_buf[..seq * kv_dim], seq, pool);

            for t in 0..seq {
                let q_t = &mut q_buf[t * q_dim..(t + 1) * q_dim];
                let k_t = &mut k_buf[t * kv_dim..(t + 1) * kv_dim];
                let v_t = &mut v_buf[t * kv_dim..(t + 1) * kv_dim];
                for head in 0..*n_heads {
                    let qh = &mut q_t[head * hd..(head + 1) * hd];
                    rms_norm_f32_simd(qh, Some(&layer.attn_q_norm), *rms_eps, &mut norm_tmp[..hd]);
                    qh.copy_from_slice(&norm_tmp[..hd]);
                    apply_rope_neox_inplace(qh, t - bounds[t].0, hd, layer.rot_dim, layer.rope_base);
                }
                for kv_h in 0..layer.n_kv_heads {
                    let kh = &mut k_t[kv_h * hd..(kv_h + 1) * hd];
                    rms_norm_f32_simd(kh, Some(&layer.attn_k_norm), *rms_eps, &mut norm_tmp[..hd]);
                    kh.copy_from_slice(&norm_tmp[..hd]);
                    apply_rope_neox_inplace(kh, t - bounds[t].0, hd, layer.rot_dim, layer.rope_base);

                    let vh = &mut v_t[kv_h * hd..(kv_h + 1) * hd];
                    rms_norm_f32_simd(vh, None, *rms_eps, &mut norm_tmp[..hd]);
                    vh.copy_from_slice(&norm_tmp[..hd]);
                }
            }

            let half_win = *sliding_window;
            for t in 0..seq {
                let (start, end) = bounds[t];
                let s_lo = if layer.is_swa { t.saturating_sub(half_win).max(start) } else { start };
                let s_hi = if layer.is_swa { (t + half_win + 1).min(end) } else { end };
                let span = s_hi - s_lo;
                let q_t = &q_buf[t * q_dim..(t + 1) * q_dim];
                let ctx_t = &mut attn_ctx_all[t * q_dim..(t + 1) * q_dim];
                for head in 0..*n_heads {
                    let kv_h = head / group_size;
                    let qh = &q_t[head * hd..(head + 1) * hd];
                    for (si, s) in (s_lo..s_hi).enumerate() {
                        let kh = &k_buf[s * kv_dim + kv_h * hd..s * kv_dim + (kv_h + 1) * hd];
                        scores[si] = dot_f32_simd(qh, kh);
                    }
                    softmax_f32_simd(&mut scores[..span]);
                    let ctx_h = &mut ctx_t[head * hd..(head + 1) * hd];
                    ctx_h.fill(0.0);
                    for (si, s) in (s_lo..s_hi).enumerate() {
                        let vh = &v_buf[s * kv_dim + kv_h * hd..s * kv_dim + (kv_h + 1) * hd];
                        axpy_f32_simd(scores[si], vh, ctx_h);
                    }
                }
            }
            self.gguf.matmat(
                &layer.wo,
                &attn_ctx_all[..seq * q_dim],
                &mut attn_out_all,
                seq,
                pool,
            );
            for t in 0..seq {
                rms_norm_f32_simd(
                    &attn_out_all[t * d..(t + 1) * d],
                    Some(&layer.post_attention_norm),
                    *rms_eps,
                    &mut norm_tmp[..d],
                );
                add_inplace_f32_simd(&mut hidden[t * d..(t + 1) * d], &norm_tmp[..d]);
            }

            // -- FFN (GeGLU) --
            for t in 0..seq {
                rms_norm_f32_simd(
                    &hidden[t * d..(t + 1) * d],
                    Some(&layer.ffn_norm),
                    *rms_eps,
                    &mut norm_buf[t * d..(t + 1) * d],
                );
            }
            self.gguf
                .matmat(&layer.ffn_gate, &norm_buf, &mut gate_all, seq, pool);
            self.gguf
                .matmat(&layer.ffn_up, &norm_buf, &mut up_all, seq, pool);
            for i in 0..seq * ff {
                gate_all[i] = gelu_tanh_f32_scalar(gate_all[i]) * up_all[i];
            }
            self.gguf
                .matmat(&layer.ffn_down, &gate_all, &mut ffn_out_all, seq, pool);
            for t in 0..seq {
                rms_norm_f32_simd(
                    &ffn_out_all[t * d..(t + 1) * d],
                    Some(&layer.post_ffw_norm),
                    *rms_eps,
                    &mut norm_tmp[..d],
                );
                add_inplace_f32_simd(&mut hidden[t * d..(t + 1) * d], &norm_tmp[..d]);
            }

            // -- PLE residual injection + layer_output_scale --
            self.gguf
                .matmat(&layer.inp_gate, &hidden, &mut ple_gate_all, seq, pool);
            for t in 0..seq {
                let ple_t =
                    &ple_inputs[t * ple_total + l_idx * pd..t * ple_total + (l_idx + 1) * pd];
                let g_t = &mut ple_gate_all[t * pd..(t + 1) * pd];
                for i in 0..pd {
                    g_t[i] = gelu_tanh_f32_scalar(g_t[i]) * ple_t[i];
                }
            }
            self.gguf
                .matmat(&layer.proj, &ple_gate_all, &mut ple_proj_all, seq, pool);
            for t in 0..seq {
                let x_t = &mut hidden[t * d..(t + 1) * d];
                rms_norm_f32_simd(
                    &ple_proj_all[t * d..(t + 1) * d],
                    Some(&layer.post_norm),
                    *rms_eps,
                    &mut norm_tmp[..d],
                );
                add_inplace_f32_simd(x_t, &norm_tmp[..d]);
                scale_f32_inplace(x_t, layer.layer_output_scale);
            }
        }

        let mut results = Vec::with_capacity(spans.len());
        let mut pooled = vec![0.0f32; d];
        for span in spans {
            let mut out = vec![0.0f32; *n_out];
            if !span.is_empty() {
                pooled.fill(0.);
                for t in span.clone() {
                    rms_norm_f32_simd(
                        &hidden[t * d..(t + 1) * d], Some(output_norm),
                        *rms_eps, &mut norm_tmp[..d],
                    );
                    add_inplace_f32_simd(&mut pooled, &norm_tmp[..d]);
                }
                scale_f32_inplace(&mut pooled, 1.0 / span.len() as f32);
                self.gguf.matvec(output_proj, &pooled, &mut out);
                l2_normalize_f32_inplace(&mut out);
            }
            results.push(apply_mrl_dim(out, self.mrl_dim));
        }
        Ok(results)
    }
}

// -- Zero-copy SQLite BLOB batch SIMD cosine Top-K retrieval --

#[derive(Clone, Copy)]
struct ScoredIdx {
    idx: usize,
    score: f32,
}

impl PartialEq for ScoredIdx {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.idx == other.idx
    }
}
impl Eq for ScoredIdx {}
impl PartialOrd for ScoredIdx {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for ScoredIdx {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap: lowest score sits on top for cheap eviction.
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

/// Zero-copy batch SIMD cosine Top-K retrieval over a packed SQLite BLOB (`[N, dim]` little-endian `f32`).
pub fn simd_batch_cosine_top_k(
    query: &[f32],
    blob: &[u8],
    dim: usize,
    top_k: usize,
) -> Vec<(usize, f32)> {
    if query.len() != dim || dim == 0 || top_k == 0 {
        return Vec::new();
    }
    let row_bytes = dim * 4;
    let n = blob.len() / row_bytes;
    if n == 0 {
        return Vec::new();
    }

    let mut heap: BinaryHeap<ScoredIdx> = BinaryHeap::with_capacity(top_k + 1);
    if let Ok(all_f32) = bytemuck::try_cast_slice::<u8, f32>(&blob[..n * row_bytes]) {
        for i in 0..n {
            let row = &all_f32[i * dim..(i + 1) * dim];
            let score = cosine_similarity_f32_simd(query, row);
            push_top_k(&mut heap, top_k, i, score);
        }
    } else {
        let mut scratch = vec![0.0f32; dim];
        for i in 0..n {
            let row_b = &blob[i * row_bytes..(i + 1) * row_bytes];
            for c in 0..dim {
                let o = c * 4;
                scratch[c] = f32::from_le_bytes([row_b[o], row_b[o + 1], row_b[o + 2], row_b[o + 3]]);
            }
            let score = cosine_similarity_f32_simd(query, &scratch);
            push_top_k(&mut heap, top_k, i, score);
        }
    }

    let mut out: Vec<(usize, f32)> = heap.into_iter().map(|s| (s.idx, s.score)).collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

/// Zero-copy batch SIMD cosine Top-K retrieval over a slice of SQLite row BLOBs.
pub fn simd_batch_cosine_top_k_slices(
    query: &[f32],
    rows: &[&[u8]],
    dim: usize,
    top_k: usize,
) -> Vec<(usize, f32)> {
    if query.len() != dim || dim == 0 || top_k == 0 || rows.is_empty() {
        return Vec::new();
    }
    let expected = dim * 4;
    let mut heap: BinaryHeap<ScoredIdx> = BinaryHeap::with_capacity(top_k + 1);
    let mut scratch = Vec::new();
    for (i, raw) in rows.iter().enumerate() {
        if raw.len() != expected {
            continue;
        }
        let score = if let Ok(vec_f32) = bytemuck::try_cast_slice::<u8, f32>(raw) {
            cosine_similarity_f32_simd(query, vec_f32)
        } else {
            scratch.resize(dim, 0.0);
            for c in 0..dim {
                let o = c * 4;
                scratch[c] = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
            }
            cosine_similarity_f32_simd(query, &scratch)
        };
        push_top_k(&mut heap, top_k, i, score);
    }
    let mut out: Vec<(usize, f32)> = heap.into_iter().map(|s| (s.idx, s.score)).collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

#[inline]
fn push_top_k(heap: &mut BinaryHeap<ScoredIdx>, top_k: usize, idx: usize, score: f32) {
    if !score.is_finite() {
        return;
    }
    if heap.len() < top_k {
        heap.push(ScoredIdx { idx, score });
    } else if let Some(top) = heap.peek() {
        if score > top.score {
            heap.pop();
            heap.push(ScoredIdx { idx, score });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_simd_batch_cosine_top_k() {
        let dim = 16usize;
        let mut blob = Vec::new();
        let query: Vec<f32> = (0..dim).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
        let vecs = [
            vec![0.1f32; dim],
            {
                let mut v = vec![0.0f32; dim];
                v[0] = 0.99;
                v[1] = 0.14;
                v
            },
            {
                let mut v = vec![0.0f32; dim];
                v[2] = 1.0;
                v
            },
            {
                let mut v = vec![0.0f32; dim];
                v[0] = 0.7;
                v[1] = 0.7;
                v
            },
        ];
        for v in &vecs {
            for &x in v {
                blob.extend_from_slice(&x.to_le_bytes());
            }
        }
        let top = simd_batch_cosine_top_k(&query, &blob, dim, 2);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].0, 1);
        assert_eq!(top[1].0, 3);
        assert!(top[0].1 > top[1].1);

        let slices: Vec<&[u8]> = blob.chunks_exact(dim * 4).collect();
        let top_s = simd_batch_cosine_top_k_slices(&query, &slices, dim, 2);
        assert_eq!(top_s, top);
    }

    #[test]
    #[ignore = "requires local model weights (run with --release -- --ignored)"]
    fn test_real_embeddinggemma2_bf16_gguf_semantics_and_latency() {
        let Ok(models_dir) = std::env::var("WIFE_BODY_MODELS_DIR") else { return };
        let path = Path::new(&models_dir).join("embedding/embeddinggemma-2-gguf/embeddinggemma-2-BF16.gguf");
        let t_load = Instant::now();
        let emb = NativeCpuEmbedder::load(&path).expect("load embeddinggemma-2-BF16.gguf");
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(emb.arch(), EmbedArch::GemmaEmbedding2);
        assert_eq!(emb.dim(), 768);

        #[derive(serde::Deserialize)]
        struct EmbedCpuFixtures {
            gemma_q: String,
            gemma_pos: String,
            gemma_neg: String,
            gemma_q2: String,
            gemma_pos2: String,
        }
        static FX: std::sync::OnceLock<EmbedCpuFixtures> = std::sync::OnceLock::new();
        let fx = FX.get_or_init(|| {
            serde_json::from_str(include_str!("../tests/fixtures/embed_cpu.json"))
                .expect("parse embed_cpu fixture")
        });
        let q = fx.gemma_q.clone();
        let pos = fx.gemma_pos.clone();
        let neg = fx.gemma_neg.clone();
        let q2 = fx.gemma_q2.clone();
        let pos2 = fx.gemma_pos2.clone();

        let t_one = Instant::now();
        let vq = emb.embed_one(&q).expect("embed q");
        let one_ms = t_one.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(vq.len(), 768);
        let norm_q: f32 = vq.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm_q - 1.0).abs() < 1e-4, "expected unit norm, got {norm_q}");

        let batch = vec![q.clone(), pos, neg, q2, pos2];
        let t_batch = Instant::now();
        let vecs = emb.embed_batch(&batch).expect("embed batch");
        let batch_ms = t_batch.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(vecs.len(), batch.len());
        for v in &vecs {
            let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((n - 1.0).abs() < 1e-4, "norm={n}");
        }

        let sim_pos = cosine_similarity_f32_simd(&vecs[0], &vecs[1]);
        let sim_neg = cosine_similarity_f32_simd(&vecs[0], &vecs[2]);
        let sim_pos2 = cosine_similarity_f32_simd(&vecs[3], &vecs[4]);
        let sim_cross = cosine_similarity_f32_simd(&vecs[0], &vecs[4]);
        println!(
            "[embed_cpu][gemma-embedding2 BF16] load={load_ms:.1}ms single={one_ms:.1}ms batch5={batch_ms:.1}ms dim={} sim_pos={sim_pos:.4} sim_neg={sim_neg:.4} sim_pos2={sim_pos2:.4} sim_cross={sim_cross:.4}",
            emb.dim()
        );
        println!(
            "  tok_lens: q={} pos={} neg={}",
            emb.tokenize(&q).len(),
            emb.tokenize(&batch[1]).len(),
            emb.tokenize(&batch[2]).len()
        );
        assert!(
            sim_pos > sim_neg,
            "semantic relevance failed: sim_pos={sim_pos:.4} <= sim_neg={sim_neg:.4}"
        );
        assert!(
            sim_pos2 > sim_cross,
            "semantic relevance 2 failed: sim_pos2={sim_pos2:.4} <= sim_cross={sim_cross:.4}"
        );
    }

    #[test]
    fn test_l02_tokenizer_max_len_budget_and_m06_validation() {
        let mut token_to_id = HashMap::new();
        for (i, s) in ["<unk>", "<bos>", "<eos>", &format!("{}hello", crate::tokenizer::SPM_SPACE), &format!("{}world", crate::tokenizer::SPM_SPACE)]
            .into_iter()
            .enumerate()
        {
            token_to_id.insert(s.to_string(), i as u32);
        }
        let tok = FastGgufTokenizer {
            kind: TokKind::Gemma4,
            token_to_id,
            merges: HashMap::new(),
            byte_tokens: [0u32; 256],
            byte_to_char: ['\0'; 256],
            bos_id: Some(1),
            eos_id: Some(2),
            unk_id: 0,
            add_bos: true,
            add_eos: true,
            add_space_prefix: true,
        };
        assert!(tok.encode("hello world", 0).is_empty());
        assert_eq!(tok.encode("hello world", 1), vec![2]);
        assert_eq!(tok.encode("hello world", 2), vec![1, 2]);
        let enc3 = tok.encode("hello world", 3);
        assert!(enc3.len() <= 3 && enc3[0] == 1 && *enc3.last().unwrap() == 2);
    }
}
