//! Pure-Rust AVX2/FMA static-graph ONNX executor (Wave E2: removes `onnxruntime.dll` dependency).
//!
//! Covers all 11 active local `.onnx` models (FireRedVAD / TurnSense v1.1 / LiveKit Turn v0.4.1 /
//! SenseVoiceSmall / Qwen3-ASR-0.6B encoder & merged decoder / WeSpeaker CAM++ / CED-Mini /
//! emotion2vec+ Large / PP-OCRv6 det & rec / SigLIP2 ONNX-Q4):
//! - Zero external C++ runtime or protobuf libraries; embeds a minimal read-only mmap Protobuf wire parser
//!   with cached mmap external-data resolution (`TensorProto.data_location == EXTERNAL`);
//! - Offline static flat graph compilation at load time: folds `Constant` nodes, aliases away `Identity` nodes,
//!   validates 100% `op_type` support, compiles `If` subgraphs, and keeps `INT8`/`UINT8`/`Q4` weights compact;
//! - Hot path preallocates and liveness-recycles `TensorBuf` arenas, reusing `cpu_simd.rs` AVX2/FMA and
//!   `ECoreThreadPool` pinned to Windows E-cores (CPU-only, 0 VRAM).

mod conv;
mod feedback;
mod fusion;
pub use feedback::OnnxFeedback;
#[cfg(test)]
mod parity;

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use parking_lot::Mutex;

use crate::cpu_simd::{
    bf16_to_f32, f16_to_f32, gelu_erf_f32_simd, gelu_tanh_f32_simd, gemm_f32_f32_par,
    gemm_nbits_q4_par, gemm_u8_i8_par, gemm_u8_u8_par, hard_sigmoid_f32_simd,
    relu_f32_simd, sigmoid_f32_simd, softmax_f32_simd, ECoreThreadPool,
};

// -- ONNX TensorProto DataType ----------------------------------------------

pub const ONNX_FLOAT: i32 = 1;
pub const ONNX_UINT8: i32 = 2;
pub const ONNX_INT8: i32 = 3;
pub const ONNX_UINT16: i32 = 4;
pub const ONNX_INT16: i32 = 5;
pub const ONNX_INT32: i32 = 6;
pub const ONNX_INT64: i32 = 7;
pub const ONNX_BOOL: i32 = 9;
pub const ONNX_FLOAT16: i32 = 10;
pub const ONNX_DOUBLE: i32 = 11;
pub const ONNX_BFLOAT16: i32 = 16;

/// Full list of ONNX operators natively supported by this executor (100% coverage of all 2026 local `.onnx` models).
pub const SUPPORTED_ONNX_OPS: &[&str] = &[
    "Abs",
    "Add",
    "ArgMax",
    "AveragePool",
    "BatchNormalization",
    "BiasGelu",
    "Cast",
    "Clip",
    "Concat",
    "Constant",
    "ConstantOfShape",
    "Conv",
    "ConvTranspose",
    "Cos",
    "DequantizeLinear",
    "Div",
    "DynamicQuantizeLinear",
    "Equal",
    "Erf",
    "Exp",
    "Expand",
    "Flatten",
    "Gather",
    "Gelu",
    "Gemm",
    "GlobalAveragePool",
    "Greater",
    "GreaterOrEqual",
    "HardSigmoid",
    "Identity",
    "If",
    "LayerNormalization",
    "Less",
    "MatMul",
    "MatMulInteger",
    "MatMulNBits",
    "MaxPool",
    "Mod",
    "Mul",
    "Neg",
    "Pad",
    "Pow",
    "QuantizeLinear",
    "Range",
    "ReduceL2",
    "ReduceMax",
    "ReduceMean",
    "ReduceProd",
    "ReduceSum",
    "Relu",
    "Reshape",
    "Resize",
    "ScatterND",
    "Shape",
    "Sigmoid",
    "Sin",
    "SkipLayerNormalization",
    "Slice",
    "Softmax",
    "Split",
    "Sqrt",
    "Squeeze",
    "Sub",
    "Tanh",
    "Tile",
    "Transpose",
    "Trilu",
    "Unsqueeze",
    "Where",
];

// -- Lightweight zero-dependency Protobuf wire decoder --

#[inline]
fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() {
            bail!("protobuf varint truncated at {}", *pos);
        }
        let b = buf[*pos];
        *pos += 1;
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 70 {
            bail!("protobuf varint overflow at {}", *pos);
        }
    }
}

enum PbField<'a> {
    Varint(u64),
    Fixed64([u8; 8]),
    Bytes(&'a [u8]),
    Fixed32([u8; 4]),
}

struct PbIter<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> PbIter<'a> {
    #[inline]
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn next_field(&mut self) -> Result<Option<(u32, PbField<'a>)>> {
        if self.pos >= self.buf.len() {
            return Ok(None);
        }
        let tag = read_varint(self.buf, &mut self.pos)?;
        let field_num = (tag >> 3) as u32;
        let wire = (tag & 7) as u8;
        let val = match wire {
            0 => PbField::Varint(read_varint(self.buf, &mut self.pos)?),
            1 => {
                if self.pos + 8 > self.buf.len() {
                    bail!("protobuf fixed64 truncated");
                }
                let arr: [u8; 8] = self.buf[self.pos..self.pos + 8].try_into().unwrap();
                self.pos += 8;
                PbField::Fixed64(arr)
            }
            2 => {
                let len = usize::try_from(read_varint(self.buf, &mut self.pos)?)
                    .context("protobuf length overflow")?;
                let end = self
                    .pos
                    .checked_add(len)
                    .ok_or_else(|| anyhow!("protobuf slice overflow"))?;
                if end > self.buf.len() {
                    bail!("protobuf bytes truncated ({end} > {})", self.buf.len());
                }
                let s = &self.buf[self.pos..end];
                self.pos = end;
                PbField::Bytes(s)
            }
            5 => {
                if self.pos + 4 > self.buf.len() {
                    bail!("protobuf fixed32 truncated");
                }
                let arr: [u8; 4] = self.buf[self.pos..self.pos + 4].try_into().unwrap();
                self.pos += 4;
                PbField::Fixed32(arr)
            }
            other => bail!("unsupported protobuf wire type {other}"),
        };
        Ok(Some((field_num, val)))
    }
}

fn read_packed_varints(bytes: &[u8], out: &mut Vec<i64>) -> Result<()> {
    let mut pos = 0usize;
    while pos < bytes.len() {
        out.push(read_varint(bytes, &mut pos)? as i64);
    }
    Ok(())
}

// -- Compact runtime tensor container (zero INT8/U8 expansion) --

// Gather on the leading KV layer axis and contiguous Slice/Split can
// share storage. A view never exposes values outside its logical range,
// even when the last owner is transferred to the public output.
#[derive(Clone, Debug)]
struct FloatView {
    storage: feedback::Storage,
    range: std::ops::Range<usize>,
    repeat: Option<Arc<RepeatedBlocks>>,
}

// ONNX exports grouped-query attention as an expansion along a singleton
// axis followed by a reshape. Keep each physical head once. Other consumers
// can request the contiguous logical tensor through the usual slice API.
#[derive(Debug)]
struct RepeatedBlocks {
    size: usize,
    copies: usize,
    dense: std::sync::OnceLock<Vec<f32>>,
}

impl FloatView {
    fn new(storage: Arc<Vec<f32>>) -> Self {
        Self { range: 0..storage.len(), storage: feedback::Storage::Flat(storage), repeat: None }
    }

    fn repeated(&self, size: usize, copies: usize) -> Self {
        debug_assert!(self.repeat.is_none() && size > 0 && self.len() % size == 0);
        let repeat = RepeatedBlocks { size, copies, dense: std::sync::OnceLock::new() };
        Self { repeat: Some(Arc::new(repeat)), ..self.clone() }
    }

    fn len(&self) -> usize {
        self.range.len() * self.repeat.as_ref().map_or(1, |r| r.copies)
    }
}

impl std::ops::Deref for FloatView {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        let Some(r) = &self.repeat else { return self.physical() };
        r.dense.get_or_init(|| {
            let mut out = Vec::with_capacity(self.len());
            for block in self.physical().chunks_exact(r.size) {
                for _ in 0..r.copies { out.extend_from_slice(block); }
            }
            out
        })
    }
}

#[derive(Clone, Debug)]
enum TensorData {
    F32(FloatView),
    I64(Vec<i64>),
    I32(Vec<i32>),
    I8(Vec<i8>),
    U8(Vec<u8>),
    Bool(Vec<bool>),
}

impl TensorData {
    #[allow(dead_code)]
    fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::Bool(v) => v.len(),
        }
    }

    fn as_f32(&self) -> Result<&[f32]> {
        match self {
            Self::F32(v) => Ok(v),
            _ => bail!("expected F32 tensor"),
        }
    }

    fn packed_f32(data: Vec<f32>) -> Self {
        Self::F32(FloatView::new(Arc::new(data)))
    }

    fn floats(&self) -> std::borrow::Cow<'_, [f32]> {
        match self {
            Self::F32(data) => std::borrow::Cow::Borrowed(data),
            _ => std::borrow::Cow::Owned(self.to_f32_vec()),
        }
    }

    fn into_floats(self) -> Vec<f32> {
        match self {
            Self::F32(data) => data.into_vec(),
            _ => self.to_f32_vec(),
        }
    }

    fn to_f32_vec(&self) -> Vec<f32> {
        match self {
            Self::F32(v) => v.to_vec(),
            Self::I64(v) => v.iter().map(|&x| x as f32).collect(),
            Self::I32(v) => v.iter().map(|&x| x as f32).collect(),
            Self::I8(v) => v.iter().map(|&x| x as f32).collect(),
            Self::U8(v) => v.iter().map(|&x| x as f32).collect(),
            Self::Bool(v) => v.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect(),
        }
    }

    fn to_i64_vec(&self) -> Vec<i64> {
        match self {
            Self::I64(v) => v.clone(),
            Self::I32(v) => v.iter().map(|&x| x as i64).collect(),
            Self::I8(v) => v.iter().map(|&x| x as i64).collect(),
            Self::U8(v) => v.iter().map(|&x| x as i64).collect(),
            Self::F32(v) => v.iter().map(|&x| x as i64).collect(),
            Self::Bool(v) => v.iter().map(|&x| if x { 1 } else { 0 }).collect(),
        }
    }

    fn to_i32_vec(&self) -> Vec<i32> {
        match self {
            Self::I32(v) => v.clone(),
            Self::I64(v) => v.iter().map(|&x| x as i32).collect(),
            Self::I8(v) => v.iter().map(|&x| x as i32).collect(),
            Self::U8(v) => v.iter().map(|&x| x as i32).collect(),
            Self::F32(v) => v.iter().map(|&x| x as i32).collect(),
            Self::Bool(v) => v.iter().map(|&x| if x { 1 } else { 0 }).collect(),
        }
    }

    fn to_u8_vec(&self) -> Vec<u8> {
        match self {
            Self::U8(v) => v.clone(),
            Self::I8(v) => v.iter().map(|&x| x as u8).collect(),
            Self::I32(v) => v.iter().map(|&x| x as u8).collect(),
            Self::I64(v) => v.iter().map(|&x| x as u8).collect(),
            Self::F32(v) => v.iter().map(|&x| x as u8).collect(),
            Self::Bool(v) => v.iter().map(|&x| if x { 1 } else { 0 }).collect(),
        }
    }

    fn to_i8_vec(&self) -> Vec<i8> {
        match self {
            Self::I8(v) => v.clone(),
            Self::U8(v) => v.iter().map(|&x| x as i8).collect(),
            Self::I32(v) => v.iter().map(|&x| x as i8).collect(),
            Self::I64(v) => v.iter().map(|&x| x as i8).collect(),
            Self::F32(v) => v.iter().map(|&x| x as i8).collect(),
            Self::Bool(v) => v.iter().map(|&x| if x { 1 } else { 0 }).collect(),
        }
    }

    fn to_bool_vec(&self) -> Vec<bool> {
        match self {
            Self::Bool(v) => v.clone(),
            Self::F32(v) => v.iter().map(|&x| x != 0.0).collect(),
            Self::I64(v) => v.iter().map(|&x| x != 0).collect(),
            Self::I32(v) => v.iter().map(|&x| x != 0).collect(),
            Self::I8(v) => v.iter().map(|&x| x != 0).collect(),
            Self::U8(v) => v.iter().map(|&x| x != 0).collect(),
        }
    }

    fn dtype_id(&self) -> i32 {
        match self {
            Self::F32(_) => ONNX_FLOAT,
            Self::I64(_) => ONNX_INT64,
            Self::I32(_) => ONNX_INT32,
            Self::I8(_) => ONNX_INT8,
            Self::U8(_) => ONNX_UINT8,
            Self::Bool(_) => ONNX_BOOL,
        }
    }
}

#[derive(Clone, Debug)]
struct Tensor {
    shape: Vec<usize>,
    data: TensorData,
}

impl Tensor {
    #[inline]
    fn f32(shape: Vec<usize>, data: Vec<f32>) -> Self {
        Self {
            shape,
            data: TensorData::packed_f32(data),
        }
    }
    #[inline]
    fn i64(shape: Vec<usize>, data: Vec<i64>) -> Self {
        Self {
            shape,
            data: TensorData::I64(data),
        }
    }
    #[inline]
    fn i32(shape: Vec<usize>, data: Vec<i32>) -> Self {
        Self {
            shape,
            data: TensorData::I32(data),
        }
    }
    #[inline]
    fn u8(shape: Vec<usize>, data: Vec<u8>) -> Self {
        Self {
            shape,
            data: TensorData::U8(data),
        }
    }
    #[inline]
    fn bool_(shape: Vec<usize>, data: Vec<bool>) -> Self {
        Self {
            shape,
            data: TensorData::Bool(data),
        }
    }
    #[inline]
    #[allow(dead_code)]
    fn numel(&self) -> usize {
        self.data.len()
    }
}

fn shape_numel(shape: &[usize]) -> usize {
    if shape.is_empty() {
        1
    } else {
        shape.iter().copied().product()
    }
}

fn checked_shape_numel(shape: &[usize]) -> Result<usize> {
    let mut acc = 1usize;
    for &d in shape {
        acc = acc
            .checked_mul(d)
            .with_context(|| format!("tensor shape numel overflow for {shape:?}"))?;
    }
    Ok(acc)
}

fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let nd = a.len().max(b.len());
    let mut out = vec![1usize; nd];
    for i in 0..nd {
        let da = if i < nd - a.len() { 1 } else { a[i - (nd - a.len())] };
        let db = if i < nd - b.len() { 1 } else { b[i - (nd - b.len())] };
        if da == db {
            out[i] = da;
        } else if da == 1 {
            out[i] = db;
        } else if db == 1 {
            out[i] = da;
        } else {
            bail!("incompatible broadcast shapes {a:?} vs {b:?}");
        }
    }
    Ok(out)
}

fn broadcast_strides(src_shape: &[usize], out_shape: &[usize]) -> Vec<usize> {
    let nd = out_shape.len();
    let pad = nd - src_shape.len();
    let raw_strides = compute_strides(src_shape);
    let mut out = vec![0usize; nd];
    for i in 0..nd {
        if i < pad {
            out[i] = 0;
        } else {
            let sd = src_shape[i - pad];
            out[i] = if sd == 1 && out_shape[i] != 1 {
                0
            } else {
                raw_strides[i - pad]
            };
        }
    }
    out
}

#[inline]
fn normalize_axis(axis: i64, rank: usize) -> Result<usize> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    if a < 0 || a >= r {
        bail!("axis {axis} out of range for rank {rank}");
    }
    Ok(a as usize)
}

#[inline]
fn normalize_flatten_axis(axis: i64, rank: usize) -> Result<usize> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    if a < 0 || a > r {
        bail!("Flatten axis {axis} out of range [{}, {rank}]", -r);
    }
    Ok(a as usize)
}

// -- TensorProto parsing (raw_data, packed fields, and cached-mmap external data) --

struct ExternalDataCache {
    dir: Option<std::path::PathBuf>,
    mmaps: HashMap<String, Mmap>,
}

impl ExternalDataCache {
    fn new(model_dir: Option<&Path>) -> Self {
        Self {
            dir: model_dir.map(Path::to_path_buf),
            mmaps: HashMap::new(),
        }
    }

    fn slice(&mut self, loc: &str, off: usize, len_opt: Option<usize>, name: &str) -> Result<&[u8]> {
        if !self.mmaps.contains_key(loc) {
            let dir = self
                .dir
                .as_ref()
                .context("external tensor requires model directory")?;
            let path = dir.join(loc);
            let file = File::open(&path)
                .with_context(|| format!("failed to open external tensor file '{}' for '{name}'", path.display()))?;
            let mmap = unsafe { Mmap::map(&file) }
                .with_context(|| format!("failed to mmap external tensor file '{}' for '{name}'", path.display()))?;
            self.mmaps.insert(loc.to_string(), mmap);
        }
        let mmap = &self.mmaps[loc];
        let end = match len_opt {
            Some(l) => off
                .checked_add(l)
                .with_context(|| format!("external tensor '{name}' offset+length overflow"))?,
            None => mmap.len(),
        };
        mmap.get(off..end).with_context(|| {
            format!(
                "external tensor '{name}' range {off}..{end} out of bounds (file len {})",
                mmap.len()
            )
        })
    }
}

fn parse_tensor_proto(bytes: &[u8], ext_cache: &mut ExternalDataCache) -> Result<(String, Tensor)> {
    let mut it = PbIter::new(bytes);
    let mut name = String::new();
    let mut dims_i64: Vec<i64> = Vec::new();
    let mut dtype: i32 = 0;
    let mut raw_data: Option<&[u8]> = None;
    let mut float_data: Vec<f32> = Vec::new();
    let mut int32_data: Vec<i32> = Vec::new();
    let mut int64_data: Vec<i64> = Vec::new();
    let mut double_data: Vec<f64> = Vec::new();
    let mut data_location: i32 = 0;
    let mut ext_kv: Vec<(String, String)> = Vec::new();

    while let Some((fn_, field)) = it.next_field()? {
        match (fn_, field) {
            (1, PbField::Varint(v)) => dims_i64.push(v as i64),
            (1, PbField::Bytes(b)) => read_packed_varints(b, &mut dims_i64)?,
            (2, PbField::Varint(v)) => dtype = v as i32,
            (4, PbField::Fixed32(b)) => float_data.push(f32::from_le_bytes(b)),
            (4, PbField::Bytes(b)) => {
                for c in b.chunks_exact(4) {
                    float_data.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            (5, PbField::Varint(v)) => int32_data.push(v as i32),
            (5, PbField::Bytes(b)) => {
                let mut pos = 0;
                while pos < b.len() {
                    int32_data.push(read_varint(b, &mut pos)? as i32);
                }
            }
            (7, PbField::Varint(v)) => int64_data.push(v as i64),
            (7, PbField::Bytes(b)) => read_packed_varints(b, &mut int64_data)?,
            (8, PbField::Bytes(b)) => name = std::str::from_utf8(b)?.to_string(),
            (9, PbField::Bytes(b)) => raw_data = Some(b),
            (10, PbField::Fixed64(b)) => double_data.push(f64::from_le_bytes(b)),
            (10, PbField::Bytes(b)) => {
                for c in b.chunks_exact(8) {
                    double_data.push(f64::from_le_bytes(c.try_into().unwrap()));
                }
            }
            (13, PbField::Bytes(b)) => {
                let mut eit = PbIter::new(b);
                let mut k = String::new();
                let mut v = String::new();
                while let Some((efn, ef)) = eit.next_field()? {
                    if let PbField::Bytes(sb) = ef {
                        match efn {
                            1 => k = std::str::from_utf8(sb)?.to_string(),
                            2 => v = std::str::from_utf8(sb)?.to_string(),
                            _ => {}
                        }
                    }
                }
                ext_kv.push((k, v));
            }
            (14, PbField::Varint(v)) => data_location = v as i32,
            _ => {}
        }
    }

    let mut shape = Vec::with_capacity(dims_i64.len());
    for d in dims_i64 {
        if d < 0 {
            bail!("negative dimension {d} in ONNX tensor '{name}'");
        }
        shape.push(usize::try_from(d).with_context(|| format!("dim overflow in tensor '{name}'"))?);
    }
    let n = checked_shape_numel(&shape)?;

    let ext_slice: Option<&[u8]> = if data_location == 1 {
        let loc = ext_kv
            .iter()
            .find(|(k, _)| k == "location")
            .map(|(_, v)| v.as_str())
            .context("external tensor missing location")?;
        let off: usize = ext_kv
            .iter()
            .find(|(k, _)| k == "offset")
            .map(|(_, v)| {
                v.parse::<usize>()
                    .with_context(|| format!("invalid external tensor offset '{v}' for '{name}'"))
            })
            .transpose()?
            .unwrap_or(0);
        let len_opt: Option<usize> = ext_kv
            .iter()
            .find(|(k, _)| k == "length")
            .map(|(_, v)| {
                v.parse::<usize>()
                    .with_context(|| format!("invalid external tensor length '{v}' for '{name}'"))
            })
            .transpose()?;
        Some(ext_cache.slice(loc, off, len_opt, &name)?)
    } else {
        None
    };
    let raw = ext_slice.or(raw_data);

    let check_raw_len = |r: &[u8], elem_bytes: usize| -> Result<()> {
        let expected = n
            .checked_mul(elem_bytes)
            .with_context(|| format!("byte length overflow for tensor '{name}'"))?;
        if r.len() != expected {
            bail!(
                "ONNX tensor '{name}' raw_data len {} != expected {expected} (shape {shape:?}, elem_bytes {elem_bytes})",
                r.len()
            );
        }
        Ok(())
    };
    let check_elem_len = |got: usize| -> Result<()> {
        if got != n {
            bail!("ONNX tensor '{name}' data len {got} != expected {n} (shape {shape:?})");
        }
        Ok(())
    };

    let data = match dtype {
        ONNX_FLOAT => {
            if let Some(r) = raw {
                check_raw_len(r, 4)?;
                let mut v = Vec::with_capacity(n);
                for c in r.chunks_exact(4) {
                    v.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                TensorData::packed_f32(v)
            } else {
                check_elem_len(float_data.len())?;
                TensorData::packed_f32(float_data)
            }
        }
        ONNX_FLOAT16 => {
            if let Some(r) = raw {
                check_raw_len(r, 2)?;
                let mut v = Vec::with_capacity(n);
                for c in r.chunks_exact(2) {
                    v.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                }
                TensorData::packed_f32(v)
            } else {
                check_elem_len(int32_data.len())?;
                TensorData::packed_f32(int32_data.into_iter().map(|x| f16_to_f32(x as u16)).collect())
            }
        }
        ONNX_BFLOAT16 => {
            if let Some(r) = raw {
                check_raw_len(r, 2)?;
                let mut v = Vec::with_capacity(n);
                for c in r.chunks_exact(2) {
                    v.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                }
                TensorData::packed_f32(v)
            } else {
                check_elem_len(int32_data.len())?;
                TensorData::packed_f32(int32_data.into_iter().map(|x| bf16_to_f32(x as u16)).collect())
            }
        }
        ONNX_DOUBLE => {
            if let Some(r) = raw {
                check_raw_len(r, 8)?;
                let mut v = Vec::with_capacity(n);
                for c in r.chunks_exact(8) {
                    v.push(f64::from_le_bytes(c.try_into().unwrap()) as f32);
                }
                TensorData::packed_f32(v)
            } else {
                check_elem_len(double_data.len())?;
                TensorData::packed_f32(double_data.into_iter().map(|x| x as f32).collect())
            }
        }
        ONNX_INT64 => {
            if let Some(r) = raw {
                check_raw_len(r, 8)?;
                let mut v = Vec::with_capacity(n);
                for c in r.chunks_exact(8) {
                    v.push(i64::from_le_bytes(c.try_into().unwrap()));
                }
                TensorData::I64(v)
            } else {
                check_elem_len(int64_data.len())?;
                TensorData::I64(int64_data)
            }
        }
        ONNX_INT32 => {
            if let Some(r) = raw {
                check_raw_len(r, 4)?;
                let mut v = Vec::with_capacity(n);
                for c in r.chunks_exact(4) {
                    v.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                TensorData::I32(v)
            } else {
                check_elem_len(int32_data.len())?;
                TensorData::I32(int32_data)
            }
        }
        ONNX_INT16 => {
            if let Some(r) = raw {
                check_raw_len(r, 2)?;
                TensorData::I32(
                    r.chunks_exact(2)
                        .map(|c| i16::from_le_bytes([c[0], c[1]]) as i32)
                        .collect(),
                )
            } else {
                check_elem_len(int32_data.len())?;
                TensorData::I32(int32_data)
            }
        }
        ONNX_UINT16 => {
            if let Some(r) = raw {
                check_raw_len(r, 2)?;
                TensorData::I32(
                    r.chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]) as i32)
                        .collect(),
                )
            } else {
                check_elem_len(int32_data.len())?;
                TensorData::I32(int32_data)
            }
        }
        ONNX_INT8 => {
            if let Some(r) = raw {
                check_raw_len(r, 1)?;
                TensorData::I8(r.iter().map(|&b| b as i8).collect())
            } else {
                check_elem_len(int32_data.len())?;
                TensorData::I8(int32_data.into_iter().map(|x| x as i8).collect())
            }
        }
        ONNX_UINT8 => {
            if let Some(r) = raw {
                check_raw_len(r, 1)?;
                TensorData::U8(r.to_vec())
            } else {
                check_elem_len(int32_data.len())?;
                TensorData::U8(int32_data.into_iter().map(|x| x as u8).collect())
            }
        }
        ONNX_BOOL => {
            if let Some(r) = raw {
                check_raw_len(r, 1)?;
                TensorData::Bool(r.iter().map(|&b| b != 0).collect())
            } else {
                check_elem_len(int32_data.len())?;
                TensorData::Bool(int32_data.into_iter().map(|x| x != 0).collect())
            }
        }
        other => bail!("unsupported ONNX initializer dtype {other} for tensor {name}"),
    };

    Ok((name, Tensor { shape, data }))
}

// -- NodeProto / AttributeProto ---------------------------------------------

#[derive(Clone, Debug)]
struct NodeAttrs {
    axis: Option<i64>,
    axes: Vec<i64>,
    perm: Vec<i64>,
    keepdims: i64,
    noop_with_empty_axes: i64,
    epsilon: f32,
    alpha: f32,
    beta: f32,
    trans_a: bool,
    trans_b: bool,
    allowzero: bool,
    group: usize,
    kernel_shape: Vec<usize>,
    strides: Vec<usize>,
    dilations: Vec<usize>,
    pads: Vec<i64>,
    output_padding: Vec<usize>,
    output_shape: Vec<usize>,
    auto_pad: String,
    ceil_mode: bool,
    count_include_pad: bool,
    mode: String,
    coord_mode: String,
    nearest_mode: String,
    approximate: String,
    to_dtype: i32,
    split: Vec<i64>,
    num_outputs: Option<usize>,
    shape_start: Option<i64>,
    shape_end: Option<i64>,
    nbits_k: usize,
    nbits_n: usize,
    nbits_bits: usize,
    nbits_block_size: usize,
    value_tensor: Option<Tensor>,
    min_val: Option<f32>,
    max_val: Option<f32>,
    fmod: i64,
    upper: i64,
    select_last_index: i64,
    reduction: String,
    then_raw: Option<Box<RawGraph>>,
    else_raw: Option<Box<RawGraph>>,
    if_compiled: Option<Box<CompiledIf>>,
}

#[derive(Clone, Debug)]
struct RawGraph {
    nodes: Vec<RawNode>,
    inits: HashMap<String, Tensor>,
    input_names: Vec<String>,
    output_names: Vec<String>,
}

#[derive(Clone, Debug)]
struct CompiledSubGraph {
    nodes: Vec<CompiledNode>,
    outputs: Vec<Option<usize>>,
}

#[derive(Clone, Debug)]
struct CompiledIf {
    then_branch: CompiledSubGraph,
    else_branch: CompiledSubGraph,
    outer_deps: Vec<usize>,
}

impl Default for NodeAttrs {
    fn default() -> Self {
        Self {
            axis: None,
            axes: Vec::new(),
            perm: Vec::new(),
            keepdims: 1,
            noop_with_empty_axes: 0,
            epsilon: 1e-5,
            alpha: 1.0,
            beta: 1.0,
            trans_a: false,
            trans_b: false,
            allowzero: false,
            group: 1,
            kernel_shape: Vec::new(),
            strides: Vec::new(),
            dilations: Vec::new(),
            pads: Vec::new(),
            output_padding: Vec::new(),
            output_shape: Vec::new(),
            auto_pad: String::new(),
            ceil_mode: false,
            count_include_pad: false,
            mode: String::new(),
            coord_mode: String::new(),
            nearest_mode: String::new(),
            approximate: String::new(),
            to_dtype: 0,
            split: Vec::new(),
            num_outputs: None,
            shape_start: None,
            shape_end: None,
            nbits_k: 0,
            nbits_n: 0,
            nbits_bits: 4,
            nbits_block_size: 32,
            value_tensor: None,
            min_val: None,
            max_val: None,
            fmod: 0,
            upper: 1,
            select_last_index: 0,
            reduction: String::new(),
            then_raw: None,
            else_raw: None,
            if_compiled: None,
        }
    }
}

fn parse_attr_into(
    bytes: &[u8],
    attrs: &mut NodeAttrs,
    op_type: &str,
    ext_cache: &mut ExternalDataCache,
    seen_ops: &mut HashSet<String>,
) -> Result<()> {
    let mut it = PbIter::new(bytes);
    let mut name = String::new();
    let mut f_val = 0.0f32;
    let mut i_val = 0i64;
    let mut s_val = String::new();
    let mut floats: Vec<f32> = Vec::new();
    let mut ints: Vec<i64> = Vec::new();
    let mut tensor_bytes: Option<&[u8]> = None;
    let mut graph_bytes: Option<&[u8]> = None;

    while let Some((fn_, field)) = it.next_field()? {
        match (fn_, field) {
            (1, PbField::Bytes(b)) => name = std::str::from_utf8(b)?.to_string(),
            (2, PbField::Fixed32(b)) => f_val = f32::from_le_bytes(b),
            (3, PbField::Varint(v)) => i_val = v as i64,
            (4, PbField::Bytes(b)) => s_val = std::str::from_utf8(b)?.to_string(),
            (5, PbField::Bytes(b)) => tensor_bytes = Some(b),
            (6, PbField::Bytes(b)) => graph_bytes = Some(b),
            (7, PbField::Fixed32(b)) => floats.push(f32::from_le_bytes(b)),
            (7, PbField::Bytes(b)) => {
                if b.len() % 4 != 0 {
                    bail!("invalid packed float attribute length {}", b.len());
                }
                for c in b.chunks_exact(4) {
                    floats.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            (8, PbField::Varint(v)) => ints.push(v as i64),
            (8, PbField::Bytes(b)) => read_packed_varints(b, &mut ints)?,
            _ => {}
        }
    }
    let set_const_tensor = |attrs: &mut NodeAttrs, t: Tensor| -> Result<()> {
        if attrs.value_tensor.is_some() {
            bail!("Constant node must specify exactly one value attribute");
        }
        attrs.value_tensor = Some(t);
        Ok(())
    };
    match name.as_str() {
        "axis" => attrs.axis = Some(i_val),
        "axes" => attrs.axes = ints,
        "perm" => attrs.perm = ints,
        "keepdims" => attrs.keepdims = i_val,
        "noop_with_empty_axes" => attrs.noop_with_empty_axes = i_val,
        "epsilon" => attrs.epsilon = f_val,
        "alpha" => attrs.alpha = f_val,
        "beta" => attrs.beta = f_val,
        "transA" => attrs.trans_a = i_val != 0,
        "transB" => attrs.trans_b = i_val != 0,
        "allowzero" => attrs.allowzero = i_val != 0,
        "group" => {
            if i_val <= 0 {
                bail!("invalid group attribute {i_val} on {op_type}");
            }
            attrs.group = i_val as usize;
        }
        "kernel_shape" => {
            let mut ks = Vec::with_capacity(ints.len());
            for v in ints {
                if v <= 0 {
                    bail!("invalid kernel_shape dim {v} on {op_type}");
                }
                ks.push(v as usize);
            }
            attrs.kernel_shape = ks;
        }
        "strides" => {
            let mut st = Vec::with_capacity(ints.len());
            for v in ints {
                if v <= 0 {
                    bail!("invalid stride {v} on {op_type}");
                }
                st.push(v as usize);
            }
            attrs.strides = st;
        }
        "dilations" => {
            let mut dl = Vec::with_capacity(ints.len());
            for v in ints {
                if v <= 0 {
                    bail!("invalid dilation {v} on {op_type}");
                }
                dl.push(v as usize);
            }
            attrs.dilations = dl;
        }
        "pads" => {
            if ints.iter().any(|&v| v < 0) {
                bail!("negative pad value in {ints:?} on {op_type}");
            }
            attrs.pads = ints;
        }
        "output_padding" => {
            let mut op = Vec::with_capacity(ints.len());
            for v in ints {
                if v < 0 {
                    bail!("negative output_padding {v} on {op_type}");
                }
                op.push(v as usize);
            }
            attrs.output_padding = op;
        }
        "output_shape" => {
            let mut os = Vec::with_capacity(ints.len());
            for v in ints {
                if v < 0 {
                    bail!("negative output_shape dim {v} on {op_type}");
                }
                os.push(v as usize);
            }
            attrs.output_shape = os;
        }
        "auto_pad" => attrs.auto_pad = s_val,
        "ceil_mode" => attrs.ceil_mode = i_val != 0,
        "count_include_pad" => attrs.count_include_pad = i_val != 0,
        "mode" => attrs.mode = s_val,
        "coordinate_transformation_mode" => attrs.coord_mode = s_val,
        "nearest_mode" => attrs.nearest_mode = s_val,
        "approximate" => attrs.approximate = s_val,
        "to" => attrs.to_dtype = i_val as i32,
        "split" => attrs.split = ints,
        "num_outputs" => {
            if i_val <= 0 {
                bail!("invalid num_outputs {i_val} on {op_type}");
            }
            attrs.num_outputs = Some(i_val as usize);
        }
        "start" => attrs.shape_start = Some(i_val),
        "end" => attrs.shape_end = Some(i_val),
        "K" => attrs.nbits_k = i_val.max(0) as usize,
        "N" => attrs.nbits_n = i_val.max(0) as usize,
        "bits" => attrs.nbits_bits = i_val.max(1) as usize,
        "block_size" => attrs.nbits_block_size = i_val.max(1) as usize,
        "min" => attrs.min_val = Some(f_val),
        "max" => attrs.max_val = Some(f_val),
        "fmod" => attrs.fmod = i_val,
        "upper" => attrs.upper = i_val,
        "select_last_index" => attrs.select_last_index = i_val,
        "reduction" => attrs.reduction = s_val,
        "then_branch" if op_type == "If" => {
            let gb = graph_bytes.context("If 'then_branch' missing GraphProto")?;
            attrs.then_raw = Some(Box::new(parse_raw_graph(gb, ext_cache, seen_ops)?));
        }
        "else_branch" if op_type == "If" => {
            let gb = graph_bytes.context("If 'else_branch' missing GraphProto")?;
            attrs.else_raw = Some(Box::new(parse_raw_graph(gb, ext_cache, seen_ops)?));
        }
        "value" if matches!(op_type, "Constant" | "ConstantOfShape") => {
            let tb = tensor_bytes.with_context(|| format!("{op_type} 'value' missing TensorProto"))?;
            let (_, t) = parse_tensor_proto(tb, ext_cache)?;
            set_const_tensor(attrs, t)?;
        }
        "value_float" if op_type == "Constant" => {
            set_const_tensor(attrs, Tensor::f32(Vec::new(), vec![f_val]))?;
        }
        "value_floats" if op_type == "Constant" => {
            let len = floats.len();
            set_const_tensor(attrs, Tensor::f32(vec![len], floats))?;
        }
        "value_int" if op_type == "Constant" => {
            set_const_tensor(attrs, Tensor::i64(Vec::new(), vec![i_val]))?;
        }
        "value_ints" if op_type == "Constant" => {
            let len = ints.len();
            set_const_tensor(attrs, Tensor::i64(vec![len], ints))?;
        }
        other @ ("value_string" | "value_strings" | "sparse_value") if op_type == "Constant" => {
            bail!("unsupported Constant attribute '{other}'");
        }
        _ => {}
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct RawNode {
    op_type: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attrs: NodeAttrs,
}

#[derive(Clone, Debug)]
struct CompiledNode {
    packed: PackedProjection,
    op_type: String,
    inputs: Vec<Option<usize>>,
    outputs: Vec<Option<usize>>,
    attrs: NodeAttrs,
}

#[derive(Clone, Debug, Default)]
enum PackedProjection {
    #[default]
    None,
    #[cfg(target_arch = "x86_64")]
    Bytes(Arc<crate::cpu_simd::vnni::PackedInt8>),
    #[cfg(target_arch = "x86_64")]
    Q4(Arc<crate::cpu_simd::nbits::PackedQ4>),
}

impl PackedProjection {
    fn build(
        op: &str, attrs: &NodeAttrs, inputs: &[Option<usize>],
        constants: &[Option<Tensor>], pool: &ECoreThreadPool,
    ) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            use crate::cpu_simd::{nbits::{PackedQ4, Q4Weights}, vnni::PackedInt8};
            let get = |index: usize| inputs.get(index).copied().flatten()
                .and_then(|i| constants[i].as_ref());
            if op == "MatMulNBits" && attrs.nbits_bits == 4 {
                let (Some(b), Some(scale)) = (get(1), get(2)) else { return Self::None };
                let (TensorData::U8(data), TensorData::F32(scales)) = (&b.data, &scale.data)
                    else { return Self::None };
                let zeros = match inputs.get(3).copied().flatten() {
                    None => None,
                    Some(_) => match get(3).map(|t| &t.data) {
                        Some(TensorData::U8(z)) => Some(z.as_slice()),
                        _ => return Self::None,
                    },
                };
                let weights = Q4Weights { data, scales, zeros };
                let packed = PackedQ4::new(weights, attrs.nbits_k, attrs.nbits_n, attrs.nbits_block_size, pool);
                return packed.map_or(Self::None, |p| Self::Q4(Arc::new(p)));
            }
            let index = match op {
                "MatMulInteger" => 1,
                "QLinearMatMulF32" => 3,
                _ => return Self::None,
            };
            let Some(t) = get(index) else { return Self::None };
            let [k, n] = t.shape[..] else { return Self::None };
            if k.checked_mul(n) != Some(t.data.len()) { return Self::None; }
            let (raw, unsigned) = match &t.data {
                TensorData::I8(v) => (bytemuck::cast_slice(v), false),
                TensorData::U8(v) => (v.as_slice(), true),
                _ => return Self::None,
            };
            PackedInt8::new(raw, k, unsigned, pool).map_or(Self::None, |p| Self::Bytes(Arc::new(p)))
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (op, attrs, inputs, constants, pool);
            Self::None
        }
    }
}

/// Input tensor view for static-graph execution.
pub enum OnnxInput<'a> {
    SharedF32 {
        name: &'a str,
        data: Arc<Vec<f32>>,
        shape: &'a [i64],
    },
    F32 {
        name: &'a str,
        data: &'a [f32],
        shape: &'a [i64],
    },
    I32 {
        name: &'a str,
        data: &'a [i32],
        shape: &'a [i64],
    },
    I64 {
        name: &'a str,
        data: &'a [i64],
        shape: &'a [i64],
    },
}

// Tensor IDs already account for folded constants and alias chains. Traverse
// in reverse topological order once per requested set, including last uses
// from that set only. An unused sibling of a multi-output node dies at birth.
struct ExecutionStep {
    node: usize,
    release: Vec<usize>,
}

struct OutputPlan {
    requested: Vec<usize>,
    steps: Vec<ExecutionStep>,
    inputs: Vec<bool>,
}

impl OutputPlan {
    fn new(nodes: &[CompiledNode], slots: usize, outputs: &[usize]) -> Self {
        let mut live = vec![false; slots];
        for &id in outputs { live[id] = true; }
        let mut steps = Vec::new();
        for (index, node) in nodes.iter().enumerate().rev() {
            if !node.outputs.iter().flatten().any(|&i| live[i]) { continue; }
            let mut release = Vec::new();
            for &id in node.outputs.iter().flatten() {
                if !live[id] { release.push(id); }
                live[id] = false;
            }
            for &id in node.inputs.iter().flatten() {
                if !live[id] {
                    release.push(id);
                    live[id] = true;
                }
            }
            if let Some(ref compiled_if) = node.attrs.if_compiled {
                for &id in &compiled_if.outer_deps {
                    if !live[id] {
                        release.push(id);
                        live[id] = true;
                    }
                }
            }
            steps.push(ExecutionStep { node: index, release });
        }
        steps.reverse();
        Self { requested: outputs.to_vec(), steps, inputs: live }
    }
}

/// Per-session recycled tensor buffer pool eliminating Windows >512 KB `VirtualAlloc` /
/// `VirtualFree` / page-fault / multi-core TLB shootdown overhead across ONNX graph steps.
#[derive(Default)]
struct Buffers<T> {
    buckets: Vec<Vec<Vec<T>>>,
}

impl<T: Copy + Default> Buffers<T> {
    // Size classes allow a growing KV time axis to reuse the preceding
    // token's storage without displacing unrelated activation shapes.
    const MIN: usize = 4096;

    fn take(&mut self, len: usize) -> Vec<T> {
        if len < Self::MIN { return vec![T::default(); len]; }
        let cap = len.next_power_of_two();
        let bucket = cap.trailing_zeros() as usize;
        let mut v = self.buckets.get_mut(bucket).and_then(Vec::pop)
            .unwrap_or_else(|| Vec::with_capacity(cap));
        v.resize(len, T::default());
        v
    }

    fn put(&mut self, v: Vec<T>) {
        if v.capacity() < Self::MIN { return; }
        let bucket = v.capacity().ilog2() as usize;
        if bucket >= self.buckets.len() { self.buckets.resize_with(bucket + 1, Vec::new); }
        let buffers = &mut self.buckets[bucket];
        if buffers.len() < 64 { buffers.push(v); }
    }
}

#[derive(Default)]
struct TensorArena {
    f32_bufs: Buffers<f32>,
    i32_bufs: Buffers<i32>,
    u8_bufs: Buffers<u8>,
}

impl TensorArena {
    fn take_f32(&mut self, len: usize) -> Vec<f32> { self.f32_bufs.take(len) }
    fn take_i32(&mut self, len: usize) -> Vec<i32> { self.i32_bufs.take(len) }
    fn take_u8(&mut self, len: usize) -> Vec<u8> { self.u8_bufs.take(len) }
    fn put_f32(&mut self, v: Vec<f32>) { self.f32_bufs.put(v); }
    fn put_i32(&mut self, v: Vec<i32>) { self.i32_bufs.put(v); }
    fn put_u8(&mut self, v: Vec<u8>) { self.u8_bufs.put(v); }

    fn recycle_tensor(&mut self, t: Tensor) {
        match t.data {
            TensorData::F32(view) => view.recycle(self),
            TensorData::I32(v) => self.put_i32(v),
            TensorData::U8(v) => self.put_u8(v),
            _ => {}
        }
    }
}

#[derive(Default)]
struct SessionScratch {
    slots: Vec<Option<Tensor>>,
    arena: TensorArena,
}

/// In-process pure-Rust AVX2/FMA static-graph ONNX session (zero DLL, zero subprocess, 0 VRAM).
pub struct NativeOnnxSession {
    pool: Arc<ECoreThreadPool>,
    opset_version: i64,
    name_to_id: HashMap<String, usize>,
    input_names: Vec<String>,
    output_names: Vec<String>,
    unique_ops: Vec<String>,
    constants: Vec<Option<Tensor>>,
    nodes: Vec<CompiledNode>,
    num_tensors: usize,
    plan: Mutex<Option<Arc<OutputPlan>>>,
    scratch: Mutex<SessionScratch>,
}

fn parse_raw_graph(
    graph_bytes: &[u8],
    ext_cache: &mut ExternalDataCache,
    seen_ops: &mut HashSet<String>,
) -> Result<RawGraph> {
    let mut nodes: Vec<RawNode> = Vec::new();
    let mut inits: HashMap<String, Tensor> = HashMap::new();
    let mut input_names: Vec<String> = Vec::new();
    let mut output_names: Vec<String> = Vec::new();

    let mut git = PbIter::new(graph_bytes);
    while let Some((fn_, field)) = git.next_field()? {
        match (fn_, field) {
            (1, PbField::Bytes(nb)) => {
                let mut op_type = String::new();
                let mut inputs = Vec::new();
                let mut outputs = Vec::new();
                let mut attr_blobs: Vec<&[u8]> = Vec::new();
                let mut nit = PbIter::new(nb);
                while let Some((nfn, nf)) = nit.next_field()? {
                    match (nfn, nf) {
                        (1, PbField::Bytes(b)) => inputs.push(std::str::from_utf8(b)?.to_string()),
                        (2, PbField::Bytes(b)) => outputs.push(std::str::from_utf8(b)?.to_string()),
                        (4, PbField::Bytes(b)) => op_type = std::str::from_utf8(b)?.to_string(),
                        (5, PbField::Bytes(b)) => attr_blobs.push(b),
                        _ => {}
                    }
                }
                if !SUPPORTED_ONNX_OPS.contains(&op_type.as_str()) {
                    bail!("unsupported ONNX op_type `{op_type}`");
                }
                let mut attrs = NodeAttrs::default();
                if op_type == "HardSigmoid" {
                    attrs.alpha = 0.2;
                    attrs.beta = 0.5;
                }
                for ab in attr_blobs {
                    parse_attr_into(ab, &mut attrs, &op_type, ext_cache, seen_ops)?;
                }
                seen_ops.insert(op_type.clone());
                nodes.push(RawNode {
                    op_type,
                    inputs,
                    outputs,
                    attrs,
                });
            }
            (5, PbField::Bytes(tb)) => {
                let (name, tensor) = parse_tensor_proto(tb, ext_cache)?;
                inits.insert(name, tensor);
            }
            (11, PbField::Bytes(vb)) => {
                let mut vit = PbIter::new(vb);
                while let Some((vfn, vf)) = vit.next_field()? {
                    if vfn == 1 {
                        if let PbField::Bytes(b) = vf {
                            input_names.push(std::str::from_utf8(b)?.to_string());
                        }
                    }
                }
            }
            (12, PbField::Bytes(vb)) => {
                let mut vit = PbIter::new(vb);
                while let Some((vfn, vf)) = vit.next_field()? {
                    if vfn == 1 {
                        if let PbField::Bytes(b) = vf {
                            output_names.push(std::str::from_utf8(b)?.to_string());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(RawGraph {
        nodes,
        inits,
        input_names,
        output_names,
    })
}

struct SubgraphScope {
    prefix: String,
    defined: HashSet<String>,
    aliases: HashMap<String, String>,
}

struct CompileCtx<'a> {
    pool: &'a ECoreThreadPool,
    name_to_id: &'a mut HashMap<String, usize>,
    constants: &'a mut Vec<Option<Tensor>>,
    outer_aliases: &'a HashMap<String, String>,
    enclosing_scopes: Vec<SubgraphScope>,
    branch_counter: &'a mut usize,
}

fn compile_subgraph(
    raw: RawGraph,
    ctx: &mut CompileCtx<'_>,
) -> Result<(CompiledSubGraph, Vec<usize>)> {
    let bid = *ctx.branch_counter;
    *ctx.branch_counter += 1;
    let prefix = format!("__sub{bid}::");
    let mut local_inits = raw.inits;
    let mut local_aliases: HashMap<String, String> = HashMap::new();
    let mut active: Vec<RawNode> = Vec::with_capacity(raw.nodes.len());
    let mut local_defined: HashSet<String> = local_inits.keys().cloned().collect();

    for node in raw.nodes {
        if node.op_type == "Constant" {
            let out_name = node
                .outputs
                .first()
                .filter(|s| !s.is_empty())
                .context("SubGraph Constant node missing output")?;
            let val = node
                .attrs
                .value_tensor
                .context("SubGraph Constant node missing value")?;
            local_defined.insert(out_name.clone());
            local_inits.insert(out_name.clone(), val);
            continue;
        }
        if node.op_type == "Identity" {
            if let (Some(src), Some(dst)) = (node.inputs.first(), node.outputs.first()) {
                if !src.is_empty() && !dst.is_empty() {
                    local_aliases.insert(dst.clone(), src.clone());
                    continue;
                }
            }
        }
        for out_nm in &node.outputs {
            if !out_nm.is_empty() {
                local_defined.insert(out_nm.clone());
            }
        }
        active.push(node);
    }

    let resolve_local = |nm: &str,
                         local_def: &HashSet<String>,
                         l_aliases: &HashMap<String, String>,
                         enclosing: &[SubgraphScope],
                         o_aliases: &HashMap<String, String>|
     -> String {
        let mut cur = nm.to_string();
        for _ in 0..64 {
            if let Some(next) = l_aliases.get(&cur) {
                cur = next.clone();
                continue;
            }
            // Local subgraph definitions take precedence over any outer Identity alias.
            if local_def.contains(&cur) {
                break;
            }
            let mut stepped = false;
            let mut shadowed_by_enclosing = false;
            for scope in enclosing.iter().rev() {
                if let Some(next) = scope.aliases.get(&cur) {
                    cur = next.clone();
                    stepped = true;
                    break;
                }
                if scope.defined.contains(&cur) {
                    shadowed_by_enclosing = true;
                    break;
                }
            }
            if stepped {
                continue;
            }
            if shadowed_by_enclosing {
                break;
            }
            if let Some(next) = o_aliases.get(&cur) {
                cur = next.clone();
            } else {
                break;
            }
        }
        cur
    };

    let alloc = |nm: &str,
                 map: &mut HashMap<String, usize>,
                 consts: &mut Vec<Option<Tensor>>|
     -> usize {
        if let Some(&id) = map.get(nm) {
            id
        } else {
            let id = consts.len();
            consts.push(None);
            map.insert(nm.to_string(), id);
            id
        }
    };

    let mut local_ids: HashSet<usize> = HashSet::new();
    for (nm, t) in local_inits {
        let scoped = format!("{prefix}{nm}");
        let id = alloc(&scoped, ctx.name_to_id, ctx.constants);
        ctx.constants[id] = Some(t);
        local_ids.insert(id);
    }

    let mut outer_deps: Vec<usize> = Vec::new();
    let mut compiled_nodes: Vec<CompiledNode> = Vec::with_capacity(active.len());

    let lookup_input = |nm: &str,
                        local_def: &HashSet<String>,
                        l_aliases: &HashMap<String, String>,
                        ctx: &mut CompileCtx<'_>,
                        deps: &mut Vec<usize>|
     -> usize {
        let canon = resolve_local(nm, local_def, l_aliases, &ctx.enclosing_scopes, ctx.outer_aliases);
        if local_def.contains(&canon) {
            let scoped = format!("{prefix}{canon}");
            alloc(&scoped, ctx.name_to_id, ctx.constants)
        } else if let Some(scope_prefix) = ctx
            .enclosing_scopes
            .iter()
            .rev()
            .find(|s| s.defined.contains(&canon))
            .map(|s| s.prefix.as_str())
        {
            let scoped = format!("{scope_prefix}{canon}");
            let id = alloc(&scoped, ctx.name_to_id, ctx.constants);
            if ctx.constants[id].is_none() && !deps.contains(&id) {
                deps.push(id);
            }
            id
        } else {
            let id = alloc(&canon, ctx.name_to_id, ctx.constants);
            if ctx.constants[id].is_none() && !deps.contains(&id) {
                deps.push(id);
            }
            id
        }
    };

    for mut node in active {
        if node.op_type == "If" {
            let then_raw = node
                .attrs
                .then_raw
                .take()
                .context("nested If missing then_branch")?;
            let else_raw = node
                .attrs
                .else_raw
                .take()
                .context("nested If missing else_branch")?;
            ctx.enclosing_scopes.push(SubgraphScope {
                prefix: prefix.clone(),
                defined: local_defined.clone(),
                aliases: local_aliases.clone(),
            });
            let then_res = compile_subgraph(*then_raw, ctx);
            let else_res = compile_subgraph(*else_raw, ctx);
            ctx.enclosing_scopes.pop();
            let (then_branch, mut d1) = then_res?;
            let (else_branch, d2) = else_res?;
            for id in d2 {
                if !d1.contains(&id) {
                    d1.push(id);
                }
            }
            for &id in &d1 {
                if !local_ids.contains(&id) && !outer_deps.contains(&id) {
                    outer_deps.push(id);
                }
            }
            node.attrs.if_compiled = Some(Box::new(CompiledIf {
                then_branch,
                else_branch,
                outer_deps: d1,
            }));
        }
        let inputs: Vec<Option<usize>> = node
            .inputs
            .iter()
            .map(|nm| {
                if nm.is_empty() {
                    None
                } else {
                    Some(lookup_input(nm, &local_defined, &local_aliases, ctx, &mut outer_deps))
                }
            })
            .collect();
        let outputs: Vec<Option<usize>> = node
            .outputs
            .iter()
            .map(|nm| {
                if nm.is_empty() {
                    None
                } else {
                    let scoped = format!("{prefix}{nm}");
                    let id = alloc(&scoped, ctx.name_to_id, ctx.constants);
                    local_ids.insert(id);
                    Some(id)
                }
            })
            .collect();
        compiled_nodes.push(CompiledNode {
            packed: PackedProjection::build(&node.op_type, &node.attrs, &inputs, ctx.constants, ctx.pool),
            op_type: node.op_type,
            inputs,
            outputs,
            attrs: node.attrs,
        });
    }

    let outputs: Vec<Option<usize>> = raw
        .output_names
        .iter()
        .map(|nm| {
            if nm.is_empty() {
                None
            } else {
                Some(lookup_input(nm, &local_defined, &local_aliases, ctx, &mut outer_deps))
            }
        })
        .collect();

    let _ = ctx.pool;
    Ok((
        CompiledSubGraph {
            nodes: compiled_nodes,
            outputs,
        },
        outer_deps,
    ))
}

impl NativeOnnxSession {
    pub fn load(path: impl AsRef<Path>, threads: usize) -> Result<Self> {
        let pool = Arc::new(ECoreThreadPool::new(Some(threads.max(1))));
        Self::load_with_pool(path, pool)
    }

    pub fn load_with_pool(path: impl AsRef<Path>, pool: Arc<ECoreThreadPool>) -> Result<Self> {
        let p = path.as_ref();
        let file = File::open(p).with_context(|| format!("open ONNX {}", p.display()))?;
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mmap ONNX {}", p.display()))?;
        let mut ext_cache = ExternalDataCache::new(p.parent());

        let mut mit = PbIter::new(&mmap);
        let mut graph_bytes: Option<&[u8]> = None;
        let mut opset_version: i64 = 0;
        while let Some((fn_, field)) = mit.next_field()? {
            match (fn_, field) {
                (7, PbField::Bytes(b)) => graph_bytes = Some(b),
                (8, PbField::Bytes(b)) => {
                    let mut oit = PbIter::new(b);
                    let mut domain = "";
                    let mut ver = 0i64;
                    while let Some((ofn, ofield)) = oit.next_field()? {
                        match (ofn, ofield) {
                            (1, PbField::Bytes(db)) => domain = std::str::from_utf8(db)?,
                            (2, PbField::Varint(v)) => ver = v as i64,
                            _ => {}
                        }
                    }
                    if domain.is_empty() || domain == "ai.onnx" {
                        opset_version = ver;
                    }
                }
                _ => {}
            }
        }
        let graph_bytes = graph_bytes.context("ONNX ModelProto missing graph")?;
        let mut seen_ops: HashSet<String> = HashSet::new();
        let raw_graph = parse_raw_graph(graph_bytes, &mut ext_cache, &mut seen_ops)
            .with_context(|| format!("parse ONNX graph {}", p.display()))?;
        let raw_nodes = raw_graph.nodes;
        let mut init_map = raw_graph.inits;
        let mut input_names = raw_graph.input_names;
        let output_names = raw_graph.output_names;

        // 1. Fold Constant nodes to eliminate runtime overhead.
        // 2. Collect Identity alias table to eliminate copy nodes.
        // 3. Record QDQ DequantizeLinear producers so MatMul(DQ(a), DQ(b)) fuses into
        //    INT8 QLinearMatMulF32 (using cache-blocked AVX2 MatMulInteger).
        let mut active_nodes: Vec<RawNode> = Vec::with_capacity(raw_nodes.len());
        let mut aliases: HashMap<String, String> = HashMap::new();
        struct DqInfo {
            x: String,
            scale: String,
            zp: String,
            axis: Option<i64>,
        }
        let mut dq_map: HashMap<String, DqInfo> = HashMap::new();
        let mut const_dq_candidates: Vec<(String, DqInfo)> = Vec::new();
        let is_qdq_byte_dtype = |t: &Tensor| matches!(t.data, TensorData::U8(_) | TensorData::I8(_));
        let mut byte_tensors: HashSet<String> = init_map
            .iter()
            .filter(|(_, t)| is_qdq_byte_dtype(t))
            .map(|(k, _)| k.clone())
            .collect();
        let resolve_early_alias = |nm: &str, aliases: &HashMap<String, String>| -> String {
            let mut cur = nm.to_string();
            for _ in 0..64 {
                if let Some(next) = aliases.get(&cur) {
                    cur = next.clone();
                } else {
                    break;
                }
            }
            cur
        };

        for node in raw_nodes {
            if node.op_type == "Constant" {
                let out_name = node
                    .outputs
                    .first()
                    .filter(|s| !s.is_empty())
                    .context("Constant node missing output name")?;
                let val = node
                    .attrs
                    .value_tensor
                    .context("Constant node missing supported value attribute")?;
                if is_qdq_byte_dtype(&val) {
                    byte_tensors.insert(out_name.clone());
                }
                init_map.insert(out_name.clone(), val);
                continue;
            }
            if node.op_type == "Identity" {
                if let (Some(src), Some(dst)) = (node.inputs.first(), node.outputs.first()) {
                    if !src.is_empty() && !dst.is_empty() {
                        let canon = resolve_early_alias(src, &aliases);
                        if byte_tensors.contains(&canon) {
                            byte_tensors.insert(dst.clone());
                        }
                        aliases.insert(dst.clone(), src.clone());
                        continue;
                    }
                }
            }
            if node.op_type == "DynamicQuantizeLinear" {
                if let Some(out_nm) = node.outputs.first().filter(|s| !s.is_empty()) {
                    byte_tensors.insert(out_nm.clone());
                }
            } else if node.op_type == "QuantizeLinear" {
                if let Some(out_nm) = node.outputs.first().filter(|s| !s.is_empty()) {
                    let zp_is_byte = match node.inputs.get(2).filter(|s| !s.is_empty()) {
                        None => true, // ONNX QuantizeLinear defaults to UINT8 when zp is omitted.
                        Some(z_nm) => {
                            let zc = resolve_early_alias(z_nm, &aliases);
                            byte_tensors.contains(&zc)
                                || init_map.get(&zc).is_some_and(is_qdq_byte_dtype)
                        }
                    };
                    if zp_is_byte {
                        byte_tensors.insert(out_nm.clone());
                    }
                }
            } else if node.op_type == "Cast"
                && matches!(node.attrs.to_dtype, ONNX_UINT8 | ONNX_INT8)
            {
                if let Some(out_nm) = node.outputs.first().filter(|s| !s.is_empty()) {
                    byte_tensors.insert(out_nm.clone());
                }
            }
            if node.op_type == "DequantizeLinear" {
                if let (Some(x_nm), Some(s_nm), Some(out_nm)) = (
                    node.inputs.first().filter(|s| !s.is_empty()),
                    node.inputs.get(1).filter(|s| !s.is_empty()),
                    node.outputs.first().filter(|s| !s.is_empty()),
                ) {
                    let x_canon = resolve_early_alias(x_nm, &aliases);
                    let s_canon = resolve_early_alias(s_nm, &aliases);
                    let zp_nm = node
                        .inputs
                        .get(2)
                        .filter(|s| !s.is_empty())
                        .map(|z| resolve_early_alias(z, &aliases))
                        .unwrap_or_default();
                    let info = DqInfo {
                        x: x_canon.clone(),
                        scale: s_canon.clone(),
                        zp: zp_nm.clone(),
                        axis: node.attrs.axis,
                    };
                    dq_map.insert(out_nm.clone(), DqInfo {
                        x: info.x.clone(),
                        scale: info.scale.clone(),
                        zp: info.zp.clone(),
                        axis: info.axis,
                    });
                    if init_map.contains_key(&x_canon)
                        && init_map.contains_key(&s_canon)
                        && (zp_nm.is_empty() || init_map.contains_key(&zp_nm))
                    {
                        // Defer F32 weight materialization until after QLinearMatMulF32 fusion
                        // so weights exclusively consumed by INT8 fused MatMul never allocate F32 copies.
                        const_dq_candidates.push((out_nm.clone(), info));
                        continue;
                    }
                }
            }
            if node.op_type == "MatMul" && node.inputs.len() >= 2 {
                let in0 = resolve_early_alias(&node.inputs[0], &aliases);
                let in1 = resolve_early_alias(&node.inputs[1], &aliases);
                if let (Some(da), Some(db)) = (dq_map.get(&in0), dq_map.get(&in1)) {
                    let a_x_ok = byte_tensors.contains(&da.x)
                        || (!da.zp.is_empty()
                            && init_map.get(&da.zp).is_some_and(is_qdq_byte_dtype));
                    let b_x_ok = byte_tensors.contains(&db.x)
                        || (!db.zp.is_empty()
                            && init_map.get(&db.zp).is_some_and(is_qdq_byte_dtype));
                    let a_s_ok = init_map.get(&da.scale).is_some_and(|t| t.data.len() == 1);
                    let a_zp_ok = da.zp.is_empty()
                        || init_map
                            .get(&da.zp)
                            .is_some_and(|t| t.data.len() == 1 && is_qdq_byte_dtype(t));
                    let b_s_ok = init_map.get(&db.scale).is_some_and(|s| {
                        if s.data.len() == 1 {
                            true
                        } else if let Some(bq) = init_map.get(&db.x) {
                            let ax = db.axis.unwrap_or(1);
                            bq.shape.len() == 2
                                && (ax == 1 || ax == -1)
                                && s.data.len() == bq.shape[1]
                                && is_qdq_byte_dtype(bq)
                        } else {
                            false
                        }
                    });
                    let b_zp_ok = db.zp.is_empty()
                        || init_map.get(&db.zp).is_some_and(|z| {
                            is_qdq_byte_dtype(z)
                                && (z.data.len() == 1
                                    || init_map
                                        .get(&db.scale)
                                        .is_some_and(|s| z.data.len() == s.data.len()))
                        });
                    if a_x_ok && b_x_ok && a_s_ok && a_zp_ok && b_s_ok && b_zp_ok {
                        active_nodes.push(RawNode {
                            op_type: "QLinearMatMulF32".to_string(),
                            inputs: vec![
                                da.x.clone(),
                                da.scale.clone(),
                                da.zp.clone(),
                                db.x.clone(),
                                db.scale.clone(),
                                db.zp.clone(),
                            ],
                            outputs: node.outputs,
                            attrs: node.attrs,
                        });
                        continue;
                    }
                }
            }
            active_nodes.push(node);
        }

        // Materialize deferred constant DequantizeLinear tensors ONLY if still referenced
        // by an unfused node, graph output, or nested subgraph.
        if !const_dq_candidates.is_empty() {
            fn collect_subgraph_refs(
                sg: &RawGraph,
                aliases: &HashMap<String, String>,
                used: &mut HashSet<String>,
            ) {
                let resolve = |nm: &str| {
                    let mut cur = nm.to_string();
                    for _ in 0..64 {
                        if let Some(next) = aliases.get(&cur) {
                            cur = next.clone();
                        } else {
                            break;
                        }
                    }
                    cur
                };
                for n in &sg.nodes {
                    for inp in &n.inputs {
                        if !inp.is_empty() {
                            used.insert(resolve(inp));
                        }
                    }
                    if let Some(ref b) = n.attrs.then_raw {
                        collect_subgraph_refs(b, aliases, used);
                    }
                    if let Some(ref b) = n.attrs.else_raw {
                        collect_subgraph_refs(b, aliases, used);
                    }
                }
                for out in &sg.output_names {
                    if !out.is_empty() {
                        used.insert(resolve(out));
                    }
                }
            }
            let mut used_names: HashSet<String> = HashSet::new();
            for n in &active_nodes {
                for inp in &n.inputs {
                    if !inp.is_empty() {
                        used_names.insert(resolve_early_alias(inp, &aliases));
                    }
                }
                if let Some(ref b) = n.attrs.then_raw {
                    collect_subgraph_refs(b, &aliases, &mut used_names);
                }
                if let Some(ref b) = n.attrs.else_raw {
                    collect_subgraph_refs(b, &aliases, &mut used_names);
                }
            }
            for out in &output_names {
                if !out.is_empty() {
                    used_names.insert(resolve_early_alias(out, &aliases));
                }
            }
            let mut init_arena = TensorArena::default();
            for (out_nm, info) in const_dq_candidates {
                if !used_names.contains(&out_nm) {
                    continue;
                }
                let x = &init_map[&info.x];
                let s = &init_map[&info.scale];
                let zp = (!info.zp.is_empty()).then(|| &init_map[&info.zp]);
                let q = QdqArgs {
                    x,
                    scale: s,
                    zp,
                    axis: info.axis,
                };
                let deq = op_dequantize_linear(&q, &pool, &mut init_arena)?;
                init_map.insert(out_nm, deq);
            }
        }

        // Filter out graph input names that also appear in initializers.
        input_names.retain(|nm| !init_map.contains_key(nm));

        let resolve_alias = |nm: &str| -> String {
            let mut cur = nm.to_string();
            for _ in 0..64 {
                if let Some(next) = aliases.get(&cur) {
                    cur = next.clone();
                } else {
                    break;
                }
            }
            cur
        };

        // 3. Assign compact Tensor IDs.
        let mut name_to_id: HashMap<String, usize> = HashMap::new();
        let mut constants: Vec<Option<Tensor>> = Vec::new();
        let alloc_id = |nm: &str,
                        map: &mut HashMap<String, usize>,
                        consts: &mut Vec<Option<Tensor>>|
         -> usize {
            if let Some(&id) = map.get(nm) {
                id
            } else {
                let id = consts.len();
                consts.push(None);
                map.insert(nm.to_string(), id);
                id
            }
        };

        for (nm, t) in init_map {
            let id = alloc_id(&nm, &mut name_to_id, &mut constants);
            constants[id] = Some(t);
        }
        for nm in &input_names {
            alloc_id(nm, &mut name_to_id, &mut constants);
        }
        for nm in &output_names {
            let canon = resolve_alias(nm);
            let id = alloc_id(&canon, &mut name_to_id, &mut constants);
            if nm != &canon {
                name_to_id.insert(nm.clone(), id);
            }
        }

        let mut compiled: Vec<CompiledNode> = Vec::with_capacity(active_nodes.len());
        let mut branch_counter = 0usize;
        for mut node in active_nodes {
            let inputs: Vec<Option<usize>> = node
                .inputs
                .iter()
                .map(|nm| {
                    if nm.is_empty() {
                        None
                    } else {
                        let canon = resolve_alias(nm);
                        Some(alloc_id(&canon, &mut name_to_id, &mut constants))
                    }
                })
                .collect();
            let outputs: Vec<Option<usize>> = node
                .outputs
                .iter()
                .map(|nm| {
                    if nm.is_empty() {
                        None
                    } else {
                        Some(alloc_id(nm, &mut name_to_id, &mut constants))
                    }
                })
                .collect();
            if node.op_type == "If" {
                let then_raw = node
                    .attrs
                    .then_raw
                    .take()
                    .context("If node missing then_branch")?;
                let else_raw = node
                    .attrs
                    .else_raw
                    .take()
                    .context("If node missing else_branch")?;
                let mut ctx = CompileCtx {
                    pool: &pool,
                    name_to_id: &mut name_to_id,
                    constants: &mut constants,
                    outer_aliases: &aliases,
                    enclosing_scopes: Vec::new(),
                    branch_counter: &mut branch_counter,
                };
                let (then_branch, mut outer_deps) = compile_subgraph(*then_raw, &mut ctx)?;
                let (else_branch, d2) = compile_subgraph(*else_raw, &mut ctx)?;
                for id in d2 {
                    if !outer_deps.contains(&id) {
                        outer_deps.push(id);
                    }
                }
                node.attrs.if_compiled = Some(Box::new(CompiledIf {
                    then_branch,
                    else_branch,
                    outer_deps,
                }));
            }
            compiled.push(CompiledNode {
                packed: PackedProjection::build(&node.op_type, &node.attrs, &inputs, &constants, &pool),
                op_type: node.op_type,
                inputs,
                outputs,
                attrs: node.attrs,
            });
        }

        // Ensure aliased outputs remain reachable in name_to_id.
        for (dst, _) in &aliases {
            let canon = resolve_alias(dst);
            if let Some(&id) = name_to_id.get(&canon) {
                name_to_id.entry(dst.clone()).or_insert(id);
            }
        }

        fusion::compile(&mut compiled, &constants);
        let num_tensors = constants.len();

        let mut unique_ops: Vec<String> = seen_ops.into_iter().collect();
        unique_ops.sort();

        Ok(Self {
            pool,
            opset_version,
            name_to_id,
            input_names,
            output_names,
            unique_ops,
            constants,
            nodes: compiled,
            num_tensors,
            plan: Mutex::new(None),
            scratch: Mutex::new(SessionScratch::default()),
        })
    }

    pub fn input_names(&self) -> &[String] {
        &self.input_names
    }

    pub fn output_names(&self) -> &[String] {
        &self.output_names
    }

    pub fn unique_ops(&self) -> &[String] {
        &self.unique_ops
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Runs the static graph synchronously and returns the `f32` output slice.
    pub fn run_f32_outputs(
        &self,
        inputs: &[OnnxInput<'_>],
        output_names: &[&str],
    ) -> Result<Vec<Vec<f32>>> {
        Ok(self
            .run_f32_outputs_with_shapes(inputs, output_names)?
            .into_iter()
            .map(|(v, _)| v)
            .collect())
    }

    /// Runs the static graph synchronously and returns the `(data, shape)` output pair.
    pub fn run_f32_outputs_with_shapes(
        &self,
        inputs: &[OnnxInput<'_>],
        output_names: &[&str],
    ) -> Result<Vec<(Vec<f32>, Vec<usize>)>> {
        self.execute(inputs, output_names, &mut [], &|| false)
    }

    pub fn run_f32_outputs_with_shapes_cancellable(
        &self,
        inputs: &[OnnxInput<'_>],
        output_names: &[&str],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<(Vec<f32>, Vec<usize>)>> {
        self.execute(inputs, output_names, &mut [], cancelled)
    }

    fn output_plan(&self, names: &[&str]) -> Result<Arc<OutputPlan>> {
        let requested = names.iter().map(|nm| {
            self.name_to_id.get(*nm).copied()
                .ok_or_else(|| anyhow!("unknown ONNX output {nm}"))
        }).collect::<Result<Vec<_>>>()?;
        let mut cache = self.plan.lock();
        if let Some(p) = cache.as_ref().filter(|p| p.requested == requested) {
            return Ok(Arc::clone(p));
        }
        let plan = Arc::new(OutputPlan::new(&self.nodes, self.num_tensors, &requested));
        *cache = Some(Arc::clone(&plan));
        Ok(plan)
    }

    pub fn run_cancellable(
        &self, inputs: &[OnnxInput<'_>], names: &[&str], cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<Vec<f32>>> {
        Ok(self.execute(inputs, names, &mut [], cancelled)?.into_iter().map(|(x, _)| x).collect())
    }

    /// Transfer each feedback output into the next step by ownership.
    /// The sequence is caller-owned so concurrent requests do not share KV.
    pub fn run_with_feedback(
        &self, inputs: &[OnnxInput<'_>], outputs: &[&str],
        state: &mut [OnnxFeedback<'_>], cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<Vec<f32>>> {
        let names: Vec<_> = outputs.iter().copied().chain(state.iter().map(|f| f.output)).collect();
        let results = self.execute(inputs, &names, state, cancelled)?;
        Ok(results.into_iter().map(|(data, _)| data).collect())
    }

    fn execute(
        &self, inputs: &[OnnxInput<'_>], output_names: &[&str],
        state: &mut [OnnxFeedback<'_>], cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<(Vec<f32>, Vec<usize>)>> {
        let plan = self.output_plan(output_names)?;
        // Concurrent captures share only immutable graph data. The scratch
        // lock protects a spare allocation, never the forward pass itself.
        let mut scratch = std::mem::take(&mut *self.scratch.lock());
        scratch.slots.resize_with(self.num_tensors, || None);
        let SessionScratch { mut slots, mut arena } = scratch;
        let check_input_shape = |name: &str, raw_shape: &[i64], data_len: usize| -> Result<Vec<usize>> {
            let mut shape = Vec::with_capacity(raw_shape.len());
            for &d in raw_shape {
                if d < 0 {
                    bail!("negative dimension {d} in ONNX input '{name}'");
                }
                shape.push(usize::try_from(d).with_context(|| format!("dim overflow in input '{name}'"))?);
            }
            let expected = checked_shape_numel(&shape)?;
            if data_len != expected {
                bail!(
                    "ONNX input '{name}' data len {data_len} != expected {expected} (shape {shape:?})"
                );
            }
            Ok(shape)
        };

        for inp in inputs {
            let name = match inp {
                OnnxInput::F32 { name, .. } | OnnxInput::SharedF32 { name, .. }
                | OnnxInput::I32 { name, .. }
                | OnnxInput::I64 { name, .. } => *name,
            };
            let id = *self.name_to_id.get(name)
                .ok_or_else(|| anyhow!("unknown ONNX input {name}"))?;
            if !plan.inputs[id] { continue; }
            let (_, tensor) = match inp {
                OnnxInput::SharedF32 { name, data, shape } => (
                    *name,
                    Tensor { shape: check_input_shape(name, shape, data.len())?, data: TensorData::F32(FloatView::new(data.clone())) },
                ),
                OnnxInput::F32 { name, data, shape } => (
                    *name,
                    Tensor::f32(check_input_shape(name, shape, data.len())?, data.to_vec()),
                ),
                OnnxInput::I32 { name, data, shape } => (
                    *name,
                    Tensor::i32(check_input_shape(name, shape, data.len())?, data.to_vec()),
                ),
                OnnxInput::I64 { name, data, shape } => (
                    *name,
                    Tensor::i64(check_input_shape(name, shape, data.len())?, data.to_vec()),
                ),
            };
            slots[id] = Some(tensor);
        }

        let result = (|| {
            for feedback in state.iter_mut() {
                let id = *self.name_to_id.get(feedback.input)
                    .with_context(|| format!("unknown feedback input {}", feedback.input))?;
                anyhow::ensure!(plan.inputs[id] && slots[id].is_none(), "invalid or duplicate feedback input");
                slots[id] = Some(feedback.value.take().context("invalidated ONNX feedback")?);
            }
            for step in &plan.steps {
                if cancelled() { bail!("inference cancelled"); }
                self.exec_node(&self.nodes[step.node], &mut slots, &mut arena)?;
                for &id in &step.release {
                    if let Some(old) = slots[id].take() {
                        arena.recycle_tensor(old);
                    }
                }
            }
            let count = plan.requested.len() - state.len();
            let mut outputs = Vec::with_capacity(count);
            for (index, &id) in plan.requested.iter().enumerate() {
                let t = if plan.requested[index + 1..].contains(&id) {
                    slots[id].clone()
                } else {
                    slots[id].take()
                }.or_else(|| self.constants[id].clone())
                    .ok_or_else(|| anyhow!("missing ONNX output {}", output_names[index]))?;
                if index < count {
                    outputs.push((t.data.into_floats(), t.shape));
                } else {
                    anyhow::ensure!(matches!(t.data, TensorData::F32(_)), "feedback requires float32");
                    state[index - count].value = Some(t);
                }
            }
            Ok(outputs)
        })();
        if result.is_err() {
            for feedback in state { feedback.value = None; }
        }
        for slot in &mut slots {
            if let Some(old) = slot.take() {
                arena.recycle_tensor(old);
            }
        }
        *self.scratch.lock() = SessionScratch { slots, arena };
        result
    }

    #[inline]
    fn get_tensor<'a>(&'a self, slots: &'a [Option<Tensor>], id: usize) -> Result<&'a Tensor> {
        slots[id]
            .as_ref()
            .or_else(|| self.constants[id].as_ref())
            .ok_or_else(|| anyhow!("missing tensor id {id}"))
    }

    fn exec_node(
        &self,
        node: &CompiledNode,
        slots: &mut [Option<Tensor>],
        arena: &mut TensorArena,
    ) -> Result<()> {
        let get = |idx: usize| -> Result<&Tensor> {
            let tid = node
                .inputs
                .get(idx)
                .and_then(|x| *x)
                .ok_or_else(|| anyhow!("op `{}` missing input #{idx}", node.op_type))?;
            self.get_tensor(slots, tid)
        };
        let get_opt = |idx: usize| -> Option<&Tensor> {
            node.inputs
                .get(idx)
                .and_then(|x| *x)
                .and_then(|tid| slots[tid].as_ref().or_else(|| self.constants[tid].as_ref()))
        };

        // Only immutable initializer data may use a compiled projection.
        let projection = |i: usize| node.inputs.get(i).copied().flatten()
            .filter(|&id| slots[id].is_none()).map(|_| &node.packed);
        let out_res: Vec<Tensor> = match node.op_type.as_str() {
            // -- Elementwise unary operators --
            "Relu" | "Sigmoid" | "Tanh" | "Gelu" => {
                let x = get(0)?;
                let src = x.data.floats();
                let mut v = arena.take_f32(src.len());
                let (grain, activation): (usize, fn(&mut [f32])) = match node.op_type.as_str() {
                    "Relu" => (65_536, relu_f32_simd),
                    "Sigmoid" => (8192, sigmoid_f32_simd),
                    "Tanh" => (8192, |part| part.iter_mut().for_each(|v| *v = v.tanh())),
                    _ if node.attrs.approximate == "tanh" => (8192, gelu_tanh_f32_simd),
                    _ => (8192, gelu_erf_f32_simd),
                };
                self.pool.for_chunks_mut(&mut v, grain, |start, part| {
                    part.copy_from_slice(&src[start..start + part.len()]);
                    activation(part);
                });
                vec![Tensor::f32(x.shape.clone(), v)]
            }
            "HardSigmoid" => {
                let x = get(0)?;
                let mut v = x.data.to_f32_vec();
                hard_sigmoid_f32_simd(&mut v, node.attrs.alpha, node.attrs.beta);
                vec![Tensor::f32(x.shape.clone(), v)]
            }
            "Abs" => {
                let x = get(0)?;
                let t = match &x.data {
                    TensorData::I64(d) => Tensor::i64(x.shape.clone(), d.iter().map(|v| v.abs()).collect()),
                    TensorData::I32(d) => Tensor::i32(x.shape.clone(), d.iter().map(|v| v.abs()).collect()),
                    _ => Tensor::f32(x.shape.clone(), x.data.floats().iter().copied().map(f32::abs).collect()),
                };
                vec![t]
            }
            "Neg" => {
                let x = get(0)?;
                let t = match &x.data {
                    TensorData::I64(d) => Tensor::i64(x.shape.clone(), d.iter().map(|v| -v).collect()),
                    TensorData::I32(d) => Tensor::i32(x.shape.clone(), d.iter().map(|v| -v).collect()),
                    _ => Tensor::f32(x.shape.clone(), x.data.floats().iter().copied().map(|v| -v).collect()),
                };
                vec![t]
            }
            "Exp" => {
                let x = get(0)?;
                vec![Tensor::f32(x.shape.clone(), x.data.floats().iter().copied().map(f32::exp).collect())]
            }
            "Sqrt" => {
                let x = get(0)?;
                vec![Tensor::f32(x.shape.clone(), x.data.floats().iter().copied().map(f32::sqrt).collect())]
            }
            "Cos" => {
                let x = get(0)?;
                vec![Tensor::f32(x.shape.clone(), x.data.floats().iter().copied().map(f32::cos).collect())]
            }
            "Sin" => {
                let x = get(0)?;
                vec![Tensor::f32(x.shape.clone(), x.data.floats().iter().copied().map(f32::sin).collect())]
            }
            "Erf" => {
                let x = get(0)?;
                let xv = x.data.floats();
                let mut out = arena.take_f32(xv.len());
                let src = xv.as_ref();
                if xv.len() >= 16_384 && self.pool.worker_count() > 1 {
                    let out_ptr = out.as_mut_ptr() as usize;
                    let grain = (xv.len() / self.pool.worker_count()).max(4096);
                    self.pool.parallel_for(xv.len(), grain, |s, e| {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(s), e - s)
                        };
                        crate::cpu_simd::erf_f32_slice_simd(&src[s..e], dst);
                    });
                } else {
                    crate::cpu_simd::erf_f32_slice_simd(src, &mut out);
                }
                vec![Tensor::f32(x.shape.clone(), out)]
            }
            "BiasGelu" => {
                let summed = binary_op(get(0)?, get(1)?, BinOp::Add, &self.pool, arena)?;
                let mut v = summed.data.into_floats();
                self.pool.for_chunks_mut(&mut v, 8192, |_, part| gelu_erf_f32_simd(part));
                vec![Tensor::f32(summed.shape, v)]
            }
            "Clip" => {
                let x = get(0)?;
                let lo = get_opt(1)
                    .and_then(|t| t.data.floats().first().copied())
                    .or(node.attrs.min_val)
                    .unwrap_or(f32::NEG_INFINITY);
                let hi = get_opt(2)
                    .and_then(|t| t.data.floats().first().copied())
                    .or(node.attrs.max_val)
                    .unwrap_or(f32::INFINITY);
                let v: Vec<f32> = x.data.floats().iter().copied().map(|a| a.clamp(lo, hi)).collect();
                vec![Tensor::f32(x.shape.clone(), v)]
            }
            "Cast" => {
                let x = get(0)?;
                let dt = match node.attrs.to_dtype {
                    ONNX_FLOAT | ONNX_FLOAT16 | ONNX_DOUBLE | ONNX_BFLOAT16 => {
                        match &x.data {
                            TensorData::F32(_) => x.data.clone(),
                            TensorData::I32(src) => {
                                let mut out = arena.take_f32(src.len());
                                for (dst, &v) in out.iter_mut().zip(src) { *dst = v as f32; }
                                TensorData::packed_f32(out)
                            }
                            _ => TensorData::packed_f32(x.data.to_f32_vec()),
                        }
                    }
                    ONNX_INT64 => TensorData::I64(x.data.to_i64_vec()),
                    ONNX_INT32 | ONNX_INT16 | ONNX_UINT16 => TensorData::I32(x.data.to_i32_vec()),
                    ONNX_UINT8 => TensorData::U8(x.data.to_u8_vec()),
                    ONNX_INT8 => TensorData::I8(x.data.to_i8_vec()),
                    ONNX_BOOL => TensorData::Bool(x.data.to_bool_vec()),
                    other => bail!("unsupported Cast target dtype {other}"),
                };
                vec![Tensor {
                    shape: x.shape.clone(),
                    data: dt,
                }]
            }

            "DequantizeBias" => vec![fusion::dequantize(get(0)?, get(1)?, get(2)?, &self.pool, arena)?],
            "NormalizeRows" => vec![fusion::normalize(get(0)?, get(1)?, get(2)?, &self.pool, arena)?],

            // -- Elementwise binary broadcast operators --
            "Add" => vec![binary_op(get(0)?, get(1)?, BinOp::Add, &self.pool, arena)?],
            "Sub" => vec![binary_op(get(0)?, get(1)?, BinOp::Sub, &self.pool, arena)?],
            "Mul" => vec![binary_op(get(0)?, get(1)?, BinOp::Mul, &self.pool, arena)?],
            "Div" => vec![binary_op(get(0)?, get(1)?, BinOp::Div, &self.pool, arena)?],
            "Pow" => vec![binary_op(get(0)?, get(1)?, BinOp::Pow, &self.pool, arena)?],
            "Mod" => vec![op_mod(get(0)?, get(1)?, node.attrs.fmod)?],
            "Equal" => vec![compare_op(get(0)?, get(1)?, CmpOp::Equal)?],
            "Less" => vec![compare_op(get(0)?, get(1)?, CmpOp::Less)?],
            "Greater" => vec![compare_op(get(0)?, get(1)?, CmpOp::Greater)?],
            "GreaterOrEqual" => vec![compare_op(get(0)?, get(1)?, CmpOp::GreaterOrEqual)?],
            "Where" => vec![op_where(get(0)?, get(1)?, get(2)?, arena)?],
            "Trilu" => vec![op_trilu(get(0)?, get_opt(1), node.attrs.upper)?],
            "ScatterND" => vec![op_scatter_nd(get(0)?, get(1)?, get(2)?, &node.attrs.reduction)?],
            "ArgMax" => vec![op_argmax(get(0)?, &node.attrs, &self.pool)?],
            "If" => {
                let cond = get(0)?.data.to_bool_vec().first().copied().unwrap_or(false);
                let compiled_if = node
                    .attrs
                    .if_compiled
                    .as_ref()
                    .context("If node missing compiled subgraphs")?;
                let branch = if cond {
                    &compiled_if.then_branch
                } else {
                    &compiled_if.else_branch
                };
                for sub_node in &branch.nodes {
                    self.exec_node(sub_node, slots, arena)?;
                }
                let mut outs = Vec::with_capacity(branch.outputs.len());
                for out_opt in &branch.outputs {
                    let tid = out_opt.context("If branch output missing tensor id")?;
                    outs.push(self.get_tensor(slots, tid)?.clone());
                }
                outs
            }

            // -- Shape and tensor manipulation operators --
            "ConstantOfShape" => {
                let shape_t = get(0)?;
                let shape: Vec<usize> = shape_t
                    .data
                    .to_i64_vec()
                    .into_iter()
                    .map(|d| d.max(0) as usize)
                    .collect();
                let n = shape_numel(&shape);
                let out = if let Some(val) = &node.attrs.value_tensor {
                    match &val.data {
                        TensorData::I64(d) => Tensor::i64(shape, vec![d.first().copied().unwrap_or(0); n]),
                        TensorData::I32(d) => Tensor::i32(shape, vec![d.first().copied().unwrap_or(0); n]),
                        TensorData::U8(d) => Tensor::u8(shape, vec![d.first().copied().unwrap_or(0); n]),
                        TensorData::I8(d) => Tensor { shape, data: TensorData::I8(vec![d.first().copied().unwrap_or(0); n]) },
                        TensorData::Bool(d) => Tensor::bool_(shape, vec![d.first().copied().unwrap_or(false); n]),
                        TensorData::F32(d) => Tensor::f32(shape, vec![d.first().copied().unwrap_or(0.0); n]),
                    }
                } else {
                    Tensor::f32(shape, vec![0.0; n])
                };
                vec![out]
            }
            "Shape" => {
                let x = get(0)?;
                let r = x.shape.len() as i64;
                let s = node.attrs.shape_start.unwrap_or(0);
                let e = node.attrs.shape_end.unwrap_or(r);
                let s = if s < 0 { (s + r).max(0) } else { s.min(r) } as usize;
                let e = if e < 0 { (e + r).max(0) } else { e.min(r) } as usize;
                let vals: Vec<i64> = if s < e {
                    x.shape[s..e].iter().map(|&d| d as i64).collect()
                } else {
                    Vec::new()
                };
                vec![Tensor::i64(vec![vals.len()], vals)]
            }
            "Range" => vec![op_range(get(0)?, get(1)?, get(2)?)?],
            "Reshape" => {
                let x = get(0)?;
                let st = get(1)?.data.to_i64_vec();
                let new_shape = resolve_reshape(&x.shape, &st, node.attrs.allowzero)?;
                vec![Tensor {
                    shape: new_shape,
                    data: x.data.clone(),
                }]
            }
            "Flatten" => {
                let x = get(0)?;
                let ax = normalize_flatten_axis(node.attrs.axis.unwrap_or(1), x.shape.len())?;
                let d0: usize = x.shape[..ax].iter().copied().product();
                let d1: usize = x.shape[ax..].iter().copied().product();
                vec![Tensor {
                    shape: vec![d0, d1],
                    data: x.data.clone(),
                }]
            }
            "Transpose" => {
                let x = get(0)?;
                let perm: Vec<usize> = if node.attrs.perm.is_empty() {
                    (0..x.shape.len()).rev().collect()
                } else {
                    let mut out = Vec::with_capacity(node.attrs.perm.len());
                    for &a in &node.attrs.perm {
                        if a < 0 {
                            bail!("negative Transpose perm axis {a}");
                        }
                        out.push(usize::try_from(a).context("Transpose perm axis overflow")?);
                    }
                    out
                };
                vec![op_transpose(x, &perm, &self.pool, arena)?]
            }
            "Concat" => {
                let axis = node.attrs.axis.unwrap_or(0);
                let mut inputs_t = Vec::with_capacity(node.inputs.len());
                for i in 0..node.inputs.len() {
                    inputs_t.push(get(i)?);
                }
                vec![op_concat(&inputs_t, axis, arena)?]
            }
            "Split" => {
                let x = get(0)?;
                let axis = normalize_axis(node.attrs.axis.unwrap_or(0), x.shape.len())?;
                let dim = x.shape[axis];
                let splits: Vec<usize> = if let Some(st) = get_opt(1) {
                    let raw = st.data.to_i64_vec();
                    let mut out = Vec::with_capacity(raw.len());
                    for v in raw {
                        if v < 0 {
                            bail!("negative Split length {v}");
                        }
                        out.push(usize::try_from(v).context("Split length overflow")?);
                    }
                    out
                } else if !node.attrs.split.is_empty() {
                    let mut out = Vec::with_capacity(node.attrs.split.len());
                    for &v in &node.attrs.split {
                        if v < 0 {
                            bail!("negative Split length {v}");
                        }
                        out.push(usize::try_from(v).context("Split length overflow")?);
                    }
                    out
                } else {
                    let n_out = node.attrs.num_outputs.unwrap_or(node.outputs.len());
                    if n_out == 0 {
                        bail!("Split num_outputs must be > 0");
                    }
                    if self.opset_version >= 18 || self.opset_version == 0 {
                        let chunk = dim.div_ceil(n_out);
                        let mut rem = dim;
                        (0..n_out)
                            .map(|_| {
                                let take = chunk.min(rem);
                                rem -= take;
                                take
                            })
                            .collect()
                    } else {
                        let base = dim / n_out;
                        let rem = dim % n_out;
                        (0..n_out).map(|i| base + if i < rem { 1 } else { 0 }).collect()
                    }
                };
                if !node.outputs.is_empty() && splits.len() != node.outputs.len() {
                    bail!(
                        "Split count ({}) != output count ({})",
                        splits.len(),
                        node.outputs.len()
                    );
                }
                let sum: usize = splits.iter().try_fold(0usize, |a, &b| {
                    a.checked_add(b).context("Split sum overflow")
                })?;
                if sum != dim {
                    bail!("Split lengths {splits:?} sum to {sum} != axis dim {dim}");
                }
                op_split(x, axis, &splits, arena)?
            }
            "Slice" => {
                let x = get(0)?;
                let starts = get(1)?.data.to_i64_vec();
                let ends = get(2)?.data.to_i64_vec();
                let axes = get_opt(3).map(|t| t.data.to_i64_vec());
                let steps = get_opt(4).map(|t| t.data.to_i64_vec());
                vec![op_slice(x, &starts, &ends, axes.as_deref(), steps.as_deref())?]
            }
            "Gather" => {
                let data = get(0)?;
                let indices = get(1)?;
                let axis = normalize_axis(node.attrs.axis.unwrap_or(0), data.shape.len())?;
                vec![op_gather(data, indices, axis)?]
            }
            "Unsqueeze" => {
                let x = get(0)?;
                let axes_i64 = if let Some(at) = get_opt(1) {
                    at.data.to_i64_vec()
                } else {
                    node.attrs.axes.clone()
                };
                let new_rank = x.shape.len() + axes_i64.len();
                let mut axes: Vec<usize> = axes_i64
                    .into_iter()
                    .map(|a| normalize_axis(a, new_rank))
                    .collect::<Result<Vec<_>>>()?;
                axes.sort_unstable();
                let mut new_shape = x.shape.clone();
                for ax in axes {
                    new_shape.insert(ax, 1);
                }
                vec![Tensor {
                    shape: new_shape,
                    data: x.data.clone(),
                }]
            }
            "Squeeze" => {
                let x = get(0)?;
                let axes_opt: Option<Vec<i64>> = if let Some(at) = get_opt(1) {
                    Some(at.data.to_i64_vec())
                } else if !node.attrs.axes.is_empty() {
                    Some(node.attrs.axes.clone())
                } else {
                    None
                };
                let new_shape = if let Some(raw_axes) = axes_opt {
                    let drop: HashSet<usize> = raw_axes
                        .into_iter()
                        .map(|a| normalize_axis(a, x.shape.len()))
                        .collect::<Result<HashSet<_>>>()?;
                    x.shape
                        .iter()
                        .enumerate()
                        .filter(|(i, &d)| !(drop.contains(i) && d == 1))
                        .map(|(_, &d)| d)
                        .collect()
                } else {
                    x.shape.iter().copied().filter(|&d| d != 1).collect()
                };
                vec![Tensor {
                    shape: new_shape,
                    data: x.data.clone(),
                }]
            }
            "Pad" => {
                let x = get(0)?;
                let pads = get(1)?.data.to_i64_vec();
                let cval = get_opt(2)
                    .and_then(|t| t.data.floats().first().copied())
                    .unwrap_or(0.0);
                let mode = if node.attrs.mode.is_empty() {
                    "constant"
                } else {
                    node.attrs.mode.as_str()
                };
                vec![op_pad(x, &pads, cval, mode)?]
            }
            "Expand" => {
                let x = get(0)?;
                let target_i64 = get(1)?.data.to_i64_vec();
                let mut target = Vec::with_capacity(target_i64.len());
                for d in target_i64 {
                    if d < 0 {
                        bail!("Expand target shape contains negative dim {d}");
                    }
                    target.push(usize::try_from(d).context("Expand dim overflow")?);
                }
                let out_shape = broadcast_shape(&x.shape, &target)?;
                op_expand(x, &out_shape).map(|t| vec![t])?
            }
            "Tile" => {
                let x = get(0)?;
                let reps: Vec<usize> = get(1)?
                    .data
                    .to_i64_vec()
                    .into_iter()
                    .map(|r| r.max(0) as usize)
                    .collect();
                vec![op_tile(x, &reps)?]
            }
            "Resize" => {
                let x = get(0)?;
                let scales = get_opt(2).map(|t| t.data.to_f32_vec());
                let sizes = get_opt(3).map(|t| t.data.to_i64_vec());
                let default_coord = if self.opset_version >= 11 || self.opset_version == 0 {
                    "half_pixel"
                } else {
                    "asymmetric"
                };
                let coord_mode = if node.attrs.coord_mode.is_empty() {
                    default_coord
                } else {
                    node.attrs.coord_mode.as_str()
                };
                let nearest_mode = if node.attrs.nearest_mode.is_empty() {
                    "round_prefer_floor"
                } else {
                    node.attrs.nearest_mode.as_str()
                };
                let mode = if node.attrs.mode.is_empty() {
                    "nearest"
                } else {
                    node.attrs.mode.as_str()
                };
                vec![op_resize(
                    x,
                    scales.as_deref(),
                    sizes.as_deref(),
                    mode,
                    coord_mode,
                    nearest_mode,
                )?]
            }

            // -- Linear / quantized matmul --
            "MatMul" => vec![op_matmul(get(0)?, get(1)?, &self.pool, arena)?],
            "Gemm" => vec![op_gemm(get(0)?, get(1)?, get_opt(2), &node.attrs, &self.pool)?],
            "DynamicQuantizeLinear" => {
                let (q, scale, zp) = op_dynamic_quantize_linear(get(0)?, arena)?;
                vec![q, scale, zp]
            }
            "QuantizeLinear" => {
                let q = QdqArgs {
                    x: get(0)?,
                    scale: get(1)?,
                    zp: get_opt(2),
                    axis: node.attrs.axis,
                };
                vec![op_quantize_linear(&q, &self.pool, arena)?]
            }
            "DequantizeLinear" => {
                let q = QdqArgs {
                    x: get(0)?,
                    scale: get(1)?,
                    zp: get_opt(2),
                    axis: node.attrs.axis,
                };
                vec![op_dequantize_linear(&q, &self.pool, arena)?]
            }
            "QLinearMatMulF32" => {
                let qinputs = QLinearMatMulInputs {
                    a: get(0)?,
                    a_scale: get(1)?,
                    a_zp: get_opt(2),
                    b: get(3)?,
                    b_scale: get(4)?,
                    b_zp: get_opt(5),
                };
                vec![op_qlinear_matmul_f32(&qinputs, &self.pool, arena, projection(3))?]
            }
            "MatMulInteger" => {
                let inp = MatMulIntInputs {
                    a: get(0)?, b: get(1)?, a_zp_opt: get_opt(2), b_zp_opt: get_opt(3),
                };
                vec![op_matmul_integer(&inp, &self.pool, arena, projection(1))?]
            }
            "MatMulNBits" => {
                let inp = NBitsInputs {
                    a: get(0)?, b: get(1)?, scales: get(2)?,
                    zp_opt: get_opt(3), g_idx: get_opt(4), bias_opt: get_opt(5),
                };
                let immutable = node.inputs.iter().skip(1).take(3).flatten().all(|&i| slots[i].is_none());
                vec![op_matmul_nbits(inp, &node.attrs, &self.pool, arena, immutable.then_some(&node.packed))?]
            }

            // -- Conv / Pool / Norm / Reduce --
            "Conv" => vec![conv::apply(get(0)?, get(1)?, get_opt(2), &node.attrs, (&self.pool, arena))?],
            "ConvTranspose" => vec![op_conv_transpose(
                get(0)?,
                get(1)?,
                get_opt(2),
                &node.attrs,
                &self.pool,
            )?],
            "MaxPool" => vec![op_pool(get(0)?, &node.attrs, true)?],
            "AveragePool" => vec![op_pool(get(0)?, &node.attrs, false)?],
            "GlobalAveragePool" => vec![op_global_avg_pool(get(0)?)?],
            "BatchNormalization" | "BatchNormRelu" => vec![op_batch_norm(
                [get(0)?, get(1)?, get(2)?, get(3)?, get(4)?], node.attrs.epsilon,
                node.op_type == "BatchNormRelu", &self.pool, arena,
            )?],
            "LayerNormalization" => {
                let (y, mean, inv_std) = op_layer_norm(
                    get(0)?,
                    get(1)?,
                    get_opt(2),
                    &node.attrs,
                    &self.pool,
                )?;
                vec![y, mean, inv_std]
            }
            "SkipLayerNormalization" => {
                let mut sum = binary_op(get(0)?, get(1)?, BinOp::Add, &self.pool, arena)?;
                if let Some(bias) = get_opt(4) {
                    sum = binary_op(&sum, bias, BinOp::Add, &self.pool, arena)?;
                }
                let (y, mean, inv_std) = op_layer_norm(
                    &sum,
                    get(2)?,
                    get_opt(3),
                    &node.attrs,
                    &self.pool,
                )?;
                vec![y, mean, inv_std, sum]
            }
            "Softmax" => vec![op_softmax(get(0)?, node.attrs.axis, self.opset_version, &self.pool, arena)?],
            "ReduceMean" => vec![op_reduce(get(0)?, get_opt(1), &node.attrs, ReduceKind::Mean)?],
            "ReduceSum" => vec![op_reduce(get(0)?, get_opt(1), &node.attrs, ReduceKind::Sum)?],
            "ReduceMax" => vec![op_reduce(get(0)?, get_opt(1), &node.attrs, ReduceKind::Max)?],
            "ReduceProd" => vec![op_reduce(get(0)?, get_opt(1), &node.attrs, ReduceKind::Prod)?],
            "ReduceL2" => vec![op_reduce(get(0)?, get_opt(1), &node.attrs, ReduceKind::L2)?],

            other => bail!("unimplemented ONNX op `{other}`"),
        };

        for (slot_opt, tensor) in node.outputs.iter().zip(out_res.into_iter()) {
            if let Some(tid) = *slot_opt {
                slots[tid] = Some(tensor);
            }
        }
        Ok(())
    }
}

// -- Operator implementations --

#[derive(Clone, Copy)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[inline]
fn is_int_pair(a: &TensorData, b: &TensorData) -> bool {
    matches!(
        (a, b),
        (TensorData::I64(_), TensorData::I64(_))
            | (TensorData::I32(_), TensorData::I32(_))
            | (TensorData::I64(_), TensorData::I32(_))
            | (TensorData::I32(_), TensorData::I64(_))
    )
}

// A dense block surrounded by broadcast axes covers trailing biases,
// channels, per-row normalization factors and shared rotary tables.
fn broadcast_repeat(shape: &[usize], out: &[usize]) -> Option<usize> {
    let first = shape.iter().position(|&d| d != 1)?;
    let last = shape.iter().rposition(|&d| d != 1)?;
    let aligned = &out[out.len() - shape.len()..];
    (shape[first..=last] == aligned[first..=last])
        .then(|| shape_numel(&aligned[last + 1..]))
}

impl BinOp {
    #[inline(always)]
    fn eval(self, x: f32, y: f32) -> f32 {
        match self {
            Self::Add => x + y,
            Self::Sub => x - y,
            Self::Mul => x * y,
            Self::Div => x / y,
            Self::Pow => x.powf(y),
        }
    }

    fn broadcast<const LEFT: bool>(
        self, full: &[f32], small: &[f32], repeat: usize, dst: &mut [f32], pool: &ECoreThreadPool,
    ) {
        let width = if repeat == 1 { small.len() } else { repeat };
        let grain = (16_384usize.div_ceil(width)).max(1) * width;
        let run = |start: usize, part: &mut [f32]| {
            let src = &full[start..start + part.len()];
            for (r, (x, out)) in src.chunks_exact(width).zip(part.chunks_exact_mut(width)).enumerate() {
                if repeat == 1 {
                    for ((value, &a), &b) in out.iter_mut().zip(x).zip(small) {
                        *value = if LEFT { self.eval(b, a) } else { self.eval(a, b) };
                    }
                } else {
                    let b = small[(start / width + r) % small.len()];
                    for (value, &a) in out.iter_mut().zip(x) {
                        *value = if LEFT { self.eval(b, a) } else { self.eval(a, b) };
                    }
                }
            }
        };
        if dst.len() >= 131_072 {
            pool.for_chunks_mut(dst, grain, run);
        } else {
            run(0, dst);
        }
    }
}

fn binary_op(
    a: &Tensor,
    b: &Tensor,
    op: BinOp,
    pool: &ECoreThreadPool,
    arena: &mut TensorArena,
) -> Result<Tensor> {
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let n = shape_numel(&out_shape);
    if n == 0 {
        if !matches!(op, BinOp::Pow) && is_int_pair(&a.data, &b.data) {
            let want_i64 =
                matches!((&a.data, &b.data), (TensorData::I64(_), _) | (_, TensorData::I64(_)));
            return Ok(if want_i64 {
                Tensor::i64(out_shape, Vec::new())
            } else {
                Tensor::i32(out_shape, Vec::new())
            });
        }
        return Ok(Tensor::f32(out_shape, Vec::new()));
    }

    // Preserve integer exactness (Shape/Range/Gather index chains depend on I64).
    if !matches!(op, BinOp::Pow) && is_int_pair(&a.data, &b.data) {
        let want_i64 = matches!((&a.data, &b.data), (TensorData::I64(_), _) | (_, TensorData::I64(_)));
        let av = a.data.to_i64_vec();
        let bv = b.data.to_i64_vec();
        let out_i64 = if a.shape == b.shape && av.len() == n && bv.len() == n {
            (0..n)
                .map(|i| match op {
                    BinOp::Add => av[i] + bv[i],
                    BinOp::Sub => av[i] - bv[i],
                    BinOp::Mul => av[i] * bv[i],
                    BinOp::Div => if bv[i] != 0 { av[i] / bv[i] } else { 0 },
                    BinOp::Pow => unreachable!(),
                })
                .collect::<Vec<i64>>()
        } else {
            let sa = broadcast_strides(&a.shape, &out_shape);
            let sb = broadcast_strides(&b.shape, &out_shape);
            let mut out = vec![0i64; n];
            let mut idx = vec![0usize; out_shape.len()];
            for o in out.iter_mut() {
                let mut ia = 0usize;
                let mut ib = 0usize;
                for d in 0..out_shape.len() {
                    ia += idx[d] * sa[d];
                    ib += idx[d] * sb[d];
                }
                *o = match op {
                    BinOp::Add => av[ia] + bv[ib],
                    BinOp::Sub => av[ia] - bv[ib],
                    BinOp::Mul => av[ia] * bv[ib],
                    BinOp::Div => if bv[ib] != 0 { av[ia] / bv[ib] } else { 0 },
                    BinOp::Pow => unreachable!(),
                };
                for d in (0..out_shape.len()).rev() {
                    idx[d] += 1;
                    if idx[d] < out_shape[d] {
                        break;
                    }
                    idx[d] = 0;
                }
            }
            out
        };
        return Ok(if want_i64 {
            Tensor::i64(out_shape, out_i64)
        } else {
            Tensor::i32(out_shape, out_i64.into_iter().map(|v| v as i32).collect())
        });
    }

    let av = a.data.floats();
    let bv = b.data.floats();
    // Pow must retain the platform powf implementation even for a square.
    // Smaller independent chunks improve throughput without changing rounding.
    let grain = if matches!(op, BinOp::Pow) { 1024 } else { 16_384 };
    if av.len() == n && bv.len() == n {
        let mut out = arena.take_f32(n);
        pool.for_chunks_mut(&mut out, grain, |start, dst| {
            for ((v, &a), &b) in dst.iter_mut().zip(&av[start..]).zip(&bv[start..]) {
                *v = op.eval(a, b);
            }
        });
        return Ok(Tensor::f32(out_shape, out));
    }
    if bv.len() == 1 && av.len() == n {
        let s = bv[0];
        // The scalar divisor path historically multiplies by the rounded
        // reciprocal. Keep that operation distinct from row-wise division.
        let (op, s) = if matches!(op, BinOp::Div) { (BinOp::Mul, 1.0 / s) } else { (op, s) };
        let mut out = arena.take_f32(n);
        pool.for_chunks_mut(&mut out, grain, |start, dst| {
            for (v, &x) in dst.iter_mut().zip(&av[start..]) {
                *v = op.eval(x, s);
            }
        });
        return Ok(Tensor::f32(out_shape, out));
    }
    if av.len() == 1 && bv.len() == n {
        let s = av[0];
        let mut out = arena.take_f32(n);
        pool.for_chunks_mut(&mut out, grain, |start, dst| {
            for (v, &y) in dst.iter_mut().zip(&bv[start..]) {
                *v = op.eval(s, y);
            }
        });
        return Ok(Tensor::f32(out_shape, out));
    }
    if av.len() == n {
        if let Some(repeat) = broadcast_repeat(&b.shape, &out_shape) {
            let mut out = arena.take_f32(n);
            op.broadcast::<false>(&av, &bv, repeat, &mut out, pool);
            return Ok(Tensor::f32(out_shape, out));
        }
    } else if bv.len() == n {
        if let Some(repeat) = broadcast_repeat(&a.shape, &out_shape) {
            let mut out = arena.take_f32(n);
            op.broadcast::<true>(&bv, &av, repeat, &mut out, pool);
            return Ok(Tensor::f32(out_shape, out));
        }
    }

    // General ND broadcast
    let sa = broadcast_strides(&a.shape, &out_shape);
    let sb = broadcast_strides(&b.shape, &out_shape);
    let mut out = vec![0.0f32; n];
    let mut idx = vec![0usize; out_shape.len()];
    for o in out.iter_mut() {
        let mut ia = 0usize;
        let mut ib = 0usize;
        for d in 0..out_shape.len() {
            ia += idx[d] * sa[d];
            ib += idx[d] * sb[d];
        }
        *o = match op {
            BinOp::Add => av[ia] + bv[ib],
            BinOp::Sub => av[ia] - bv[ib],
            BinOp::Mul => av[ia] * bv[ib],
            BinOp::Div => av[ia] / bv[ib],
            BinOp::Pow => av[ia].powf(bv[ib]),
        };
        for d in (0..out_shape.len()).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Ok(Tensor::f32(out_shape, out))
}

#[derive(Clone, Copy)]
enum CmpOp {
    Equal,
    Less,
    Greater,
    GreaterOrEqual,
}

fn compare_op(a: &Tensor, b: &Tensor, op: CmpOp) -> Result<Tensor> {
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let n = shape_numel(&out_shape);
    let sa = broadcast_strides(&a.shape, &out_shape);
    let sb = broadcast_strides(&b.shape, &out_shape);
    let mut out = vec![false; n];
    let mut idx = vec![0usize; out_shape.len()];

    if is_int_pair(&a.data, &b.data) {
        let av = a.data.to_i64_vec();
        let bv = b.data.to_i64_vec();
        for o in out.iter_mut() {
            let (mut ia, mut ib) = (0usize, 0usize);
            for d in 0..out_shape.len() {
                ia += idx[d] * sa[d];
                ib += idx[d] * sb[d];
            }
            *o = match op {
                CmpOp::Equal => av[ia] == bv[ib],
                CmpOp::Less => av[ia] < bv[ib],
                CmpOp::Greater => av[ia] > bv[ib],
                CmpOp::GreaterOrEqual => av[ia] >= bv[ib],
            };
            for d in (0..out_shape.len()).rev() {
                idx[d] += 1;
                if idx[d] < out_shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
    } else {
        let av = a.data.floats();
        let bv = b.data.floats();
        for o in out.iter_mut() {
            let (mut ia, mut ib) = (0usize, 0usize);
            for d in 0..out_shape.len() {
                ia += idx[d] * sa[d];
                ib += idx[d] * sb[d];
            }
            *o = match op {
                CmpOp::Equal => av[ia] == bv[ib],
                CmpOp::Less => av[ia] < bv[ib],
                CmpOp::Greater => av[ia] > bv[ib],
                CmpOp::GreaterOrEqual => av[ia] >= bv[ib],
            };
            for d in (0..out_shape.len()).rev() {
                idx[d] += 1;
                if idx[d] < out_shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
    }
    Ok(Tensor::bool_(out_shape, out))
}

fn op_mod(a: &Tensor, b: &Tensor, fmod: i64) -> Result<Tensor> {
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let n = shape_numel(&out_shape);
    let sa = broadcast_strides(&a.shape, &out_shape);
    let sb = broadcast_strides(&b.shape, &out_shape);
    let mut idx = vec![0usize; out_shape.len()];

    if is_int_pair(&a.data, &b.data) {
        let want_i64 = matches!((&a.data, &b.data), (TensorData::I64(_), _) | (_, TensorData::I64(_)));
        let av = a.data.to_i64_vec();
        let bv = b.data.to_i64_vec();
        let mut out = vec![0i64; n];
        for o in out.iter_mut() {
            let (mut ia, mut ib) = (0usize, 0usize);
            for d in 0..out_shape.len() {
                ia += idx[d] * sa[d];
                ib += idx[d] * sb[d];
            }
            let x = av[ia];
            let y = bv[ib];
            *o = if y == 0 {
                0
            } else if fmod != 0 {
                x.wrapping_rem(y)
            } else {
                let r = x.wrapping_rem(y);
                if r != 0 && (r < 0) != (y < 0) { r + y } else { r }
            };
            for d in (0..out_shape.len()).rev() {
                idx[d] += 1;
                if idx[d] < out_shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        return Ok(if want_i64 {
            Tensor::i64(out_shape, out)
        } else {
            Tensor::i32(out_shape, out.into_iter().map(|v| v as i32).collect())
        });
    }

    let av = a.data.floats();
    let bv = b.data.floats();
    let mut out = vec![0.0f32; n];
    for o in out.iter_mut() {
        let (mut ia, mut ib) = (0usize, 0usize);
        for d in 0..out_shape.len() {
            ia += idx[d] * sa[d];
            ib += idx[d] * sb[d];
        }
        let x = av[ia];
        let y = bv[ib];
        let r = x % y;
        *o = if fmod != 0 || r == 0.0 || (r < 0.0) == (y < 0.0) {
            r
        } else {
            r + y
        };
        for d in (0..out_shape.len()).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Ok(Tensor::f32(out_shape, out))
}

fn op_trilu(x: &Tensor, k_opt: Option<&Tensor>, upper: i64) -> Result<Tensor> {
    let rank = x.shape.len();
    if rank < 2 {
        bail!("Trilu expects rank >= 2, got {:?}", x.shape);
    }
    let k = k_opt
        .and_then(|t| t.data.to_i64_vec().first().copied())
        .unwrap_or(0);
    let h = x.shape[rank - 2];
    let w = x.shape[rank - 1];
    let batches: usize = x.shape[..rank - 2].iter().copied().product();
    let keep = |r: usize, c: usize| -> bool {
        let diff = c as i64 - r as i64;
        if upper != 0 { diff >= k } else { diff <= k }
    };
    match &x.data {
        TensorData::I64(src) => {
            let mut out = vec![0i64; src.len()];
            for b in 0..batches {
                let base = b * h * w;
                for r in 0..h {
                    for c in 0..w {
                        if keep(r, c) {
                            out[base + r * w + c] = src[base + r * w + c];
                        }
                    }
                }
            }
            Ok(Tensor::i64(x.shape.clone(), out))
        }
        TensorData::Bool(src) => {
            let mut out = vec![false; src.len()];
            for b in 0..batches {
                let base = b * h * w;
                for r in 0..h {
                    for c in 0..w {
                        if keep(r, c) {
                            out[base + r * w + c] = src[base + r * w + c];
                        }
                    }
                }
            }
            Ok(Tensor::bool_(x.shape.clone(), out))
        }
        _ => {
            let src = x.data.floats();
            let mut out = vec![0.0f32; src.len()];
            for b in 0..batches {
                let base = b * h * w;
                for r in 0..h {
                    for c in 0..w {
                        if keep(r, c) {
                            out[base + r * w + c] = src[base + r * w + c];
                        }
                    }
                }
            }
            Ok(Tensor::f32(x.shape.clone(), out))
        }
    }
}

fn op_scatter_nd(
    data: &Tensor,
    indices: &Tensor,
    updates: &Tensor,
    reduction: &str,
) -> Result<Tensor> {
    let r = data.shape.len();
    let q = indices.shape.len();
    if q == 0 {
        bail!("ScatterND indices must have rank >= 1");
    }
    let k = indices.shape[q - 1];
    if k > r {
        bail!("ScatterND index depth {k} exceeds data rank {r}");
    }
    let idx_vals = indices.data.to_i64_vec();
    let n_updates: usize = indices.shape[..q - 1].iter().copied().product();
    let slice_len: usize = data.shape[k..].iter().copied().product();
    let need_indices = n_updates
        .checked_mul(k)
        .context("ScatterND indices size overflow")?;
    if idx_vals.len() < need_indices {
        bail!(
            "ScatterND indices len {} < required {need_indices}",
            idx_vals.len()
        );
    }
    let need_updates = n_updates
        .checked_mul(slice_len)
        .context("ScatterND updates size overflow")?;
    if updates.data.len() < need_updates {
        bail!(
            "ScatterND updates len {} < required {need_updates}",
            updates.data.len()
        );
    }
    let data_strides = compute_strides(&data.shape);

    let resolve_offset = |u: usize| -> Result<usize> {
        let mut off = 0usize;
        for d in 0..k {
            let dim = data.shape[d] as i64;
            let mut ix = idx_vals[u * k + d];
            if ix < 0 {
                ix += dim;
            }
            if ix < 0 || ix >= dim {
                bail!("ScatterND index {ix} out of bounds for dim {dim} at axis {d}");
            }
            off += (ix as usize) * data_strides[d];
        }
        Ok(off)
    };

    match &data.data {
        TensorData::I64(src) => {
            let mut out = src.clone();
            let uv = updates.data.to_i64_vec();
            for u in 0..n_updates {
                let base = resolve_offset(u)?;
                let ubase = u * slice_len;
                for j in 0..slice_len {
                    let dst = &mut out[base + j];
                    let val = uv[ubase + j];
                    match reduction {
                        "add" => *dst += val,
                        "mul" => *dst *= val,
                        "max" => *dst = (*dst).max(val),
                        "min" => *dst = (*dst).min(val),
                        _ => *dst = val,
                    }
                }
            }
            Ok(Tensor::i64(data.shape.clone(), out))
        }
        TensorData::Bool(src) => {
            let mut out = src.clone();
            let uv = updates.data.to_bool_vec();
            for u in 0..n_updates {
                let base = resolve_offset(u)?;
                let ubase = u * slice_len;
                for j in 0..slice_len {
                    out[base + j] = uv[ubase + j];
                }
            }
            Ok(Tensor::bool_(data.shape.clone(), out))
        }
        _ => {
            let mut out = data.data.to_f32_vec();
            let uv = updates.data.floats();
            for u in 0..n_updates {
                let base = resolve_offset(u)?;
                let ubase = u * slice_len;
                for j in 0..slice_len {
                    let dst = &mut out[base + j];
                    let val = uv[ubase + j];
                    match reduction {
                        "add" => *dst += val,
                        "mul" => *dst *= val,
                        "max" => *dst = dst.max(val),
                        "min" => *dst = dst.min(val),
                        _ => *dst = val,
                    }
                }
            }
            Ok(Tensor::f32(data.shape.clone(), out))
        }
    }
}

fn op_argmax(x: &Tensor, attrs: &NodeAttrs, pool: &ECoreThreadPool) -> Result<Tensor> {
    let rank = x.shape.len();
    if rank == 0 {
        bail!("ArgMax requires rank >= 1");
    }
    let ax = normalize_axis(attrs.axis.unwrap_or(0), rank)?;
    let dim = x.shape[ax];
    if dim == 0 {
        bail!("ArgMax cannot reduce over zero-sized axis {ax}");
    }
    let outer: usize = x.shape[..ax].iter().copied().product();
    let inner: usize = x.shape[ax + 1..].iter().copied().product();
    let select_last = attrs.select_last_index != 0;
    let xv = x.data.floats();

    let mut out_shape = Vec::with_capacity(rank);
    for (d, &s) in x.shape.iter().enumerate() {
        if d == ax {
            if attrs.keepdims != 0 {
                out_shape.push(1);
            }
        } else {
            out_shape.push(s);
        }
    }
    let mut out = vec![0i64; outer * inner];
    // Decoder prefill returns one vocabulary row per position. Keep the
    // ordered comparison within each row (including ties and NaNs).
    pool.for_chunks_mut(&mut out, 32_768usize.div_ceil(dim), |start, part| {
        for (i, index) in part.iter_mut().enumerate() {
            let pos = start + i;
            let base = pos / inner * dim * inner + pos % inner;
            let mut best_idx = 0usize;
            let mut best_val = xv[base];
            for k in 1..dim {
                let v = xv[base + k * inner];
                if if select_last { v >= best_val } else { v > best_val } {
                    best_val = v;
                    best_idx = k;
                }
            }
            *index = best_idx as i64;
        }
    });
    Ok(Tensor::i64(out_shape, out))
}

fn op_where(cond: &Tensor, x: &Tensor, y: &Tensor, arena: &mut TensorArena) -> Result<Tensor> {
    let s0 = broadcast_shape(&cond.shape, &x.shape)?;
    let out_shape = broadcast_shape(&s0, &y.shape)?;
    let n = shape_numel(&out_shape);
    let sc = broadcast_strides(&cond.shape, &out_shape);
    let sx = broadcast_strides(&x.shape, &out_shape);
    let sy = broadcast_strides(&y.shape, &out_shape);
    let cv = cond.data.to_bool_vec();
    let mut idx = vec![0usize; out_shape.len()];

    if is_int_pair(&x.data, &y.data) {
        let xv = x.data.to_i64_vec();
        let yv = y.data.to_i64_vec();
        let mut out = vec![0i64; n];
        for o in out.iter_mut() {
            let (mut ic, mut ix, mut iy) = (0usize, 0usize, 0usize);
            for d in 0..out_shape.len() {
                ic += idx[d] * sc[d];
                ix += idx[d] * sx[d];
                iy += idx[d] * sy[d];
            }
            *o = if cv[ic] { xv[ix] } else { yv[iy] };
            for d in (0..out_shape.len()).rev() {
                idx[d] += 1;
                if idx[d] < out_shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        return Ok(Tensor::i64(out_shape, out));
    }

    let xv = x.data.floats();
    let yv = y.data.floats();
    let mut out = arena.take_f32(n);
    // A padding mask selects whole feature rows. Test the mask once per
    // row and retain the precise scalar (including the sign of zero).
    if n != 0 && (xv.len() == 1 || xv.len() == n) && (yv.len() == 1 || yv.len() == n) {
        let repeat = if cv.len() == 1 { Some(n) } else { broadcast_repeat(&cond.shape, &out_shape) };
        if repeat == Some(1) && xv.len() == 1 && yv.len() == n {
            let scalar = xv[0];
            for (dst, src) in out.chunks_exact_mut(cv.len()).zip(yv.chunks_exact(cv.len())) {
                for ((y, &v), &mask) in dst.iter_mut().zip(src).zip(&cv) {
                    *y = if mask { scalar } else { v };
                }
            }
            return Ok(Tensor::f32(out_shape, out));
        }
        if let Some(width) = repeat.filter(|&w| w > 1) {
            for (i, row) in out.chunks_exact_mut(width).enumerate() {
                let src = if cv[i % cv.len()] { &xv } else { &yv };
                if src.len() == 1 {
                    row.fill(src[0]);
                } else {
                    row.copy_from_slice(&src[i * width..(i + 1) * width]);
                }
            }
            return Ok(Tensor::f32(out_shape, out));
        }
    }
    for o in out.iter_mut() {
        let (mut ic, mut ix, mut iy) = (0usize, 0usize, 0usize);
        for d in 0..out_shape.len() {
            ic += idx[d] * sc[d];
            ix += idx[d] * sx[d];
            iy += idx[d] * sy[d];
        }
        *o = if cv[ic] { xv[ix] } else { yv[iy] };
        for d in (0..out_shape.len()).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Ok(Tensor::f32(out_shape, out))
}

fn op_range(start: &Tensor, limit: &Tensor, delta: &Tensor) -> Result<Tensor> {
    const MAX_RANGE_ELEMS: usize = 16 * 1024 * 1024;
    if matches!(start.data, TensorData::I64(_) | TensorData::I32(_)) {
        let s = start.data.to_i64_vec().first().copied().unwrap_or(0);
        let l = limit.data.to_i64_vec().first().copied().unwrap_or(0);
        let d = delta.data.to_i64_vec().first().copied().unwrap_or(1);
        if d == 0 {
            bail!("Range delta cannot be 0");
        }
        let mut out = Vec::new();
        let mut cur = s;
        if d > 0 {
            while cur < l {
                if out.len() >= MAX_RANGE_ELEMS {
                    bail!("Range output exceeds safety limit ({MAX_RANGE_ELEMS})");
                }
                out.push(cur);
                match cur.checked_add(d) {
                    Some(next) => cur = next,
                    None => break,
                }
            }
        } else {
            while cur > l {
                if out.len() >= MAX_RANGE_ELEMS {
                    bail!("Range output exceeds safety limit ({MAX_RANGE_ELEMS})");
                }
                out.push(cur);
                match cur.checked_add(d) {
                    Some(next) => cur = next,
                    None => break,
                }
            }
        }
        let len = out.len();
        Ok(Tensor::i64(vec![len], out))
    } else {
        let s = start.data.floats().first().copied().unwrap_or(0.0);
        let l = limit.data.floats().first().copied().unwrap_or(0.0);
        let d = delta.data.floats().first().copied().unwrap_or(1.0);
        if !s.is_finite() || !l.is_finite() || !d.is_finite() || d == 0.0 {
            bail!("Range requires finite start/limit/delta with delta != 0 (got s={s}, l={l}, d={d})");
        }
        let steps = (l - s) / d;
        if !steps.is_finite() {
            bail!("Range float step count overflow (s={s}, l={l}, d={d})");
        }
        let ceil_steps = steps.ceil().max(0.0);
        if ceil_steps > MAX_RANGE_ELEMS as f32 {
            bail!("Range float output exceeds safety limit ({ceil_steps} > {MAX_RANGE_ELEMS})");
        }
        let n = ceil_steps as usize;
        let out: Vec<f32> = (0..n).map(|i| s + (i as f32) * d).collect();
        Ok(Tensor::f32(vec![n], out))
    }
}

fn resolve_reshape(src_shape: &[usize], spec: &[i64], allowzero: bool) -> Result<Vec<usize>> {
    let total = checked_shape_numel(src_shape)?;
    let mut out = Vec::with_capacity(spec.len());
    let mut neg_idx: Option<usize> = None;
    let mut known_prod = 1usize;
    for (i, &d) in spec.iter().enumerate() {
        if d == -1 {
            if neg_idx.is_some() {
                bail!("multiple -1 in Reshape spec {spec:?}");
            }
            neg_idx = Some(i);
            out.push(1);
        } else if d == 0 && !allowzero {
            let copied = *src_shape
                .get(i)
                .ok_or_else(|| anyhow!("Reshape 0 out of range for {src_shape:?}"))?;
            out.push(copied);
            known_prod = known_prod
                .checked_mul(copied)
                .context("Reshape known dim product overflow")?;
        } else if d >= 0 {
            let v = usize::try_from(d).context("Reshape dim overflow")?;
            out.push(v);
            known_prod = known_prod
                .checked_mul(v)
                .context("Reshape known dim product overflow")?;
        } else {
            bail!("invalid Reshape dim {d}");
        }
    }
    if let Some(idx) = neg_idx {
        if known_prod == 0 {
            bail!(
                "Reshape cannot infer -1 dimension when known product is 0 (src={src_shape:?}, spec={spec:?})"
            );
        }
        if total % known_prod != 0 {
            bail!(
                "Reshape incompatible size: {total} elements not divisible by {known_prod} (src={src_shape:?}, spec={spec:?})"
            );
        }
        out[idx] = total / known_prod;
    }
    let new_total = checked_shape_numel(&out)?;
    if new_total != total {
        bail!(
            "Reshape element count mismatch: src={src_shape:?} ({total}) vs dst={out:?} ({new_total})"
        );
    }
    Ok(out)
}

struct TransposePlan<'a> {
    out_shape: &'a [usize],
    p_strides: &'a [usize],
    perm: &'a [usize],
}

fn transpose_slice_into<T: Copy + Default + Send + Sync>(
    src: &[T],
    out: &mut [T],
    plan: &TransposePlan<'_>,
    pool: &ECoreThreadPool,
) {
    let out_shape = plan.out_shape;
    let p_strides = plan.p_strides;
    let perm = plan.perm;
    let rank = out_shape.len();
    let n = out.len();
    if n == 0 {
        return;
    }
    // Find contiguous trailing identity suffix (e.g. [1, 400, 6, 64] -> [1, 6, 400, 64] has block=64).
    let mut split = rank;
    while split > 0 && perm[split - 1] == split - 1 {
        split -= 1;
    }
    if split == 0 {
        out.copy_from_slice(src);
        return;
    }
    // Score matrices and FSMN activations swap the innermost axes.
    // Walk tiles in source order instead of dividing by every stride
    // for every element. Each job owns complete destination rows.
    if rank >= 2 && perm[rank - 2] == rank - 1 && perm[rank - 1] == rank - 2
        && perm[..rank - 2].iter().enumerate().all(|(i, &d)| i == d)
    {
        let rows = out_shape[rank - 2];
        let cols = out_shape[rank - 1];
        let run = |start: usize, dst: &mut [T]| {
            for (tile, part) in dst.chunks_mut(16 * cols).enumerate() {
                let mut first = start / cols + tile * 16;
                let mut tail = part;
                while !tail.is_empty() {
                    let count = (tail.len() / cols).min(rows - first % rows);
                    let (block, rest) = tail.split_at_mut(count * cols);
                    let base = first / rows * rows * cols + first % rows;
                    for j in 0..cols {
                        let offset = base + j * rows;
                        for i in 0..count {
                            block[i * cols + j] = src[offset + i];
                        }
                    }
                    first += count;
                    tail = rest;
                }
            }
        };
        if n >= 32_768 {
            pool.for_chunks_mut(out, 16 * cols, run);
        } else {
            run(0, out);
        }
        return;
    }
    let block: usize = out_shape[split..].iter().copied().product();
    let outer: usize = out_shape[..split].iter().copied().product();
    let out_outer_strides = compute_strides(&out_shape[..split]);
    let ptr = out.as_mut_ptr() as usize;
    let run = |o0: usize, o1: usize| {
        for o in o0..o1 {
            let mut rem = o;
            let mut src_off = 0usize;
            for d in 0..split {
                let c = rem / out_outer_strides[d];
                rem %= out_outer_strides[d];
                src_off += c * p_strides[d];
            }
            let dst = unsafe {
                std::slice::from_raw_parts_mut((ptr as *mut T).add(o * block), block)
            };
            if block == 1 {
                dst[0] = src[src_off];
            } else {
                dst.copy_from_slice(&src[src_off..src_off + block]);
            }
        }
    };
    if n >= 32_768 && outer >= 32 && pool.worker_count() > 1 {
        pool.parallel_for(outer, (outer / pool.worker_count()).max(1), run);
    } else {
        run(0, outer);
    }
}

fn op_transpose(
    x: &Tensor,
    perm: &[usize],
    pool: &ECoreThreadPool,
    arena: &mut TensorArena,
) -> Result<Tensor> {
    let rank = x.shape.len();
    if perm.len() != rank {
        bail!("Transpose perm {perm:?} len != rank {rank}");
    }
    let mut seen = vec![false; rank];
    for &p in perm {
        if p >= rank || seen[p] {
            bail!("invalid Transpose perm {perm:?} for rank {rank}");
        }
        seen[p] = true;
    }
    let out_shape: Vec<usize> = perm.iter().map(|&p| x.shape[p]).collect();
    // Moving singleton axes leaves the physical order intact.
    if matches!(x.data, TensorData::F32(_))
        && perm.iter().copied().filter(|&axis| x.shape[axis] > 1).is_sorted()
    {
        return Ok(Tensor { shape: out_shape, data: x.data.clone() });
    }
    if let (TensorData::F32(v), [0, 1, 3, 2]) = (&x.data, perm) {
        if let Some(r) = &v.repeat {
            if x.shape[1] % r.copies == 0 && x.shape[2] * x.shape[3] == r.size {
                let mut shape = x.shape.clone();
                shape[1] /= r.copies;
                let physical = FloatView { repeat: None, ..v.clone() };
                let compact = Tensor { shape, data: TensorData::F32(physical) };
                let transposed = op_transpose(&compact, perm, pool, arena)?;
                let TensorData::F32(t) = transposed.data else { unreachable!() };
                return Ok(Tensor { shape: out_shape, data: TensorData::F32(t.repeated(r.size, r.copies)) });
            }
        }
    }
    let n = shape_numel(&out_shape);
    let in_strides = compute_strides(&x.shape);
    let p_strides: Vec<usize> = perm.iter().map(|&p| in_strides[p]).collect();
    let plan = TransposePlan {
        out_shape: &out_shape,
        p_strides: &p_strides,
        perm,
    };

    let data = match &x.data {
        TensorData::F32(v) => {
            let mut out = arena.take_f32(n);
            #[cfg(target_arch = "x86_64")]
            if n > 0 && is_x86_feature_detected!("avx2") {
                // Consecutive axes can form either side of a matrix
                // transpose, including [B,T,H,D] -> [B,H,D,T].
                if let Some(start) = perm.iter().enumerate().position(|(i, &axis)| i != axis) {
                    let pivot = perm[start];
                    if perm[start..].iter().copied().eq((pivot..rank).chain(start..pivot)) {
                        let rows = shape_numel(&x.shape[pivot..]);
                        let cols = shape_numel(&x.shape[start..pivot]);
                        if rows >= 8 && cols >= 8 {
                            crate::cpu_simd::transpose::matrices(v, &mut out, rows, cols, pool);
                            return Ok(Tensor::f32(out_shape, out));
                        }
                    }
                }
            }
            transpose_slice_into(v, &mut out, &plan, pool);
            TensorData::packed_f32(out)
        }
        TensorData::I64(v) => {
            let mut out = vec![0i64; n];
            transpose_slice_into(v, &mut out, &plan, pool);
            TensorData::I64(out)
        }
        TensorData::I32(v) => {
            let mut out = arena.take_i32(n);
            transpose_slice_into(v, &mut out, &plan, pool);
            TensorData::I32(out)
        }
        TensorData::I8(v) => {
            let mut out = vec![0i8; n];
            transpose_slice_into(v, &mut out, &plan, pool);
            TensorData::I8(out)
        }
        TensorData::U8(v) => {
            let mut out = arena.take_u8(n);
            transpose_slice_into(v, &mut out, &plan, pool);
            TensorData::U8(out)
        }
        TensorData::Bool(v) => {
            let mut out = vec![false; n];
            transpose_slice_into(v, &mut out, &plan, pool);
            TensorData::Bool(out)
        }
    };
    Ok(Tensor {
        shape: out_shape,
        data,
    })
}

fn op_concat(inputs: &[&Tensor], raw_axis: i64, arena: &mut TensorArena) -> Result<Tensor> {
    if inputs.is_empty() {
        bail!("Concat requires >= 1 input");
    }
    let rank = inputs[0].shape.len();
    let axis = normalize_axis(raw_axis, rank)?;
    let mut out_shape = inputs[0].shape.clone();
    out_shape[axis] = inputs.iter().map(|t| t.shape[axis]).sum();
    let outer: usize = out_shape[..axis].iter().copied().product();
    let inner: usize = out_shape[axis + 1..].iter().copied().product();

    let first_dt = inputs[0].data.dtype_id();
    if inputs.iter().all(|t| t.data.dtype_id() == first_dt) {
        match first_dt {
            ONNX_INT64 => {
                let mut out = Vec::with_capacity(shape_numel(&out_shape));
                for o in 0..outer {
                    for t in inputs {
                        let chunk = t.shape[axis] * inner;
                        if let TensorData::I64(v) = &t.data {
                            out.extend_from_slice(&v[o * chunk..(o + 1) * chunk]);
                        }
                    }
                }
                return Ok(Tensor::i64(out_shape, out));
            }
            ONNX_INT32 => {
                let mut out = Vec::with_capacity(shape_numel(&out_shape));
                for o in 0..outer {
                    for t in inputs {
                        let chunk = t.shape[axis] * inner;
                        if let TensorData::I32(v) = &t.data {
                            out.extend_from_slice(&v[o * chunk..(o + 1) * chunk]);
                        }
                    }
                }
                return Ok(Tensor::i32(out_shape, out));
            }
            ONNX_FLOAT => {
                let len = checked_shape_numel(&out_shape)?;
                if axis == 0 && rank >= 3 && inputs[0].shape[0] == 1 {
                    if let Some(view) = FloatView::stack(inputs, inner) {
                        return Ok(Tensor { shape: out_shape, data: TensorData::F32(view) });
                    }
                }
                let mut out = arena.take_f32(len);
                let mut write = 0;
                for o in 0..outer {
                    for t in inputs {
                        let chunk = t.shape[axis] * inner;
                        if let TensorData::F32(v) = &t.data {
                            out[write..write + chunk].copy_from_slice(&v[o * chunk..(o + 1) * chunk]);
                            write += chunk;
                        }
                    }
                }
                return Ok(Tensor::f32(out_shape, out));
            }
            _ => {}
        }
    }

    let mut out = Vec::with_capacity(shape_numel(&out_shape));
    let convs: Vec<_> = inputs.iter().map(|t| t.data.floats()).collect();
    for o in 0..outer {
        for (t, v) in inputs.iter().zip(convs.iter()) {
            let chunk = t.shape[axis] * inner;
            out.extend_from_slice(&v[o * chunk..(o + 1) * chunk]);
        }
    }
    Ok(Tensor::f32(out_shape, out))
}

fn op_split(x: &Tensor, axis: usize, splits: &[usize], arena: &mut TensorArena) -> Result<Vec<Tensor>> {
    let outer: usize = x.shape[..axis].iter().copied().product();
    let inner: usize = x.shape[axis + 1..].iter().copied().product();
    let ax_total = x.shape[axis];
    if let TensorData::F32(v) = &x.data {
        let mut offset = 0;
        let stride = ax_total * inner;
        return Ok(splits.iter().map(|&sp| {
            let mut shape = x.shape.clone();
            shape[axis] = sp;
            let width = sp * inner;
            let view = if outer == 1 {
                v.slice(offset, width)
            } else {
                let mut dst = arena.take_f32(outer * width);
                if width > 0 {
                    for (row, src) in dst.chunks_exact_mut(width).zip(v.chunks_exact(stride)) {
                        row.copy_from_slice(&src[offset..offset + width]);
                    }
                }
                FloatView::new(Arc::new(dst))
            };
            offset += width;
            Tensor { shape, data: TensorData::F32(view) }
        }).collect());
    }
    macro_rules! do_split {
        ($vec:expr, $wrap:expr) => {{
            let mut results = Vec::with_capacity(splits.len());
            let mut off = 0usize;
            for &sp in splits {
                let mut s = x.shape.clone();
                s[axis] = sp;
                let mut out = Vec::with_capacity(outer * sp * inner);
                for o in 0..outer {
                    let base = (o * ax_total + off) * inner;
                    out.extend_from_slice(&$vec[base..base + sp * inner]);
                }
                off += sp;
                results.push(Tensor {
                    shape: s,
                    data: $wrap(out),
                });
            }
            results
        }};
    }
    let res = match &x.data {
        TensorData::F32(_) => unreachable!(),
        TensorData::I64(v) => do_split!(v, TensorData::I64),
        TensorData::I32(v) => do_split!(v, TensorData::I32),
        TensorData::I8(v) => do_split!(v, TensorData::I8),
        TensorData::U8(v) => do_split!(v, TensorData::U8),
        TensorData::Bool(v) => do_split!(v, TensorData::Bool),
    };
    Ok(res)
}

fn op_slice(
    x: &Tensor,
    starts: &[i64],
    ends: &[i64],
    axes_opt: Option<&[i64]>,
    steps_opt: Option<&[i64]>,
) -> Result<Tensor> {
    let rank = x.shape.len();
    let mut s_arr = vec![0i64; rank];
    let mut e_arr: Vec<i64> = x.shape.iter().map(|&d| d as i64).collect();
    let mut step_arr = vec![1i64; rank];

    for i in 0..starts.len() {
        let ax = match axes_opt {
            Some(ax_list) => normalize_axis(ax_list[i], rank)?,
            None => i,
        };
        let dim = x.shape[ax] as i64;
        let step = steps_opt.and_then(|st| st.get(i).copied()).unwrap_or(1);
        if step == 0 {
            bail!("Slice step cannot be 0");
        }
        let mut st = starts[i];
        let mut en = ends[i];
        if st < 0 {
            st += dim;
        }
        if en < 0 {
            en += dim;
        }
        if step > 0 {
            st = st.clamp(0, dim);
            en = en.clamp(0, dim);
        } else {
            st = st.clamp(-1, dim - 1);
            en = en.clamp(-1, dim - 1);
        }
        s_arr[ax] = st;
        e_arr[ax] = en;
        step_arr[ax] = step;
    }

    let mut out_shape = Vec::with_capacity(rank);
    for d in 0..rank {
        let st = s_arr[d];
        let en = e_arr[d];
        let sp = step_arr[d];
        let len = if sp > 0 {
            if en <= st { 0 } else { ((en - st + sp - 1) / sp) as usize }
        } else if st <= en {
            0
        } else {
            ((st - en - sp - 1) / (-sp)) as usize
        };
        out_shape.push(len);
    }

    let n = shape_numel(&out_shape);
    let in_strides = compute_strides(&x.shape);

    if step_arr.iter().all(|&step| step == 1) && out_shape == x.shape {
        return Ok(x.clone());
    }
    // Include the last partially selected axis when its step is one.
    // Even a strided outer slice can copy complete contiguous rows.
    let mut split = rank;
    while split > 0 && step_arr[split - 1] == 1 {
        split -= 1;
        if out_shape[split] != x.shape[split] { break; }
    }
    let block = shape_numel(&out_shape[split..]);
    let base: usize = (split..rank).map(|d| s_arr[d] as usize * in_strides[d]).sum();
    if let TensorData::F32(v) = &x.data {
        if block == n && n > 0 {
            let offset = base + (0..split).map(|d| s_arr[d] as usize * in_strides[d]).sum::<usize>();
            return Ok(Tensor { shape: out_shape, data: TensorData::F32(v.slice(offset, n)) });
        }
    }
    macro_rules! do_slice {
        ($vec:expr, $zero:expr, $wrap:expr) => {{
            let mut out = Vec::with_capacity(n);
            if n > 0 {
                let mut idx = vec![0usize; split];
                for _ in 0..n / block {
                    let mut src = base;
                    for d in 0..split {
                        let coord = s_arr[d] + (idx[d] as i64) * step_arr[d];
                        src += (coord as usize) * in_strides[d];
                    }
                    out.extend_from_slice(&$vec[src..src + block]);
                    for d in (0..split).rev() {
                        idx[d] += 1;
                        if idx[d] < out_shape[d] { break; }
                        idx[d] = 0;
                    }
                }
            }
            $wrap(out)
        }};
    }

    let data = match &x.data {
        TensorData::F32(v) => do_slice!(v, 0.0f32, TensorData::packed_f32),
        TensorData::I64(v) => do_slice!(v, 0i64, TensorData::I64),
        TensorData::I32(v) => do_slice!(v, 0i32, TensorData::I32),
        TensorData::I8(v) => do_slice!(v, 0i8, TensorData::I8),
        TensorData::U8(v) => do_slice!(v, 0u8, TensorData::U8),
        TensorData::Bool(v) => do_slice!(v, false, TensorData::Bool),
    };
    Ok(Tensor {
        shape: out_shape,
        data,
    })
}

fn op_gather(data: &Tensor, indices: &Tensor, axis: usize) -> Result<Tensor> {
    let idx_vals = indices.data.to_i64_vec();
    let ax_dim = data.shape[axis];
    let outer: usize = data.shape[..axis].iter().copied().product();
    let inner: usize = data.shape[axis + 1..].iter().copied().product();
    let mut out_shape = Vec::with_capacity(data.shape.len() + indices.shape.len() - 1);
    out_shape.extend_from_slice(&data.shape[..axis]);
    out_shape.extend_from_slice(&indices.shape);
    out_shape.extend_from_slice(&data.shape[axis + 1..]);

    if ax_dim == 0 && !idx_vals.is_empty() {
        bail!("Gather cannot index non-empty indices into empty axis (dim=0)");
    }
    let ax_i64 = ax_dim as i64;
    let mut norm_idx = Vec::with_capacity(idx_vals.len());
    for &raw_i in &idx_vals {
        if raw_i < -ax_i64 || raw_i >= ax_i64 {
            bail!(
                "Gather index {raw_i} out of bounds for axis {axis} with size {ax_dim}"
            );
        }
        let i = if raw_i < 0 { raw_i + ax_i64 } else { raw_i };
        norm_idx.push(i as usize);
    }

    if let TensorData::F32(v) = &data.data {
        if outer == 1 && norm_idx.len() == 1 {
            return Ok(Tensor {
                shape: out_shape,
                data: TensorData::F32(v.slice(norm_idx[0] * inner, inner)),
            });
        }
    }
    macro_rules! do_gather {
        ($vec:expr, $wrap:expr) => {{
            let mut out = Vec::with_capacity(outer * norm_idx.len() * inner);
            for o in 0..outer {
                let obase = o * ax_dim * inner;
                for &ii in &norm_idx {
                    let src = obase + ii * inner;
                    out.extend_from_slice(&$vec[src..src + inner]);
                }
            }
            $wrap(out)
        }};
    }

    let dt = match &data.data {
        TensorData::F32(v) => do_gather!(v, TensorData::packed_f32),
        TensorData::I64(v) => do_gather!(v, TensorData::I64),
        TensorData::I32(v) => do_gather!(v, TensorData::I32),
        TensorData::I8(v) => do_gather!(v, TensorData::I8),
        TensorData::U8(v) => do_gather!(v, TensorData::U8),
        TensorData::Bool(v) => do_gather!(v, TensorData::Bool),
    };
    Ok(Tensor {
        shape: out_shape,
        data: dt,
    })
}

fn op_pad(x: &Tensor, pads: &[i64], cval: f32, mode: &str) -> Result<Tensor> {
    let rank = x.shape.len();
    if pads.len() != rank * 2 {
        bail!("Pad pads len {} != 2 * rank {}", pads.len(), rank * 2);
    }
    let out_shape: Vec<usize> = (0..rank)
        .map(|d| (x.shape[d] as i64 + pads[d] + pads[rank + d]).max(0) as usize)
        .collect();
    let n = shape_numel(&out_shape);
    let xv = x.data.floats();
    let in_strides = compute_strides(&x.shape);
    let mut out = vec![cval; n];
    if n == 0 {
        return Ok(Tensor::f32(out_shape, out));
    }
    if mode != "reflect" && mode != "edge" {
        let mut changed = (0..rank).filter(|&d| pads[d] != 0 || pads[d + rank] != 0);
        let Some(axis) = changed.next() else {
            return Ok(Tensor::f32(out_shape, xv.into_owned()));
        };
        if changed.next().is_none() && x.shape[axis] != 0 {
            let inner = in_strides[axis];
            let src_len = inner * x.shape[axis];
            let dst_len = inner * out_shape[axis];
            let src_start = (pads[axis].saturating_neg().max(0) as usize).min(x.shape[axis]) * inner;
            let dst_start = (pads[axis].max(0) as usize).min(out_shape[axis]) * inner;
            let count = (src_len - src_start).min(dst_len - dst_start);
            for (src, dst) in xv.chunks_exact(src_len).zip(out.chunks_exact_mut(dst_len)) {
                dst[dst_start..dst_start + count].copy_from_slice(&src[src_start..src_start + count]);
            }
            return Ok(Tensor::f32(out_shape, out));
        }
    }
    let mut idx = vec![0usize; rank];
    for o in out.iter_mut() {
        let mut inside = true;
        let mut src_off = 0usize;
        for d in 0..rank {
            let dim = x.shape[d] as i64;
            let mut c = idx[d] as i64 - pads[d];
            if c < 0 || c >= dim {
                match mode {
                    "reflect" => {
                        if dim <= 1 {
                            c = 0;
                        } else {
                            let period = 2 * (dim - 1);
                            let mut r = c.rem_euclid(period);
                            if r >= dim {
                                r = period - r;
                            }
                            c = r;
                        }
                    }
                    "edge" => {
                        c = c.clamp(0, dim - 1);
                    }
                    _ => {
                        inside = false;
                        break;
                    }
                }
            }
            src_off += (c as usize) * in_strides[d];
        }
        if inside {
            *o = xv[src_off];
        }
        for d in (0..rank).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Ok(Tensor::f32(out_shape, out))
}

fn op_expand(x: &Tensor, out_shape: &[usize]) -> Result<Tensor> {
    let n = checked_shape_numel(out_shape)?;
    if n == 0 {
        let data = match &x.data {
            TensorData::F32(_) => TensorData::packed_f32(Vec::new()),
            TensorData::I64(_) => TensorData::I64(Vec::new()),
            TensorData::I32(_) => TensorData::I32(Vec::new()),
            TensorData::I8(_) => TensorData::I8(Vec::new()),
            TensorData::U8(_) => TensorData::U8(Vec::new()),
            TensorData::Bool(_) => TensorData::Bool(Vec::new()),
        };
        return Ok(Tensor {
            shape: out_shape.to_vec(),
            data,
        });
    }
    if n == x.data.len() {
        return Ok(Tensor { shape: out_shape.to_vec(), data: x.data.clone() });
    }
    if let (TensorData::F32(v), [batch, heads, 1, time, width], [b, h, copies, t, w]) =
        (&x.data, x.shape.as_slice(), out_shape)
    {
        if v.repeat.is_none() && (batch, heads, time, width) == (b, h, t, w) && *copies > 1 {
            return Ok(Tensor {
                shape: out_shape.to_vec(),
                data: TensorData::F32(v.repeated(time * width, *copies)),
            });
        }
    }
    let strides = broadcast_strides(&x.shape, out_shape);
    let mut split = out_shape.len();
    let mut block = 1;
    let repeat = strides.iter().zip(out_shape).rev()
        .find(|(_, &d)| d > 1).is_some_and(|(&s, _)| s == 0);
    while split > 0 {
        let d = split - 1;
        if out_shape[d] != 1 && strides[d] != if repeat { 0 } else { block } { break; }
        block *= out_shape[d];
        split = d;
    }
    macro_rules! do_expand {
        ($vec:expr, $zero:expr, $wrap:expr) => {{
            let mut out = Vec::with_capacity(n);
            let mut idx = vec![0usize; split];
            for _ in 0..n / block {
                let mut src = 0usize;
                for d in 0..split {
                    src += idx[d] * strides[d];
                }
                if repeat {
                    out.resize(out.len() + block, $vec[src]);
                } else {
                    out.extend_from_slice(&$vec[src..src + block]);
                }
                for d in (0..split).rev() {
                    idx[d] += 1;
                    if idx[d] < out_shape[d] { break; }
                    idx[d] = 0;
                }
            }
            $wrap(out)
        }};
    }
    let data = match &x.data {
        TensorData::F32(v) => do_expand!(v, 0.0f32, TensorData::packed_f32),
        TensorData::I64(v) => do_expand!(v, 0i64, TensorData::I64),
        TensorData::I32(v) => do_expand!(v, 0i32, TensorData::I32),
        TensorData::I8(v) => do_expand!(v, 0i8, TensorData::I8),
        TensorData::U8(v) => do_expand!(v, 0u8, TensorData::U8),
        TensorData::Bool(v) => do_expand!(v, false, TensorData::Bool),
    };
    Ok(Tensor {
        shape: out_shape.to_vec(),
        data,
    })
}

fn op_tile(x: &Tensor, reps: &[usize]) -> Result<Tensor> {
    let rank = x.shape.len();
    if reps.len() != rank {
        bail!("Tile reps len != rank");
    }
    let out_shape: Vec<usize> = (0..rank).map(|d| x.shape[d] * reps[d]).collect();
    let n = shape_numel(&out_shape);
    let in_strides = compute_strides(&x.shape);
    let xv = x.data.floats();
    let mut out = vec![0.0f32; n];
    if n == 0 {
        return Ok(Tensor::f32(out_shape, out));
    }
    let mut idx = vec![0usize; rank];
    for o in out.iter_mut() {
        let mut src = 0usize;
        for d in 0..rank {
            src += (idx[d] % x.shape[d]) * in_strides[d];
        }
        *o = xv[src];
        for d in (0..rank).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Ok(Tensor::f32(out_shape, out))
}

fn op_resize(
    x: &Tensor,
    scales: Option<&[f32]>,
    sizes: Option<&[i64]>,
    mode: &str,
    coord_mode: &str,
    nearest_mode: &str,
) -> Result<Tensor> {
    if x.shape.len() != 4 {
        bail!("Resize expects 4D NCHW tensor, got {:?}", x.shape);
    }
    if mode != "nearest" && mode != "linear" {
        bail!("Resize unsupported mode '{mode}'");
    }
    if !matches!(
        coord_mode,
        "half_pixel" | "asymmetric" | "align_corners" | "pytorch_half_pixel"
    ) {
        bail!("Resize unsupported coordinate_transformation_mode '{coord_mode}'");
    }
    if mode == "nearest"
        && !matches!(
            nearest_mode,
            "floor" | "ceil" | "round_prefer_ceil" | "round_prefer_floor"
        )
    {
        bail!("Resize unsupported nearest_mode '{nearest_mode}'");
    }

    let (n, c, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (oh, ow, scale_h, scale_w) = if let Some(sz) = sizes {
        if sz.len() != 4 || sz[2] < 0 || sz[3] < 0 {
            bail!("Resize invalid sizes {sz:?}");
        }
        let oh = sz[2] as usize;
        let ow = sz[3] as usize;
        let sh = if ih == 0 { 1.0 } else { oh as f32 / ih as f32 };
        let sw = if iw == 0 { 1.0 } else { ow as f32 / iw as f32 };
        (oh, ow, sh, sw)
    } else if let Some(sc) = scales {
        if sc.len() != 4 || !sc[2].is_finite() || !sc[3].is_finite() || sc[2] <= 0.0 || sc[3] <= 0.0
        {
            bail!("Resize invalid scales {sc:?}");
        }
        let oh = ((ih as f32) * sc[2]).floor() as usize;
        let ow = ((iw as f32) * sc[3]).floor() as usize;
        (oh, ow, sc[2], sc[3])
    } else {
        (ih, iw, 1.0f32, 1.0f32)
    };
    if oh == 0 || ow == 0 || ih == 0 || iw == 0 || n == 0 || c == 0 {
        return Ok(Tensor::f32(vec![n, c, oh, ow], Vec::new()));
    }
    let xv = x.data.floats();
    let mut out = vec![0.0f32; n * c * oh * ow];
    let map_coord = |dst: usize, in_len: usize, out_len: usize, scale: f32| -> f32 {
        match coord_mode {
            "align_corners" => {
                if out_len <= 1 {
                    0.0
                } else {
                    (dst as f32) * ((in_len - 1) as f32) / ((out_len - 1) as f32)
                }
            }
            "half_pixel" => ((dst as f32 + 0.5) / scale) - 0.5,
            "pytorch_half_pixel" => {
                if out_len <= 1 {
                    0.0
                } else {
                    ((dst as f32 + 0.5) / scale) - 0.5
                }
            }
            _ => (dst as f32) / scale, // "asymmetric"
        }
    };
    let is_linear = mode == "linear";
    for bi in 0..n {
        for ci in 0..c {
            let src_plane = &xv[(bi * c + ci) * ih * iw..(bi * c + ci + 1) * ih * iw];
            let dst_plane = &mut out[(bi * c + ci) * oh * ow..(bi * c + ci + 1) * oh * ow];
            for y in 0..oh {
                let sy = map_coord(y, ih, oh, scale_h);
                for xx in 0..ow {
                    let sx = map_coord(xx, iw, ow, scale_w);
                    if is_linear {
                        let sy_c = sy.clamp(0.0, (ih - 1) as f32);
                        let sx_c = sx.clamp(0.0, (iw - 1) as f32);
                        let y0 = sy_c.floor() as usize;
                        let x0 = sx_c.floor() as usize;
                        let y1 = (y0 + 1).min(ih - 1);
                        let x1 = (x0 + 1).min(iw - 1);
                        let wy = sy_c - y0 as f32;
                        let wx = sx_c - x0 as f32;
                        let top = src_plane[y0 * iw + x0] * (1.0 - wx) + src_plane[y0 * iw + x1] * wx;
                        let bot = src_plane[y1 * iw + x0] * (1.0 - wx) + src_plane[y1 * iw + x1] * wx;
                        dst_plane[y * ow + xx] = top * (1.0 - wy) + bot * wy;
                    } else {
                        let pick = |v: f32, lim: usize| -> usize {
                            let idx = match nearest_mode {
                                "ceil" => v.ceil(),
                                "round_prefer_ceil" => (v + 0.5).floor(),
                                "round_prefer_floor" => (v - 0.5).ceil(),
                                _ => v.floor(),
                            };
                            idx.clamp(0.0, lim.saturating_sub(1) as f32) as usize
                        };
                        dst_plane[y * ow + xx] = src_plane[pick(sy, ih) * iw + pick(sx, iw)];
                    }
                }
            }
        }
    }
    Ok(Tensor::f32(vec![n, c, oh, ow], out))
}

// -- Linear and quantized matrix multiplication --

fn op_matmul(a: &Tensor, b: &Tensor, pool: &ECoreThreadPool, arena: &mut TensorArena) -> Result<Tensor> {
    let a_rank = a.shape.len();
    let b_rank = b.shape.len();
    if a_rank == 0 || b_rank == 0 {
        bail!("MatMul requires rank >= 1 tensors, got {:?} and {:?}", a.shape, b.shape);
    }
    let av = a.data.floats();
    let a_1d = a_rank == 1;
    let b_1d = b_rank == 1;
    let a_s = if a_1d { vec![1, a.shape[0]] } else { a.shape.clone() };
    let b_s = if b_1d { vec![b.shape[0], 1] } else { b.shape.clone() };
    let (m, k) = (a_s[a_s.len() - 2], a_s[a_s.len() - 1]);
    let (k_b, n) = (b_s[b_s.len() - 2], b_s[b_s.len() - 1]);
    if k != k_b {
        bail!(
            "MatMul contraction dimension mismatch: A={:?} vs B={:?}",
            a.shape,
            b.shape
        );
    }
    let a_batch = &a_s[..a_s.len() - 2];
    let b_batch = &b_s[..b_s.len() - 2];
    let batch_shape = broadcast_shape(a_batch, b_batch)?;
    let n_batch = checked_shape_numel(&batch_shape)?;
    let sa = broadcast_strides(a_batch, &batch_shape);
    let sb = broadcast_strides(b_batch, &batch_shape);
    let mk = m.checked_mul(k).context("MatMul mk overflow")?;
    let kn = k.checked_mul(n).context("MatMul kn overflow")?;
    let mn = m.checked_mul(n).context("MatMul mn overflow")?;

    let (bv, copies) = match &b.data {
        TensorData::F32(v) if v.repeat.as_ref().is_some_and(|r| r.size == kn) => {
            (std::borrow::Cow::Borrowed(v.physical()), v.repeat.as_ref().unwrap().copies)
        }
        _ => (b.data.floats(), 1),
    };
    let mut out = arena.take_f32(n_batch.checked_mul(mn).context("MatMul out overflow")?);
    if n_batch == 1 {
        gemm_f32_f32_par(&av, &bv, &mut out, m, k, n, false, false, 1.0, Some(pool));
    } else if !out.is_empty() {
        // Submit all attention heads together. Splitting on row boundaries
        // keeps each GEMM independent and avoids nested dispatch per head.
        let splits = pool.worker_count().div_ceil(n_batch);
        let rows = m.div_ceil(splits).next_multiple_of(12).min(m);
        let jobs_per_head = m.div_ceil(rows);
        let jobs = n_batch * jobs_per_head;
        let ptr = out.as_mut_ptr() as usize;
        let work = |start: usize, end: usize| {
            for task in start..end {
                let bi = task / jobs_per_head;
                let first = task % jobs_per_head * rows;
                let count = rows.min(m - first);
                let mut rem = bi;
                let mut oa = 0;
                let mut ob = 0;
                for d in (0..batch_shape.len()).rev() {
                    let idx = rem % batch_shape[d];
                    rem /= batch_shape[d];
                    oa += idx * sa[d];
                    ob += idx * sb[d];
                }
                let ai = oa * mk + first * k;
                let bj = (ob / copies) * kn;
                // SAFETY: disjoint head/row ranges, bounded by the checked output length.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((ptr as *mut f32).add(bi * mn + first * n), count * n)
                };
                gemm_f32_f32_par(&av[ai..ai + count * k], &bv[bj..bj + kn], dst,
                    count, k, n, false, false, 1.0, None);
            }
        };
        if out.len().saturating_mul(k) >= 65_536 {
            pool.parallel_for(jobs, 1, work);
        } else {
            work(0, jobs);
        }
    }
    let mut out_shape = batch_shape;
    if !a_1d {
        out_shape.push(m);
    }
    if !b_1d {
        out_shape.push(n);
    }
    Ok(Tensor::f32(out_shape, out))
}

fn op_gemm(
    a: &Tensor,
    b: &Tensor,
    c_opt: Option<&Tensor>,
    attrs: &NodeAttrs,
    pool: &ECoreThreadPool,
) -> Result<Tensor> {
    if a.shape.len() != 2 || b.shape.len() != 2 {
        bail!("Gemm requires 2D A and B, got {:?} and {:?}", a.shape, b.shape);
    }
    let m = if attrs.trans_a { a.shape[1] } else { a.shape[0] };
    let k_a = if attrs.trans_a { a.shape[0] } else { a.shape[1] };
    let k_b = if attrs.trans_b { b.shape[1] } else { b.shape[0] };
    let n = if attrs.trans_b { b.shape[0] } else { b.shape[1] };
    if k_a != k_b {
        bail!(
            "Gemm contraction dimension mismatch: op(A)=[{m},{k_a}] vs op(B)=[{k_b},{n}]"
        );
    }
    let k = k_a;
    let av = a.data.floats();
    let bv = b.data.floats();
    let mut out = vec![0.0f32; m.checked_mul(n).context("Gemm out overflow")?];
    gemm_f32_f32_par(
        &av,
        &bv,
        &mut out,
        m,
        k,
        n,
        attrs.trans_a,
        attrs.trans_b,
        attrs.alpha,
        Some(pool),
    );
    if let Some(c) = c_opt {
        if c.shape.len() > 2 {
            bail!("Gemm bias C must have rank <= 2, got {:?}", c.shape);
        }
        let target = [m, n];
        let bshape = broadcast_shape(&target, &c.shape)?;
        if bshape != target {
            bail!(
                "Gemm bias C shape {:?} is not unidirectionally broadcastable to [{m}, {n}]",
                c.shape
            );
        }
        let cv = c.data.floats();
        let beta = attrs.beta;
        if beta != 0.0 && !out.is_empty() && !cv.is_empty() {
            if c.shape.is_empty() || c.shape == [1] || c.shape == [1, 1] {
                let s = beta * cv[0];
                for v in &mut out {
                    *v += s;
                }
            } else if c.shape == [n] || c.shape == [1, n] {
                for row in out.chunks_exact_mut(n) {
                    for j in 0..n {
                        row[j] += beta * cv[j];
                    }
                }
            } else if c.shape == [m, n] {
                for i in 0..m * n {
                    out[i] += beta * cv[i];
                }
            } else {
                let sc = broadcast_strides(&c.shape, &target);
                for i in 0..m {
                    for j in 0..n {
                        out[i * n + j] += beta * cv[i * sc[0] + j * sc[1]];
                    }
                }
            }
        }
    }
    Ok(Tensor::f32(vec![m, n], out))
}

fn dynamic_range(x: &[f32]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu_simd::has_avx2_fma() {
        // SAFETY: AVX2 checked above. Loads cover complete 8-element chunks.
        return unsafe { dynamic_range_avx2(x) };
    }
    x.iter().fold((0.0, 0.0), |(lo, hi), &v| (lo.min(v), hi.max(v)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dynamic_range_avx2(x: &[f32]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mut lo = _mm256_setzero_ps();
    let mut hi = _mm256_setzero_ps();
    let mut chunks = x.chunks_exact(8);
    for part in chunks.by_ref() {
        let v = _mm256_loadu_ps(part.as_ptr());
        // The second operand wins unordered comparisons. Ignore NaNs.
        lo = _mm256_min_ps(v, lo);
        hi = _mm256_max_ps(v, hi);
    }
    let mut lows = [0.0; 8];
    let mut highs = [0.0; 8];
    _mm256_storeu_ps(lows.as_mut_ptr(), lo);
    _mm256_storeu_ps(highs.as_mut_ptr(), hi);
    let low = lows.into_iter().fold(0.0, f32::min);
    let high = highs.into_iter().fold(0.0, f32::max);
    chunks.remainder().iter().fold((low, high), |(l, h), &v| (l.min(v), h.max(v)))
}

fn op_dynamic_quantize_linear(x: &Tensor, arena: &mut TensorArena) -> Result<(Tensor, Tensor, Tensor)> {
    let xv = x.data.floats();
    let (min_v, max_v) = dynamic_range(&xv);
    let scale = (max_v - min_v) / 255.0;
    let (scale_out, zp_u8) = if scale <= 0.0 || !scale.is_finite() {
        (1.0f32, 0u8)
    } else {
        let zp = (-min_v / scale).round_ties_even().clamp(0.0, 255.0) as u8;
        (scale, zp)
    };
    let zp_f = zp_u8 as f32;
    let mut q = arena.take_u8(xv.len());
    let mut done = false;
    #[cfg(target_arch = "x86_64")]
    if crate::cpu_simd::has_avx2_fma() {
        // DynamicQuantizeLinear divides before rounding. A reciprocal
        // multiply would change half-way cases and thus the logits.
        unsafe { quantize_u8_avx2::<true>(&xv, &mut q, scale_out, zp_f); }
        done = true;
    }
    if !done {
        for (d, &v) in q.iter_mut().zip(xv.iter()) {
            *d = ((v / scale_out).round_ties_even() + zp_f).clamp(0.0, 255.0) as u8;
        }
    }
    Ok((
        Tensor::u8(x.shape.clone(), q),
        Tensor::f32(Vec::new(), vec![scale_out]),
        Tensor::u8(Vec::new(), vec![zp_u8]),
    ))
}

fn qdq_axis_dims(shape: &[usize], scale_len: usize, axis_attr: Option<i64>) -> Result<(usize, usize, usize)> {
    if scale_len <= 1 {
        let total = checked_shape_numel(shape)?;
        return Ok((1, 1, total));
    }
    let rank = shape.len();
    if rank == 0 {
        bail!("per-channel QuantizeLinear/DequantizeLinear requires rank >= 1");
    }
    let raw_axis = axis_attr.unwrap_or(1);
    let axis = if raw_axis < 0 {
        (raw_axis + rank as i64) as usize
    } else {
        raw_axis as usize
    };
    if axis >= rank || shape[axis] != scale_len {
        bail!(
            "QDQ axis {raw_axis} mismatch for shape {:?} and scale len {scale_len}",
            shape
        );
    }
    let outer: usize = shape[..axis].iter().product();
    let ch = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    Ok((outer, ch, inner))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_u8_avx2<const DIVIDE: bool>(src: &[f32], dst: &mut [u8], factor: f32, zp: f32) {
    use std::arch::x86_64::*;
    assert_eq!(src.len(), dst.len());
    let scale = _mm256_set1_ps(factor);
    let vzp = _mm256_set1_ps(zp);
    let vlo = _mm256_setzero_ps();
    let vhi = _mm256_set1_ps(255.0);
    let convert = |ptr| {
        let v = _mm256_loadu_ps(ptr);
        let scaled = if DIVIDE { _mm256_div_ps(v, scale) } else { _mm256_mul_ps(v, scale) };
        let rounded = _mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(rounded, vzp), vlo), vhi))
    };
    let mut i = 0usize;
    while i + 32 <= src.len() {
        let p = src.as_ptr().add(i);
        let q0 = convert(p);
        let q1 = convert(p.add(8));
        let q2 = convert(p.add(16));
        let q3 = convert(p.add(24));
        let u16_0 = _mm256_permute4x64_epi64(_mm256_packus_epi32(q0, q1), 0xD8);
        let u16_1 = _mm256_permute4x64_epi64(_mm256_packus_epi32(q2, q3), 0xD8);
        let u8_all = _mm256_permute4x64_epi64(_mm256_packus_epi16(u16_0, u16_1), 0xD8);
        _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), u8_all);
        i += 32;
    }
    while i < src.len() {
        let scaled = if DIVIDE { src[i] / factor } else { src[i] * factor };
        dst[i] = (scaled.round_ties_even() + zp).clamp(0.0, 255.0) as u8;
        i += 1;
    }
}

struct QdqArgs<'a> {
    x: &'a Tensor,
    scale: &'a Tensor,
    zp: Option<&'a Tensor>,
    axis: Option<i64>,
}

fn op_quantize_linear(
    args: &QdqArgs<'_>,
    pool: &ECoreThreadPool,
    arena: &mut TensorArena,
) -> Result<Tensor> {
    let (x, scale, zp_opt, axis_attr) = (args.x, args.scale, args.zp, args.axis);
    let xv = x.data.floats();
    let sv = scale.data.floats();
    if sv.is_empty() {
        bail!("QuantizeLinear empty scale");
    }
    let (outer, ch, inner) = qdq_axis_dims(&x.shape, sv.len(), axis_attr)?;
    let out_dtype = zp_opt.map(|z| z.data.dtype_id()).unwrap_or(ONNX_UINT8);
    let zp_f = zp_opt.map(|z| z.data.floats());
    if let Some(ref z) = zp_f {
        if z.len() != 1 && z.len() != ch {
            bail!(
                "QuantizeLinear zero_point len {} does not match channel dim {ch}",
                z.len()
            );
        }
    }
    let get_zp = |c: usize| -> f32 {
        match &zp_f {
            None => 0.0,
            Some(z) if z.len() == 1 => z[0],
            Some(z) => z[c],
        }
    };

    match out_dtype {
        ONNX_UINT8 => {
            let mut out = arena.take_u8(xv.len());
            if sv.len() == 1 {
                let inv_s = 1.0f32 / sv[0];
                let zp = get_zp(0);
                let src = xv.as_ref();
                let ptr = out.as_mut_ptr() as usize;
                let run = |s: usize, e: usize| {
                    let dst = unsafe { std::slice::from_raw_parts_mut((ptr as *mut u8).add(s), e - s) };
                    #[cfg(target_arch = "x86_64")]
                    if crate::cpu_simd::has_avx2_fma() {
                        unsafe { quantize_u8_avx2::<false>(&src[s..e], dst, inv_s, zp); }
                        return;
                    }
                    for (d, &v) in dst.iter_mut().zip(&src[s..e]) {
                        *d = ((v * inv_s).round_ties_even() + zp).clamp(0.0, 255.0) as u8;
                    }
                };
                if xv.len() >= 65_536 && pool.worker_count() > 1 {
                    let grain = (xv.len() / pool.worker_count()).max(16_384);
                    pool.parallel_for(xv.len(), grain, run);
                } else {
                    run(0, xv.len());
                }
            } else {
                for o in 0..outer {
                    for c in 0..ch {
                        let inv_s = 1.0f32 / sv[c];
                        let zp = get_zp(c);
                        let base = (o * ch + c) * inner;
                        for j in 0..inner {
                            out[base + j] =
                                ((xv[base + j] * inv_s).round_ties_even() + zp).clamp(0.0, 255.0)
                                    as u8;
                        }
                    }
                }
            }
            Ok(Tensor::u8(x.shape.clone(), out))
        }
        ONNX_INT8 => {
            let mut out = vec![0i8; xv.len()];
            if sv.len() == 1 {
                let inv_s = 1.0f32 / sv[0];
                let zp = get_zp(0);
                let src = xv.as_ref();
                let ptr = out.as_mut_ptr() as usize;
                let run = |s: usize, e: usize| {
                    let dst = unsafe { std::slice::from_raw_parts_mut((ptr as *mut i8).add(s), e - s) };
                    for (d, &v) in dst.iter_mut().zip(&src[s..e]) {
                        *d = ((v * inv_s).round_ties_even() + zp).clamp(-128.0, 127.0) as i8;
                    }
                };
                if xv.len() >= 65_536 && pool.worker_count() > 1 {
                    let grain = (xv.len() / pool.worker_count()).max(16_384);
                    pool.parallel_for(xv.len(), grain, run);
                } else {
                    run(0, xv.len());
                }
            } else {
                for o in 0..outer {
                    for c in 0..ch {
                        let inv_s = 1.0f32 / sv[c];
                        let zp = get_zp(c);
                        let base = (o * ch + c) * inner;
                        for j in 0..inner {
                            out[base + j] = ((xv[base + j] * inv_s).round_ties_even() + zp)
                                .clamp(-128.0, 127.0) as i8;
                        }
                    }
                }
            }
            Ok(Tensor {
                shape: x.shape.clone(),
                data: TensorData::I8(out),
            })
        }
        ONNX_INT32 => {
            let mut out = arena.take_i32(xv.len());
            if sv.len() == 1 {
                let inv_s = 1.0f32 / sv[0];
                let zp = get_zp(0);
                for (dst, &v) in out.iter_mut().zip(xv.iter()) {
                    *dst = ((v * inv_s).round_ties_even() + zp)
                        .clamp(i32::MIN as f32, i32::MAX as f32) as i32;
                }
            } else {
                for o in 0..outer {
                    for c in 0..ch {
                        let inv_s = 1.0f32 / sv[c];
                        let zp = get_zp(c);
                        let base = (o * ch + c) * inner;
                        for j in 0..inner {
                            out[base + j] = ((xv[base + j] * inv_s).round_ties_even() + zp)
                                .clamp(i32::MIN as f32, i32::MAX as f32)
                                as i32;
                        }
                    }
                }
            }
            Ok(Tensor::i32(x.shape.clone(), out))
        }
        other => bail!("unsupported QuantizeLinear output dtype {other}"),
    }
}

fn op_dequantize_linear(
    args: &QdqArgs<'_>,
    pool: &ECoreThreadPool,
    arena: &mut TensorArena,
) -> Result<Tensor> {
    let (x, scale, zp_opt, axis_attr) = (args.x, args.scale, args.zp, args.axis);
    let sv = scale.data.floats();
    if sv.is_empty() {
        bail!("DequantizeLinear empty scale");
    }
    let (outer, ch, inner) = qdq_axis_dims(&x.shape, sv.len(), axis_attr)?;
    let zp_f = zp_opt.map(|z| z.data.floats());
    if let Some(ref z) = zp_f {
        if z.len() != 1 && z.len() != ch {
            bail!(
                "DequantizeLinear zero_point len {} does not match channel dim {ch}",
                z.len()
            );
        }
    }
    let get_zp = |c: usize| -> f32 {
        match &zp_f {
            None => 0.0,
            Some(z) if z.len() == 1 => z[0],
            Some(z) => z[c],
        }
    };
    let total = x.data.len();
    let mut out = arena.take_f32(total);
    if sv.len() == 1 {
        let s = sv[0];
        let zp = get_zp(0);
        let ptr = out.as_mut_ptr() as usize;
        match &x.data {
            TensorData::U8(src) => {
                let run = |lo: usize, hi: usize| {
                    let dst = unsafe { std::slice::from_raw_parts_mut((ptr as *mut f32).add(lo), hi - lo) };
                    for (d, &v) in dst.iter_mut().zip(&src[lo..hi]) {
                        *d = (v as f32 - zp) * s;
                    }
                };
                if total >= 65_536 && pool.worker_count() > 1 {
                    let grain = (total / pool.worker_count()).max(16_384);
                    pool.parallel_for(total, grain, run);
                } else {
                    run(0, total);
                }
            }
            TensorData::I8(src) => {
                let run = |lo: usize, hi: usize| {
                    let dst = unsafe { std::slice::from_raw_parts_mut((ptr as *mut f32).add(lo), hi - lo) };
                    for (d, &v) in dst.iter_mut().zip(&src[lo..hi]) {
                        *d = (v as f32 - zp) * s;
                    }
                };
                if total >= 65_536 && pool.worker_count() > 1 {
                    let grain = (total / pool.worker_count()).max(16_384);
                    pool.parallel_for(total, grain, run);
                } else {
                    run(0, total);
                }
            }
            _ => {
                let xv = x.data.floats();
                for (dst, &v) in out.iter_mut().zip(xv.iter()) {
                    *dst = (v - zp) * s;
                }
            }
        }
    } else {
        let xv = x.data.floats();
        for o in 0..outer {
            for c in 0..ch {
                let s = sv[c];
                let zp = get_zp(c);
                let base = (o * ch + c) * inner;
                for j in 0..inner {
                    out[base + j] = (xv[base + j] - zp) * s;
                }
            }
        }
    }
    Ok(Tensor::f32(x.shape.clone(), out))
}

struct QLinearMatMulInputs<'a> {
    a: &'a Tensor,
    a_scale: &'a Tensor,
    a_zp: Option<&'a Tensor>,
    b: &'a Tensor,
    b_scale: &'a Tensor,
    b_zp: Option<&'a Tensor>,
}

fn op_qlinear_matmul_f32(
    inp: &QLinearMatMulInputs<'_>,
    pool: &ECoreThreadPool,
    arena: &mut TensorArena,
    packed: Option<&PackedProjection>,
) -> Result<Tensor> {
    let mm_inp = MatMulIntInputs {
        a: inp.a,
        b: inp.b,
        a_zp_opt: inp.a_zp,
        b_zp_opt: inp.b_zp,
    };
    let prod = op_matmul_integer(&mm_inp, pool, arena, packed)?;
    let sa = inp
        .a_scale
        .data
        .floats()
        .first()
        .copied()
        .context("QLinearMatMulF32 empty a_scale")?;
    let sb = inp.b_scale.data.floats();
    if sb.is_empty() {
        bail!("QLinearMatMulF32 empty b_scale");
    }
    let Tensor { shape: prod_shape, data: prod_data } = prod;
    let iv_vec = match prod_data {
        TensorData::I32(v) => v,
        _ => bail!("MatMulInteger did not return I32"),
    };
    let iv = iv_vec.as_slice();
    let mut out = arena.take_f32(iv.len());
    let ptr = out.as_mut_ptr() as usize;
    if sb.len() == 1 {
        let scale = sa * sb[0];
        let run = |lo: usize, hi: usize| {
            let dst = unsafe { std::slice::from_raw_parts_mut((ptr as *mut f32).add(lo), hi - lo) };
            for (d, &v) in dst.iter_mut().zip(&iv[lo..hi]) {
                *d = (v as f32) * scale;
            }
        };
        if iv.len() >= 65_536 && pool.worker_count() > 1 {
            let grain = (iv.len() / pool.worker_count()).max(16_384);
            pool.parallel_for(iv.len(), grain, run);
        } else {
            run(0, iv.len());
        }
    } else {
        let cols = sb.len();
        let rows = iv.len() / cols;
        let combined: Vec<f32> = sb.iter().map(|&s| sa * s).collect();
        let run = |r0: usize, r1: usize| {
            for r in r0..r1 {
                let in_row = &iv[r * cols..(r + 1) * cols];
                let out_row = unsafe {
                    std::slice::from_raw_parts_mut((ptr as *mut f32).add(r * cols), cols)
                };
                for j in 0..cols {
                    out_row[j] = (in_row[j] as f32) * combined[j];
                }
            }
        };
        if iv.len() >= 65_536 && rows >= 16 && pool.worker_count() > 1 {
            let grain = (rows / pool.worker_count()).max(8);
            pool.parallel_for(rows, grain, run);
        } else {
            run(0, rows);
        }
    }
    arena.put_i32(iv_vec);
    Ok(Tensor::f32(prod_shape, out))
}

struct MatMulIntInputs<'a> {
    a: &'a Tensor,
    b: &'a Tensor,
    a_zp_opt: Option<&'a Tensor>,
    b_zp_opt: Option<&'a Tensor>,
}

fn op_matmul_integer(
    inp: &MatMulIntInputs<'_>,
    pool: &ECoreThreadPool,
    arena: &mut TensorArena,
    packed: Option<&PackedProjection>,
) -> Result<Tensor> {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = packed;
    let (a, b, a_zp_opt, b_zp_opt) = (inp.a, inp.b, inp.a_zp_opt, inp.b_zp_opt);
    let a_rank = a.shape.len();
    let b_rank = b.shape.len();
    if a_rank == 0 || b_rank == 0 {
        bail!("MatMulInteger requires rank >= 1 tensors, got {:?} and {:?}", a.shape, b.shape);
    }
    let a_1d = a_rank == 1;
    let b_1d = b_rank == 1;
    let a_s = if a_1d { vec![1, a.shape[0]] } else { a.shape.clone() };
    let b_s = if b_1d { vec![b.shape[0], 1] } else { b.shape.clone() };
    let (m, k) = (a_s[a_s.len() - 2], a_s[a_s.len() - 1]);
    let (k_b, n) = (b_s[b_s.len() - 2], b_s[b_s.len() - 1]);
    if k != k_b {
        bail!(
            "MatMulInteger contraction dimension mismatch: A={:?} vs B={:?}",
            a.shape,
            b.shape
        );
    }
    let a_batch = &a_s[..a_s.len() - 2];
    let b_batch = &b_s[..b_s.len() - 2];
    let batch_shape = broadcast_shape(a_batch, b_batch)?;
    let n_batch = checked_shape_numel(&batch_shape)?;
    let sa = broadcast_strides(a_batch, &batch_shape);
    let sb = broadcast_strides(b_batch, &batch_shape);
    let mk = m.checked_mul(k).context("MatMulInteger mk overflow")?;
    let kn = k.checked_mul(n).context("MatMulInteger kn overflow")?;
    let mn = m.checked_mul(n).context("MatMulInteger mn overflow")?;

    // Preserve signedness of A: shift signed i8 A and its zero point by +128 into u8 domain
    // so (a_i8 + 128) - (a_zp_i8 + 128) == a_i8 - a_zp_i8 exactly in i32.
    let (a_u8_owned, a_zp_shift): (Option<Vec<u8>>, i32) = match &a.data {
        TensorData::U8(_) => (None, 0),
        TensorData::I8(v) => (Some(v.iter().map(|&x| (x as i16 + 128) as u8).collect()), 128),
        _ => bail!("MatMulInteger A must be U8 or I8, got dtype {}", a.data.dtype_id()),
    };
    let a_u8: &[u8] = match (&a.data, &a_u8_owned) {
        (TensorData::U8(v), _) => v.as_slice(),
        (_, Some(v)) => v.as_slice(),
        _ => unreachable!(),
    };

    let b_is_u8 = matches!(&b.data, TensorData::U8(_));
    let b_i8_owned;
    let (b_u8_opt, b_i8_opt): (Option<&[u8]>, Option<&[i8]>) = match &b.data {
        TensorData::U8(v) => (Some(v.as_slice()), None),
        TensorData::I8(v) => (None, Some(v.as_slice())),
        _ => {
            b_i8_owned = b.data.to_i8_vec();
            (None, Some(b_i8_owned.as_slice()))
        }
    };

    let a_zp_vals = a_zp_opt.map(|t| t.data.to_i32_vec());
    let b_zp_vals = b_zp_opt.map(|t| t.data.to_i32_vec());
    let a_zp_at = |bi: usize, row: usize| -> Result<i32> {
        let Some(ref vals) = a_zp_vals else {
            return Ok(a_zp_shift);
        };
        let t = a_zp_opt.unwrap();
        let raw = if vals.len() == 1 {
            vals[0]
        } else if t.shape == [m] || t.shape == [m, 1] {
            vals[row]
        } else if t.shape.len() == 1 && vals.len() == n_batch && m == 1 {
            vals[bi]
        } else {
            let mut full_target = batch_shape.clone();
            full_target.push(m);
            full_target.push(1);
            let bs = broadcast_shape(&full_target, &t.shape)?;
            if bs != full_target {
                bail!("MatMulInteger a_zero_point shape {:?} incompatible with {full_target:?}", t.shape);
            }
            let st = broadcast_strides(&t.shape, &full_target);
            let mut idx = vec![0usize; batch_shape.len()];
            let mut rem = bi;
            for d in (0..batch_shape.len()).rev() {
                idx[d] = rem % batch_shape[d];
                rem /= batch_shape[d];
            }
            let mut off = row * st[batch_shape.len()];
            for d in 0..batch_shape.len() {
                off += idx[d] * st[d];
            }
            vals[off]
        };
        Ok(raw + a_zp_shift)
    };
    let b_zp_row_at = |bi: usize| -> Result<(Option<Vec<i32>>, i32)> {
        let Some(ref vals) = b_zp_vals else {
            return Ok((None, 0));
        };
        let t = b_zp_opt.unwrap();
        if vals.len() == 1 {
            return Ok((None, vals[0]));
        }
        if t.shape == [n] || t.shape == [1, n] {
            return Ok((Some(vals.clone()), 0));
        }
        let mut full_target = batch_shape.clone();
        full_target.push(1);
        full_target.push(n);
        let bs = broadcast_shape(&full_target, &t.shape)?;
        if bs != full_target {
            bail!("MatMulInteger b_zero_point shape {:?} incompatible with {full_target:?}", t.shape);
        }
        let st = broadcast_strides(&t.shape, &full_target);
        let mut idx = vec![0usize; batch_shape.len()];
        let mut rem = bi;
        for d in (0..batch_shape.len()).rev() {
            idx[d] = rem % batch_shape[d];
            rem /= batch_shape[d];
        }
        let mut base = 0usize;
        for d in 0..batch_shape.len() {
            base += idx[d] * st[d];
        }
        let col_stride = st[batch_shape.len() + 1];
        let row_zps: Vec<i32> = (0..n).map(|j| vals[base + j * col_stride]).collect();
        Ok((Some(row_zps), 0))
    };

    let out_len = n_batch.checked_mul(mn).context("MatMulInteger out overflow")?;
    let mut out = arena.take_i32(out_len);
    // Fast path: multi-head / batched attention (n_batch > 1) with uniform scalar zero points ->
    // parallelize directly across batch heads so every head runs concurrently with zero nested pool overhead.
    let scalar_azp = a_zp_vals.as_ref().map_or(true, |v| v.len() == 1);
    let scalar_bzp = b_zp_vals.as_ref().map_or(true, |v| v.len() == 1);
    if n_batch > 1 && scalar_azp && scalar_bzp && pool.worker_count() > 1 {
        let az = a_zp_vals.as_ref().map_or(0, |v| v[0]) + a_zp_shift;
        let bz = b_zp_vals.as_ref().map_or(0, |v| v[0]);
        let out_ptr = out.as_mut_ptr() as usize;
        let batch_strides_out = compute_strides(&batch_shape);
        pool.parallel_for(n_batch, 1, |b0, b1| {
            for bi in b0..b1 {
                let mut rem = bi;
                let mut oa = 0usize;
                let mut ob = 0usize;
                for d in 0..batch_shape.len() {
                    let c = rem / batch_strides_out[d];
                    rem %= batch_strides_out[d];
                    oa += c * sa[d];
                    ob += c * sb[d];
                }
                let a_slice = &a_u8[oa * mk..(oa + 1) * mk];
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut((out_ptr as *mut i32).add(bi * mn), mn)
                };
                if b_is_u8 {
                    let b_slice = &b_u8_opt.unwrap()[ob * kn..(ob + 1) * kn];
                    gemm_u8_u8_par(a_slice, b_slice, az, None, bz, out_slice, m, k, n, None);
                } else {
                    let b_slice = &b_i8_opt.unwrap()[ob * kn..(ob + 1) * kn];
                    gemm_u8_i8_par(a_slice, b_slice, az, None, bz, out_slice, m, k, n, None);
                }
            }
        });
        let mut out_shape = batch_shape;
        if !a_1d {
            out_shape.push(m);
        }
        if !b_1d {
            out_shape.push(n);
        }
        return Ok(Tensor::i32(out_shape, out));
    }

    let mut b_idx = vec![0usize; batch_shape.len()];
    for bi in 0..n_batch {
        let mut oa = 0usize;
        let mut ob = 0usize;
        for d in 0..batch_shape.len() {
            oa += b_idx[d] * sa[d];
            ob += b_idx[d] * sb[d];
        }
        let a_slice = &a_u8[oa * mk..(oa + 1) * mk];
        let out_slice = &mut out[bi * mn..(bi + 1) * mn];
        let (b_zp_col_vec, b_zp_scalar) = b_zp_row_at(bi)?;
        let b_zp_col = b_zp_col_vec.as_deref();

        // Check if a_zp is uniform across all rows in this batch (fast AVX2 path).
        let first_azp = if m > 0 { a_zp_at(bi, 0)? } else { a_zp_shift };
        let uniform_azp = (1..m).all(|r| a_zp_at(bi, r).is_ok_and(|z| z == first_azp));

        #[cfg(target_arch = "x86_64")]
        let computed = if let Some(PackedProjection::Bytes(weights)) = packed.filter(|_| uniform_azp) {
            let zero = crate::cpu_simd::vnni::ZeroPoints {
                input: first_azp,
                weight: b_zp_scalar,
                columns: b_zp_col,
            };
            weights.multiply(a_slice, zero, out_slice, pool);
            true
        } else {
            false
        };
        #[cfg(not(target_arch = "x86_64"))]
        let computed = false;
        if !computed && uniform_azp {
            if b_is_u8 {
                let b_slice = &b_u8_opt.unwrap()[ob * kn..(ob + 1) * kn];
                gemm_u8_u8_par(a_slice, b_slice, first_azp, b_zp_col, b_zp_scalar, out_slice, m, k, n, Some(pool));
            } else {
                let b_slice = &b_i8_opt.unwrap()[ob * kn..(ob + 1) * kn];
                gemm_u8_i8_par(a_slice, b_slice, first_azp, b_zp_col, b_zp_scalar, out_slice, m, k, n, Some(pool));
            }
        } else if !uniform_azp {
            for r in 0..m {
                let azp_r = a_zp_at(bi, r)?;
                let a_row = &a_slice[r * k..(r + 1) * k];
                let o_row = &mut out_slice[r * n..(r + 1) * n];
                if b_is_u8 {
                    let b_slice = &b_u8_opt.unwrap()[ob * kn..(ob + 1) * kn];
                    gemm_u8_u8_par(a_row, b_slice, azp_r, b_zp_col, b_zp_scalar, o_row, 1, k, n, Some(pool));
                } else {
                    let b_slice = &b_i8_opt.unwrap()[ob * kn..(ob + 1) * kn];
                    gemm_u8_i8_par(a_row, b_slice, azp_r, b_zp_col, b_zp_scalar, o_row, 1, k, n, Some(pool));
                }
            }
        }

        for d in (0..batch_shape.len()).rev() {
            b_idx[d] += 1;
            if b_idx[d] < batch_shape[d] {
                break;
            }
            b_idx[d] = 0;
        }
    }

    let mut out_shape = batch_shape;
    if !a_1d {
        out_shape.push(m);
    }
    if !b_1d {
        out_shape.push(n);
    }
    Ok(Tensor::i32(out_shape, out))
}

struct NBitsInputs<'a> {
    a: &'a Tensor,
    b: &'a Tensor,
    scales: &'a Tensor,
    zp_opt: Option<&'a Tensor>,
    g_idx: Option<&'a Tensor>,
    bias_opt: Option<&'a Tensor>,
}

fn op_matmul_nbits(
    inputs: NBitsInputs<'_>, attrs: &NodeAttrs, pool: &ECoreThreadPool,
    arena: &mut TensorArena, packed: Option<&PackedProjection>,
) -> Result<Tensor> {
    let NBitsInputs { a, b, scales, zp_opt, g_idx, bias_opt } = inputs;
    #[cfg(not(target_arch = "x86_64"))]
    let _ = packed;
    if attrs.nbits_bits != 4 {
        bail!("MatMulNBits only supports bits=4, got {}", attrs.nbits_bits);
    }
    if g_idx.is_some() {
        bail!("MatMulNBits g_idx group-index permutation is not supported");
    }
    if a.shape.is_empty() {
        bail!("MatMulNBits input A must have rank >= 1, got scalar []");
    }
    let k = attrs.nbits_k;
    let n = attrs.nbits_n;
    let block_size = attrs.nbits_block_size;
    if k == 0 || n == 0 || block_size == 0 {
        bail!("MatMulNBits invalid dims K={k} N={n} block_size={block_size}");
    }
    if a.shape.last().copied() != Some(k) {
        bail!(
            "MatMulNBits A trailing dim {:?} != K {k}",
            a.shape.last()
        );
    }
    let m: usize = a.shape[..a.shape.len() - 1]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .context("MatMulNBits M dimension overflow")?;
    let mut out_shape = a.shape[..a.shape.len() - 1].to_vec();
    out_shape.push(n);

    let mn = m.checked_mul(n).context("MatMulNBits out size overflow")?;
    let mk = m.checked_mul(k).context("MatMulNBits A size overflow")?;
    let n_blocks = k
        .checked_add(block_size - 1)
        .context("MatMulNBits n_blocks overflow")?
        / block_size;
    let blob_size = block_size
        .checked_add(1)
        .context("MatMulNBits blob_size overflow")?
        / 2;
    let row_bytes = n_blocks
        .checked_mul(blob_size)
        .context("MatMulNBits row_bytes overflow")?;
    let b_need = n
        .checked_mul(row_bytes)
        .context("MatMulNBits B size overflow")?;
    let s_need = n
        .checked_mul(n_blocks)
        .context("MatMulNBits scales size overflow")?;
    let zp_row_bytes = n_blocks
        .checked_add(1)
        .context("MatMulNBits zp_row_bytes overflow")?
        / 2;

    let av = a.data.floats();
    if av.len() < mk {
        bail!("MatMulNBits A buffer too short: {} < {mk}", av.len());
    }
    let b_u8_owned;
    let b_u8: &[u8] = match &b.data {
        TensorData::U8(v) => v.as_slice(),
        _ => {
            b_u8_owned = b.data.to_u8_vec();
            &b_u8_owned
        }
    };
    if b_u8.len() < b_need {
        bail!("MatMulNBits B buffer too short: {} < {b_need}", b_u8.len());
    }
    let sv = scales.data.as_f32()?;
    if sv.len() < s_need {
        bail!(
            "MatMulNBits scales buffer too short: {} < {s_need}",
            sv.len()
        );
    }
    let zp_owned;
    let zp_slice = match zp_opt {
        Some(t) => match &t.data {
            TensorData::U8(v) => Some(v.as_slice()),
            _ => {
                zp_owned = t.data.to_u8_vec();
                Some(zp_owned.as_slice())
            }
        },
        None => None,
    };
    if let Some(zp_data) = zp_slice {
        let z_need = n
            .checked_mul(zp_row_bytes)
            .context("MatMulNBits zero_points size overflow")?;
        if zp_data.len() < z_need {
            bail!(
                "MatMulNBits zero_points buffer too short: {} < {z_need}",
                zp_data.len()
            );
        }
    }
    let bias_slice = bias_opt.map(|t| t.data.as_f32()).transpose()?;
    if let Some(bs) = bias_slice {
        if bs.len() < n {
            bail!("MatMulNBits bias buffer too short: {} < {n}", bs.len());
        }
    }
    let mut out = arena.take_f32(mn);
    #[cfg(target_arch = "x86_64")]
    if let Some(PackedProjection::Q4(weights)) = packed {
        weights.multiply(&av, bias_slice, &mut out, pool);
        return Ok(Tensor::f32(out_shape, out));
    }
    gemm_nbits_q4_par(
        &av,
        b_u8,
        sv,
        zp_slice,
        bias_slice,
        &mut out,
        m,
        k,
        n,
        block_size,
        Some(pool),
    );
    Ok(Tensor::f32(out_shape, out))
}

// -- Conv / Pool / Norm / Reduce --

fn compute_auto_pads(
    in_dim: usize,
    k: usize,
    stride: usize,
    dilation: usize,
    auto_pad: &str,
) -> (usize, usize) {
    if in_dim == 0 || k == 0 || stride == 0 || dilation == 0 {
        return (0, 0);
    }
    let eff_k = (k - 1) * dilation + 1;
    match auto_pad {
        "SAME_UPPER" | "SAME_LOWER" => {
            let out_dim = in_dim.div_ceil(stride);
            let total = ((out_dim - 1) * stride + eff_k).saturating_sub(in_dim);
            let p0 = if auto_pad == "SAME_UPPER" {
                total / 2
            } else {
                total - total / 2
            };
            (p0, total - p0)
        }
        _ => (0, 0),
    }
}

fn calc_conv_out_dim(in_d: usize, k: usize, stride: usize, dil: usize, p0: usize, p1: usize) -> Result<usize> {
    if k == 0 || stride == 0 || dil == 0 {
        bail!("Conv kernel ({k}), stride ({stride}), and dilation ({dil}) must be > 0");
    }
    if in_d == 0 {
        return Ok(0);
    }
    let eff_k = (k as i128 - 1) * (dil as i128) + 1;
    let num = (in_d as i128) + (p0 as i128) + (p1 as i128) - eff_k;
    if num < 0 {
        bail!(
            "Conv output dimension negative: in={in_d}, eff_k={eff_k}, pads=({p0},{p1})"
        );
    }
    Ok((num / (stride as i128) + 1) as usize)
}

fn op_conv_transpose(
    x: &Tensor,
    w: &Tensor,
    bias_opt: Option<&Tensor>,
    attrs: &NodeAttrs,
    _pool: &ECoreThreadPool,
) -> Result<Tensor> {
    if x.shape.len() != 4 || w.shape.len() != 4 {
        bail!(
            "ConvTranspose expects 4D NCHW input and weight, got {:?} and {:?}",
            x.shape,
            w.shape
        );
    }
    let (n, c_in, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let g = attrs.group;
    if g == 0 {
        bail!("ConvTranspose group must be > 0");
    }
    if c_in % g != 0 || w.shape[0] != c_in {
        bail!(
            "ConvTranspose channel mismatch: C_in={c_in}, group={g}, W[0]={}",
            w.shape[0]
        );
    }
    let c_in_g = c_in / g;
    let (c_out_g, kh, kw) = (w.shape[1], w.shape[2], w.shape[3]);
    let c_out = c_out_g * g;
    if let Some(bt) = bias_opt {
        if bt.data.len() != c_out {
            bail!("ConvTranspose bias len {} != C_out {c_out}", bt.data.len());
        }
    }
    let sy = attrs.strides.first().copied().unwrap_or(1);
    let sx = attrs.strides.get(1).copied().unwrap_or(sy);
    let dy = attrs.dilations.first().copied().unwrap_or(1);
    let dx = attrs.dilations.get(1).copied().unwrap_or(dy);
    if kh == 0 || kw == 0 || sy == 0 || sx == 0 || dy == 0 || dx == 0 {
        bail!("ConvTranspose kernel/stride/dilation must be > 0");
    }
    let opy = attrs.output_padding.first().copied().unwrap_or(0);
    let opx = attrs.output_padding.get(1).copied().unwrap_or(0);
    let eff_kh = (kh as i128 - 1) * (dy as i128) + 1;
    let eff_kw = (kw as i128 - 1) * (dx as i128) + 1;
    let split_pad = |total: i128, upper: bool| -> (i128, i128) {
        if upper {
            (total / 2, total - total / 2)
        } else {
            (total - total / 2, total / 2)
        }
    };
    let resolve_axis = |in_d: usize,
                        s: usize,
                        eff_k: i128,
                        op: usize,
                        target_out: Option<usize>,
                        pad_pair: Option<(i64, i64)>|
     -> Result<(usize, i128, i128)> {
        if in_d == 0 {
            return Ok((target_out.unwrap_or(0), 0, 0));
        }
        let base_span = (s as i128) * (in_d as i128 - 1) + (op as i128) + eff_k;
        if let Some((p0, p1)) = pad_pair {
            let out_d = base_span - (p0 as i128) - (p1 as i128);
            if out_d < 0 {
                bail!("ConvTranspose negative output size {out_d}");
            }
            return Ok((out_d as usize, p0 as i128, p1 as i128));
        }
        let upper = attrs.auto_pad != "SAME_LOWER";
        if let Some(out_d) = target_out {
            let total = base_span - (out_d as i128);
            if total < 0 {
                bail!("ConvTranspose output_shape {out_d} exceeds unpadded max {base_span}");
            }
            let (p0, p1) = split_pad(total, upper);
            return Ok((out_d, p0, p1));
        }
        if matches!(attrs.auto_pad.as_str(), "SAME_UPPER" | "SAME_LOWER") {
            let out_d = in_d * s;
            let total = base_span - (out_d as i128);
            if total < 0 {
                bail!("ConvTranspose SAME output {out_d} exceeds unpadded max {base_span}");
            }
            let (p0, p1) = split_pad(total, upper);
            return Ok((out_d, p0, p1));
        }
        Ok((base_span as usize, 0, 0))
    };

    let (target_oh, target_ow) = match attrs.output_shape.len() {
        0 => (None, None),
        2 => (Some(attrs.output_shape[0]), Some(attrs.output_shape[1])),
        4 => (Some(attrs.output_shape[2]), Some(attrs.output_shape[3])),
        other => bail!("ConvTranspose invalid output_shape rank {other}"),
    };
    let (pad_y, pad_x) = if attrs.pads.is_empty() {
        (None, None)
    } else if attrs.pads.len() == 4 {
        (Some((attrs.pads[0], attrs.pads[2])), Some((attrs.pads[1], attrs.pads[3])))
    } else {
        bail!("ConvTranspose pads len {} != 4", attrs.pads.len());
    };
    let (oh, pt, _pb) = resolve_axis(ih, sy, eff_kh, opy, target_oh, pad_y)?;
    let (ow, pl, _pr) = resolve_axis(iw, sx, eff_kw, opx, target_ow, pad_x)?;

    let xv = x.data.floats();
    let wv = w.data.floats();
    let mut out = vec![0.0f32; n * c_out * oh * ow];
    if let Some(bt) = bias_opt {
        let bv = bt.data.floats();
        for bi in 0..n {
            for c in 0..c_out {
                out[(bi * c_out + c) * oh * ow..(bi * c_out + c + 1) * oh * ow].fill(bv[c]);
            }
        }
    }
    for bi in 0..n {
        for gi in 0..g {
            for ic in 0..c_in_g {
                let ci = gi * c_in_g + ic;
                for iy in 0..ih {
                    for ix in 0..iw {
                        let v = xv[((bi * c_in + ci) * ih + iy) * iw + ix];
                        if v == 0.0 {
                            continue;
                        }
                        for oc in 0..c_out_g {
                            let co = gi * c_out_g + oc;
                            for ky in 0..kh {
                                let oy = (iy * sy + ky * dy) as i128 - pt;
                                if oy < 0 || (oy as usize) >= oh {
                                    continue;
                                }
                                let oy_u = oy as usize;
                                for kx in 0..kw {
                                    let ox = (ix * sx + kx * dx) as i128 - pl;
                                    if ox < 0 || (ox as usize) >= ow {
                                        continue;
                                    }
                                    let wval = wv[((ci * c_out_g + oc) * kh + ky) * kw + kx];
                                    out[((bi * c_out + co) * oh + oy_u) * ow + ox as usize] += v * wval;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(Tensor::f32(vec![n, c_out, oh, ow], out))
}

fn op_pool(x: &Tensor, attrs: &NodeAttrs, is_max: bool) -> Result<Tensor> {
    let calc_out = |in_d: usize, k: usize, s: usize, d: usize, p0: usize, p1: usize| -> Result<usize> {
        if in_d == 0 {
            return Ok(0);
        }
        let eff_k = (k as i128 - 1) * (d as i128) + 1;
        let num = (in_d as i128) + (p0 as i128) + (p1 as i128) - eff_k;
        if num < 0 {
            if attrs.ceil_mode {
                return Ok(1);
            }
            bail!("Pool output dimension negative: in={in_d}, eff_k={eff_k}, pads=({p0},{p1})");
        }
        let mut out_d = if attrs.ceil_mode {
            ((num + (s as i128) - 1) / (s as i128) + 1) as usize
        } else {
            (num / (s as i128) + 1) as usize
        };
        if attrs.ceil_mode {
            while out_d > 0 && ((out_d - 1) * s) >= (in_d + p0) {
                out_d -= 1;
            }
        }
        Ok(out_d)
    };

    if x.shape.len() == 3 {
        let (n, c, il) = (x.shape[0], x.shape[1], x.shape[2]);
        let kl = attrs.kernel_shape.first().copied().unwrap_or(1);
        let sl = attrs.strides.first().copied().unwrap_or(1);
        let dl = attrs.dilations.first().copied().unwrap_or(1);
        if kl == 0 || sl == 0 || dl == 0 {
            bail!("Pool1D kernel/stride/dilation must be > 0");
        }
        let (pl, pr) = if !attrs.pads.is_empty() {
            if attrs.pads.len() != 2 {
                bail!("Pool1D pads len {} != 2", attrs.pads.len());
            }
            (attrs.pads[0] as usize, attrs.pads[1] as usize)
        } else {
            compute_auto_pads(il, kl, sl, dl, &attrs.auto_pad)
        };
        let ol = calc_out(il, kl, sl, dl, pl, pr)?;
        let xv = x.data.floats();
        let mut out = vec![0.0f32; n * c * ol];
        for bi in 0..n {
            for ci in 0..c {
                let src = &xv[(bi * c + ci) * il..(bi * c + ci + 1) * il];
                let dst = &mut out[(bi * c + ci) * ol..(bi * c + ci + 1) * ol];
                for ox in 0..ol {
                    if is_max {
                        let mut mx = f32::NEG_INFINITY;
                        for kx in 0..kl {
                            let ix = (ox * sl + kx * dl) as isize - pl as isize;
                            if ix >= 0 && (ix as usize) < il {
                                let v = src[ix as usize];
                                if v > mx {
                                    mx = v;
                                }
                            }
                        }
                        dst[ox] = mx;
                    } else {
                        let mut sum = 0.0f32;
                        let mut cnt = 0usize;
                        for kx in 0..kl {
                            let ix = (ox * sl + kx * dl) as isize - pl as isize;
                            if ix >= 0 && (ix as usize) < il {
                                sum += src[ix as usize];
                                cnt += 1;
                            } else if attrs.count_include_pad {
                                cnt += 1;
                            }
                        }
                        dst[ox] = if cnt > 0 { sum / (cnt as f32) } else { 0.0 };
                    }
                }
            }
        }
        return Ok(Tensor::f32(vec![n, c, ol], out));
    }

    if x.shape.len() != 4 {
        bail!("Pool expects 3D NCL or 4D NCHW tensor, got {:?}", x.shape);
    }
    let (n, c, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let kh = attrs.kernel_shape.first().copied().unwrap_or(1);
    let kw = attrs.kernel_shape.get(1).copied().unwrap_or(kh);
    let sy = attrs.strides.first().copied().unwrap_or(1);
    let sx = attrs.strides.get(1).copied().unwrap_or(sy);
    let dy = attrs.dilations.first().copied().unwrap_or(1);
    let dx = attrs.dilations.get(1).copied().unwrap_or(dy);
    if kh == 0 || kw == 0 || sy == 0 || sx == 0 || dy == 0 || dx == 0 {
        bail!("Pool kernel/stride/dilation must be > 0");
    }
    let (pt, pl, pb, pr) = if !attrs.pads.is_empty() {
        if attrs.pads.len() != 4 {
            bail!("Pool pads len {} != 4", attrs.pads.len());
        }
        (
            attrs.pads[0] as usize,
            attrs.pads[1] as usize,
            attrs.pads[2] as usize,
            attrs.pads[3] as usize,
        )
    } else {
        let (t, b) = compute_auto_pads(ih, kh, sy, dy, &attrs.auto_pad);
        let (l, r) = compute_auto_pads(iw, kw, sx, dx, &attrs.auto_pad);
        (t, l, b, r)
    };
    let oh = calc_out(ih, kh, sy, dy, pt, pb)?;
    let ow = calc_out(iw, kw, sx, dx, pl, pr)?;
    let xv = x.data.floats();
    let mut out = vec![0.0f32; n * c * oh * ow];
    for bi in 0..n {
        for ci in 0..c {
            let src = &xv[(bi * c + ci) * ih * iw..(bi * c + ci + 1) * ih * iw];
            let dst = &mut out[(bi * c + ci) * oh * ow..(bi * c + ci + 1) * oh * ow];
            for oy in 0..oh {
                for ox in 0..ow {
                    if is_max {
                        let mut mx = f32::NEG_INFINITY;
                        for ky in 0..kh {
                            let iy = (oy * sy + ky * dy) as isize - pt as isize;
                            if iy < 0 || (iy as usize) >= ih {
                                continue;
                            }
                            for kx in 0..kw {
                                let ix = (ox * sx + kx * dx) as isize - pl as isize;
                                if ix < 0 || (ix as usize) >= iw {
                                    continue;
                                }
                                let v = src[(iy as usize) * iw + ix as usize];
                                if v > mx {
                                    mx = v;
                                }
                            }
                        }
                        dst[oy * ow + ox] = mx;
                    } else {
                        let mut sum = 0.0f32;
                        let mut cnt = 0usize;
                        for ky in 0..kh {
                            let iy = (oy * sy + ky * dy) as isize - pt as isize;
                            for kx in 0..kw {
                                let ix = (ox * sx + kx * dx) as isize - pl as isize;
                                if iy >= 0 && (iy as usize) < ih && ix >= 0 && (ix as usize) < iw {
                                    sum += src[(iy as usize) * iw + ix as usize];
                                    cnt += 1;
                                } else if attrs.count_include_pad {
                                    cnt += 1;
                                }
                            }
                        }
                        dst[oy * ow + ox] = if cnt > 0 { sum / (cnt as f32) } else { 0.0 };
                    }
                }
            }
        }
    }
    Ok(Tensor::f32(vec![n, c, oh, ow], out))
}

fn op_global_avg_pool(x: &Tensor) -> Result<Tensor> {
    if x.shape.len() < 3 {
        bail!("GlobalAveragePool expects >= 3D input, got {:?}", x.shape);
    }
    let (n, c) = (x.shape[0], x.shape[1]);
    let spatial: usize = x.shape[2..].iter().copied().product();
    let xv = x.data.floats();
    let mut out = vec![0.0f32; n * c];
    let inv = 1.0 / (spatial.max(1) as f32);
    for i in 0..n * c {
        let s: f32 = xv[i * spatial..(i + 1) * spatial].iter().copied().sum();
        out[i] = s * inv;
    }
    let mut out_shape = vec![n, c];
    out_shape.resize(x.shape.len(), 1);
    Ok(Tensor::f32(out_shape, out))
}

fn op_batch_norm(
    inputs: [&Tensor; 5], eps: f32, relu: bool, pool: &ECoreThreadPool, arena: &mut TensorArena,
) -> Result<Tensor> {
    let [x, scale, bias, mean, var] = inputs;
    let channels = *x.shape.get(1).context("BatchNormalization requires a channel axis")?;
    let spatial = checked_shape_numel(&x.shape[2..])?;
    let src = x.data.floats();
    let sc = scale.data.as_f32()?;
    let bs = bias.data.as_f32()?;
    let mn = mean.data.as_f32()?;
    let vr = var.data.as_f32()?;
    anyhow::ensure!([sc, bs, mn, vr].iter().all(|t| t.len() == channels), "invalid batch norm parameters");
    let mut out = arena.take_f32(src.len());
    if !src.is_empty() {
        let grain = 8192usize.div_ceil(spatial) * spatial;
        pool.for_chunks_mut(&mut out, grain, |start, dst| {
            for (i, row) in dst.chunks_exact_mut(spatial).enumerate() {
                let c = (start / spatial + i) % channels;
                let inv_std = 1.0 / (vr[c] + eps).sqrt();
                let a = sc[c] * inv_std;
                let b = bs[c] - mn[c] * a;
                let pos = start + i * spatial;
                for (y, &v) in row.iter_mut().zip(&src[pos..pos + spatial]) {
                    *y = v * a + b;
                }
            }
            if relu { relu_f32_simd(dst); }
        });
    }
    Ok(Tensor::f32(x.shape.clone(), out))
}

fn op_layer_norm(
    x: &Tensor,
    scale: &Tensor,
    bias_opt: Option<&Tensor>,
    attrs: &NodeAttrs,
    pool: &ECoreThreadPool,
) -> Result<(Tensor, Tensor, Tensor)> {
    let raw_axis = attrs.axis.unwrap_or(-1);
    let eps = attrs.epsilon;
    let ax = normalize_axis(raw_axis, x.shape.len())?;
    let bscale = broadcast_shape(&x.shape, &scale.shape)?;
    if bscale != x.shape {
        bail!(
            "LayerNormalization Scale shape {:?} not unidirectionally broadcastable to X {:?}",
            scale.shape,
            x.shape
        );
    }
    let scale_strides = broadcast_strides(&scale.shape, &x.shape);
    let bias_strides = if let Some(bt) = bias_opt {
        let bbias = broadcast_shape(&x.shape, &bt.shape)?;
        if bbias != x.shape {
            bail!(
                "LayerNormalization B shape {:?} not unidirectionally broadcastable to X {:?}",
                bt.shape,
                x.shape
            );
        }
        Some(broadcast_strides(&bt.shape, &x.shape))
    } else {
        None
    };

    let norm_sz: usize = x.shape[ax..].iter().copied().product();
    let outer: usize = x.shape[..ax].iter().copied().product();
    let xv = x.data.floats();
    let w = scale.data.as_f32()?;
    let b = bias_opt.map(|t| t.data.as_f32()).transpose()?;

    let mut stat_shape = x.shape.clone();
    for d in &mut stat_shape[ax..] {
        *d = 1;
    }
    let mut means = vec![0.0f32; outer];
    let mut inv_stds = vec![0.0f32; outer];
    let mut out = vec![0.0f32; xv.len()];

    // Fast path: scale/bias strictly broadcast along trailing axes `x.shape[ax..]`
    // (all standard Transformer LayerNorms), never misapplying outer-axis shapes like `[B, 1]`.
    let is_trailing_norm_shape = |s: &[usize], tail: &[usize]| -> bool {
        if s.len() < tail.len() {
            return false;
        }
        let lead = s.len() - tail.len();
        s[..lead].iter().all(|&d| d == 1) && &s[lead..] == tail
    };
    let tail_shape = &x.shape[ax..];
    let simple_1d = norm_sz > 0
        && w.len() == norm_sz
        && is_trailing_norm_shape(&scale.shape, tail_shape)
        && bias_opt.map_or(true, |bt| {
            b.is_some_and(|bv| bv.len() == norm_sz) && is_trailing_norm_shape(&bt.shape, tail_shape)
        });
    if simple_1d {
        let out_ptr = out.as_mut_ptr() as usize;
        let mean_ptr = means.as_mut_ptr() as usize;
        let std_ptr = inv_stds.as_mut_ptr() as usize;
        let src = xv.as_ref();
        let run = |o0: usize, o1: usize| {
            let inv_n = 1.0f64 / (norm_sz as f64);
            for o in o0..o1 {
                let base = o * norm_sz;
                let slice = &src[base..base + norm_sz];
                let mean = slice.iter().map(|&v| v as f64).sum::<f64>() * inv_n;
                let var = slice
                    .iter()
                    .map(|&v| {
                        let d = (v as f64) - mean;
                        d * d
                    })
                    .sum::<f64>()
                    * inv_n;
                let inv_std = 1.0f64 / (var + eps as f64).sqrt();
                unsafe {
                    *(mean_ptr as *mut f32).add(o) = mean as f32;
                    *(std_ptr as *mut f32).add(o) = inv_std as f32;
                }
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(base), norm_sz)
                };
                let mf = mean as f32;
                let isf = inv_std as f32;
                if let Some(bv) = b {
                    for inn in 0..norm_sz {
                        dst[inn] = (slice[inn] - mf) * isf * w[inn] + bv[inn];
                    }
                } else {
                    for inn in 0..norm_sz {
                        dst[inn] = (slice[inn] - mf) * isf * w[inn];
                    }
                }
            }
        };
        if outer >= 32 && xv.len() >= 16_384 && pool.worker_count() > 1 {
            pool.parallel_for(outer, 16, run);
        } else {
            run(0, outer);
        }
        return Ok((
            Tensor::f32(x.shape.clone(), out),
            Tensor::f32(stat_shape.clone(), means),
            Tensor::f32(stat_shape, inv_stds),
        ));
    }

    let rank = x.shape.len();
    let mut coords = vec![0usize; rank];
    for o in 0..outer {
        let base = o * norm_sz;
        let slice = &xv[base..base + norm_sz];
        if norm_sz == 0 {
            means[o] = f32::NAN;
            inv_stds[o] = f32::NAN;
            continue;
        }
        let inv_n = 1.0f64 / (norm_sz as f64);
        let mean = slice.iter().map(|&v| v as f64).sum::<f64>() * inv_n;
        let var = slice
            .iter()
            .map(|&v| {
                let d = (v as f64) - mean;
                d * d
            })
            .sum::<f64>()
            * inv_n;
        let inv_std = 1.0f64 / (var + eps as f64).sqrt();
        means[o] = mean as f32;
        inv_stds[o] = inv_std as f32;

        // Decode outer coords
        let mut rem = o;
        for d in (0..ax).rev() {
            coords[d] = rem % x.shape[d];
            rem /= x.shape[d];
        }
        for d in &mut coords[ax..] {
            *d = 0;
        }
        for inn in 0..norm_sz {
            let mut s_off = 0usize;
            let mut b_off = 0usize;
            for d in 0..rank {
                s_off += coords[d] * scale_strides[d];
                if let Some(ref bs) = bias_strides {
                    b_off += coords[d] * bs[d];
                }
            }
            let normed = ((slice[inn] as f64) - mean) * inv_std;
            let mut y = (normed as f32) * w[s_off];
            if let Some(bv) = b {
                y += bv[b_off];
            }
            out[base + inn] = y;
            for d in (ax..rank).rev() {
                coords[d] += 1;
                if coords[d] < x.shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
    }
    Ok((
        Tensor::f32(x.shape.clone(), out),
        Tensor::f32(stat_shape.clone(), means),
        Tensor::f32(stat_shape, inv_stds),
    ))
}

fn op_softmax(
    x: &Tensor,
    axis_opt: Option<i64>,
    opset_version: i64,
    pool: &ECoreThreadPool,
    arena: &mut TensorArena,
) -> Result<Tensor> {
    let legacy_2d = opset_version > 0 && opset_version < 13;
    let default_axis = if legacy_2d { 1 } else { -1 };
    let ax = normalize_axis(axis_opt.unwrap_or(default_axis), x.shape.len())?;
    let xv = x.data.floats();
    let src = xv.as_ref();
    let mut out = arena.take_f32(src.len());
    if legacy_2d {
        // ONNX opset < 13: coerce shape to [prod(0..ax), prod(ax..)] and softmax across rows.
        let outer: usize = x.shape[..ax].iter().copied().product();
        let dim: usize = x.shape[ax..].iter().copied().product();
        let ptr = out.as_mut_ptr() as usize;
        let run = |o0: usize, o1: usize| {
            for o in o0..o1 {
                let row = unsafe {
                    std::slice::from_raw_parts_mut((ptr as *mut f32).add(o * dim), dim)
                };
                row.copy_from_slice(&src[o * dim..(o + 1) * dim]);
                softmax_f32_simd(row);
            }
        };
        if outer >= 32 && out.len() >= 16_384 && pool.worker_count() > 1 {
            let grain = (outer / pool.worker_count()).max(8);
            pool.parallel_for(outer, grain, run);
        } else {
            run(0, outer);
        }
    } else {
        let outer: usize = x.shape[..ax].iter().copied().product();
        let dim = x.shape[ax];
        let inner: usize = x.shape[ax + 1..].iter().copied().product();
        if inner == 1 {
            let ptr = out.as_mut_ptr() as usize;
            let run = |o0: usize, o1: usize| {
                for o in o0..o1 {
                    let row = unsafe {
                        std::slice::from_raw_parts_mut((ptr as *mut f32).add(o * dim), dim)
                    };
                    row.copy_from_slice(&src[o * dim..(o + 1) * dim]);
                    softmax_f32_simd(row);
                }
            };
            if outer >= 32 && out.len() >= 16_384 && pool.worker_count() > 1 {
                let grain = (outer / pool.worker_count()).max(8);
                pool.parallel_for(outer, grain, run);
            } else {
                run(0, outer);
            }
        } else {
            out.copy_from_slice(src);
            let mut buf = vec![0.0f32; dim];
            for o in 0..outer {
                for inn in 0..inner {
                    let base = o * dim * inner + inn;
                    for d in 0..dim {
                        buf[d] = out[base + d * inner];
                    }
                    softmax_f32_simd(&mut buf);
                    for d in 0..dim {
                        out[base + d * inner] = buf[d];
                    }
                }
            }
        }
    }
    Ok(Tensor::f32(x.shape.clone(), out))
}

#[derive(Clone, Copy)]
enum ReduceKind {
    Mean,
    Sum,
    Max,
    Prod,
    L2,
}

fn op_reduce(
    x: &Tensor,
    axes_in: Option<&Tensor>,
    attrs: &NodeAttrs,
    kind: ReduceKind,
) -> Result<Tensor> {
    let rank = x.shape.len();
    let raw_axes: Option<Vec<i64>> = if let Some(at) = axes_in {
        Some(at.data.to_i64_vec())
    } else if !attrs.axes.is_empty() {
        Some(attrs.axes.clone())
    } else {
        None
    };

    let reduce_dims: HashSet<usize> = match raw_axes {
        Some(list) if !list.is_empty() => list
            .into_iter()
            .map(|a| normalize_axis(a, rank))
            .collect::<Result<HashSet<_>>>()?,
        Some(_) if attrs.noop_with_empty_axes != 0 => {
            return Ok(x.clone());
        }
        _ => (0..rank).collect(),
    };

    let keepdims = attrs.keepdims != 0;
    let mut out_shape = Vec::new();
    for (d, &sz) in x.shape.iter().enumerate() {
        if reduce_dims.contains(&d) {
            if keepdims {
                out_shape.push(1);
            }
        } else {
            out_shape.push(sz);
        }
    }
    let out_n = shape_numel(&out_shape);
    let reduce_count: usize = x
        .shape
        .iter()
        .enumerate()
        .filter(|(d, _)| reduce_dims.contains(d))
        .map(|(_, &sz)| sz)
        .product();

    // Preserve integer ReduceProd / ReduceSum (used by Shape chains).
    if matches!(kind, ReduceKind::Prod | ReduceKind::Sum)
        && matches!(x.data, TensorData::I64(_) | TensorData::I32(_))
    {
        let xv = x.data.to_i64_vec();
        let init = if matches!(kind, ReduceKind::Prod) { 1i64 } else { 0i64 };
        let mut out = vec![init; out_n];
        let mut out_strides_full = vec![0usize; rank];
        let mut cur_stride = 1usize;
        for d in (0..rank).rev() {
            if !reduce_dims.contains(&d) {
                out_strides_full[d] = cur_stride;
                cur_stride *= x.shape[d];
            }
        }
        let mut idx = vec![0usize; rank];
        for &val in xv.iter() {
            let mut o_off = 0usize;
            for d in 0..rank {
                o_off += idx[d] * out_strides_full[d];
            }
            match kind {
                ReduceKind::Prod => out[o_off] *= val,
                ReduceKind::Sum => out[o_off] += val,
                _ => unreachable!(),
            }
            for d in (0..rank).rev() {
                idx[d] += 1;
                if idx[d] < x.shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        return Ok(if matches!(x.data, TensorData::I64(_)) {
            Tensor::i64(out_shape, out)
        } else {
            Tensor::i32(out_shape, out.into_iter().map(|v| v as i32).collect())
        });
    }

    let xv = x.data.floats();
    let init = match kind {
        ReduceKind::Prod => 1.0f32,
        ReduceKind::Max => f32::NEG_INFINITY,
        _ => 0.0f32,
    };
    let mut out = vec![init; out_n];
    // A contiguous set of reduction axes has a single inner stride.
    // Loop over the reduced dimension in source order, vectorizing only
    // independent output lanes. Never reassociate a floating point sum.
    if let (Some(&first), Some(&last)) = (reduce_dims.iter().min(), reduce_dims.iter().max()) {
        if last - first + 1 == reduce_dims.len() && out_n != 0 && reduce_count != 0 {
            let inner = shape_numel(&x.shape[last + 1..]);
            let inv = 1.0 / reduce_count as f32;
            for (dst, src) in out.chunks_exact_mut(inner).zip(xv.chunks_exact(reduce_count * inner)) {
                if inner == 1 {
                    let mut sum = init;
                    for &v in src {
                        match kind {
                            ReduceKind::Sum | ReduceKind::Mean => sum += v,
                            ReduceKind::Prod => sum *= v,
                            ReduceKind::Max => if v > sum { sum = v; },
                            ReduceKind::L2 => sum += v * v,
                        }
                    }
                    dst[0] = sum;
                } else {
                    for row in src.chunks_exact(inner) {
                        for (y, &v) in dst.iter_mut().zip(row) {
                            match kind {
                                ReduceKind::Sum | ReduceKind::Mean => *y += v,
                                ReduceKind::Prod => *y *= v,
                                ReduceKind::Max => if v > *y { *y = v; },
                                ReduceKind::L2 => *y += v * v,
                            }
                        }
                    }
                }
                match kind {
                    ReduceKind::Mean => dst.iter_mut().for_each(|v| *v *= inv),
                    ReduceKind::L2 => dst.iter_mut().for_each(|v| *v = v.sqrt()),
                    _ => {}
                }
            }
            return Ok(Tensor::f32(out_shape, out));
        }
    }
    let mut out_strides_full = vec![0usize; rank];
    let mut cur_stride = 1usize;
    for d in (0..rank).rev() {
        if !reduce_dims.contains(&d) {
            out_strides_full[d] = cur_stride;
            cur_stride *= x.shape[d];
        }
    }
    let mut idx = vec![0usize; rank];
    for &val in xv.iter() {
        let mut o_off = 0usize;
        for d in 0..rank {
            o_off += idx[d] * out_strides_full[d];
        }
        match kind {
            ReduceKind::Sum | ReduceKind::Mean => out[o_off] += val,
            ReduceKind::Prod => out[o_off] *= val,
            ReduceKind::Max => {
                if val > out[o_off] {
                    out[o_off] = val;
                }
            }
            ReduceKind::L2 => out[o_off] += val * val,
        }
        for d in (0..rank).rev() {
            idx[d] += 1;
            if idx[d] < x.shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    match kind {
        ReduceKind::Mean => {
            let inv = 1.0 / (reduce_count.max(1) as f32);
            for v in &mut out {
                *v *= inv;
            }
        }
        ReduceKind::L2 => {
            for v in &mut out {
                *v = v.sqrt();
            }
        }
        _ => {}
    }
    Ok(Tensor::f32(out_shape, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_plan_skips_unrequested_tower_and_preserves_shared_values() {
        let n = |src, dst| CompiledNode {
            packed: PackedProjection::default(),
            op_type: "Relu".into(), inputs: vec![Some(src)], outputs: vec![Some(dst)],
            attrs: NodeAttrs::default(),
        };
        let s = NativeOnnxSession {
            pool: Arc::new(ECoreThreadPool::new(Some(1))),
            opset_version: 18,
            name_to_id: [("x", 0), ("missing", 1), ("mid", 2), ("aux", 3), ("main", 4), ("alias", 4)]
                .into_iter().map(|(k, v)| (k.into(), v)).collect(),
            input_names: Vec::new(), output_names: Vec::new(), unique_ops: Vec::new(),
            constants: vec![None; 5], nodes: vec![n(0, 2), n(1, 3), n(2, 4)], num_tensors: 5,
            plan: Mutex::new(None), scratch: Mutex::new(SessionScratch::default()),
        };
        let x = [OnnxInput::F32 { name: "x", data: &[-1.0, 0.25], shape: &[2] }];
        let plan = s.output_plan(&["main"]).unwrap();
        assert_eq!(plan.steps.len(), 2);
        assert!(!plan.inputs[1]);
        assert!(Arc::ptr_eq(&plan, &s.output_plan(&["alias"]).unwrap()));
        assert_eq!(s.run_f32_outputs(&x, &["main", "mid", "alias"]).unwrap(), vec![vec![0.0, 0.25]; 3]);
        assert!(s.run_f32_outputs(&x, &["aux"]).is_err());
        assert!(s.run_cancellable(&x, &["main"], &|| true).is_err());
        assert_eq!(s.run_f32_outputs(&x, &["alias"]).unwrap()[0], [0.0, 0.25]);
        let data = TensorData::packed_f32(vec![1.; 8]);
        assert_eq!(data.floats().as_ptr(), data.clone().floats().as_ptr());
    }

    #[test]
    fn new_2026_ops_unit_correctness() {
        // 1. Greater / GreaterOrEqual / Mod
        let a = Tensor::i64(vec![4], vec![-5, 0, 5, 7]);
        let b = Tensor::i64(vec![4], vec![3, 0, 5, 4]);
        let ge = compare_op(&a, &b, CmpOp::GreaterOrEqual).unwrap();
        assert_eq!(ge.data.to_bool_vec(), vec![false, true, true, true]);
        let gt = compare_op(&a, &b, CmpOp::Greater).unwrap();
        assert_eq!(gt.data.to_bool_vec(), vec![false, false, false, true]);
        let m_floor = op_mod(&Tensor::i64(vec![2], vec![-1, 7]), &Tensor::i64(vec![1], vec![4]), 0).unwrap();
        assert_eq!(m_floor.data.to_i64_vec(), vec![3, 3]);
        let m_c = op_mod(&Tensor::i64(vec![2], vec![-1, 7]), &Tensor::i64(vec![1], vec![4]), 1).unwrap();
        assert_eq!(m_c.data.to_i64_vec(), vec![-1, 3]);

        // 2. Trilu (upper=1, k=1)
        let mat = Tensor::f32(vec![1, 3, 3], vec![1., 2., 3., 4., 5., 6., 7., 8., 9.]);
        let tri = op_trilu(&mat, Some(&Tensor::i64(vec![], vec![1])), 1).unwrap();
        assert_eq!(tri.data.to_f32_vec(), vec![0., 2., 3., 0., 0., 6., 0., 0., 0.]);

        // 3. ScatterND
        let data = Tensor::f32(vec![2, 3], vec![0.0; 6]);
        let indices = Tensor::i64(vec![2, 2], vec![0, 1, 1, -1]);
        let updates = Tensor::f32(vec![2], vec![5.0, 9.0]);
        let sc = op_scatter_nd(&data, &indices, &updates, "none").unwrap();
        assert_eq!(sc.data.to_f32_vec(), vec![0.0, 5.0, 0.0, 0.0, 0.0, 9.0]);

        // 4. ArgMax (axis=-1, keepdims=0)
        let logits = Tensor::f32(vec![2, 3], vec![0.1, 0.9, 0.2, 5.0, 1.0, 2.0]);
        let mut am_attrs = NodeAttrs::default();
        am_attrs.axis = Some(-1);
        am_attrs.keepdims = 0;
        let am = op_argmax(&logits, &am_attrs, ECoreThreadPool::global()).unwrap();
        assert_eq!(am.shape, vec![2]);
        assert_eq!(am.data.to_i64_vec(), vec![1, 0]);

        // 5. 3D AveragePool with ceil_mode=true (WeSpeaker CAM++)
        let seq = Tensor::f32(vec![1, 1, 5], vec![1.0, 3.0, 5.0, 7.0, 9.0]);
        let mut p_attrs = NodeAttrs::default();
        p_attrs.kernel_shape = vec![2];
        p_attrs.strides = vec![2];
        p_attrs.pads = vec![0, 0];
        p_attrs.ceil_mode = true;
        let pooled = op_pool(&seq, &p_attrs, false).unwrap();
        assert_eq!(pooled.shape, vec![1, 1, 3]);
        assert_eq!(pooled.data.to_f32_vec(), vec![2.0, 6.0, 9.0]);
    }

    #[test]
    fn onnx_simd_soundness_edge_cases() {
        let pool = ECoreThreadPool::new(Some(1));
        let mut arena = TensorArena::default();

        // 1. Empty integer binary_op must preserve I64 / I32 dtype (never degrade to F32).
        let empty_i64 = Tensor::i64(vec![0, 4], Vec::new());
        let one_i64 = Tensor::i64(vec![1], vec![1]);
        let res_i64 = binary_op(&empty_i64, &one_i64, BinOp::Add, &pool, &mut arena).unwrap();
        assert!(matches!(res_i64.data, TensorData::I64(_)));
        assert_eq!(res_i64.shape, vec![0, 4]);

        let empty_i32 = Tensor::i32(vec![0], Vec::new());
        let one_i32 = Tensor::i32(vec![1], vec![2]);
        let res_i32 = binary_op(&empty_i32, &one_i32, BinOp::Sub, &pool, &mut arena).unwrap();
        assert!(matches!(res_i32.data, TensorData::I32(_)));

        // 2. LayerNorm with outer-axis scale [4, 1] must NOT take simple_1d fast path.
        let x = Tensor::f32(
            vec![4, 4],
            vec![
                1.0, 2.0, 3.0, 4.0,
                1.0, 2.0, 3.0, 4.0,
                1.0, 2.0, 3.0, 4.0,
                1.0, 2.0, 3.0, 4.0,
            ],
        );
        let scale = Tensor::f32(vec![4, 1], vec![1.0, 2.0, 3.0, 4.0]);
        let mut ln_attrs = NodeAttrs::default();
        ln_attrs.axis = Some(-1);
        ln_attrs.epsilon = 1e-5;
        let (ln_y, _, _) = op_layer_norm(&x, &scale, None, &ln_attrs, &pool).unwrap();
        let yv = ln_y.data.to_f32_vec();
        // Row 1 must be 2x Row 0, Row 3 must be 4x Row 0.
        for c in 0..4 {
            assert!((yv[4 + c] - 2.0 * yv[c]).abs() < 1e-4);
            assert!((yv[12 + c] - 4.0 * yv[c]).abs() < 1e-4);
        }

        // 3. Upfront bounds checks return Err cleanly instead of panicking.
        assert!(op_transpose(&x, &[0, 5], &pool, &mut arena).is_err());
        assert!(op_transpose(&x, &[1, 1], &pool, &mut arena).is_err());

        let sc_data = Tensor::f32(vec![3, 2], vec![0.0; 6]);
        let sc_idx = Tensor::i64(vec![2, 1], vec![0, 2]);
        let sc_upd_short = Tensor::f32(vec![1, 2], vec![1.0, 2.0]);
        assert!(op_scatter_nd(&sc_data, &sc_idx, &sc_upd_short, "none").is_err());

        let qx = Tensor::f32(vec![1, 4], vec![0.1, 0.2, 0.3, 0.4]);
        let qs = Tensor::f32(vec![4], vec![0.1, 0.1, 0.1, 0.1]);
        let bad_zp = Tensor::u8(vec![2], vec![0, 0]);
        assert!(op_quantize_linear(
            &QdqArgs { x: &qx, scale: &qs, zp: Some(&bad_zp), axis: Some(1) },
            &pool,
            &mut arena
        )
        .is_err());

        // 4. Nested If referencing an enclosing If branch intermediate compiles to the enclosing scope ID.
        let inner_then = RawGraph {
            nodes: vec![RawNode {
                op_type: "Add".into(),
                inputs: vec!["outer_mid".into(), "outer_mid".into()],
                outputs: vec!["inner_out".into()],
                attrs: NodeAttrs::default(),
            }],
            inits: HashMap::new(),
            input_names: Vec::new(),
            output_names: vec!["inner_out".into()],
        };
        let inner_else = RawGraph {
            nodes: Vec::new(),
            inits: HashMap::new(),
            input_names: Vec::new(),
            output_names: vec!["outer_mid".into()],
        };
        let mut inner_if_attrs = NodeAttrs::default();
        inner_if_attrs.then_raw = Some(Box::new(inner_then));
        inner_if_attrs.else_raw = Some(Box::new(inner_else));
        let outer_branch = RawGraph {
            nodes: vec![
                RawNode {
                    op_type: "Relu".into(),
                    inputs: vec!["top_in".into()],
                    outputs: vec!["outer_mid".into()],
                    attrs: NodeAttrs::default(),
                },
                RawNode {
                    op_type: "If".into(),
                    inputs: vec!["cond2".into()],
                    outputs: vec!["final_out".into()],
                    attrs: inner_if_attrs,
                },
            ],
            inits: HashMap::new(),
            input_names: Vec::new(),
            output_names: vec!["final_out".into()],
        };
        let mut name_to_id = HashMap::new();
        let mut constants = Vec::new();
        let aliases = HashMap::new();
        let mut branch_counter = 0usize;
        let mut ctx = CompileCtx {
            pool: &pool,
            name_to_id: &mut name_to_id,
            constants: &mut constants,
            outer_aliases: &aliases,
            enclosing_scopes: Vec::new(),
            branch_counter: &mut branch_counter,
        };
        let (compiled, outer_deps) = compile_subgraph(outer_branch, &mut ctx).unwrap();
        let mid_id = compiled.nodes[0].outputs[0].expect("outer_mid output id");
        let nested_if = compiled.nodes[1]
            .attrs
            .if_compiled
            .as_ref()
            .expect("nested compiled if");
        // Inner branch MUST reference enclosing branch's scoped `mid_id`, not an unscoped top-level slot!
        assert_eq!(nested_if.then_branch.nodes[0].inputs[0], Some(mid_id));
        assert_eq!(nested_if.else_branch.outputs[0], Some(mid_id));
        assert!(nested_if.outer_deps.contains(&mid_id));
        // Outer branch's own `outer_deps` must NOT leak its local `mid_id` upward.
        assert!(!outer_deps.contains(&mid_id));

        // 5. op_mod integer branch must not panic on i64::MIN % -1 (fmod=1 and fmod=0).
        let min_t = Tensor::i64(vec![2], vec![i64::MIN, -7]);
        let neg_one = Tensor::i64(vec![2], vec![-1, 3]);
        let mod_fmod1 = op_mod(&min_t, &neg_one, 1).unwrap();
        assert_eq!(mod_fmod1.data.to_i64_vec(), vec![0, -1]);
        let mod_fmod0 = op_mod(&min_t, &neg_one, 0).unwrap();
        assert_eq!(mod_fmod0.data.to_i64_vec(), vec![0, 2]);

        // 6. op_matmul_nbits rejects rank-0 A, g_idx.is_some(), and short buffers cleanly.
        let mut nb_attrs = NodeAttrs::default();
        nb_attrs.nbits_bits = 4;
        nb_attrs.nbits_k = 4;
        nb_attrs.nbits_n = 2;
        nb_attrs.nbits_block_size = 4;
        let scalar_a = Tensor::f32(vec![], vec![1.0]);
        let valid_a = Tensor::f32(vec![1, 4], vec![1.0; 4]);
        let valid_b = Tensor::u8(vec![2, 1, 2], vec![0u8; 4]);
        let valid_s = Tensor::f32(vec![2, 1], vec![1.0; 2]);
        let g_idx = Tensor::i32(vec![4], vec![0, 0, 0, 0]);
        let run = |a, b, g_idx| {
            let args = NBitsInputs { a, b, scales: &valid_s, zp_opt: None, g_idx, bias_opt: None };
            op_matmul_nbits(args, &nb_attrs, &pool, &mut TensorArena::default(), None)
        };
        assert!(run(&scalar_a, &valid_b, None).is_err());
        assert!(run(&valid_a, &valid_b, Some(&g_idx)).is_err());
        let short_b = Tensor::u8(vec![1], vec![0u8]);
        assert!(run(&valid_a, &short_b, None).is_err());

        // 7. op_range near i64::MAX does not overflow/panic; non-finite float delta returns Err.
        let r_start = Tensor::i64(vec![1], vec![i64::MAX - 2]);
        let r_limit = Tensor::i64(vec![1], vec![i64::MAX]);
        let r_delta = Tensor::i64(vec![1], vec![5]);
        let r_out = op_range(&r_start, &r_limit, &r_delta).unwrap();
        assert_eq!(r_out.data.to_i64_vec(), vec![i64::MAX - 2]);
        let nan_t = Tensor::f32(vec![1], vec![f32::NAN]);
        let one_f = Tensor::f32(vec![1], vec![1.0]);
        assert!(op_range(&one_f, &nan_t, &one_f).is_err());

        // 8. Subgraph-local definitions must NOT be shadowed by outer Identity aliases.
        let mut outer_aliases = HashMap::new();
        outer_aliases.insert("shared_nm".to_string(), "outer_target".to_string());
        let sg_shadow = RawGraph {
            nodes: vec![
                RawNode {
                    op_type: "Relu".into(),
                    inputs: vec!["top_x".into()],
                    outputs: vec!["shared_nm".into()],
                    attrs: NodeAttrs::default(),
                },
                RawNode {
                    op_type: "Abs".into(),
                    inputs: vec!["shared_nm".into()],
                    outputs: vec!["sg_out".into()],
                    attrs: NodeAttrs::default(),
                },
            ],
            inits: HashMap::new(),
            input_names: Vec::new(),
            output_names: vec!["sg_out".into()],
        };
        let mut n2i = HashMap::new();
        let mut consts = Vec::new();
        let mut bc = 0usize;
        let mut sg_ctx = CompileCtx {
            pool: &pool,
            name_to_id: &mut n2i,
            constants: &mut consts,
            outer_aliases: &outer_aliases,
            enclosing_scopes: Vec::new(),
            branch_counter: &mut bc,
        };
        let (sg_comp, _) = compile_subgraph(sg_shadow, &mut sg_ctx).unwrap();
        assert_eq!(
            sg_comp.nodes[1].inputs[0], sg_comp.nodes[0].outputs[0],
            "outer alias must not shadow subgraph-local tensor definition"
        );
    }

    #[test]
    #[ignore = "requires local model weights (run with --release -- --ignored)"]
    fn test_real_onnx_models_load_and_verify_supported_ops() {
        let Ok(body_dir) = std::env::var("WIFE_BODY_MODELS_DIR") else {
            return;
        };
        let body_root = Path::new(&body_dir);
        let models = [
            r"asr\firered-vad\model.onnx",
            r"asr\campplus\campplus.onnx",
            r"asr\turnsense-v1.1\model_int8.onnx",
            r"asr\livekit-turn\model_q8.onnx",
            r"asr\sensevoice-onnx\model.int8.onnx",
            r"asr\ced-audio-tagging\model.onnx",
            r"asr\emotion2vec-plus-large\emotion2vec_plus_large.onnx",
            r"asr\qwen3-asr-0.6b-onnx\encoder.int4.onnx",
            r"asr\qwen3-asr-0.6b-onnx\decoder_merged.int4.onnx",
            r"ocr\pp-ocrv6-small\PP-OCRv6_small_det_onnx\inference.onnx",
            r"ocr\pp-ocrv6-small\PP-OCRv6_small_rec_onnx\inference.onnx",
            r"vision_semantic\siglip2-base-patch16-224\ba1f3b0843f24bc5417d38e19c37b287d719b2f4\ONNX-Q4\model_q4.onnx",
        ];
        for rel in models {
            let p = body_root.join(rel);
            if !p.is_file() {
                continue;
            }
            let sess = NativeOnnxSession::load(&p, 4)
                .unwrap_or_else(|e| panic!("failed to load {}: {e}", p.display()));
            println!(
                "[ONNX SIMD] loaded {} | active_nodes={} | ops={}",
                p.file_name().unwrap().to_string_lossy(),
                sess.node_count(),
                sess.unique_ops().len()
            );
            assert!(sess.node_count() > 0);
        }
    }

    #[test]
    #[ignore = "requires local model weights (run with --release -- --ignored)"]
    fn test_real_ocr_det_inference_finite() {
        let Ok(body_dir) = std::env::var("WIFE_BODY_MODELS_DIR") else {
            return;
        };
        let p = Path::new(&body_dir).join(r"ocr\pp-ocrv6-small\PP-OCRv6_small_det_onnx\inference.onnx");
        if !p.is_file() {
            return;
        }
        let sess = NativeOnnxSession::load(&p, 4).expect("load PP-OCRv6 det");
        let input = vec![0.1f32; 1 * 3 * 64 * 64];
        let t0 = std::time::Instant::now();
        let outs = sess
            .run_f32_outputs(
                &[OnnxInput::F32 {
                    name: "x",
                    data: &input,
                    shape: &[1, 3, 64, 64],
                }],
                &["fetch_name_0"],
            )
            .expect("run PP-OCRv6 det");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(outs[0].len(), 64 * 64);
        assert!(outs[0].iter().all(|v| v.is_finite()));
        println!("[ONNX SIMD PP-OCRv6 det 64x64] len={} latency={ms:.2} ms first={:.5}", outs[0].len(), outs[0][0]);
    }

    #[test]
    #[ignore = "requires local model weights (run with --release -- --ignored)"]
    fn test_real_ocr_rec_inference_finite() {
        let Ok(body_dir) = std::env::var("WIFE_BODY_MODELS_DIR") else {
            return;
        };
        let p = Path::new(&body_dir).join(r"ocr\pp-ocrv6-small\PP-OCRv6_small_rec_onnx\inference.onnx");
        if !p.is_file() {
            return;
        }
        let sess = NativeOnnxSession::load(&p, 4).expect("load PP-OCRv6 rec");
        let input = vec![0.1f32; 1 * 3 * 48 * 160];
        let t0 = std::time::Instant::now();
        let outs = sess
            .run_f32_outputs(
                &[OnnxInput::F32 {
                    name: "x",
                    data: &input,
                    shape: &[1, 3, 48, 160],
                }],
                &["fetch_name_0"],
            )
            .expect("run PP-OCRv6 rec");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(!outs[0].is_empty());
        assert!(outs[0].iter().all(|v| v.is_finite()));
        println!("[ONNX SIMD PP-OCRv6 rec 48x160] len={} latency={ms:.2} ms", outs[0].len());
    }

    #[test]
    #[ignore = "requires staged TurnSense v1.1, SenseVoiceSmall, and SigLIP2 ONNX-Q4 models"]
    fn test_real_turnsense_sensevoice_siglip2_forward() {
        let body_root = std::env::var_os("WIFE_BODY_MODELS_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));

        // 1. TurnSense v1.1 (INT8 MatMulInteger u8 x i8 + LayerNorm + FSMN DepthwiseConv1D + Gelu)
        let ts_p = body_root.join(r"asr\turnsense-v1.1\model_int8.onnx");
        assert!(ts_p.is_file(), "missing {}", ts_p.display());
        {
            let sess = NativeOnnxSession::load(&ts_p, 8).expect("load TurnSense");
            let feats = vec![0.05f32; 1 * 8 * 560];
            let lens = [8i64];
            let t0 = std::time::Instant::now();
            let outs = sess
                .run_f32_outputs(
                    &[
                        OnnxInput::F32 { name: "feats", data: &feats, shape: &[1, 8, 560] },
                        OnnxInput::I64 { name: "feat_lengths", data: &lens, shape: &[1] },
                    ],
                    &["logits"],
                )
                .expect("run TurnSense");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(outs[0].len(), 3);
            assert!(outs[0].iter().all(|v| v.is_finite()));
            println!("[ONNX SIMD TurnSense T=8] probs={:?} latency={ms:.2} ms", outs[0]);
        }

        // 2. SenseVoiceSmall (UINT8 MatMulInteger u8 x u8 + FSMN DepthwiseConv1D + CTC logits)
        let sv_p = body_root.join(r"asr\sensevoice-onnx\model.int8.onnx");
        assert!(sv_p.is_file(), "missing {}", sv_p.display());
        {
            let sess = NativeOnnxSession::load(&sv_p, 8).expect("load SenseVoiceSmall");
            let feats = vec![0.05f32; 1 * 8 * 560];
            let x_len = [8i32];
            let lang = [0i32];
            let tnorm = [14i32];
            let t0 = std::time::Instant::now();
            let outs = sess
                .run_f32_outputs(
                    &[
                        OnnxInput::F32 { name: "x", data: &feats, shape: &[1, 8, 560] },
                        OnnxInput::I32 { name: "x_length", data: &x_len, shape: &[1] },
                        OnnxInput::I32 { name: "language", data: &lang, shape: &[1] },
                        OnnxInput::I32 { name: "text_norm", data: &tnorm, shape: &[1] },
                    ],
                    &["logits"],
                )
                .expect("run SenseVoiceSmall");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(!outs[0].is_empty());
            assert!(outs[0].iter().all(|v| v.is_finite()));
            println!("[ONNX SIMD SenseVoice T=8] len={} latency={ms:.2} ms", outs[0].len());
        }

        // 3. SigLIP2 ONNX-Q4 (com.microsoft::MatMulNBits 4-bit + ReduceL2 -> 768-d image_embeds)
        let sg_p = body_root.join(r"vision_semantic\siglip2-base-patch16-224\ba1f3b0843f24bc5417d38e19c37b287d719b2f4\ONNX-Q4\model_q4.onnx");
        assert!(sg_p.is_file(), "missing {}", sg_p.display());
        {
            let sess = NativeOnnxSession::load(&sg_p, 8).expect("load SigLIP2 Q4");
            let ids = [0i64];
            let px = vec![0.1f32; 1 * 3 * 224 * 224];
            let t0 = std::time::Instant::now();
            let outs = sess
                .run_f32_outputs(
                    &[
                        OnnxInput::I64 { name: "input_ids", data: &ids, shape: &[1, 1] },
                        OnnxInput::F32 { name: "pixel_values", data: &px, shape: &[1, 3, 224, 224] },
                    ],
                    &["image_embeds"],
                )
                .expect("run SigLIP2 Q4");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(!outs[0].is_empty());
            assert!(outs[0].iter().all(|v| v.is_finite()));
            assert!(sess.output_plan(&["image_embeds"]).unwrap().steps.len() < sess.node_count());
            let image = OnnxInput::F32 {
                name: "pixel_values",
                data: &px,
                shape: &[1, 3, 224, 224],
            };
            assert_eq!(outs, sess.run_f32_outputs(&[image], &["image_embeds"]).unwrap());
            println!("[ONNX SIMD SigLIP2 Q4 224x224] dim={} latency={ms:.2} ms", outs[0].len());
        }
    }
}
