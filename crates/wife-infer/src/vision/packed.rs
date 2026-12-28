//! Transfer W4M Q6_K matrices in their stored representation. Decode on
//! the vision stream into the same FP32 weights as the host reference.
//! The immutable model owner binds these ranges to a single allocation.

use super::{Qwen4VitWeightsF32, VisionCache};
use crate::cuda_ffi::{
    check_rt, cudaMemcpyAsync, qwen4_dequant_q6k_to_f32, CudaStream, DeviceBuffer,
    PinnedMappedBuffer, CUDA_MEMCPY_HOST_TO_DEVICE,
};
use crate::qwen4_runner::{decode_desc_f32, read_vision_layers};
use crate::w4m::{W4mFile, WeightCodec};
use anyhow::{ensure, Context, Result};
use std::{borrow::Cow, collections::HashMap, sync::Arc};

struct Range {
    offset: usize,
    len: usize,
    q6: bool,
}

pub(super) struct Source {
    index: HashMap<(usize, usize), Range>,
    host: PinnedMappedBuffer<u8>,
    max_raw: usize,
}

impl VisionCache {
    /// Load the CPU reference and the compact DMA source in one traversal.
    /// The pinned allocation outlives Game-mode device scratch.
    pub fn load(w4m: &W4mFile) -> Result<Option<(Arc<Qwen4VitWeightsF32>, Self)>> {
        let mut parts = Vec::new();
        let mut size = 0usize;
        let mut max_raw = 0;
        let mut index = HashMap::new();
        let model = read_vision_layers(w4m, |name| {
            let desc = w4m.tensor_desc(name).with_context(|| format!("missing vision tensor {name}"))?;
            let values = decode_desc_f32(w4m, desc)?;
            let q6 = WeightCodec::from_u16(desc.codec)? == WeightCodec::Q6K;
            let data = if q6 {
                let raw = w4m.tensor_bytes(desc)?;
                ensure!(values.len() <= (i32::MAX - 255) as usize, "vision matrix exceeds CUDA index");
                max_raw = max_raw.max(raw.len());
                Cow::Borrowed(raw)
            } else {
                // Only the serialized Q6_K representation is expanded on
                // device. Other codecs keep their host FP32 conversion.
                Cow::Owned(bytemuck::cast_slice(&values).to_vec())
            };
            let key = (values.as_ptr() as usize, values.len());
            index.insert(key, Range { offset: size, len: data.len(), q6 });
            size = size.checked_add(data.len()).context("vision data size overflow")?;
            parts.push(data);
            Ok(values)
        })?;
        let Some(model) = model.map(Arc::new) else { return Ok(None) };
        let mut host = PinnedMappedBuffer::alloc(size)?;
        let mut offset = 0;
        for data in parts {
            let end = offset + data.len();
            host.as_mut_slice()[offset..end].copy_from_slice(&data);
            offset = end;
        }
        let mut cache = Self { owner: Arc::downgrade(&model), ..Self::default() };
        cache.buffers.source = Some(Source { host, index, max_raw });
        Ok(Some((model, cache)))
    }
}

impl Source {
    /// # Safety
    /// The caller owns the source and all buffers through stream completion.
    /// Each use of the shared encoded range precedes its next upload.
    pub(super) unsafe fn upload(
        &self, key: (usize, usize), raw: &mut Option<DeviceBuffer<u8>>,
        output: &DeviceBuffer<f32>, stream: &CudaStream,
    ) -> Result<()> {
        let range = self.index.get(&key).context("unbound vision matrix")?;
        ensure!(key.1 <= output.len(), "vision scratch too short");
        let host = self.host.host_ptr().add(range.offset);
        if range.q6 {
            if raw.is_none() { *raw = Some(DeviceBuffer::alloc(self.max_raw)?); }
            let staging = raw.as_ref().context("missing vision staging buffer")?;
            check_rt(cudaMemcpyAsync(
                staging.as_ptr().cast_mut().cast(), host.cast(), range.len,
                CUDA_MEMCPY_HOST_TO_DEVICE, stream.raw(),
            ), "vision Q6 upload")?;
            check_rt(qwen4_dequant_q6k_to_f32(
                staging.as_ptr(), output.as_ptr().cast_mut(), 1, key.1 as i32, stream.raw(),
            ), "vision Q6 expansion")
        } else {
            check_rt(cudaMemcpyAsync(
                output.as_ptr().cast_mut().cast(), host.cast(), range.len,
                CUDA_MEMCPY_HOST_TO_DEVICE, stream.raw(),
            ), "vision FP32 upload")
        }
    }
}
