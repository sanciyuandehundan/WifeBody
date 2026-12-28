//! Asynchronous, ordered logit statistics. The sampled distribution and
//! the diagnostic support have different semantics. Neither mutates the
//! logits or requires a full vocabulary readback for a turn.

use super::Qwen4GpuRunner;
use crate::cuda_ffi::{
    check_rt, qwen4_logit_support, CudaEvent, CudaStream, DeviceBuffer,
    PinnedMappedBuffer, Qwen4LogitBlock,
};
use crate::sampler::LogitTelemetryAccumulator;
use anyhow::{ensure, Result};
use std::sync::Arc;

pub(super) struct TelemetryBuffer(Arc<PinnedMappedBuffer<Qwen4LogitBlock>>);

pub struct PendingLogitObservation {
    data: Arc<PinnedMappedBuffer<Qwen4LogitBlock>>,
    ready: Option<CudaEvent>,
}

impl TelemetryBuffer {
    pub(super) fn new(vocab: usize) -> Result<Self> {
        Ok(Self(Arc::new(PinnedMappedBuffer::alloc(vocab.div_ceil(256))?)))
    }

    fn capture(
        &mut self, logits: *const f32, vocab: usize, scratch: &mut DeviceBuffer<u32>,
        stream: &CudaStream,
    ) -> Result<PendingLogitObservation> {
        ensure!(vocab > 0 && scratch.len() >= 512, "invalid telemetry shape");
        if Arc::strong_count(&self.0) != 1 || self.0.len() != vocab.div_ceil(256) {
            *self = Self::new(vocab)?;
        }
        let ready = CudaEvent::new_disable_timing()?;
        // SAFETY: the output is exclusively leased until the event signals.
        // Scratch is streamed in order with the argmax kernels that share it.
        let result = check_rt(unsafe {
            qwen4_logit_support(logits, i32::try_from(vocab)?, scratch.as_mut_ptr().cast(),
                self.0.device_mut_ptr(), stream.raw())
        }, "logit support").and_then(|_| ready.record(stream));
        if let Err(err) = result {
            stream.sync()?;
            return Err(err);
        }
        Ok(PendingLogitObservation { data: self.0.clone(), ready: Some(ready) })
    }
}

impl PendingLogitObservation {
    pub fn observe(mut self, acc: &mut LogitTelemetryAccumulator) -> Result<()> {
        if let Some(event) = self.ready.take() { event.sync()?; }
        let blocks = self.data.as_slice();
        ensure!(blocks.iter().all(|b| b.count <= 256), "invalid logit support count");
        let values = blocks.iter().flat_map(|b| b.deltas[..b.count as usize].iter().copied());
        acc.observe_centered(blocks[0].runner_up_delta, values);
        Ok(())
    }
}

impl Drop for PendingLogitObservation {
    fn drop(&mut self) {
        // A cancelled or interrupted turn must also finish the mapped write.
        if let Some(event) = self.ready.take() { let _ = event.sync(); }
    }
}

impl Qwen4GpuRunner {
    pub fn stage_logit_telemetry(&mut self) -> Result<Option<PendingLogitObservation>> {
        self.check_not_poisoned()?;
        if !self.last_logits_valid { return Ok(None); }
        let vocab = self.cfg.vocab_size;
        let offset = self.last_m.saturating_sub(1) * vocab;
        ensure!(offset + vocab <= self.d_logits.len(), "logits outside device buffer");
        let src = unsafe { self.d_logits.as_ptr().add(offset) };
        self.telemetry.capture(src, vocab, &mut self.d_argmax_scratch, &self.stream).map(Some)
    }

    pub fn observe_last_logits_telemetry(&mut self, acc: &mut LogitTelemetryAccumulator) -> Result<()> {
        if let Some(readout) = self.stage_logit_telemetry()? {
            readout.observe(acc)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA"]
    fn compact_support_matches_ordered_host_statistics() -> Result<()> {
        let _guard = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        crate::cuda_ffi::init_cuda_device(0)?;
        let stream = CudaStream::new_non_blocking()?;
        let mut scratch = DeviceBuffer::alloc(512)?;
        let mut buffer = TelemetryBuffer::new(1)?;
        let mut cases = vec![
            vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
            vec![1.0],
            vec![0.0, -30.0, -29.999998, f32::NEG_INFINITY, -0.0],
            vec![1000.0, -1000.0, -30.0],
            vec![3.0; 257],
        ];
        for n in [255, 256, 511, 2049, 248_320] {
            cases.push((0..n).map(|i| ((i * 97 + i / 31) % 997) as f32 / 11.0 - 25.0).collect());
        }
        for logits in cases {
            let device = DeviceBuffer::from_slice(&logits)?;
            let mut expected = LogitTelemetryAccumulator::new();
            let mut actual = LogitTelemetryAccumulator::new();
            let first = buffer.capture(device.as_ptr(), logits.len(), &mut scratch, &stream)?;
            let second = buffer.capture(device.as_ptr(), logits.len(), &mut scratch, &stream)?;
            for readout in [first, second] {
                expected.observe_logits(&logits);
                readout.observe(&mut actual)?;
                assert_eq!(actual.finish(), expected.finish());
            }
        }
        Ok(())
    }
}
