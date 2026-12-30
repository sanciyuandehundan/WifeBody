//! In-process pure-Rust AVX2/FMA static-graph ONNX host (Wave E2: removes `onnxruntime.dll` and `libloading` completely).
//!
//! Preserves the clean `OrtRuntime` / `OrtSession` / `OrtInputTensor` contract while directly driving
//! `wife_infer::onnx_simd::NativeOnnxSession` on lane-aware P-core (`CpuLane::Realtime`) or
//! E-core (`CpuLane::Background`) CPU worker pools (**0 VRAM**).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Result};
use wife_core::cpu_topology::{CpuLane, CpuTopology};
use wife_infer::cpu_simd::{ECoreThreadPool, WorkerLane};
use wife_infer::onnx_simd::NativeOnnxSession;
pub use wife_infer::onnx_simd::{OnnxFeedback as OrtFeedback, OnnxInput as OrtInputTensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum OrtElemType {
    Float = 1,
    Int32 = 6,
    Int64 = 7,
}

#[inline]
fn to_worker_lane(lane: CpuLane) -> WorkerLane {
    match lane {
        CpuLane::Realtime => WorkerLane::Realtime,
        CpuLane::Background => WorkerLane::Background,
    }
}

/// In-process pure-CPU AVX2/FMA ONNX host (zero external DLLs, zero subprocesses, 0 VRAM).
pub struct OrtRuntime {
    pool: Arc<ECoreThreadPool>,
    lane: CpuLane,
    pub version: String,
    pub dll_path: PathBuf,
}

impl OrtRuntime {
    /// Returns a lightweight handle backed by the process-wide pool for `lane`:
    /// - `CpuLane::Realtime`: P-core affinity + `THREAD_PRIORITY_ABOVE_NORMAL` (VAD, TurnSense, fast ASR, TTS).
    /// - `CpuLane::Background`: E-core affinity + `THREAD_PRIORITY_BELOW_NORMAL` (OCR, SigLIP2, Qwen3-ASR refinement, embeddings).
    pub fn load_for_lane(lane: CpuLane) -> Result<Arc<Self>> {
        let pool = Arc::clone(ECoreThreadPool::global_for_lane(to_worker_lane(lane)));
        Ok(Arc::new(Self {
            pool,
            lane,
            version: "wife-onnx-simd-e2".to_string(),
            dll_path: PathBuf::from("in-process://wife-infer/onnx_simd"),
        }))
    }

    /// Returns a handle backed by the process-wide real-time P-core pool.
    pub fn load_realtime() -> Result<Arc<Self>> {
        Self::load_for_lane(CpuLane::Realtime)
    }

    /// Returns a handle backed by the process-wide background E-core pool.
    pub fn load_background() -> Result<Arc<Self>> {
        Self::load_for_lane(CpuLane::Background)
    }

    /// Returns a lightweight handle backed by the single process-wide background `ECoreThreadPool::global()`.
    pub fn load_global() -> Result<Arc<Self>> {
        Self::load_background()
    }

    pub fn load_default() -> Result<Arc<Self>> {
        Self::load_global()
    }

    pub fn load_for_lane_with_threads(lane: CpuLane, threads: usize) -> Result<Arc<Self>> {
        let worker_lane = to_worker_lane(lane);
        let pool = if threads <= 1 {
            // 1-thread pool spawns zero background OS worker threads (caller-only execution).
            Arc::new(ECoreThreadPool::new_for_lane(worker_lane, Some(1)))
        } else {
            Arc::clone(ECoreThreadPool::global_for_lane(worker_lane))
        };
        Ok(Arc::new(Self {
            pool,
            lane,
            version: "wife-onnx-simd-e2".to_string(),
            dll_path: PathBuf::from("in-process://wife-infer/onnx_simd"),
        }))
    }

    pub fn load_with_threads(threads: usize) -> Result<Arc<Self>> {
        Self::load_for_lane_with_threads(CpuLane::Background, threads)
    }

    /// Scheduling lane configured for this runtime handle.
    #[inline]
    pub fn lane(&self) -> CpuLane {
        self.lane
    }

    /// Worker thread count of the pool backing this runtime handle.
    #[inline]
    pub fn worker_count(&self) -> usize {
        self.pool.worker_count()
    }

    /// Reports whether the detected host CPU topology is hybrid P-core + E-core.
    #[inline]
    pub fn topology_is_hybrid(&self) -> Result<bool> {
        Ok(CpuTopology::detect()?.is_hybrid)
    }

    pub fn create_session(
        self: &Arc<Self>,
        model_path: impl AsRef<Path>,
        intra_threads: usize,
    ) -> Result<OrtSession> {
        self.create_session_for_lane(model_path, self.lane, intra_threads)
    }

    /// Creates an ONNX session bound explicitly to the requested `CpuLane`.
    pub fn create_session_for_lane(
        self: &Arc<Self>,
        model_path: impl AsRef<Path>,
        lane: CpuLane,
        intra_threads: usize,
    ) -> Result<OrtSession> {
        let model_path = model_path.as_ref();
        if !model_path.is_file() {
            bail!("ONNX model file not found: {}", model_path.display());
        }
        let worker_lane = to_worker_lane(lane);
        let pool = if intra_threads <= 1 {
            Arc::new(ECoreThreadPool::new_for_lane(worker_lane, Some(1)))
        } else if self.lane == lane && self.pool.worker_count() > 1 {
            Arc::clone(&self.pool)
        } else {
            Arc::clone(ECoreThreadPool::global_for_lane(worker_lane))
        };
        let sess = NativeOnnxSession::load_with_pool(model_path, pool)?;
        Ok(OrtSession { sess })
    }
}

pub struct OrtSession {
    sess: NativeOnnxSession,
}

impl OrtSession {
    /// Execute with private scratch and transfer ownership of unique outputs.
    pub fn run_f32_outputs(
        &self,
        inputs: &[OrtInputTensor<'_>],
        output_names: &[&str],
    ) -> Result<Vec<Vec<f32>>> {
        self.run_cancellable(inputs, output_names, &|| false)
    }

    /// Execute with private scratch and return `(data, shape)` pairs for each requested output.
    pub fn run_f32_outputs_with_shapes(
        &self,
        inputs: &[OrtInputTensor<'_>],
        output_names: &[&str],
    ) -> Result<Vec<(Vec<f32>, Vec<usize>)>> {
        self.sess.run_f32_outputs_with_shapes(inputs, output_names)
    }

    /// Execute with private scratch and cooperative cancellation, returning `(data, shape)` pairs.
    pub fn run_f32_outputs_with_shapes_cancellable(
        &self,
        inputs: &[OrtInputTensor<'_>],
        output_names: &[&str],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<(Vec<f32>, Vec<usize>)>> {
        self.sess
            .run_f32_outputs_with_shapes_cancellable(inputs, output_names, cancelled)
    }

    pub(crate) fn run_with_feedback(
        &self, inputs: &[OrtInputTensor<'_>], names: &[&str],
        state: &mut [OrtFeedback<'_>], cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<Vec<f32>>> {
        self.sess.run_with_feedback(inputs, names, state, cancelled)
    }

    pub(crate) fn run_cancellable(
        &self,
        inputs: &[OrtInputTensor<'_>],
        output_names: &[&str],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<Vec<f32>>> {
        self.sess.run_cancellable(inputs, output_names, cancelled)
    }

    pub fn unique_ops(&self) -> &[String] {
        self.sess.unique_ops()
    }

    pub fn node_count(&self) -> usize {
        self.sess.node_count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ort_runtime_lane_pool_selection() {
        let rt = OrtRuntime::load_realtime().expect("realtime runtime");
        let bg = OrtRuntime::load_background().expect("background runtime");
        let single_rt =
            OrtRuntime::load_for_lane_with_threads(CpuLane::Realtime, 1).expect("single rt");
        let single_bg =
            OrtRuntime::load_for_lane_with_threads(CpuLane::Background, 1).expect("single bg");

        assert_eq!(rt.lane(), CpuLane::Realtime);
        assert_eq!(bg.lane(), CpuLane::Background);
        assert!(rt.worker_count() >= 1);
        assert!(bg.worker_count() >= 1);
        assert_eq!(single_rt.lane(), CpuLane::Realtime);
        assert_eq!(single_rt.worker_count(), 1);
        assert_eq!(single_bg.lane(), CpuLane::Background);
        assert_eq!(single_bg.worker_count(), 1);
        assert_eq!(rt.topology_is_hybrid().unwrap(), CpuTopology::detect().unwrap().is_hybrid);

        let missing = rt.create_session_for_lane(
            Path::new("nonexistent_wife_ort_model_file.onnx"),
            CpuLane::Realtime,
            2,
        );
        assert!(missing.is_err());
    }
}
