//! Layer 0 (`engines`): Pure capability traits and in-process model runners.
//!
//! Strictly acyclic leaf layer: ZERO imports of `drivers/`, `senses/`, `outputs/`,
//! `mind_loop/`, or `bootstrap`.

pub mod asr_guard;
pub mod brain_cloud;
#[cfg(not(cpu_only))]
pub mod brain_native;
pub mod native;
pub mod ced_audio;
pub mod emotion2vec;
pub mod gemma4_e4b;
pub mod gpu_mem;
pub mod livekit_turn;
pub mod memory_cache;
pub mod model_downloader;
pub mod models_shelf;
pub mod ort_native;
pub mod ort_speech;
pub mod ort_vision;
pub mod qwen3_asr;
pub mod rgb_frame;
pub mod timing;
pub mod traits;
pub mod tts_zonos;
