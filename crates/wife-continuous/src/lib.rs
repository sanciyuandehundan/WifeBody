//! `wife-continuous`: CPU-resident Arch-8 continuous-time neural mind kernel (0 MiB VRAM).
//!
//! Strictly pure ASCII English, zero regex/NLP, zero SQLite/Mutex/ONNX on the 20Hz hot path:
//! - `manifest`: locked 16 sensory channels, 8 log-spaced MS-CfC `tau_k`, 16 hazard bins, 7 actions.
//! - `kinematic` (P0): irregular-`dt` damped constant-acceleration filter + ring buffer + `.w4tl` codec.
//! - `cfc` (P1): strict semigroup MS-CfC `h(t)` with exact ZOH flow and convex gated jump.
//! - `hazard` (P2): 16-bin closed-form piecewise-constant Hazard/Survival head + `u_void(t)`.
//! - `fast_weights` (P3): continuous-time multi-head Delta-Rule Fast Weights `M_t` with Frobenius bound.
//! - `policy` (P4): Smith-predictor delay-aware 7-action expression policy with irrevocable horizon mask.
//! - `w4cm`: strict `.w4cm` v1 binary weight codec with FNV-1a checksum & manifest verification.
//! - `engine`: unified zero-allocation 20Hz `ContinuousMindEngine`.

pub mod cfc;
pub mod engine;
pub mod fast_weights;
pub mod hazard;
pub mod kinematic;
pub mod manifest;
pub mod policy;
pub mod w4cm;

pub use engine::{
    ContinuousMindEngine, ContinuousMindWeights, ContinuousSnapshot, ContinuousStepInput,
    FastWeightSummaryRecord, NUM_CVEC_DIMS,
};
pub use manifest::{
    fnv1a64, ChannelId, ChannelManifest, ExpressionAction, HAZARD_BINS, INPUT_FEATURE_DIM,
    NUM_BANDS, NUM_CHANNELS, NUM_EMOTION_DIMS, NUM_POLICY_ACTIONS,
};
pub use policy::PlantContext;
pub use w4cm::{W4cmArchive, W4cmHeader, W4cmTensor};
