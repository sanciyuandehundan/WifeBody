//! Layer 1 (`drivers`): Pure OS & hardware leaf drivers.
//!
//! Strictly acyclic Layer 1: imports ONLY Layer 0 (`engines/`) and Layer-1 siblings.
//! ZERO imports of `senses/`, `outputs/`, `mind_loop/`, or `bootstrap`.

pub mod pc_control;
pub mod vram_nvml;
pub mod wasapi_endpoint;
pub mod wasapi_in;
pub mod waveout_sink;
pub mod win32_input;
pub mod win32_screen;
pub mod win32_smtc;
pub mod win32_window;
