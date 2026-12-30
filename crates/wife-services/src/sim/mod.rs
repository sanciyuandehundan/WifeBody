//! Step-by-step Sense-layer simulator (`SenseSimDriver`).
//!
//! Exercises the real production pipeline (`Sense -> 47-Slot SenseSlotStore ->
//! SenseAssembler -> InputAssembler -> Brain -> OutputBus`) with deterministic
//! fake clock stepping, isolated temporary SQLite state, and line-delimited
//! NDJSON step protocol.

pub mod driver;
pub mod protocol;

pub use wife_infer::qwen4_runner::{
    ContrastTokenPair, WhiteboxSpanContext, WhiteboxStepRecord, WhiteboxTraceConfig,
};
pub use driver::{SenseSimDriver, SimOutputSink};
pub use protocol::{
    encode_response_line, parse_command_line, RouterStatsGroupSpec, SimAssembledSnapshot,
    SimBrainOutcome, SimCharacterSpec, SimClock, SimCommand, SimDriverOptions, SimMode,
    SimResponse, SimSlotPowerPatch, SimStateSnapshot, SimTimingMs, SimValidationOutcome,
};
