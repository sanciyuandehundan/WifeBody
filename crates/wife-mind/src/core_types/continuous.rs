//! Layer 0 pure value DTOs for Arch-8 continuous fast-weight sleep consolidation.
//!
//! Zero upper-layer dependencies; shared cleanly across `storage`, `domain`, `cognition`,
//! and `wife-services`.

use serde::{Deserialize, Serialize};

/// Compact behavioral summary extracted from a waking-session fast-weight matrix `M_t`
/// for offline CLS sleep-time consolidation into `lived_attitudes`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FastWeightConsolidationSummary {
    pub scope: String,
    pub target: String,
    pub summary: String,
    pub dominant_emotion: String,
    pub peak_surprise: f64,
    pub mean_arousal: f64,
    pub valence_bias: f64,
    pub frobenius_norm: f64,
    pub active_head_count: u32,
    pub source_event_id: Option<i64>,
    pub observed_at: f64,
}

/// Deterministic accounting report produced when consolidating fast-weight summaries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FastWeightConsolidationReport {
    pub summaries_considered: usize,
    pub attitudes_updated: usize,
    pub skipped_low_surprise: usize,
}
