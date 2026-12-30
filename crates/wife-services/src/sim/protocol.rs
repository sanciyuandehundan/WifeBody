//! Line-delimited NDJSON protocol and deterministic `SimClock` for `SenseSimDriver`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use chrono::{DateTime, FixedOffset};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use wife_core::output_bus::OutputEvent;
use wife_i18n::Lang;
use wife_infer::qwen4_runner::{ContrastTokenPair, WhiteboxTraceConfig};

/// Runtime VRAM/context profile exercised by `SenseSimDriver`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimMode {
    #[default]
    Daily,
    Game,
}

impl SimMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Daily => "daily",
            Self::Game => "game",
        }
    }

    pub const fn is_game(self) -> bool {
        matches!(self, Self::Game)
    }
}

/// Deterministic monotonic fake clock shared across `SenseSimDriver` steps.
#[derive(Debug, Clone)]
pub struct SimClock {
    inner: Arc<Mutex<SimClockState>>,
}

#[derive(Debug, Clone, Copy)]
struct SimClockState {
    unix_secs: f64,
    tz_offset_secs: i32,
}

impl Default for SimClock {
    fn default() -> Self {
        // 2026-12-30T22:00:00+08:00
        Self::new(1_798_639_200.0, 8 * 3600)
    }
}

impl SimClock {
    pub fn new(unix_secs: f64, tz_offset_secs: i32) -> Self {
        Self {
            inner: Arc::new(Mutex::new(SimClockState {
                unix_secs,
                tz_offset_secs,
            })),
        }
    }

    pub fn now(&self) -> f64 {
        self.inner.lock().unix_secs
    }

    pub fn tz_offset_secs(&self) -> i32 {
        self.inner.lock().tz_offset_secs
    }

    pub fn fixed_offset(&self) -> FixedOffset {
        let secs = self.tz_offset_secs();
        FixedOffset::east_opt(secs).unwrap_or_else(|| FixedOffset::east_opt(0).unwrap())
    }

    pub fn set(&self, unix_secs: f64) -> Result<f64> {
        if !unix_secs.is_finite() || unix_secs < 0.0 {
            return Err(anyhow!("invalid clock timestamp: {unix_secs}"));
        }
        let mut guard = self.inner.lock();
        guard.unix_secs = unix_secs;
        Ok(guard.unix_secs)
    }

    pub fn set_tz_offset(&self, tz_offset_secs: i32) -> Result<()> {
        if FixedOffset::east_opt(tz_offset_secs).is_none() {
            return Err(anyhow!("tz_offset_secs out of range: {tz_offset_secs}"));
        }
        self.inner.lock().tz_offset_secs = tz_offset_secs;
        Ok(())
    }

    pub fn set_from_iso(&self, iso: &str) -> Result<f64> {
        let parsed = DateTime::parse_from_rfc3339(iso)
            .with_context(|| format!("invalid RFC3339 now_iso: {iso}"))?;
        let ts = parsed.timestamp() as f64 + f64::from(parsed.timestamp_subsec_nanos()) * 1e-9;
        let offset = parsed.offset().local_minus_utc();
        let mut guard = self.inner.lock();
        guard.unix_secs = ts;
        guard.tz_offset_secs = offset;
        Ok(ts)
    }

    pub fn advance(&self, delta_secs: f64) -> Result<f64> {
        if !delta_secs.is_finite() || delta_secs < 0.0 {
            return Err(anyhow!(
                "clock.advance delta_secs must be finite and >= 0, got {delta_secs}"
            ));
        }
        let mut guard = self.inner.lock();
        guard.unix_secs += delta_secs;
        Ok(guard.unix_secs)
    }
}

/// Configuration options for constructing a `SenseSimDriver`.
#[derive(Debug, Clone)]
pub struct SimDriverOptions {
    pub mode: SimMode,
    pub unmasked: bool,
    pub dump_router_stats: Option<PathBuf>,
    /// Optional white-box internal-state trace configuration (`None` => strict zero overhead).
    pub trace_internal: Option<WhiteboxTraceConfig>,
    pub render_only: bool,
    pub his_lang: Lang,
    pub seed: u64,
    pub use_schema_for_aux: bool,
    pub use_schema_for_speech: bool,
    pub think: bool,
    pub manifest_path: Option<PathBuf>,
    pub home_dir: Option<PathBuf>,
    pub locales_dir: Option<PathBuf>,
}

impl Default for SimDriverOptions {
    fn default() -> Self {
        Self {
            mode: SimMode::Daily,
            unmasked: false,
            dump_router_stats: None,
            trace_internal: None,
            render_only: true,
            his_lang: Lang::Zh,
            seed: 2026_1224,
            use_schema_for_aux: true,
            use_schema_for_speech: false,
            think: true,
            manifest_path: None,
            home_dir: None,
            locales_dir: None,
        }
    }
}

/// Router stats tagging metadata attached to `user.turn`, `proactive.tick`, or `aux.call`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RouterStatsGroupSpec {
    #[serde(default)]
    pub task_id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub group: String,
    #[serde(default = "default_positive_role")]
    pub role: String,
}

fn default_positive_role() -> String {
    "positive".to_string()
}

impl RouterStatsGroupSpec {
    pub fn resolved_group_key(&self, fallback_task: &str) -> String {
        if !self.group.trim().is_empty() {
            return self.group.trim().to_string();
        }
        if !self.task_id.trim().is_empty() {
            return self.task_id.trim().to_string();
        }
        fallback_task.to_string()
    }

    pub fn resolved_role(&self) -> &str {
        if self.role.trim().eq_ignore_ascii_case("negative") {
            "negative"
        } else {
            "positive"
        }
    }
}

/// Character profile payload accepted by `session.init`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SimCharacterSpec {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub address: String,
    #[serde(default)]
    pub initial_address: String,
    #[serde(default)]
    pub intimate_address: String,
    #[serde(default)]
    pub profile: Value,
}

/// Explicit power-state override for a single slot in `capability.set`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum SimSlotPowerPatch {
    On,
    Off {
        #[serde(default)]
        reason: Option<String>,
    },
    TurnScopedOn {
        turn_id: u64,
    },
}

/// Inbound step command sent to `SenseSimDriver` (1 JSON object per NDJSON line).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op")]
pub enum SimCommand {
    #[serde(rename = "session.init")]
    SessionInit {
        #[serde(default)]
        step_id: String,
        #[serde(default)]
        now_iso: Option<String>,
        #[serde(default)]
        tz_offset_secs: Option<i32>,
        #[serde(default)]
        character: Option<SimCharacterSpec>,
        #[serde(default)]
        relationship_stage: Option<u8>,
        #[serde(default)]
        carrier: Option<String>,
        #[serde(default)]
        doll_height_restricted: Option<bool>,
        #[serde(default)]
        capabilities: BTreeMap<String, bool>,
        #[serde(default)]
        user_understanding: Vec<String>,
        #[serde(default)]
        requirements: Vec<String>,
        #[serde(default)]
        lived_attitudes: Vec<String>,
        #[serde(default)]
        episodic_bridge: Option<String>,
        #[serde(default)]
        memories: Vec<String>,
    },
    #[serde(rename = "capability.set")]
    CapabilitySet {
        #[serde(default)]
        step_id: String,
        #[serde(default)]
        capabilities: BTreeMap<String, bool>,
        #[serde(default)]
        slot_powers: BTreeMap<String, SimSlotPowerPatch>,
        #[serde(default)]
        carrier: Option<String>,
        #[serde(default)]
        doll_height_restricted: Option<bool>,
    },
    #[serde(rename = "sense.event")]
    SenseEvent {
        #[serde(default)]
        step_id: String,
        sense: String,
        #[serde(default)]
        at: Option<f64>,
        #[serde(default)]
        payload: Value,
    },
    #[serde(rename = "clock.advance")]
    ClockAdvance {
        #[serde(default)]
        step_id: String,
        delta_secs: f64,
        #[serde(default = "default_cerebellum_hz")]
        tick_cerebellum_hz: u32,
    },
    #[serde(rename = "user.turn")]
    UserTurn {
        #[serde(default)]
        step_id: String,
        text: String,
        #[serde(default = "default_input_kind")]
        input_kind: String,
        #[serde(default)]
        prosody: Option<String>,
        #[serde(default)]
        photo_rgb_path: Option<String>,
        #[serde(default)]
        screen_rgb_path: Option<String>,
        #[serde(default)]
        beat_mode: Option<String>,
        #[serde(default)]
        router_stats_group: Option<RouterStatsGroupSpec>,
    },
    #[serde(rename = "proactive.tick")]
    ProactiveTick {
        #[serde(default)]
        step_id: String,
        #[serde(default)]
        force_beat_mode: Option<String>,
        #[serde(default)]
        trigger_note: Option<String>,
        #[serde(default)]
        router_stats_group: Option<RouterStatsGroupSpec>,
    },
    #[serde(rename = "barge_in")]
    BargeIn {
        #[serde(default)]
        step_id: String,
        #[serde(default)]
        turn_id: Option<i64>,
        #[serde(default)]
        heard_chars: usize,
        #[serde(default = "default_true")]
        verified_master: bool,
    },
    #[serde(rename = "aux.call")]
    AuxCall {
        #[serde(default)]
        step_id: String,
        aux_kind: String,
        #[serde(default)]
        payload: Value,
        #[serde(default)]
        router_stats_group: Option<RouterStatsGroupSpec>,
    },
    #[serde(rename = "contract.query")]
    ContractQuery {
        #[serde(default)]
        step_id: String,
    },
    #[serde(rename = "protocol.validate")]
    ProtocolValidate {
        #[serde(default)]
        step_id: String,
        #[serde(default = "default_single_beat")]
        beat_mode: String,
        raw_output: String,
    },
    #[serde(rename = "trace.configure")]
    TraceConfigure {
        #[serde(default)]
        step_id: String,
        #[serde(default)]
        contrast_pairs: Option<Vec<ContrastTokenPair>>,
        #[serde(default)]
        layers: Option<Vec<usize>>,
        #[serde(default)]
        logit_lens_top_k: Option<usize>,
        #[serde(default)]
        step_stride: Option<usize>,
    },
    #[serde(rename = "session.end")]
    SessionEnd {
        #[serde(default)]
        step_id: String,
    },
}

fn default_cerebellum_hz() -> u32 {
    20
}

fn default_input_kind() -> String {
    "voice".to_string()
}

fn default_single_beat() -> String {
    "single".to_string()
}

fn default_true() -> bool {
    true
}

impl SimCommand {
    pub fn step_id(&self) -> &str {
        match self {
            Self::SessionInit { step_id, .. }
            | Self::CapabilitySet { step_id, .. }
            | Self::SenseEvent { step_id, .. }
            | Self::ClockAdvance { step_id, .. }
            | Self::UserTurn { step_id, .. }
            | Self::ProactiveTick { step_id, .. }
            | Self::BargeIn { step_id, .. }
            | Self::AuxCall { step_id, .. }
            | Self::ContractQuery { step_id }
            | Self::ProtocolValidate { step_id, .. }
            | Self::TraceConfigure { step_id, .. }
            | Self::SessionEnd { step_id } => step_id.as_str(),
        }
    }
}

/// Snapshot of the 5-layer prompt assembled for a step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimAssembledSnapshot {
    pub messages: Vec<(String, String)>,
    pub sense_block: String,
    pub state_anchor: String,
    pub emitted_revisions: Vec<(String, u64)>,
    pub approx_total_tokens: usize,
    pub l1_tokens: usize,
    pub l2_off_lines: Vec<String>,
    pub is_epoch_head: bool,
}

/// Protocol validation result for a raw model output string.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimValidationOutcome {
    pub valid: bool,
    pub error: Option<String>,
}

/// Decode timing breakdown in milliseconds.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SimTimingMs {
    pub prefill: f64,
    pub ttft: f64,
    pub decode: f64,
    pub tokens: usize,
    pub tok_s: f64,
}

/// Brain execution outcome attached to turn/proactive/aux/validate responses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimBrainOutcome {
    pub skipped_render_only: bool,
    pub task_id: String,
    pub beat_mode: String,
    pub raw_output: String,
    pub decoded: Option<Value>,
    pub validation: SimValidationOutcome,
    pub subtitle: Option<String>,
    pub timing_ms: SimTimingMs,
}

/// Runtime state summary attached to every step response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimStateSnapshot {
    pub sim_now: f64,
    pub cerebellum_action: String,
    pub subconscious_tension: f32,
    pub privacy_guarded: bool,
    pub output_events: Vec<OutputEvent>,
    pub vram_mode: String,
    pub cuda_free_mib: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<Value>,
}

/// Outbound response written as 1 compact JSON line per command.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimResponse {
    pub step_id: String,
    pub ok: bool,
    pub error: Option<String>,
    pub prompt_locales_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assembled: Option<SimAssembledSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brain: Option<SimBrainOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<SimStateSnapshot>,
}

impl SimResponse {
    pub fn err(step_id: impl Into<String>, locales_hash: String, err: impl Into<String>) -> Self {
        Self {
            step_id: step_id.into(),
            ok: false,
            error: Some(err.into()),
            prompt_locales_hash: locales_hash,
            assembled: None,
            brain: None,
            state: None,
        }
    }
}

/// Parse one NDJSON line into a typed `SimCommand`.
pub fn parse_command_line(line: &str) -> Result<SimCommand> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Err(anyhow!("empty command line"));
    }
    serde_json::from_str(trimmed).context("failed to parse SimCommand NDJSON line")
}

/// Serialize one `SimResponse` into a single compact NDJSON line (no trailing newline).
pub fn encode_response_line(resp: &SimResponse) -> Result<String> {
    serde_json::to_string(resp).context("failed to serialize SimResponse")
}
