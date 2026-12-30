//! Layer 2b (`outputs`): Unified `OutputBus` / `OutputSink` sockets consuming typed `OutputEvent`s.
//!
//! Strictly acyclic Layer 2b:
//! - Every output imports ONLY `models/`, `drivers/`, `senses::world_state` (read-only),
//!   `wife_core::output_bus`, and shared narrow Layer-2b traits in `outputs/mod.rs`.
//! - ZERO cross-output imports (`outputs/voice` never imports `outputs/addons`, `outputs/tools`
//!   never imports `outputs/addons`, `outputs/mobile_relay` never imports `outputs/addons`, etc.).
//! - ZERO imports of `mind_loop/` or `bootstrap`.
//! - ZERO legacy `OutputRegistry` shells or `ReplySink` bypasses.

pub mod addons;
pub mod desktop_ui;
pub mod mobile_relay;
pub mod tools;
pub mod voice;

use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use wife_core::output_bus::{
    CapabilityHealth as BusCapabilityHealth, OutputBus, OutputEvent, OutputEventKind, OutputFilter,
    OutputId, OutputRoute, OutputSink, OutputSubscriptionId, ResolvedBodyDirective,
    TurnOutputControl,
};

use crate::models::traits::{CapabilityHealth, Delivery};

/// Convert Layer-0 `models::traits::CapabilityHealth` to `wife_core::output_bus::CapabilityHealth`.
pub fn to_bus_health(status: &CapabilityHealth) -> BusCapabilityHealth {
    match status {
        CapabilityHealth::Active => BusCapabilityHealth::Active,
        CapabilityHealth::DisabledByUser => BusCapabilityHealth::DisabledByUser,
        CapabilityHealth::Unavailable(reason) => BusCapabilityHealth::Unavailable(reason.clone()),
    }
}

/// Convert `wife_core::output_bus::CapabilityHealth` to Layer-0 `models::traits::CapabilityHealth`.
pub fn from_bus_health(status: &BusCapabilityHealth) -> CapabilityHealth {
    match status {
        BusCapabilityHealth::Active => CapabilityHealth::Active,
        BusCapabilityHealth::DisabledByUser => CapabilityHealth::DisabledByUser,
        BusCapabilityHealth::Unavailable(reason) => CapabilityHealth::Unavailable(reason.clone()),
    }
}

/// Typed downlink audio request for `DownlinkAudioTransport` (<= 5 params).
pub struct DownlinkAudioPacket<'a> {
    pub sample_rate: u32,
    pub channels: u16,
    pub pcm: &'a [u8],
    pub turn_id: Option<i64>,
    pub channel: &'a str,
    pub session: &'a str,
}

/// Narrow Layer-2b transport trait breaking cross-output coupling between `mobile_relay` and `addons`.
pub trait DownlinkAudioTransport: Send + Sync {
    fn forward_sleep_pcm(&self, sample_rate: u32, channels: u16, pcm: &[u8]) -> bool;
    fn forward_turn_pcm(&self, packet: &DownlinkAudioPacket<'_>) -> (usize, bool);
    fn drain_turn(&self, turn_id: i64, cancel: &AtomicBool) -> Delivery;
    fn finish_turn(&self, turn_id: Option<i64>, completed: bool);
    fn finish_sleep(&self);
    fn publish_event_json(&self, event: &str, body: Value);
}

/// Typed addon-tool dispatch result crossing the Layer-2b boundary (`outputs/tools` <-> `outputs/addons`)
/// without any cross-output module imports.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddonToolOutcome {
    pub ok: bool,
    pub status: String,
    pub message: String,
    pub said: String,
    pub told: String,
}

/// Narrow Layer-2b trait allowing `outputs/tools/tool_dispatcher` to delegate `<addon_id>/<tool>`
/// calls to `AddonApiServer::dispatch_tool_call` with zero cross-output imports.
pub trait AddonToolDelegate: Send + Sync {
    fn dispatch_addon_tool(
        &self,
        addon_id: &str,
        tool_name: &str,
        arguments: Value,
        what: &str,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = AddonToolOutcome> + Send + '_>>;

    fn has_declared_tool(&self, addon_id: &str, tool_name: &str) -> bool;

    fn declared_tools(&self) -> Vec<Value> {
        Vec::new()
    }
}
