//! Layer 2b (`outputs`): Plug-and-play output sockets consuming orthogonal `ExpressionStream`.
//!
//! Strictly acyclic Layer 2b:
//! - Every output imports ONLY `engines/`, `drivers/`, `senses::world_state` (read-only),
//!   and shared Layer-2b traits in `outputs/mod.rs`.
//! - ZERO cross-output imports (`outputs/voice` never imports `outputs/addons`, `outputs/tools`
//!   never imports `outputs/addons`, `outputs/mobile_relay` never imports `outputs/addons`, etc.).
//! - ZERO imports of `mind_loop/` or `bootstrap`.

pub mod addons;
pub mod desktop_ui;
pub mod mobile_relay;
pub mod tools;
pub mod voice;

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use anyhow::Result;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::engines::traits::{CapabilityHealth, Delivery};
use crate::senses::world_state::LiveWorld;

/// Unique identifier for each plug-and-play output socket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OutputId {
    Voice,
    DesktopUi,
    MobileRelay,
    Tools,
    Addons,
}

impl OutputId {
    pub const fn health_key(self) -> &'static str {
        match self {
            Self::Voice => "output.voice",
            Self::DesktopUi => "output.desktop_ui",
            Self::MobileRelay => "output.mobile_relay",
            Self::Tools => "output.tools",
            Self::Addons => "output.addons",
        }
    }
}

/// Orthogonal expression event emitted by Layer 3 (`mind_loop`) to all plugged `OutputSink`s.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExpressionEvent {
    TurnStarted {
        turn_id: i64,
        emotion: String,
        route_channel: String,
        route_session: String,
        voiced: bool,
    },
    ThoughtDelta {
        turn_id: i64,
        text: String,
    },
    ReplyDelta {
        turn_id: i64,
        text: String,
        voiced: bool,
        follow_beat: bool,
    },
    SubtitleDelta {
        turn_id: i64,
        text: String,
        voiced: bool,
        is_final: bool,
    },
    AuraShift {
        emotion: String,
        intensity: f32,
    },
    TurnEnded {
        turn_id: i64,
        delivered_text: String,
        voiced: bool,
        emotion: String,
        proactive: bool,
        route_channel: String,
        route_session: String,
        subtitle_pending: bool,
    },
    TurnAborted {
        turn_id: i64,
        reason: String,
    },
    ToolExecuted {
        turn_id: i64,
        tool_name: String,
        ok: bool,
        summary: String,
    },
    CapabilityNotice {
        capability: String,
        health: CapabilityHealth,
    },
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

/// Plug-and-play output socket contract consuming `ExpressionEvent`s orthogonally.
pub trait OutputSink: Send + Sync {
    fn id(&self) -> OutputId;
    fn name(&self) -> &'static str;
    fn health(&self) -> CapabilityHealth;
    fn emit(&self, event: &ExpressionEvent) -> Result<()>;
    fn abort_turn(&self, turn_id: i64);
}

/// Hot-pluggable registry fanning out `ExpressionEvent`s to all active `OutputSink`s.
/// Unplugging any single output marks its health `CapabilityHealth::Unavailable` in `LiveWorld`
/// without interrupting any sibling outputs.
pub struct OutputRegistry {
    world: Arc<LiveWorld>,
    sinks: RwLock<HashMap<OutputId, Arc<dyn OutputSink>>>,
}

impl OutputRegistry {
    pub fn new(world: Arc<LiveWorld>) -> Self {
        Self {
            world,
            sinks: RwLock::new(HashMap::new()),
        }
    }

    pub fn plug(&self, sink: Arc<dyn OutputSink>) {
        let id = sink.id();
        self.world.set_health(id.health_key(), sink.health());
        self.sinks.write().insert(id, sink);
    }

    pub fn unplug(&self, id: OutputId, reason: impl Into<String>) -> bool {
        let removed = self.sinks.write().remove(&id);
        let status = CapabilityHealth::unavailable(reason);
        self.world.set_health(id.health_key(), status);
        removed.is_some()
    }

    pub fn emit_all(&self, event: &ExpressionEvent) -> Vec<(OutputId, Result<()>)> {
        let list: Vec<(OutputId, Arc<dyn OutputSink>)> = self
            .sinks
            .read()
            .iter()
            .map(|(k, v)| (*k, Arc::clone(v)))
            .collect();
        let mut results = Vec::with_capacity(list.len());
        for (id, sink) in list {
            let res = sink.emit(event);
            if let Err(ref e) = res {
                self.world
                    .set_health(id.health_key(), CapabilityHealth::unavailable(e.to_string()));
            }
            results.push((id, res));
        }
        results
    }

    pub fn abort_all(&self, turn_id: i64) {
        let list: Vec<Arc<dyn OutputSink>> = self.sinks.read().values().cloned().collect();
        for sink in list {
            sink.abort_turn(turn_id);
        }
    }

    pub fn health_report(&self) -> HashMap<OutputId, CapabilityHealth> {
        self.sinks
            .read()
            .iter()
            .map(|(k, v)| (*k, v.health()))
            .collect()
    }
}
