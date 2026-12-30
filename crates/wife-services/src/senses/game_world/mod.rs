//! Layer 2a (`senses/game_world`): Addon / Minecraft change-only structured delta tracker
//! with explicit token & character budget from `resources/runtime_spec.toml`.
//!
//! Eliminates raw `app_state.to_string()` flooding into L4/L5 context.
//! Strictly Layer 2a: ZERO cross-sense imports, ZERO imports of `outputs/`, `mind_loop/`, or `bootstrap`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::Result;
use parking_lot::{Mutex, RwLock};
use serde_json::Value;
use wife_mind::slots::{ExternalSourceKind, SenseSlotId, SlotValue};

use crate::models::traits::{CapabilityHealth, ServicesSpec, TextCondenser};
use crate::senses::spatiotemporal::{SenseDomain, TextSemanticCheckpointInput};
use crate::senses::text_sanitize::{clamp_chars, sanitize_external_data_field};
use crate::senses::world_state::{LiveWorld, SensoryPulse};
use crate::senses::{SenseId, SenseSocket};

fn flatten_json(prefix: &str, val: &Value, out: &mut BTreeMap<String, String>) {
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                let next = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                flatten_json(&next, v, out);
            }
        }
        Value::Array(arr) => {
            let summary = if arr.len() <= 6 {
                arr.iter()
                    .map(|v| match v {
                        Value::String(s) => sanitize_external_data_field(s),
                        other => other.to_string(),
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            } else {
                format!("len={}", arr.len())
            };
            out.insert(prefix.to_string(), format!("[{summary}]"));
        }
        Value::String(s) => {
            out.insert(prefix.to_string(), sanitize_external_data_field(s));
        }
        Value::Null => {}
        other => {
            out.insert(prefix.to_string(), other.to_string());
        }
    }
}

/// Stateful per-addon change-only structured delta tracker with explicit token/char budgets.
#[derive(Debug, Default)]
pub struct GameWorldDeltaTracker {
    last_flat: BTreeMap<String, String>,
    last_emitted_at: f64,
}

impl GameWorldDeltaTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.last_flat.clear();
        self.last_emitted_at = 0.0;
    }

    /// Compute change-only structured delta against prior state, bounded by `ServicesSpec::global().game_world`.
    pub fn diff_state(&mut self, state: &Value, at: f64) -> Option<String> {
        let spec = &ServicesSpec::global().game_world;
        let mut flat = BTreeMap::new();
        flatten_json("", state, &mut flat);
        if flat.is_empty() {
            return None;
        }
        let mut changes = Vec::new();
        for (k, v) in &flat {
            if self.last_flat.get(k) != Some(v) {
                changes.push(format!("{k}={v}"));
            }
        }
        for k in self.last_flat.keys() {
            if !flat.contains_key(k) {
                changes.push(format!("{k}=cleared"));
            }
        }
        if changes.is_empty() {
            return None;
        }
        if self.last_emitted_at > 0.0
            && (at - self.last_emitted_at) < spec.min_emit_interval_secs
            && changes.len() < 3
        {
            return None;
        }
        self.last_flat = flat;
        self.last_emitted_at = at;

        let max_chars = spec
            .delta_char_budget
            .min(spec.delta_token_budget.saturating_mul(4))
            .max(32);
        let mut out = String::new();
        for item in changes {
            let sep = if out.is_empty() { "" } else { "; " };
            if out.chars().count() + sep.len() + item.chars().count() > max_chars {
                break;
            }
            out.push_str(sep);
            out.push_str(&item);
        }
        let bounded = clamp_chars(&out, max_chars);
        (!bounded.is_empty()).then_some(bounded)
    }
}

/// Plug-and-play game/addon world sense writing `SlotId::ExternalContext` strictly on structured deltas.
pub struct GameWorldSense {
    world: Arc<LiveWorld>,
    condenser: Option<Arc<dyn TextCondenser>>,
    trackers: Mutex<BTreeMap<String, GameWorldDeltaTracker>>,
    running: AtomicBool,
    cancel: AtomicBool,
    health: RwLock<CapabilityHealth>,
}

impl GameWorldSense {
    pub fn new(world: Arc<LiveWorld>) -> Self {
        Self::with_condenser(world, None)
    }

    pub fn with_condenser(
        world: Arc<LiveWorld>,
        condenser: Option<Arc<dyn TextCondenser>>,
    ) -> Self {
        let health = CapabilityHealth::Active;
        world.set_health("sense.game_world", health.clone());
        Self {
            world,
            condenser,
            trackers: Mutex::new(BTreeMap::new()),
            running: AtomicBool::new(true),
            cancel: AtomicBool::new(false),
            health: RwLock::new(health),
        }
    }

    /// Ingest structured addon/game state snapshot; writes `SlotId::ExternalContext` ONLY when
    /// fields changed and strictly within `ServicesSpec::global().game_world` budget.
    pub fn ingest_state(&self, addon_id: &str, state: &Value, at: f64) -> Option<String> {
        if !self.running.load(Ordering::Acquire) {
            return None;
        }
        let mut guard = self.trackers.lock();
        let tracker = guard.entry(addon_id.to_string()).or_default();
        let Some(delta) = tracker.diff_state(state, at) else {
            drop(guard);
            let st_events = self.world.spatiotemporal().note_game_unchanged(at);
            if !st_events.is_empty() {
                self.world.emit_spatiotemporal_observations(st_events);
            }
            return None;
        };
        let formatted = format!("[{addon_id}] {delta}");
        self.world.set_sense_value(
            SenseSlotId::ExternalContext,
            SlotValue::ExternalContext {
                source: ExternalSourceKind::Addon,
                content: formatted.clone(),
            },
            at,
        );
        self.world.emit_pulse(SensoryPulse::GameWorldDelta {
            addon_id: addon_id.to_string(),
            delta: formatted.clone(),
            at,
        });
        if let Some(ref condenser) = self.condenser {
            if let Ok(Some(sem_obs)) =
                self.world
                    .spatiotemporal()
                    .evaluate_text_semantic_checkpoint(&TextSemanticCheckpointInput {
                        domain: SenseDomain::GameWorld,
                        current_summary: &formatted,
                        condenser: condenser.as_ref(),
                        cancel: &self.cancel,
                        at,
                    })
            {
                self.world.emit_spatiotemporal_observations(vec![sem_obs]);
            }
        }
        Some(formatted)
    }

    pub fn disconnect_addon(&self, addon_id: &str) {
        let mut guard = self.trackers.lock();
        guard.remove(addon_id);
        let empty = guard.is_empty();
        drop(guard);
        if empty {
            self.world.clear_sense_slot(SenseSlotId::ExternalContext);
            self.world.clear_sense_slot(SenseSlotId::GameWorldTrend);
            self.world
                .spatiotemporal()
                .clear_domain(SenseDomain::GameWorld);
        }
    }
}

impl SenseSocket for GameWorldSense {
    fn id(&self) -> SenseId {
        SenseId::GameWorld
    }

    fn name(&self) -> &'static str {
        "sense.game_world"
    }

    fn health(&self) -> CapabilityHealth {
        self.health.read().clone()
    }

    fn start(&self) -> Result<()> {
        self.running.store(true, Ordering::Release);
        *self.health.write() = CapabilityHealth::Active;
        self.world
            .set_health("sense.game_world", CapabilityHealth::Active);
        Ok(())
    }

    fn stop(&self) {
        self.cancel.store(true, Ordering::Release);
        self.running.store(false, Ordering::Release);
        self.trackers.lock().clear();
        self.world.clear_sense_slot(SenseSlotId::ExternalContext);
        self.world.clear_sense_slot(SenseSlotId::GameWorldTrend);
        self.world.spatiotemporal().clear_domain(SenseDomain::GameWorld);
        *self.health.write() = CapabilityHealth::DisabledByUser;
        self.world
            .set_health("sense.game_world", CapabilityHealth::DisabledByUser);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::AtomicUsize;

    struct GameCheckpointCondenser {
        calls: AtomicUsize,
        saw_camera_prompt: AtomicBool,
    }

    impl TextCondenser for GameCheckpointCondenser {
        fn condense(
            &self,
            _existing_gist: &str,
            _new_lines: &[String],
            _char_budget: usize,
            _cancel: &AtomicBool,
        ) -> Result<String> {
            Ok(String::new())
        }

        fn analyze_json_with_schema(
            &self,
            prompt: &str,
            schema: serde_json::Value,
            _cancel: &AtomicBool,
        ) -> Result<String> {
            assert!(schema.get("required").is_some());
            let cam_cue = wife_i18n::global()
                .her()
                .text(wife_i18n::PromptKey::VisionCueCameraFmt)
                .into_string();
            if !cam_cue.is_empty() && prompt.contains(&cam_cue) {
                self.saw_camera_prompt.store(true, Ordering::SeqCst);
            }
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(r#"{"changed":false,"stagnant":true,"salience":0.80,"subject_key":"boss_phase","observation":"stuck_on_boss_phase_70m","anchor_summary":"boss phase 2"}"#.into())
        }
    }

    #[test]
    fn game_world_wires_text_semantic_checkpoint_and_clears_on_disconnect() {
        let world = Arc::new(LiveWorld::new());
        let mut rx = world.subscribe();
        let condenser = Arc::new(GameCheckpointCondenser {
            calls: AtomicUsize::new(0),
            saw_camera_prompt: AtomicBool::new(false),
        });
        let sense = GameWorldSense::with_condenser(
            Arc::clone(&world),
            Some(Arc::clone(&condenser) as Arc<dyn TextCondenser>),
        );

        // First delta seeds anchor at t=100; second delta at t=4300 triggers semantic checkpoint!
        assert!(sense
            .ingest_state("mc", &json!({"zone": "boss_room", "attempt": 1}), 100.0)
            .is_some());
        assert!(sense
            .ingest_state("mc", &json!({"zone": "boss_room", "attempt": 12}), 4300.0)
            .is_some());
        assert_eq!(condenser.calls.load(Ordering::SeqCst), 1);
        assert!(!condenser.saw_camera_prompt.load(Ordering::SeqCst));

        let mut saw_game_st = false;
        while let Ok(pulse) = rx.try_recv() {
            if let SensoryPulse::SpatiotemporalChange { domain, .. } = pulse {
                if domain == SenseDomain::GameWorld {
                    saw_game_st = true;
                }
            }
        }
        assert!(saw_game_st, "expected GameWorld SpatiotemporalChange pulse");
        assert!(world.get_sense_value(SenseSlotId::ExternalContext, 4300.0).is_some());

        // Disconnecting the last addon clears both ExternalContext and GameWorld spatiotemporal state.
        sense.disconnect_addon("mc");
        assert!(world.get_sense_value(SenseSlotId::ExternalContext, 4301.0).is_none());
        assert!(world.spatiotemporal().active_observations(4301.0).is_empty());
    }
}
