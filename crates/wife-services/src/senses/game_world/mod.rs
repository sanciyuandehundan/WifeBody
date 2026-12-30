//! Layer 2a (`senses/game_world`): Orthogonal Addon v2 world-state, event, and action-receipt
//! sense writing strictly into `SenseSlotId::{AddonState, AddonEvents, AddonActionReceipts}`.
//!
//! Zero cross-addon clobbering: disconnecting one addon removes ONLY its own key from `AddonState`,
//! while transient events and action receipts live in separate bounded TTL rings.
//! Strictly Layer 2a: ZERO cross-sense imports, ZERO imports of `outputs/`, `mind_loop/`, or `bootstrap`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::Result;
use parking_lot::{Mutex, RwLock};
use serde_json::Value;
use wife_mind::provenance::TrustLevel;
use wife_mind::slots::{
    AddonActionReceipt, AddonEventItem, AddonStateEntry, SenseSlotId,
    DEFAULT_ADDON_EVENT_TTL_SECS, DEFAULT_ADDON_RECEIPT_TTL_SECS,
};

use crate::models::traits::{CapabilityHealth, ServicesSpec, TextCondenser};
use crate::senses::spatiotemporal::{SenseDomain, TextSemanticCheckpointInput};
use crate::senses::text_sanitize::{clamp_chars, sanitize_external_data_field};
use crate::senses::world_state::{LiveWorld, SensoryPulse};
use crate::senses::{SenseId, SenseSocket};

fn parse_trust(val: Option<&Value>) -> TrustLevel {
    match val.and_then(Value::as_str).unwrap_or("") {
        "app_fact" => TrustLevel::AppFact,
        _ => TrustLevel::UntrustedExternal,
    }
}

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

/// Plug-and-play Addon v2 world sense writing orthogonal `AddonState`, `AddonEvents`, and `AddonActionReceipts`.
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

    /// Ingest persistent addon state (`state.set`: `{state, abilities?, ttl_secs?, trust?}`).
    pub fn ingest_state(&self, addon_id: &str, body: &Value, at: f64) -> Option<String> {
        if !self.running.load(Ordering::Acquire) {
            return None;
        }
        let state_val = body.get("state").unwrap_or(body);
        let abilities: Vec<String> = body
            .get("abilities")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(sanitize_external_data_field)
                    .filter(|s| !s.is_empty())
                    .take(16)
                    .collect()
            })
            .unwrap_or_default();
        let ttl_secs = body
            .get("ttl_secs")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0);
        let trust = parse_trust(body.get("trust"));

        let mut guard = self.trackers.lock();
        let tracker = guard.entry(addon_id.to_string()).or_default();
        let Some(delta) = tracker.diff_state(state_val, at) else {
            drop(guard);
            let st_events = self.world.spatiotemporal().note_game_unchanged(at);
            if !st_events.is_empty() {
                self.world.emit_spatiotemporal_observations(st_events);
            }
            return None;
        };
        drop(guard);

        self.world.upsert_addon_state(
            AddonStateEntry {
                addon_id: addon_id.to_string(),
                summary: delta.clone(),
                abilities,
                updated_at: at,
                ttl_secs,
                trust,
            },
            at,
        );
        let formatted = format!("[{addon_id}] {delta}");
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

    /// Ingest transient addon events (`event.emit`: `[{kind, text, ttl_secs?, trust?}]`).
    pub fn ingest_events(&self, addon_id: &str, events: &[Value], at: f64) -> usize {
        if !self.running.load(Ordering::Acquire) {
            return 0;
        }
        let mut accepted = 0usize;
        for ev in events {
            let kind = sanitize_external_data_field(
                ev.get("kind").and_then(Value::as_str).unwrap_or("event"),
            );
            let text = sanitize_external_data_field(
                ev.get("text")
                    .or_else(|| ev.get("summary"))
                    .or_else(|| ev.get("message"))
                    .and_then(Value::as_str)
                    .unwrap_or(""),
            );
            if text.is_empty() {
                continue;
            }
            let ttl_secs = ev
                .get("ttl_secs")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(DEFAULT_ADDON_EVENT_TTL_SECS);
            let trust = parse_trust(ev.get("trust"));
            self.world.push_addon_event(
                AddonEventItem {
                    addon_id: addon_id.to_string(),
                    kind,
                    text: clamp_chars(&text, 240),
                    at,
                    ttl_secs,
                    trust,
                },
                at,
            );
            accepted += 1;
        }
        accepted
    }

    /// Ingest external action receipts (`action.report`: `{results: [...]}` or single receipt object).
    pub fn ingest_action_report(&self, addon_id: &str, body: &Value, at: f64) -> usize {
        if !self.running.load(Ordering::Acquire) {
            return 0;
        }
        let items: Vec<&Value> = if let Some(arr) = body.get("results").and_then(Value::as_array) {
            arr.iter().collect()
        } else if body.is_object() {
            vec![body]
        } else {
            Vec::new()
        };
        let mut accepted = 0usize;
        for item in items {
            let action = sanitize_external_data_field(
                item.get("action")
                    .or_else(|| item.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("action"),
            );
            let ok = item.get("ok").and_then(Value::as_bool).unwrap_or(true);
            let summary = sanitize_external_data_field(
                item.get("summary")
                    .or_else(|| item.get("message"))
                    .or_else(|| item.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or(""),
            );
            if summary.is_empty() {
                continue;
            }
            let ttl_secs = item
                .get("ttl_secs")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(DEFAULT_ADDON_RECEIPT_TTL_SECS);
            let trust = parse_trust(item.get("trust"));
            self.world.push_addon_receipt(
                AddonActionReceipt {
                    addon_id: addon_id.to_string(),
                    action,
                    ok,
                    summary: clamp_chars(&summary, 240),
                    at,
                    ttl_secs,
                    trust,
                },
                at,
            );
            accepted += 1;
        }
        accepted
    }

    pub fn disconnect_addon(&self, addon_id: &str) {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        self.disconnect_addon_at(addon_id, now);
    }

    pub fn disconnect_addon_at(&self, addon_id: &str, now: f64) {
        let mut guard = self.trackers.lock();
        guard.remove(addon_id);
        let empty = guard.is_empty();
        drop(guard);
        self.world.remove_addon_state(addon_id, now);
        if empty {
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
        self.world.clear_sense_slot(SenseSlotId::AddonState);
        self.world.clear_sense_slot(SenseSlotId::AddonEvents);
        self.world.clear_sense_slot(SenseSlotId::AddonActionReceipts);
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
    fn game_world_isolates_per_addon_state_events_and_receipts() {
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

        assert!(sense
            .ingest_state("mc", &json!({"state": {"zone": "boss_room", "attempt": 1}}), 100.0)
            .is_some());
        assert!(sense
            .ingest_state("other", &json!({"state": {"room": "studio"}}), 105.0)
            .is_some());
        assert_eq!(
            sense.ingest_events(
                "mc",
                &[json!({"kind": "combat", "text": "dragon landed", "ttl_secs": 45.0})],
                106.0
            ),
            1
        );
        assert_eq!(
            sense.ingest_action_report(
                "mc",
                &json!({"results": [{"action": "wave", "ok": true, "summary": "waved hand"}]}),
                107.0
            ),
            1
        );
        assert!(sense
            .ingest_state("mc", &json!({"state": {"zone": "boss_room", "attempt": 12}}), 4300.0)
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
        assert!(world.get_sense_value(SenseSlotId::AddonState, 4300.0).is_some());
        assert!(world.get_sense_value(SenseSlotId::AddonEvents, 110.0).is_some());
        assert!(world.get_sense_value(SenseSlotId::AddonActionReceipts, 110.0).is_some());

        // Disconnecting "mc" keeps "other" intact!
        sense.disconnect_addon_at("mc", 4301.0);
        match world.get_sense_value(SenseSlotId::AddonState, 4301.0) {
            Some(wife_mind::slots::SlotValue::AddonState(map)) => {
                assert!(!map.contains_key("mc"));
                assert!(map.contains_key("other"));
            }
            other => panic!("expected AddonState with 'other' intact, got {other:?}"),
        }

        // Disconnecting last addon clears AddonState & GameWorldTrend.
        sense.disconnect_addon_at("other", 4302.0);
        assert!(world.get_sense_value(SenseSlotId::AddonState, 4302.0).is_none());
        assert!(world.spatiotemporal().active_observations(4302.0).is_empty());
    }
}
