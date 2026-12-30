//! Shared unidirectional host state snapshot and UI projection types.
//!
//! `HostStateSnapshot` is the single versioned authority broadcast symmetrically to Desktop UI,
//! iOS, Android, and Addon v2 peers (`effective = local_os && local_toggle && host.sensory_gates[s]`).
//! `UiProjection` is published through a `tokio::sync::watch::Receiver<Arc<UiProjection>>` so
//! `wife-ui` remains a pure unidirectional view layer with zero shadow DB/config/policy state.

use crate::output_bus::CapabilityHealth;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use wife_i18n::Lang;

/// Versioned host runtime & privacy authority snapshot synced to PC UI, mobile peers, and addons.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostStateSnapshot {
    pub session_epoch: u64,
    pub policy_version: u64,
    pub her_lang: Lang,
    pub ui_lang: Lang,
    pub awake: bool,
    pub sensory_gates: BTreeMap<String, bool>,
}

impl Default for HostStateSnapshot {
    fn default() -> Self {
        Self {
            session_epoch: 0,
            policy_version: 0,
            her_lang: Lang::Ja,
            ui_lang: Lang::En,
            awake: false,
            sensory_gates: BTreeMap::new(),
        }
    }
}

/// Local client device toggle flags evaluated alongside host privacy authority.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientGateFlags {
    pub local_os_granted: bool,
    pub local_user_toggle: bool,
}

impl HostStateSnapshot {
    /// Returns whether `gate` is permitted by the host authority (fail-closed `false` if absent).
    pub fn gate_allowed(&self, gate: &str) -> bool {
        self.sensory_gates.get(gate).copied().unwrap_or(false)
    }

    /// Evaluates symmetric effective mobile/client telemetry permission:
    /// `local_os_granted && local_user_toggle && host.gate_allowed(gate)`.
    pub fn effective_client_gate(&self, gate: &str, client: ClientGateFlags) -> bool {
        client.local_os_granted && client.local_user_toggle && self.gate_allowed(gate)
    }

    /// Serializes `sensory_gates` into a JSON object for Addon Wire Protocol v2 (`ready`, `health`,
    /// and `sensory_gates` push events).
    pub fn sensory_gates_json(&self) -> serde_json::Value {
        let mut obj = serde_json::Map::with_capacity(self.sensory_gates.len());
        for (k, v) in &self.sensory_gates {
            obj.insert(k.clone(), serde_json::Value::Bool(*v));
        }
        serde_json::Value::Object(obj)
    }
}

/// Immutable unidirectional UI view model broadcast from `WifeRuntime` via `watch::Sender<Arc<UiProjection>>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiProjection {
    pub revision: u64,
    pub host: HostStateSnapshot,
    pub character_id: String,
    pub character_name: String,
    pub avatar_id: String,
    pub expression: String,
    pub tts_ready: bool,
    pub llm_ready: bool,
    pub listening: bool,
    pub speaking: bool,
    pub enrolling: bool,
    pub hide_desktop_captions: bool,
    pub hide_desktop_transcripts: bool,
    pub active_turn_id: Option<i64>,
    pub vram_mode: String,
    pub recent_memories_count: usize,
    pub open_threads_count: usize,
    pub pending_review_preferences: usize,
    pub capabilities_health: BTreeMap<String, CapabilityHealth>,
}

impl Default for UiProjection {
    fn default() -> Self {
        Self {
            revision: 0,
            host: HostStateSnapshot::default(),
            character_id: String::new(),
            character_name: String::new(),
            avatar_id: String::new(),
            expression: "neutral".to_string(),
            tts_ready: false,
            llm_ready: false,
            listening: false,
            speaking: false,
            enrolling: false,
            hide_desktop_captions: false,
            hide_desktop_transcripts: false,
            active_turn_id: None,
            vram_mode: "auto".to_string(),
            recent_memories_count: 0,
            open_threads_count: 0,
            pending_review_preferences: 0,
            capabilities_health: BTreeMap::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_state_snapshot_enforces_symmetric_gate_and_roundtrips_json() {
        let mut gates = BTreeMap::new();
        gates.insert("heart_rate".to_string(), true);
        gates.insert("location".to_string(), false);
        gates.insert("addons_acting_allowed".to_string(), true);

        let snap = HostStateSnapshot {
            session_epoch: 4,
            policy_version: 12,
            her_lang: Lang::Ja,
            ui_lang: Lang::Zh,
            awake: true,
            sensory_gates: gates,
        };

        let both_on = ClientGateFlags {
            local_os_granted: true,
            local_user_toggle: true,
        };
        let os_off = ClientGateFlags {
            local_os_granted: false,
            local_user_toggle: true,
        };
        assert!(snap.effective_client_gate("heart_rate", both_on));
        assert!(!snap.effective_client_gate("heart_rate", os_off));
        assert!(!snap.effective_client_gate("location", both_on));
        assert!(!snap.effective_client_gate("unknown_gate", both_on));
        assert_eq!(snap.sensory_gates_json()["addons_acting_allowed"], true);

        let proj = UiProjection {
            revision: 9,
            host: snap.clone(),
            character_id: "Wife".into(),
            character_name: "Hana".into(),
            tts_ready: true,
            llm_ready: true,
            ..Default::default()
        };
        let encoded = serde_json::to_string(&proj).unwrap();
        let decoded: UiProjection = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, proj);
        assert_eq!(decoded.host.her_lang, Lang::Ja);
        assert_eq!(decoded.host.ui_lang, Lang::Zh);
    }
}
