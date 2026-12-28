//! Layer 2b (`outputs/addons/mobile_relay`): WifeLink mobile audio relay policy and sleep-session bridge state.

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::outputs::addons::auth::MobileTransport;
use crate::outputs::addons::frame::{
    truncate_chars, MOBILE_ADDON_ID, PROTOCOL_MAX_IDENTIFIER_CHARS, RELAY_LEASE_SECS,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MobileRelayPolicy {
    /// Block audio relay over cellular/metered links (default: true).
    pub wifi_only: bool,
    /// Require explicit on-demand request (call / sleep / user tap) before relaying audio.
    pub on_demand_only: bool,
    /// Allow remote WAN (public IP) relay when `wifi_only` is disabled.
    pub allow_remote_wan: bool,
}

impl Default for MobileRelayPolicy {
    fn default() -> Self {
        Self {
            wifi_only: true,
            on_demand_only: true,
            allow_remote_wan: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RelayRouteState {
    pub peer_id: u64,
    pub route: String,
    pub phone_session: String,
    pub transport: MobileTransport,
    pub on_demand: bool,
    pub expires_at: Instant,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MobileSleepState {
    pub session: String,
    pub active: bool,
    pub volume: f32,
    pub scene: String,
    pub share: f32,
    pub relay: bool,
}

pub struct MobileBridge {
    relay_policy: RwLock<MobileRelayPolicy>,
    active_relay: RwLock<Option<RelayRouteState>>,
    sleep_states: RwLock<HashMap<String, MobileSleepState>>,
    voice_output_enabled: RwLock<bool>,
}

impl Default for MobileBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl MobileBridge {
    pub fn new() -> Self {
        Self {
            relay_policy: RwLock::new(MobileRelayPolicy::default()),
            active_relay: RwLock::new(None),
            sleep_states: RwLock::new(HashMap::new()),
            voice_output_enabled: RwLock::new(true),
        }
    }

    pub fn set_relay_policy(&self, policy: MobileRelayPolicy) {
        *self.relay_policy.write() = policy;
    }

    pub fn relay_policy(&self) -> MobileRelayPolicy {
        self.relay_policy.read().clone()
    }

    pub fn set_voice_output_enabled(&self, enabled: bool) {
        *self.voice_output_enabled.write() = enabled;
    }

    pub fn active_relay(&self) -> Option<RelayRouteState> {
        let now = Instant::now();
        let mut guard = self.active_relay.write();
        if let Some(cur) = guard.as_ref() {
            if now >= cur.expires_at {
                *guard = None;
                return None;
            }
            return Some(cur.clone());
        }
        None
    }

    pub fn release_relay_for_peer(&self, peer_id: u64) {
        let mut guard = self.active_relay.write();
        if guard.as_ref().map(|r| r.peer_id) == Some(peer_id) {
            *guard = None;
        }
    }

    /// Handles `mobile.relay` with paired-phone check, anti-cellular-drain gate,
    /// single-phone exclusivity, and 5s keepalive lease.
    pub fn handle_relay(
        &self,
        peer_id: u64,
        addon_id: &str,
        body: &Value,
        has_paired_phone: bool,
    ) -> std::result::Result<Value, (u16, String)> {
        if addon_id != MOBILE_ADDON_ID || !has_paired_phone {
            return Err((403, wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonUnpaired).into_string()));
        }
        let route = truncate_chars(
            body.get("route").and_then(|v| v.as_str()).unwrap_or(""),
            PROTOCOL_MAX_IDENTIFIER_CHARS,
        );
        let ready = body.get("ready").and_then(|v| v.as_bool()).unwrap_or(false);
        if !ready {
            let mut guard = self.active_relay.write();
            if guard
                .as_ref()
                .map(|r| r.peer_id == peer_id && (route.is_empty() || r.route == route))
                .unwrap_or(false)
            {
                *guard = None;
            }
            return Ok(json!({"ready": false}));
        }
        let phone = truncate_chars(
            body.get("phone").and_then(|v| v.as_str()).unwrap_or(""),
            PROTOCOL_MAX_IDENTIFIER_CHARS,
        );
        if route.is_empty() || phone.is_empty() {
            return Err((400, wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonNoRoute).into_string()));
        }

        // Determine transport & anti-cellular-drain check
        let metered_flag = body.get("metered").and_then(|v| v.as_bool()).unwrap_or(false);
        let transport = if metered_flag {
            MobileTransport::Cellular
        } else if let Some(net) = body.get("network").and_then(|v| v.as_str()) {
            MobileTransport::from_str_lossy(net)
        } else if route == "usb" {
            MobileTransport::Usb
        } else if route == "bluetooth" || route == "ble" {
            MobileTransport::Bluetooth
        } else {
            MobileTransport::Wifi
        };
        if transport != MobileTransport::Usb {
            return Err((403, wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonUsbOnly).into_string()));
        }
        let on_demand = body
            .get("on_demand")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let policy = self.relay_policy.read().clone();
        if policy.on_demand_only && !on_demand {
            return Err((403, wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonRelayOff).into_string()));
        }

        let lease_secs = body
            .get("lease_seconds")
            .and_then(|v| v.as_u64())
            .unwrap_or(RELAY_LEASE_SECS)
            .clamp(1, 60);
        let now = Instant::now();
        let mut guard = self.active_relay.write();
        if let Some(cur) = guard.as_ref() {
            if now < cur.expires_at && cur.peer_id != peer_id {
                return Err((409, wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonPhoneBusy).into_string()));
            }
        }
        *guard = Some(RelayRouteState {
            peer_id,
            route: route.clone(),
            phone_session: phone.clone(),
            transport,
            on_demand,
            expires_at: now + Duration::from_secs(lease_secs),
        });
        Ok(json!({
            "ready": true,
            "route": route,
            "phone": phone,
            "transport": transport,
            "wifi_only": policy.wifi_only,
            "on_demand_only": policy.on_demand_only,
        }))
    }

    /// Handles `mobile.sleep` remote toggle and volume/scene adjustment.
    pub fn handle_sleep(
        &self,
        addon_id: &str,
        body: &Value,
    ) -> std::result::Result<(MobileSleepState, bool), (u16, String)> {
        if addon_id != MOBILE_ADDON_ID {
            return Err((404, "unknown message type".to_string()));
        }
        let session = truncate_chars(
            body.get("session").and_then(|v| v.as_str()).unwrap_or(""),
            PROTOCOL_MAX_IDENTIFIER_CHARS,
        );
        let enabled = *self.voice_output_enabled.read();
        let target_on = body.get("on").and_then(Value::as_bool);
        if target_on.is_none() && (body.get("on").is_some() || body.get("text").is_some()) {
            return Err((400, wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonSleepBool).into_string()));
        }

        let relay_active = self
            .active_relay()
            .map(|r| r.phone_session == session)
            .unwrap_or(false);

        let mut states = self.sleep_states.write();
        let entry = states.entry(session.clone()).or_insert_with(|| MobileSleepState {
            session: session.clone(),
            active: false,
            volume: 1.0,
            scene: "rain".to_string(),
            share: 0.14,
            relay: relay_active,
        });
        let was_active = entry.active;
        entry.relay = relay_active;
        if let Some(vol) = body.get("volume").and_then(|v| v.as_f64()) {
            entry.volume = (vol as f32).clamp(0.0, 1.0);
        }
        if let Some(scene) = body.get("scene").and_then(|v| v.as_str()) {
            let trimmed = scene.trim();
            if !trimmed.is_empty() {
                entry.scene = truncate_chars(trimmed, PROTOCOL_MAX_IDENTIFIER_CHARS);
            }
        }
        if let Some(share) = body.get("share").and_then(|v| v.as_f64()) {
            entry.share = (share as f32).clamp(0.0, 1.0);
        }
        if let Some(on) = target_on {
            entry.active = on && enabled;
        }
        Ok((entry.clone(), was_active))
    }

    pub fn sleep_state(&self, session: &str) -> Option<MobileSleepState> {
        self.sleep_states.read().get(session).cloned()
    }
}


