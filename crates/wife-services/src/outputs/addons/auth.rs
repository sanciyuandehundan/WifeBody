//! Layer 2b (`outputs/addons/auth`): Loopback tokens, phone pairing credentials, and mobile session auth.

use anyhow::{anyhow, Result};
use parking_lot::RwLock;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::outputs::addons::frame::{
    ct_eq, is_valid_addon_id, now_ms, MOBILE_ADDON_ID,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpatialOrigin {
    Desktop,
    Mobile,
    Addon,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MobileTransport {
    Wifi,
    Lan,
    Usb,
    Bluetooth,
    Cellular,
    Unknown,
}

impl MobileTransport {
    pub fn is_unmetered(self) -> bool {
        matches!(self, Self::Wifi | Self::Lan | Self::Usb | Self::Bluetooth)
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "wifi" | "wi-fi" | "wlan" => Self::Wifi,
            "lan" | "ethernet" | "local" => Self::Lan,
            "usb" | "usbmux" => Self::Usb,
            "ble" | "bluetooth" | "bt" => Self::Bluetooth,
            "cellular" | "mobile" | "4g" | "5g" | "lte" | "wan" | "metered" => Self::Cellular,
            _ => Self::Unknown,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedPhone {
    pub device_id: String,
    pub name: String,
    pub pair_token: String,
    pub paired_at_ms: u64,
    pub last_seen_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MobileSessionState {
    pub session_id: String,
    pub device_id: String,
    pub app: String,
    pub transport: MobileTransport,
    pub in_call: bool,
    pub near_pc: bool,
    pub sleep_active: bool,
    pub voice_replies: bool,
    pub relay_route: Option<String>,
    pub last_seen_ms: u64,
}

/// Manages local loopback random token, per-addon tokens, WifeLink pairing tokens,
/// and active mobile sessions (no defensive signature chains).
pub struct AddonAuth {
    loopback_token: RwLock<String>,
    addon_tokens: RwLock<HashMap<String, String>>,
    paired_phones: RwLock<HashMap<String, PairedPhone>>,
    mobile_sessions: RwLock<HashMap<String, MobileSessionState>>,
}

impl AddonAuth {
    /// Generates a 256-bit cryptographically random hex token.
    pub fn generate_token() -> String {
        let mut buf = [0u8; 32];
        rand::rngs::OsRng.fill_bytes(&mut buf);
        let mut hex = String::with_capacity(64);
        for b in buf {
            hex.push_str(&format!("{b:02x}"));
        }
        hex
    }

    /// Creates an auth manager initialized with a fresh random loopback token.
    pub fn new_random() -> Self {
        Self::with_loopback_token(Self::generate_token())
    }

    pub fn with_loopback_token(token: impl Into<String>) -> Self {
        Self {
            loopback_token: RwLock::new(token.into()),
            addon_tokens: RwLock::new(HashMap::new()),
            paired_phones: RwLock::new(HashMap::new()),
            mobile_sessions: RwLock::new(HashMap::new()),
        }
    }

    pub fn loopback_token(&self) -> String {
        self.loopback_token.read().clone()
    }

    pub fn rotate_loopback_token(&self) -> String {
        let next = Self::generate_token();
        *self.loopback_token.write() = next.clone();
        next
    }

    pub fn is_auth_required(&self) -> bool {
        !self.loopback_token.read().is_empty()
            || !self.addon_tokens.read().is_empty()
            || !self.paired_phones.read().is_empty()
    }

    /// Standard AddonSDKWife credential file path: `<base_dir>/addons/<port>/id-<addon_id>.token`.
    pub fn credential_path(base_dir: &Path, port: u16, addon_id: &str) -> PathBuf {
        base_dir
            .join("addons")
            .join(port.to_string())
            .join(format!("id-{addon_id}.token"))
    }

    pub fn register_addon_token(&self, addon_id: &str, token: impl Into<String>) -> Result<()> {
        if !is_valid_addon_id(addon_id) {
            return Err(anyhow!("invalid addon_id: {addon_id}"));
        }
        let tok = token.into();
        if tok.is_empty() {
            return Err(anyhow!("addon token cannot be empty"));
        }
        self.addon_tokens.write().insert(addon_id.to_string(), tok);
        Ok(())
    }

    /// Provisions (or returns existing) random token for `addon_id` and persists it to disk.
    pub fn provision_to_disk(
        &self,
        base_dir: &Path,
        port: u16,
        addon_id: &str,
    ) -> Result<(String, PathBuf)> {
        if !is_valid_addon_id(addon_id) {
            return Err(anyhow!("invalid addon_id: {addon_id}"));
        }
        let path = Self::credential_path(base_dir, port, addon_id);
        let token = if path.is_file() {
            let existing = std::fs::read_to_string(&path)?.trim().to_string();
            if !existing.is_empty() {
                existing
            } else {
                Self::generate_token()
            }
        } else {
            Self::generate_token()
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, token.as_bytes())?;
        self.addon_tokens
            .write()
            .insert(addon_id.to_string(), token.clone());
        Ok((token, path))
    }

    /// Scans `<base_dir>/addons/<port>/id-*.token` and registers all valid addon tokens in memory.
    pub fn load_tokens_from_dir(&self, base_dir: &Path, port: u16) -> Result<usize> {
        let dir = base_dir.join("addons").join(port.to_string());
        if !dir.is_dir() {
            return Ok(0);
        }
        let mut count = 0usize;
        for entry in std::fs::read_dir(&dir)?.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some(rest) = fname.strip_prefix("id-") else {
                continue;
            };
            let Some(addon_id) = rest.strip_suffix(".token") else {
                continue;
            };
            if !is_valid_addon_id(addon_id) {
                continue;
            }
            if let Ok(raw) = std::fs::read_to_string(&path) {
                let tok = raw.trim_start_matches('\u{feff}').trim();
                if !tok.is_empty() && self.register_addon_token(addon_id, tok).is_ok() {
                    count += 1;
                }
            }
        }
        Ok(count)
    }

    /// Registers a paired WifeLink device with a pairing token (random if omitted).
    pub fn pair_phone(
        &self,
        device_id: impl Into<String>,
        name: impl Into<String>,
        pair_token: Option<String>,
    ) -> PairedPhone {
        let dev = device_id.into();
        let now = now_ms();
        let phone = PairedPhone {
            device_id: dev.clone(),
            name: name.into(),
            pair_token: pair_token.unwrap_or_else(Self::generate_token),
            paired_at_ms: now,
            last_seen_ms: now,
        };
        self.paired_phones.write().insert(dev, phone.clone());
        phone
    }

    pub fn unpair_phone(&self, device_id: &str) -> bool {
        let removed = self.paired_phones.write().remove(device_id).is_some();
        self.mobile_sessions
            .write()
            .retain(|_, s| s.device_id != device_id);
        removed
    }

    pub fn has_paired_phone(&self) -> bool {
        !self.paired_phones.read().is_empty()
    }

    /// Loads WifeLink's `data/devices.json` (`[{"dev": "...", "key": "...", "name": "..."}]`).
    pub fn load_paired_devices_file(&self, path: &Path) -> Result<usize> {
        let raw = std::fs::read_to_string(path)?;
        let clean = raw.strip_prefix(wife_core::text::BOM).unwrap_or(&raw);
        let items: Vec<Value> = serde_json::from_str(clean)?;
        let mut count = 0;
        let now = now_ms();
        let mut guard = self.paired_phones.write();
        for item in items {
            let Some(obj) = item.as_object() else { continue };
            let dev = obj.get("dev").and_then(|v| v.as_str()).unwrap_or("").trim();
            let key = obj.get("key").and_then(|v| v.as_str()).unwrap_or("").trim();
            if dev.is_empty() || key.is_empty() {
                continue;
            }
            let name = obj
                .get("name")
                .and_then(|v| v.as_str())
                .map(str::to_owned).unwrap_or_else(|| wife_i18n::global().her().text(wife_i18n::PromptKey::AddonMsgPhone).into_string())
                .to_string();
            guard.insert(
                dev.to_string(),
                PairedPhone {
                    device_id: dev.to_string(),
                    name,
                    pair_token: key.to_string(),
                    paired_at_ms: now,
                    last_seen_ms: now,
                },
            );
            count += 1;
        }
        Ok(count)
    }

    pub fn verify_phone_token(&self, device_id: &str, pair_token: &str) -> bool {
        if device_id.is_empty() || pair_token.is_empty() {
            return false;
        }
        let mut phones = self.paired_phones.write();
        if let Some(p) = phones.get_mut(device_id) {
            if ct_eq(&p.pair_token, pair_token) {
                p.last_seen_ms = now_ms();
                return true;
            }
        }
        false
    }

    /// Authenticates an add-on hello frame `(addon_id, token)`.
    pub fn authenticate(&self, addon_id: &str, token: &str) -> bool {
        if !is_valid_addon_id(addon_id) {
            return false;
        }
        if !self.is_auth_required() {
            return true;
        }
        if token.is_empty() {
            return false;
        }
        // 1. Per-addon token match
        if let Some(expected) = self.addon_tokens.read().get(addon_id) {
            if ct_eq(token, expected) {
                return true;
            }
        }
        // 2. Global loopback random token match
        {
            let lb = self.loopback_token.read();
            if !lb.is_empty() && ct_eq(token, &lb) {
                return true;
            }
        }
        // 3. WifeLink paired phone token match (`pair_token` or `device_id:pair_token`)
        if addon_id == MOBILE_ADDON_ID {
            let mut phones = self.paired_phones.write();
            if let Some((dev, tok)) = token.split_once(':') {
                if let Some(p) = phones.get_mut(dev) {
                    if ct_eq(&p.pair_token, tok) {
                        p.last_seen_ms = now_ms();
                        return true;
                    }
                }
            } else {
                for p in phones.values_mut() {
                    if ct_eq(&p.pair_token, token) {
                        p.last_seen_ms = now_ms();
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Authenticates an HTTP WebSocket upgrade request using `Authorization: Bearer <token>`
    /// or `?token=<token>` (accepting loopback token, provisioned per-addon tokens, and paired phones).
    /// Returns `Ok(Some(addon_id))` when authenticated at upgrade, `Ok(None)` when no HTTP credentials
    /// were supplied (deferring to v1 `hello`), or `Err(())` when supplied credentials are invalid.
    pub fn authenticate_http_request(
        &self,
        auth_header: Option<&str>,
        query: Option<&str>,
    ) -> std::result::Result<Option<String>, ()> {
        self.check_http_credentials(auth_header, query)
    }

    /// Validates an HTTP upgrade `Authorization: Bearer <token>` header or `?token=` query param.
    /// Returns `Ok(Some(addon_id))` if authenticated via HTTP, `Ok(None)` if no HTTP credential
    /// was supplied (so WS should proceed to v1 `hello` handshake), or `Err(())` if invalid.
    pub fn check_http_credentials(
        &self,
        auth_header: Option<&str>,
        query: Option<&str>,
    ) -> std::result::Result<Option<String>, ()> {
        let mut q_token: Option<String> = None;
        let mut q_addon: Option<String> = None;
        if let Some(q) = query {
            for pair in q.split('&') {
                if let Some((k, v)) = pair.split_once('=') {
                    if k == "token" {
                        q_token = Some(v.to_string());
                    } else if k == "addon_id" {
                        q_addon = Some(v.to_string());
                    }
                }
            }
        }
        let bearer = auth_header.and_then(|h| h.strip_prefix("Bearer "));
        let supplied = bearer.or(q_token.as_deref());
        let Some(tok) = supplied else {
            return Ok(None);
        };
        let addon_id = q_addon
            .filter(|id| is_valid_addon_id(id))
            .unwrap_or_else(|| "local-client".to_string());
        if self.authenticate(&addon_id, tok) {
            return Ok(Some(addon_id));
        }
        // Also allow matching any provisioned addon token or paired phone when addon_id wasn't in query
        if let Some(id) = self
            .addon_tokens
            .read()
            .iter()
            .find(|(_, expected)| ct_eq(tok, expected))
            .map(|(k, _)| k.clone())
        {
            return Ok(Some(id));
        }
        if self.authenticate(MOBILE_ADDON_ID, tok) {
            return Ok(Some(MOBILE_ADDON_ID.to_string()));
        }
        Err(())
    }

    pub fn start_mobile_session(
        &self,
        device_id: &str,
        pair_token: &str,
        app: &str,
        transport: MobileTransport,
    ) -> Result<MobileSessionState> {
        if !self.verify_phone_token(device_id, pair_token) {
            return Err(anyhow!("invalid mobile pairing token"));
        }
        let session_id = format!("mob-{}", &Self::generate_token()[..16]);
        let state = MobileSessionState {
            session_id: session_id.clone(),
            device_id: device_id.to_string(),
            app: if app.is_empty() {
                "open".to_string()
            } else {
                app.to_string()
            },
            transport,
            in_call: false,
            near_pc: false,
            sleep_active: false,
            voice_replies: false,
            relay_route: None,
            last_seen_ms: now_ms(),
        };
        self.mobile_sessions
            .write()
            .insert(session_id, state.clone());
        Ok(state)
    }

    pub fn update_mobile_session(
        &self,
        session_id: &str,
        f: impl FnOnce(&mut MobileSessionState),
    ) -> bool {
        let mut sessions = self.mobile_sessions.write();
        if let Some(s) = sessions.get_mut(session_id) {
            f(s);
            s.last_seen_ms = now_ms();
            true
        } else {
            false
        }
    }

    pub fn end_mobile_session(&self, session_id: &str) -> bool {
        self.mobile_sessions.write().remove(session_id).is_some()
    }

    pub fn mobile_session(&self, session_id: &str) -> Option<MobileSessionState> {
        self.mobile_sessions.read().get(session_id).cloned()
    }

    pub fn active_mobile_sessions(&self) -> Vec<MobileSessionState> {
        self.mobile_sessions.read().values().cloned().collect()
    }
}
