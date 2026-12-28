//! AddonSDKWife v1 WebSocket gateway, AddonAuth, AddonActions, ListenLease,
//! WifeLink remote linkage (spatial separation, audio relay, sleep ambience),
//! and `wife-addon.json` manifest discovery / subprocess lifecycle management.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

pub const DEFAULT_ADDON_HOST: &str = "127.0.0.1";
pub const DEFAULT_ADDON_PORT: u16 = 18765;
pub const ADDON_PROTOCOL_VERSION: u32 = 1;
pub const ADDON_WS_PATH: &str = "/v1/addon";
pub const MOBILE_ADDON_ID: &str = "wife-mobile";
pub const ADDON_MANIFEST_NAME: &str = "wife-addon.json";
pub const ADDON_BINDING_NAME: &str = "wife-binding.json";
pub const MAX_UPLOAD_BYTES: usize = 32 * 1024 * 1024;
/// Runaway-guard limits matching `protocol_contract.json` (`generation_limits.max_chars`).
pub const PROTOCOL_MAX_TEXT_CHARS: usize = 32_768;
pub const PROTOCOL_MAX_METADATA_CHARS: usize = 4_096;
pub const PROTOCOL_MAX_IDENTIFIER_CHARS: usize = 256;
pub const PROTOCOL_MAX_ABILITIES: usize = 16;
pub(crate) const PEER_OUTBOX_CAP: usize = 512;
pub(crate) const RELAY_LEASE_SECS: u64 = 5;

/// Reads the canonical default addon port from embedded `protocol_contract.json`.
pub fn protocol_default_port() -> u16 {
    static PORT: OnceLock<u16> = OnceLock::new();
    *PORT.get_or_init(|| {
        serde_json::from_str::<Value>(wife_core::embedded_assets::PROTOCOL_CONTRACT_JSON)
            .ok()
            .and_then(|v| v.get("default_addon_port").and_then(Value::as_u64))
            .and_then(|p| u16::try_from(p).ok())
            .filter(|&p| p > 0)
            .unwrap_or(DEFAULT_ADDON_PORT)
    })
}

/// Resolves the addon WebSocket port dynamically from `wife-binding.json` (`addon_port`),
/// falling back to `<wife_root>/config/wife_config.json` (`addon_api_port`), and finally
/// the shared protocol contract default.
pub fn resolve_port_from_binding(binding_path: &Path) -> u16 {
    let parsed: Option<Value> = std::fs::read_to_string(binding_path)
        .ok()
        .and_then(|raw| {
            let clean = raw.strip_prefix(wife_core::text::BOM).unwrap_or(&raw);
            serde_json::from_str(clean).ok()
        });
    if let Some(ref val) = parsed {
        if let Some(port) = val
            .get("addon_port")
            .and_then(Value::as_u64)
            .and_then(|p| u16::try_from(p).ok())
            .filter(|&p| p > 0)
        {
            return port;
        }
        if let Some(root) = val
            .get("wife_root")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let cfg_path = Path::new(root).join("config").join("wife_config.json");
            if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
                let clean = raw.strip_prefix(wife_core::text::BOM).unwrap_or(&raw);
                if let Ok(cfg) = serde_json::from_str::<Value>(clean) {
                    if let Some(port) = cfg
                        .get("addon_api_port")
                        .and_then(Value::as_u64)
                        .and_then(|p| u16::try_from(p).ok())
                        .filter(|&p| p > 0)
                    {
                        return port;
                    }
                }
            }
        }
    }
    protocol_default_port()
}

/// Resolves the addon credential directory dynamically:
/// 1. `WIFE_CREDENTIAL_DIR` env var override
/// 2. `<wife_root>/addons` (portable `AppHome` / `wife-binding.json`)
/// 3. `<WIFE_HOME>/addons` env var
/// 4. OS user-data fallback (`%LOCALAPPDATA%/Wife/addons` on Windows).
pub fn resolve_credential_dir(wife_root: Option<&Path>) -> PathBuf {
    if let Ok(override_dir) = std::env::var("WIFE_CREDENTIAL_DIR") {
        let trimmed = override_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Some(root) = wife_root {
        if !root.as_os_str().is_empty() {
            return root.join("addons");
        }
    }
    if let Ok(home) = std::env::var("WIFE_HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("addons");
        }
    }
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            let trimmed = local.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("Wife").join("addons");
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("Wife")
                .join("addons");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("Wife").join("addons");
        }
    }
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home)
        .join(".local")
        .join("share")
        .join("Wife")
        .join("addons")
}

/// Acoustic amplitude and mouth/viseme cue computed directly from PCM16-LE samples.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AudioCueMetrics {
    pub rms: f32,
    pub peak: f32,
    pub mouth_open: f32,
    pub viseme: &'static str,
}

/// Computes normalized RMS amplitude, peak, mouth openness, and acoustic viseme bucket
/// from little-endian 16-bit signed PCM bytes using pure DSP arithmetic.
pub fn analyze_pcm16_cue(pcm: &[u8], channels: u16) -> AudioCueMetrics {
    let ch = usize::from(channels.max(1));
    let frame_bytes = ch * 2;
    let total_frames = pcm.len() / frame_bytes;
    if total_frames == 0 {
        return AudioCueMetrics {
            rms: 0.0,
            peak: 0.0,
            mouth_open: 0.0,
            viseme: "sil",
        };
    }
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    let mut zero_crossings = 0usize;
    let mut prev_sign = 0i8;
    for frame in pcm.chunks_exact(frame_bytes) {
        let mut mono = 0.0f32;
        for c in 0..ch {
            let lo = frame[c * 2];
            let hi = frame[c * 2 + 1];
            let sample = i16::from_le_bytes([lo, hi]) as f32 / 32768.0;
            mono += sample;
        }
        mono /= ch as f32;
        let abs = mono.abs();
        if abs > peak {
            peak = abs;
        }
        sum_sq += f64::from(mono) * f64::from(mono);
        let sign = if mono > 0.001 {
            1
        } else if mono < -0.001 {
            -1
        } else {
            0
        };
        if sign != 0 {
            if prev_sign != 0 && sign != prev_sign {
                zero_crossings += 1;
            }
            prev_sign = sign;
        }
    }
    let rms = (sum_sq / total_frames as f64).sqrt().clamp(0.0, 1.0) as f32;
    let zcr = zero_crossings as f32 / total_frames as f32;
    let mouth_open = (rms * 3.2).clamp(0.0, 1.0);
    let viseme = if rms < 0.012 {
        "sil"
    } else if rms < 0.03 {
        "closed"
    } else if zcr > 0.18 {
        "ee"
    } else if zcr < 0.08 {
        "oh"
    } else {
        "aa"
    };
    AudioCueMetrics {
        rms,
        peak: peak.clamp(0.0, 1.0),
        mouth_open,
        viseme,
    }
}

/// 3D spatial source metadata attached to downlink audio streams and live expression updates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialAudioMeta {
    pub mode: String,
    pub channels: u16,
    pub position: [f64; 3],
    pub distance_m: f64,
    pub zone: String,
    pub hrtf: bool,
    pub attenuation: String,
}

impl SpatialAudioMeta {
    pub fn from_context(channels: u16, mind: Option<&wife_mind::brain::Mind>) -> Self {
        let (distance_m, zone) = mind
            .map(|m| m.emotions.spatial_proximity(None))
            .unwrap_or((1.0, "beside"));
        let hrtf = channels >= 2;
        let mode = if hrtf { "binaural" } else { "mono" }.to_string();
        let attenuation = if hrtf { "hrtf" } else { "positional_3d" }.to_string();
        Self {
            mode,
            channels: channels.max(1),
            position: [0.0, 0.0, -distance_m],
            distance_m,
            zone: zone.to_string(),
            hrtf,
            attenuation,
        }
    }
}

/// Live character expression/mood snapshot attached to audio streams and pushed to add-ons.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpressionSnapshot {
    pub mood: String,
    pub intensity: f64,
    pub voice_emotion: String,
    pub active_feelings: Value,
}

impl Default for ExpressionSnapshot {
    fn default() -> Self {
        Self::from_mind(None)
    }
}

impl ExpressionSnapshot {
    pub fn from_mind(mind: Option<&wife_mind::brain::Mind>) -> Self {
        let Some(mind) = mind else {
            return Self {
                mood: "neutral".to_string(),
                intensity: 0.0,
                voice_emotion: "general".to_string(),
                active_feelings: json!({}),
            };
        };
        let values = mind.emotions.values(None);
        let mut dominant_name = "neutral".to_string();
        let mut dominant_val = 0.0f64;
        let mut active = Map::new();
        for (name, val) in values {
            if val.is_finite() && val > 0.05 {
                let rounded = (val * 1000.0).round() / 1000.0;
                active.insert(name.clone(), json!(rounded));
                if val > dominant_val {
                    dominant_val = val;
                    dominant_name = name;
                }
            }
        }
        Self {
            mood: dominant_name,
            intensity: (dominant_val * 1000.0).round() / 1000.0,
            voice_emotion: mind.emotions.voice(None).to_string(),
            active_feelings: Value::Object(active),
        }
    }
}

/// Inbound event channel into the host runtime: `(event_name, json_payload)`.
pub type AddonInboundTx = mpsc::UnboundedSender<(String, Value)>;

/// Optional callback for raw uplink audio PCM/Opus frames from WifeLink.
pub type MobileAudioUplinkHandler = Arc<dyn Fn(&str, u64, &[u8]) + Send + Sync>;

/// Peer-aware uplink audio callback: `(addon_id, peer_id, stream_id, payload)`.
pub type MobileAudioPeerUplinkHandler = Arc<dyn Fn(&str, u64, u64, &[u8]) + Send + Sync>;

/// Optional callback invoked when a WebSocket peer disconnects: `(addon_id, peer_id)`.
pub type PeerDisconnectHandler = Arc<dyn Fn(&str, u64) + Send + Sync>;

/// In-memory visual description callback for phone-uploaded JPEG bytes `(image_bytes, scene_hint) -> Result<description>` (never written to disk).
pub type MobileCameraDescriber = Arc<dyn Fn(&[u8], &str) -> Result<String> + Send + Sync>;

/// In-memory STT callback for addon/phone-uploaded audio bytes `(addon_id, audio_bytes) -> Option<transcript>`.
pub type MobileSpeechTranscriber = Arc<dyn Fn(&str, &[u8]) -> Option<String> + Send + Sync>;

/// Detailed STT outcome distinguishing unavailable, voiceprint mismatch, empty speech, and transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MobileSpeechOutcome {
    Ok(String),
    Empty,
    VoiceprintMismatch,
    Unavailable(String),
}

pub type MobileSpeechDetailedTranscriber =
    Arc<dyn Fn(&str, &[u8]) -> MobileSpeechOutcome + Send + Sync>;

/// Mobile voiceprint management callback `(action, audio_bytes) -> Result<count, (status, message)>`.
pub type MobileVoiceprintHandler =
    Arc<dyn Fn(&str, Option<&[u8]>) -> std::result::Result<u64, (u16, String)> + Send + Sync>;

/// Check whether local ASR is genuinely available.
pub type AsrReadyCheck = Arc<dyn Fn() -> bool + Send + Sync>;

// -----------------------------------------------------------------------------
// Wire framing (AddonSDKWife v1, frame kind lives in `type`)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddonFrame {
    #[serde(default, rename = "type")]
    pub event: String,
    #[serde(default)]
    pub body: Value,
    #[serde(default)]
    pub id: Option<Value>,
}

pub fn parse_addon_frame(raw: &str) -> Option<AddonFrame> {
    let val: Value = serde_json::from_str(raw).ok()?;
    let obj = val.as_object()?;
    let event = obj
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let body = obj.get("body").cloned().unwrap_or(Value::Null);
    let id = obj.get("id").cloned();
    Some(AddonFrame { event, body, id })
}

/// Encodes a host->addon event frame (AddonSDKWife v1 `type`).
pub fn encode_addon_event(event: &str, body: Value) -> String {
    json!({"type": event, "body": body}).to_string()
}

pub fn encode_addon_response(request_id: &str, ok: bool, body: Value) -> String {
    json!({"type": "response", "id": request_id, "ok": ok, "body": body}).to_string()
}

/// Wire v1 binary frame: 8-byte big-endian `u64` stream_id followed by raw bytes.
pub fn encode_binary_frame(stream_id: u64, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(&stream_id.to_be_bytes());
    out.extend_from_slice(payload);
    out
}

pub fn split_binary_frame(data: &[u8]) -> Option<(u64, &[u8])> {
    if data.len() < 8 {
        return None;
    }
    let mut hdr = [0u8; 8];
    hdr.copy_from_slice(&data[..8]);
    Some((u64::from_be_bytes(hdr), &data[8..]))
}

pub fn is_valid_addon_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 80
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

pub fn is_valid_tool_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 80
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.')
}

pub(crate) fn ct_eq(a: &str, b: &str) -> bool {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub(crate) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub(crate) fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

pub fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn decode_hex(s: &str) -> Option<Vec<u8>> {
    let bytes = s.trim().as_bytes();
    if bytes.is_empty() || bytes.len() % 2 != 0 {
        return None;
    }
    let val = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        out.push((val(pair[0])? << 4) | val(pair[1])?);
    }
    Some(out)
}
