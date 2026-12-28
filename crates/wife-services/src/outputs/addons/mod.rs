//! Layer 2b (`outputs/addons`): Modular AddonSDKWife v1 WebSocket gateway & transport layer.
//!
//! Strictly acyclic Layer 2b:
//! - ZERO `Weak<ConversationCoordinator>`, ZERO `Weak<PerceptionWatcher>`, ZERO `ContinuousMind`,
//!   ZERO `runtime::*`, ZERO `vision::*`, ZERO cross-output imports.
//! - Talks to Layer 2a/3 strictly through the narrow `InboundSenseSink` trait.
//! - NEVER returns fake `{"accepted": true}` on dropped camera/voice/photo/voiceprint RPCs:
//!   returns explicit `503` whenever the inbound sink or required capability is unavailable.

pub mod actions;
pub mod auth;
pub mod frame;
pub mod lease;
pub mod mobile_relay;
pub mod process_mgr;
pub mod ws_server;

use serde_json::Value;

pub use actions::*;
pub use auth::*;
pub use frame::*;
pub use lease::*;
pub use mobile_relay::*;
pub use process_mgr::*;
pub use ws_server::*;

/// Typed raw binary uplink audio chunk forwarded from WebSocket receive loop in wire order.
#[derive(Debug, Clone)]
pub struct MobileAudioUplinkChunk {
    pub peer_id: u64,
    pub stream_id: u64,
    pub addon_id: String,
    pub session: String,
    pub pcm: Vec<u8>,
}

/// Narrow Layer-2b -> Layer-3/4 callback boundary replacing `Weak<ConversationCoordinator>` and
/// `Weak<PerceptionWatcher>`. Implemented cleanly in Layer 4 (`bootstrap.rs`) or tests.
pub trait InboundSenseSink: Send + Sync {
    /// Active character identifier (empty if no character is loaded).
    fn active_character_id(&self) -> String;

    /// Active character info snapshot (name, address, avatar path, capabilities) for mobile clients.
    fn character_info_snapshot(&self) -> Option<Value>;

    /// Current live expression snapshot for mobile presentation updates.
    fn expression_snapshot(&self) -> ExpressionSnapshot;

    /// Current spatial audio metadata for downlink PCM framing.
    fn spatial_audio_meta(&self, channels: u16) -> SpatialAudioMeta;

    /// Forward an inbound addon/mobile user message into the living mind.
    fn on_user_message(&self, addon_id: &str, body: &Value) -> std::result::Result<Value, (u16, String)>;

    /// Forward an inbound mobile photo into the living mind.
    fn on_mobile_photo(
        &self,
        addon_id: &str,
        bytes: Vec<u8>,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)>;

    /// Forward an inbound mobile camera frame (strictly in-memory) into `CameraSense`.
    fn on_mobile_camera_frame(
        &self,
        bytes: Vec<u8>,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)>;

    /// Forward an inbound mobile voice clip into `MicVoiceSense`.
    fn on_mobile_voice(
        &self,
        bytes: Vec<u8>,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)>;

    /// Forward an inbound mobile voiceprint enrollment sample.
    fn on_mobile_voiceprint(
        &self,
        bytes: Vec<u8>,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)>;

    /// Forward structured mobile telemetry (biometrics/health/motion/device) into `MobileSense`.
    fn on_mobile_telemetry(
        &self,
        kind: &str,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)>;

    /// Forward game/addon world state snapshot into `GameWorldSense`.
    fn on_addon_state(&self, addon_id: &str, state: &Value);

    /// Cancel an active turn by ID.
    fn cancel_turn(&self, turn_id: i64) -> bool;

    /// Record mobile surface activity so desktop presence yields cleanly.
    fn record_mobile_activity(&self, activity: &str);

    /// Synchronize mobile sleep-companion session state.
    fn sync_mobile_sleep(&self, session: &str, active: bool);

    /// Query recent chat history for mobile thin-terminal sync.
    fn query_history(&self, body: &Value) -> std::result::Result<Value, (u16, String)>;

    /// Transcribe uploaded audio (`stt` v1 RPC).
    fn on_stt(
        &self,
        _addon_id: &str,
        _bytes: Vec<u8>,
        _body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Err((503, "capability_unavailable: stt".into()))
    }

    /// Describe an uploaded image (`see` v1 RPC).
    fn on_see(
        &self,
        _addon_id: &str,
        _bytes: Vec<u8>,
        _body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Err((503, "capability_unavailable: see".into()))
    }

    /// Synthesize speech audio (`tts` v1 RPC), returning encoded WAV bytes.
    fn on_tts(
        &self,
        _addon_id: &str,
        _body: &Value,
    ) -> std::result::Result<Vec<u8>, (u16, String)> {
        Err((503, "capability_unavailable: tts".into()))
    }

    /// Fetch the active character's avatar (`avatar` v1 RPC).
    fn on_avatar(&self, _body: &Value) -> std::result::Result<Value, (u16, String)> {
        Ok(serde_json::json!({ "avatar_id": "", "jpeg": "" }))
    }

    /// Handle factual application events (`events` v1 RPC).
    fn on_addon_events(
        &self,
        _addon_id: &str,
        _events: &[Value],
        _app_context: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Ok(serde_json::json!({ "ok": true, "accepted": _events.len(), "actions": [] }))
    }

    /// Query the active character's prerecorded `VoiceBank` catalog (`voice-bank` v1 RPC).
    fn on_voice_bank(
        &self,
        _addon_id: &str,
        _body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Ok(serde_json::json!({
            "ready_clips": 0,
            "lines": {},
            "available": false,
            "reason": "voice_bank_not_generated",
        }))
    }

    /// Report actual downlink playback completion or cancellation (`audio-result` v1 RPC).
    fn on_audio_result(
        &self,
        _addon_id: &str,
        _body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Ok(serde_json::json!({ "ok": true }))
    }

    /// Query live active character DB & runtime state (`context` v1 RPC).
    fn on_context(&self, _body: &Value) -> std::result::Result<Value, (u16, String)> {
        Ok(serde_json::json!({
            "available": false,
            "events": [],
            "user": [],
            "replies": [],
            "preferences": [],
            "voice_active": false,
        }))
    }

    /// Record real outcome of an external action executed by an add-on (`action-result` v1 RPC).
    fn on_action_result(
        &self,
        _addon_id: &str,
        _body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Ok(serde_json::json!({ "ok": true }))
    }

    /// Ingest raw binary call uplink PCM chunks in strict FIFO order (0-byte `pcm` signals EOF).
    fn on_mobile_audio_uplink(&self, _chunk: MobileAudioUplinkChunk) {}

    /// Clean up any open mobile call uplink stream buffers owned by a disconnected WebSocket peer.
    fn on_mobile_peer_disconnected(&self, _peer_id: u64) {}

    /// Clean up stateful game/addon world slots when the last WebSocket peer for `addon_id` disconnects.
    fn on_addon_disconnected(&self, _addon_id: &str) {}
}
