//! Layer 2a (`senses/inbound`): Narrow inbound sense callback boundary shared cleanly between
//! `senses/mobile` (`DirectMobileHostSink`, zero localhost WS hop) and `outputs/addons` (Addon v2).
//!
//! Strictly Layer 2a: ZERO imports of `outputs/`, `mind_loop/`, or `bootstrap`.

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// Spatial audio metadata attached to downlink PCM streams.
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

/// Typed raw binary uplink audio chunk forwarded in strict wire order.
#[derive(Debug, Clone)]
pub struct MobileAudioUplinkChunk {
    pub peer_id: u64,
    pub stream_id: u64,
    pub addon_id: String,
    pub session: String,
    pub pcm: Vec<u8>,
}

/// Narrow Layer-2 -> Layer-3/4 callback boundary shared by `DirectMobileHostSink` and
/// `AddonApiServer`. Implemented cleanly in Layer 4 (`bootstrap.rs`) or tests.
pub trait InboundSenseSink: Send + Sync {
    /// Active character identifier (empty if no character is loaded).
    fn active_character_id(&self) -> String;

    /// Active character info snapshot (name, address, avatar path, capabilities) for clients.
    fn character_info_snapshot(&self) -> Option<Value>;

    /// Current live expression snapshot for presentation updates.
    fn expression_snapshot(&self) -> ExpressionSnapshot;

    /// Current spatial audio metadata for downlink PCM framing.
    fn spatial_audio_meta(&self, channels: u16) -> SpatialAudioMeta;

    /// Whether TTS is currently ready to synthesize speech.
    fn tts_ready(&self) -> bool {
        false
    }

    /// Whether the local LLM brain is currently ready.
    fn llm_ready(&self) -> bool {
        false
    }

    /// Forward an inbound verified owner mobile message (`VerifiedOwnerUtterance`,
    /// called strictly by `DirectMobileHostSink`).
    fn on_user_message(&self, addon_id: &str, body: &Value) -> std::result::Result<Value, (u16, String)>;

    /// Forward a third-party Addon v2 `turn.submit` (`AddonInteraction`, NEVER
    /// `VerifiedOwnerUtterance`).
    fn on_addon_turn(
        &self,
        addon_id: &str,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        self.on_user_message(addon_id, body)
    }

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

    /// Transcribe uploaded audio (`stt` RPC).
    fn on_stt(
        &self,
        _addon_id: &str,
        _bytes: Vec<u8>,
        _body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Err((503, "capability_unavailable: stt".into()))
    }

    /// Describe an uploaded image (`see` RPC).
    fn on_see(
        &self,
        _addon_id: &str,
        _bytes: Vec<u8>,
        _body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Err((503, "capability_unavailable: see".into()))
    }

    /// Synthesize speech audio (`tts` RPC), returning encoded WAV bytes.
    fn on_tts(
        &self,
        _addon_id: &str,
        _body: &Value,
    ) -> std::result::Result<Vec<u8>, (u16, String)> {
        Err((503, "capability_unavailable: tts".into()))
    }

    /// Fetch the active character's avatar (`avatar` RPC).
    fn on_avatar(&self, _body: &Value) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({ "avatar_id": "", "jpeg": "" }))
    }

    /// Handle factual application events (`event.emit` RPC).
    fn on_addon_events(
        &self,
        _addon_id: &str,
        _events: &[Value],
        _app_context: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({ "ok": true, "accepted": _events.len(), "actions": [] }))
    }

    /// Query the active character's prerecorded `VoiceBank` catalog (`voice.bank` RPC).
    fn on_voice_bank(
        &self,
        _addon_id: &str,
        _body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({
            "ready_clips": 0,
            "lines": {},
            "available": false,
            "reason": "voice_bank_not_generated",
        }))
    }

    /// Report actual downlink playback completion or cancellation (`audio.result` RPC).
    fn on_audio_result(
        &self,
        _addon_id: &str,
        _body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({ "ok": true }))
    }

    /// Query live active character DB & runtime state (`context` RPC).
    fn on_context(&self, _body: &Value) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({
            "available": false,
            "events": [],
            "user": [],
            "replies": [],
            "preferences": [],
            "voice_active": false,
        }))
    }

    /// Record real outcome of an external action executed by an add-on (`action.report` RPC).
    fn on_action_result(
        &self,
        _addon_id: &str,
        _body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({ "ok": true }))
    }

    /// Ingest raw binary call uplink PCM chunks in strict FIFO order (0-byte `pcm` signals EOF).
    fn on_mobile_audio_uplink(&self, _chunk: MobileAudioUplinkChunk) {}

    /// Clean up any open mobile call uplink stream buffers owned by a disconnected peer.
    fn on_mobile_peer_disconnected(&self, _peer_id: u64) {}

    /// Clean up stateful game/addon world slots when the last peer for `addon_id` disconnects.
    fn on_addon_disconnected(&self, _addon_id: &str) {}
}
