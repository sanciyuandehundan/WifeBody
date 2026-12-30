//! Layer 4 (`bootstrap`): Linear Acyclic DAG Runtime Lifecycle (`WifeRuntime`).
//!
//! Strict top-down linear construction order:
//!   `Config + ServicesSpec -> Engines -> Drivers -> LiveWorld -> OutputSinks -> Subconscious -> ContinuousMind -> Senses -> AddonServer -> SubconsciousPump & Bounded Schedulers`
//!
//! Architectural guarantees:
//! - ZERO `Weak` cycles!
//! - Explicit startup `CapabilityHealth` verification for every enabled slot/sense/output.
//! - Zero toxic silent downgrades (`tts_manager.start()` failure, missing `EmbeddingCache`,
//!   missing `NativeOcrEngine`/`SigLIP2`/`SpeechModels`/`CedAudioTagger`/`E4B` all surface
//!   explicit `CapabilityHealth::Unavailable`).
//! - Fails fast on `AddonApiServer::start()` TCP bind error.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use chrono::FixedOffset;
use parking_lot::{Mutex, RwLock};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use wife_core::bus::{Bus, SubscriptionId, Topic};
use wife_core::character::{load_character, Character};
use wife_core::config::{SharedListenerHeadPose, WifeConfig};
use wife_core::home::AppHome;
use wife_infer::cloud::CloudEndpoint;
use wife_mind::brain::{BrainClient, Mind};
use wife_mind::db::Database;
use wife_mind::emotions::Emotions;
use wife_mind::intuition::SensoryIntuition;
use wife_mind::memory::Memory;
use wife_mind::preference_policy::PreferencePolicy;
use wife_mind::slots::SlotId;
use wife_mind::threads::Threads;

use crate::drivers::pc_control::{InputBackend, MockInputBackend, PcController, Win32InputBackend};
use crate::drivers::vram_nvml::{
    sample_vram_and_game, VramAutoSwitcher, VramModeSetting, VramModeWatcher, VramWatcherConfig,
};
use crate::drivers::wasapi_in::{encode_wav_pcm16, VoiceInputGate};
use crate::drivers::waveout_sink::{AudioSink, NullAudioSink, WaveOutPlayer};
use crate::drivers::win32_screen::Win32GdiCapturer;
use crate::engines::brain_cloud::CloudBrainClient;
use crate::engines::native::{self, NativeKernel};
use crate::engines::ced_audio::CedAudioTagger;
use crate::engines::gemma4_e4b::{E4bAudioFrontend, DEFAULT_E4B_MANIFEST_REL};
use crate::engines::memory_cache::EmbeddingCache;
use crate::engines::models_shelf;
use crate::engines::ort_speech::{
    CamPlusPlusOrt, NativeAsrPaths, SenseVoiceOrt, SpeakerVerifier, SpeechModels, TurnSenseOrt,
    VoiceprintCondition,
};
use crate::engines::ort_vision::{NativeOcrEngine, OcrReader, Siglip2Config, Siglip2ImageEmbedder};
use crate::engines::qwen3_asr::{HighAccuracyAsrEngine, Qwen3AsrOnnx, Qwen3AsrResult};
use crate::engines::rgb_frame::RgbFrame;
use crate::engines::traits::{
    base64_encode, is_dark_image_bytes, AsrEngine, AudioUnderstander, CapabilityHealth,
    ImageSemantic, MultimodalEmbedder, SemanticTurnEngine, ServicesSpec, SpeakerEmbedder,
    SpeechEmotionRecognizer, TextCondenser, TurnEndpointEngine, VadEngine,
};
use crate::engines::tts_zonos::TTSClient;
use crate::mind_loop::characters::VoiceBank;
use crate::mind_loop::continuous_mind::{
    ContinuousMind, ContinuousMindConfig, InputKind, UserInputOptions,
};
use crate::mind_loop::schedulers::{
    BoundedLoopScheduler, OfflineMemoryScheduler, SubconsciousPump, ThinkingScheduler,
};
use crate::mind_loop::subconscious::SubconsciousAttention;
use crate::outputs::addons::frame::{
    is_valid_addon_id, ExpressionSnapshot, SpatialAudioMeta, MOBILE_ADDON_ID,
};
use crate::outputs::addons::process_mgr::discover_addons;
use crate::outputs::addons::ws_server::{
    sensory_gates, start_background_addons, AddonApiServer, AddonOutputSink,
};
use crate::outputs::addons::InboundSenseSink;
use crate::outputs::desktop_ui::DesktopUiSink;
use crate::outputs::mobile_relay::{
    ConfiguredAudioSink, ConfiguredSinkConfig, MobileRelayOutputSink,
};
use crate::outputs::tools::bilibili::BilibiliClient;
use crate::outputs::tools::chrome_search::ChromeGoogleSearch;
use crate::outputs::tools::her_pc::HerPc;
use crate::outputs::tools::her_sandbox::HerSandbox;
use crate::outputs::tools::her_world::{HerWorld, HerWorldConfig};
use crate::outputs::tools::lookup::UserLocationStore;
use crate::outputs::tools::tool_dispatcher::{ToolContext, ToolDispatcher};
use crate::outputs::voice::binaural_physics::resolve_foley_dir;
use crate::outputs::voice::companionship_beds::{
    ClingingBreathPlayer, SilenceKeeper, SleepAmbienceRunner,
};
use crate::outputs::voice::cue_manifest::{TtsManager, TtsManagerConfig};
use crate::outputs::voice::foley::FoleyAssetPool;
use crate::outputs::voice::sleep_ambience_dsp::SleepAmbience;
use crate::outputs::voice::voice_out::{VoiceOutConfig, VoiceOutPipeline, VoiceOutputSink};
use crate::outputs::{AddonToolDelegate, DownlinkAudioTransport, OutputRegistry};
use crate::senses::ambient::{AmbientFrame, AmbientSense, AudioOrigin};
use crate::senses::camera::{CameraFrameInput, CameraSense, CameraSenseConfig};
use crate::senses::desktop_os::{DesktopOsSense, PerceptionWatcher};
use crate::senses::game_world::GameWorldSense;
use crate::senses::mic_voice::{
    MicAmbientPacket, MicVoiceConfig, MicVoiceEngines, MicVoiceGates, MicVoicePaths,
    MicVoiceSense, MicVoiceTuning, MobileUplinkPcmRequest, VoiceprintEnrollmentHandle,
};
use crate::senses::mobile::MobileSense;
use crate::senses::pc_audio::{LoopbackSegmentConfig, PcAudioConfig, PcAudioSense};
use crate::senses::screen::{ScreenSense, ScreenSenseConfig, VisionPipeline};
use crate::senses::world_state::{FrameSource, LiveWorld};
use crate::senses::SenseRegistry;

pub use crate::engines::traits::{scale_pcm16_le, stereo_f32_block_to_pcm16};

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn block_on_safe<F, T>(rt: &tokio::runtime::Handle, fut: F) -> T
where
    F: std::future::Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    if tokio::runtime::Handle::try_current().is_ok() {
        let h = rt.clone();
        std::thread::spawn(move || h.block_on(fut))
            .join()
            .expect("bootstrap async bridge panicked")
    } else {
        rt.block_on(fut)
    }
}

/// Resolve the active brain folder manifest (`<shelf>/<folder>/manifest.json`) across
/// `<AppHome>/models/brains` and configured `model_search_dirs` overlays.
/// - If `active_brain` is configured (relative folder name, no `.managed.json`), resolves strictly
///   to that folder or fails closed.
/// - If unset, requires **exactly 1** valid offered brain folder across configured shelves;
///   0 or >1 fails closed with an explicit error.
pub fn default_manifest_path(home: &AppHome) -> Result<PathBuf> {
    let cfg = WifeConfig::load(home.root(), None)?;
    let active = cfg.get_str("active_brain").trim().to_string();
    let shelves = models_shelf::brain_search_dirs(home.root(), Some(&cfg));
    if !active.is_empty() {
        let mut last_err: Option<anyhow::Error> = None;
        for shelf in &shelves {
            match models_shelf::resolve_active_brain(shelf, &active, home.root()) {
                Ok(Some(item)) => return Ok(item.manifest_path),
                Ok(None) => {}
                Err(e) => last_err = Some(e),
            }
        }
        return Err(last_err.unwrap_or_else(|| {
            anyhow::anyhow!("configured active_brain '{active}' not found under models/brains/*/")
        }));
    }

    let mut found: Vec<PathBuf> = Vec::new();
    let mut seen_canon: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    for shelf in &shelves {
        for item in models_shelf::offered_brains(shelf)? {
            let canon = std::fs::canonicalize(&item.manifest_path)
                .unwrap_or_else(|_| item.manifest_path.clone());
            if seen_canon.insert(canon) {
                found.push(item.manifest_path);
            }
        }
    }
    match found.len() {
        1 => Ok(found.into_iter().next().unwrap()),
        0 => anyhow::bail!(
            "no valid brain folder found under models/brains/*/manifest.json"
        ),
        n => anyhow::bail!(
            "found {n} brain folders under models/brains/*/; configure active_brain explicitly"
        ),
    }
}

/// Resolve a character ID or relative/absolute profile path to the canonical `character_profile.json` path.
fn resolve_character_profile_value(home: &AppHome, raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let direct = PathBuf::from(trimmed);
    if direct.is_file() {
        return direct.to_string_lossy().to_string();
    }
    let rel = home.root().join(trimmed);
    if rel.is_file() {
        return rel.to_string_lossy().to_string();
    }
    let by_id = home
        .characters_dir()
        .join(trimmed)
        .join("character_profile.json");
    if by_id.is_file() {
        return by_id.to_string_lossy().to_string();
    }
    trimmed.to_string()
}

/// Resolve active voice directory for a character without hidden fallback guessing.
pub fn resolve_active_voice_dir(voice_dir: &Path, character_id: &str) -> PathBuf {
    crate::outputs::voice::cue_manifest::VoiceVersionIndex::load_or_default(voice_dir, character_id)
        .map(|idx| idx.resolved_active_voice_dir(voice_dir))
        .unwrap_or_else(|_| voice_dir.to_path_buf())
}

fn resolve_ref_audio_in_dir(voice_dir: &Path) -> String {
    let cand = voice_dir.join("ref.wav");
    if cand.is_file() {
        cand.to_string_lossy().to_string()
    } else {
        String::new()
    }
}

/// Runtime startup configuration passed from `wife-app`.
#[derive(Clone)]
pub struct WifeRuntimeConfig {
    pub project_root: PathBuf,
    pub character_id: Option<String>,
    pub brain_manifest: Option<PathBuf>,
    pub enable_tts: bool,
    pub addon_port: u16,
    pub rt_handle: tokio::runtime::Handle,
    pub bus: Option<Bus>,
}

/// Live voiceprint enrollment handle directly backed by `MicVoiceSense::enrollment_handle()`.
pub struct VoiceInputController {
    handle: Arc<VoiceprintEnrollmentHandle>,
    mic_voice: Arc<MicVoiceSense>,
}

impl VoiceInputController {
    fn new(handle: Arc<VoiceprintEnrollmentHandle>, mic_voice: Arc<MicVoiceSense>) -> Self {
        Self { handle, mic_voice }
    }

    pub fn request_voiceprint_enroll(&self) {
        self.handle.request_manual();
    }

    pub fn request_voiceprint_enroll_slot(&self, slot_index: usize, condition: VoiceprintCondition) {
        self.handle.request_slot(slot_index, condition);
    }

    pub fn clear_templates(&self) -> Result<usize> {
        let removed = self.handle.clear_templates()?;
        let _ = self.mic_voice.reload_voiceprints();
        Ok(removed)
    }
}

/// Decode WAV (RIFF/PCM16) or raw PCM16-LE bytes into normalized `f32` samples.
fn decode_wav_or_pcm16_to_f32(bytes: &[u8]) -> Vec<f32> {
    let pcm = if bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        let mut pos = 12usize;
        let mut data_slice = &bytes[44..];
        while pos + 8 <= bytes.len() {
            let tag = &bytes[pos..pos + 4];
            let len = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize;
            let body_start = pos + 8;
            let body_end = body_start.saturating_add(len).min(bytes.len());
            if tag == b"data" {
                data_slice = &bytes[body_start..body_end];
                break;
            }
            pos = body_end + (len & 1);
        }
        data_slice
    } else {
        bytes
    };
    pcm.chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
        .collect()
}

fn resolve_voice_bank_dir(
    character: &Character,
    addon_id: &str,
    requested_bank: Option<&str>,
) -> Option<PathBuf> {
    let char_root = character
        .profile_path
        .parent()
        .map(Path::to_path_buf)
        .or_else(|| character.state_dir.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| character.state_dir.clone());
    let safe_rel = requested_bank.and_then(|raw| {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let p = Path::new(trimmed);
        let is_safe = p
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)));
        is_safe.then(|| p.to_path_buf())
    });
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(rel) = safe_rel {
        candidates.push(char_root.join(&rel));
        candidates.push(character.voice_dir.join(&rel));
        candidates.push(character.state_dir.join(&rel));
    }
    if !addon_id.is_empty() && is_valid_addon_id(addon_id) {
        candidates.push(char_root.join("voice_bank").join(addon_id));
        candidates.push(character.voice_dir.join("voice_bank").join(addon_id));
    }
    candidates.push(char_root.join("voice_bank").join("minecraft"));
    candidates.push(char_root.join("voice_bank"));
    candidates.push(character.voice_dir.join("voice_bank"));
    candidates.push(character.state_dir.join("voice_bank"));
    candidates
        .into_iter()
        .find(|dir| dir.join("catalog.json").is_file())
}

#[derive(Default)]
struct AvatarCache {
    file: Option<(PathBuf, SystemTime, u64)>,
    id: String,
    jpeg: String,
}

impl AvatarCache {
    fn load(&mut self, state_dir: &Path) -> Option<(String, String)> {
        let path = ["png", "jpg", "jpeg", "webp"]
            .into_iter()
            .map(|ext| state_dir.join(format!("avatar.{ext}")))
            .find(|p| p.is_file())?;
        let meta = path.metadata().ok()?;
        let key = (path, meta.modified().ok()?, meta.len());
        if self.file.as_ref() != Some(&key) {
            let img = image::load_from_memory(&std::fs::read(&key.0).ok()?).ok()?;
            let side = img.width().min(img.height()).min(256);
            let square = img
                .resize_to_fill(side, side, image::imageops::FilterType::Lanczos3)
                .into_rgb8();
            let mut bytes = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 90)
                .encode_image(&square)
                .ok()?;
            self.id = wife_mind::memory::sha256_hex(&bytes);
            self.jpeg = base64_encode(&bytes);
            self.file = Some(key);
        }
        Some((self.id.clone(), self.jpeg.clone()))
    }
}

/// Layer-4 adapter implementing Layer-2b `InboundSenseSink` linearly (ZERO `Weak` cycles!).
struct BootstrapInboundSink {
    world: Arc<LiveWorld>,
    mind: Arc<ContinuousMind>,
    voice_out: Arc<VoiceOutPipeline>,
    image_semantic: Option<Arc<dyn ImageSemantic>>,
    policy: Arc<RwLock<PreferencePolicy>>,
    rt_handle: tokio::runtime::Handle,
    camera: Arc<CameraSense>,
    mic_voice: Arc<MicVoiceSense>,
    mobile: Arc<MobileSense>,
    game_world: Arc<GameWorldSense>,
    desktop_os: Arc<DesktopOsSense>,
    avatar_cache: Mutex<AvatarCache>,
}

impl InboundSenseSink for BootstrapInboundSink {
    fn active_character_id(&self) -> String {
        self.mind.active_mind().character.id.clone()
    }

    fn character_info_snapshot(&self) -> Option<Value> {
        let (owner, m) = self.mind.active_snapshot();
        let avatar_id = self
            .avatar_cache
            .lock()
            .load(&m.character.state_dir)
            .map(|(id, _)| id)
            .unwrap_or_default();
        Some(json!({
            "id": m.character.id,
            "character": m.character.id,
            "character_activation_epoch": owner.character_activation_epoch,
            "name": m.character.name,
            "address": m.character.address,
            "primary_language": m.character.primary_language,
            "her_lang": m.character.her_lang().code(),
            "ui_lang": wife_i18n::global().his().lang().code(),
            "avatar_id": avatar_id,
        }))
    }

    fn expression_snapshot(&self) -> ExpressionSnapshot {
        let m = self.mind.active_mind();
        ExpressionSnapshot::from_mind(Some(&m))
    }

    fn spatial_audio_meta(&self, channels: u16) -> SpatialAudioMeta {
        let m = self.mind.active_mind();
        SpatialAudioMeta::from_context(channels, Some(&m))
    }

    fn on_user_message(
        &self,
        addon_id: &str,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let text = body.get("text").and_then(Value::as_str).unwrap_or("");
        let opts = UserInputOptions::from_packet(addon_id, body);
        let outcome = self
            .mind
            .handle_user_input(text, opts)
            .map_err(|e| {
                let msg = e.to_string();
                let code = if msg.contains("recipient mismatch")
                    || msg.contains("stale character activation")
                    || msg.contains("message ID reused")
                {
                    409
                } else {
                    503
                };
                (code, msg)
            })?;
        let emotion = if !outcome.emotion.is_empty() {
            outcome.emotion.clone()
        } else {
            self.expression_snapshot().voice_emotion
        };
        Ok(json!({
            "accepted": true,
            "turn_id": outcome.turn_id,
            "reply": outcome.reply,
            "played": outcome.played,
            "emotion": emotion,
            "cancelled": outcome.interrupted,
            "voice_allowed": outcome.voice_allowed,
            "subtitle_unavailable": false,
        }))
    }

    fn on_mobile_photo(
        &self,
        addon_id: &str,
        bytes: Vec<u8>,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        if bytes.is_empty() {
            return Err((400, "empty mobile photo bytes".into()));
        }
        let img = image::load_from_memory(&bytes)
            .map_err(|e| (400, format!("invalid mobile photo image: {e}")))?
            .to_rgb8();
        let frame = Arc::new(
            RgbFrame::new(img.width(), img.height(), img.into_raw())
                .map_err(|e| (400, format!("invalid rgb frame: {e}")))?,
        );
        let caption = body.get("text").and_then(Value::as_str).unwrap_or("");
        let mut opts = UserInputOptions::from_packet(addon_id, body);
        opts.input_kind = InputKind::Photo;
        opts.visual_requested = true;
        opts.extra_images.push(frame);
        let outcome = self
            .mind
            .handle_user_input(caption, opts)
            .map_err(|e| {
                let msg = e.to_string();
                let code = if msg.contains("recipient mismatch")
                    || msg.contains("stale character activation")
                    || msg.contains("message ID reused")
                {
                    409
                } else {
                    503
                };
                (code, msg)
            })?;
        let emotion = if !outcome.emotion.is_empty() {
            outcome.emotion.clone()
        } else {
            self.expression_snapshot().voice_emotion
        };
        Ok(json!({
            "accepted": true,
            "turn_id": outcome.turn_id,
            "reply": outcome.reply,
            "played": outcome.played,
            "emotion": emotion,
            "cancelled": outcome.interrupted,
            "voice_allowed": outcome.voice_allowed,
            "subtitle_unavailable": false,
        }))
    }

    fn on_mobile_camera_frame(
        &self,
        bytes: Vec<u8>,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let stamp = self.world.start_capture(FrameSource::Camera);
        let captured_at = unix_now();
        if is_dark_image_bytes(&bytes) {
            self.world.clear_latest_camera_frame();
            return Ok(json!({ "dark_frame": true, "persisted": false }));
        }
        let img = image::load_from_memory(&bytes)
            .map_err(|e| (400, format!("invalid camera image: {e}")))?
            .to_rgb8();
        let frame = Arc::new(
            RgbFrame::new(img.width(), img.height(), img.into_raw())
                .map_err(|e| (400, format!("invalid rgb frame: {e}")))?,
        );
        let third_person = body
            .get("third_person")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let obs = self
            .camera
            .observe_captured(stamp, CameraFrameInput {
                frame,
                raw_vlm_json: body
                    .get("description")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string),
                third_person_detected: third_person,
                at: captured_at,
            })
            .map_err(|e| (503, format!("capability_unavailable: {e}")))?;
        Ok(json!({
            "persisted": false,
            "description": obs.as_ref().map(|o| o.description.as_str()).unwrap_or(""),
        }))
    }

    fn on_mobile_voice(
        &self,
        bytes: Vec<u8>,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let provided = body
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let transcript = if !provided.is_empty() {
            provided
        } else {
            let pcm_f32 = decode_wav_or_pcm16_to_f32(&bytes);
            let route = wife_mind::brain::TurnRoute::new(
                MOBILE_ADDON_ID,
                body.get("session").and_then(Value::as_str).unwrap_or(""),
            );
            let voiceprint_required = body
                .get("voiceprint_required")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            self.mic_voice
                .ingest_mobile_uplink_pcm(MobileUplinkPcmRequest {
                    pcm_16k: pcm_f32,
                    route,
                    voiceprint_required,
                    at: unix_now(),
                })
                .map_err(|e| (503, format!("capability_unavailable: {e}")))?
                .unwrap_or_default()
        };
        Ok(json!({ "text": transcript }))
    }

    fn on_mobile_voiceprint(
        &self,
        bytes: Vec<u8>,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let action = body
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or(if bytes.is_empty() { "count" } else { "add" });
        match action {
            "count" => Ok(json!({ "count": self.mic_voice.phone_voiceprint_count() })),
            "clear" => {
                let _ = self
                    .mic_voice
                    .clear_phone_voiceprints()
                    .map_err(|e| (500, format!("voiceprint_clear_failed: {e}")))?;
                Ok(json!({ "count": 0 }))
            }
            "add" => {
                if !self.mic_voice.has_speaker_embedder() {
                    return Err((503, "capability_unavailable: speaker_embedder".into()));
                }
                if bytes.len() < 2 {
                    return Err((400, "empty mobile voiceprint pcm".into()));
                }
                let pcm_f32 = decode_wav_or_pcm16_to_f32(&bytes);
                let slot_index = body
                    .get("slot_index")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize);
                let count = self
                    .mic_voice
                    .enroll_mobile_voiceprint_pcm(&pcm_f32, slot_index)
                    .map_err(|e| (503, format!("voiceprint_enroll_failed: {e}")))?;
                Ok(json!({ "enrolled": true, "count": count }))
            }
            other => Err((400, format!("unknown voiceprint action: {other}"))),
        }
    }

    fn on_mobile_telemetry(
        &self,
        kind: &str,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let updated = self.mobile.ingest_telemetry_json(kind, body, unix_now());
        let slots: Vec<String> = updated.iter().map(|s| format!("{s:?}")).collect();
        Ok(json!({ "recorded": kind, "slots": slots }))
    }

    fn on_addon_state(&self, addon_id: &str, state: &Value) {
        let _ = self.game_world.ingest_state(addon_id, state, unix_now());
    }

    fn cancel_turn(&self, turn_id: i64) -> bool {
        self.mind.interrupt_active_turn(Some(turn_id))
    }

    fn record_mobile_activity(&self, activity: &str) {
        self.desktop_os
            .watcher()
            .record_mobile_activity(true, activity, false);
    }

    fn sync_mobile_sleep(&self, session: &str, active: bool) {
        self.mind.sync_mobile_sleep(session, active, unix_now());
    }

    fn query_history(&self, _body: &Value) -> std::result::Result<Value, (u16, String)> {
        let m = self.mind.active_mind();
        let rows = m.db.scene_events(&["user", "self"], 0.0, unix_now(), 30);
        let items: Vec<Value> = rows
            .into_iter()
            .map(|e| json!({ "id": e.id, "kind": e.kind, "content": e.text, "ts": e.at }))
            .collect();
        Ok(json!({ "events": items }))
    }

    fn on_stt(
        &self,
        _addon_id: &str,
        bytes: Vec<u8>,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let is_phone = body.get("speaker").and_then(Value::as_str) == Some("phone");
        let pcm_f32 = decode_wav_or_pcm16_to_f32(&bytes);
        let vp_required = is_phone && self.policy.read().voiceprint_check;
        let (master, transcript) = self
            .mic_voice
            .transcribe_mobile_clip(&pcm_f32, vp_required, unix_now())
            .map_err(|e| (503, e.to_string()))?;
        if !master {
            return Ok(json!({
                "text": "",
                "master": false,
                "reason": "voiceprint_mismatch",
                "byte_len": bytes.len(),
            }));
        }
        let clean = transcript.unwrap_or_default().trim().to_string();
        let reason = if clean.is_empty() { "empty" } else { "ok" };
        Ok(json!({
            "text": clean,
            "master": true,
            "reason": reason,
            "byte_len": bytes.len(),
        }))
    }

    fn on_see(
        &self,
        _addon_id: &str,
        bytes: Vec<u8>,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let Some(ref vlm) = self.image_semantic else {
            return Err((503, "capability_unavailable: vision".into()));
        };
        let img = image::load_from_memory(&bytes)
            .map_err(|e| (400, format!("invalid image: {e}")))?
            .to_rgb8();
        let frame = Arc::new(
            RgbFrame::new(img.width(), img.height(), img.into_raw())
                .map_err(|e| (400, format!("invalid rgb frame: {e}")))?,
        );
        let about = body
            .get("about")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let base_prompt = wife_i18n::global()
            .her()
            .text(wife_i18n::PromptKey::AuxVlmScreen)
            .into_string();
        let prompt = if about.is_empty() {
            base_prompt
        } else {
            format!("{base_prompt} ({about})")
        };
        let raw = vlm
            .describe_rgb(&frame, &prompt)
            .map_err(|e| (503, format!("vision_unavailable: {e}")))?;
        let text = crate::senses::camera::observation(&raw)
            .map(|o| o.description)
            .unwrap_or(raw)
            .trim()
            .to_string();
        Ok(json!({ "text": text, "byte_len": bytes.len() }))
    }

    fn on_tts(
        &self,
        addon_id: &str,
        body: &Value,
    ) -> std::result::Result<Vec<u8>, (u16, String)> {
        let text = body
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if text.is_empty() {
            return Err((400, "empty tts text".into()));
        }
        let owner = self.mind.active_mind();
        if body.get("preset_exact").and_then(Value::as_bool) == Some(true) {
            let requested = body
                .get("voice_bank")
                .or_else(|| body.get("bank"))
                .and_then(Value::as_str);
            if let Some(bank_dir) = resolve_voice_bank_dir(&owner.character, addon_id, requested) {
                if let Some(exact_wav) = VoiceBank::new(bank_dir).exact_audio(&text) {
                    return Ok(exact_wav);
                }
            }
        }
        let turn_id = body.get("turn_id").and_then(Value::as_i64);
        if let Some((pcm, rate, channels)) =
            turn_id.and_then(|tid| self.voice_out.cached_turn_pcm(tid, &text))
        {
            return Ok(encode_wav_pcm16(&pcm, rate, channels));
        }
        if self.voice_out.tts.is_none() {
            return Err((503, "capability_unavailable: tts".into()));
        }
        let emotion = body
            .get("emotion")
            .and_then(Value::as_str)
            .unwrap_or("general")
            .to_string();
        let voice_hint = body
            .get("voice")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| turn_id.and_then(|tid| self.voice_out.cached_turn_voice(tid, &text)));
        let lang = owner.character.primary_language.clone();
        let voice_out = Arc::clone(&self.voice_out);
        let (pcm, rate, channels) = block_on_safe(&self.rt_handle, async move {
            voice_out
                .synthesize_oneshot_pcm_with_voice(&text, voice_hint.as_deref(), &emotion, &lang)
                .await
        })
        .map_err(|e| (502, format!("tts_failed: {e}")))?;
        Ok(encode_wav_pcm16(&pcm, rate, channels))
    }

    fn on_avatar(&self, _body: &Value) -> std::result::Result<Value, (u16, String)> {
        let m = self.mind.active_mind();
        let loaded = self.avatar_cache.lock().load(&m.character.state_dir);
        let (avatar_id, jpeg) = loaded.unwrap_or_default();
        Ok(json!({ "avatar_id": avatar_id, "jpeg": jpeg }))
    }

    fn on_addon_events(
        &self,
        addon_id: &str,
        events: &[Value],
        app_context: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let now = unix_now();
        let mind = self.mind.active_mind();
        let mut actions = Vec::new();
        let mut items = events.to_vec();
        if items.iter().any(|e| e["danger"] == true) {
            let mut hold = !self.policy.read().addons_acting_allowed
                || items.iter().any(|e| e["user_forbade_intervention"] == true);
            hold |= wife_mind::listening::intervention_blocked(&mind.db, now);
            if hold {
                for ev in &mut items {
                    ev["user_forbade_intervention"] = json!(true);
                }
            } else {
                actions.push(json!({ "type": "protect" }));
            }
        }
        let state_payload = json!({
            "events": items,
            "app_context": app_context,
        });
        let _ = self.game_world.ingest_state(addon_id, &state_payload, now);
        Ok(json!({
            "ok": true,
            "accepted": events.len(),
            "actions": actions,
        }))
    }

    fn on_voice_bank(
        &self,
        addon_id: &str,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let m = self.mind.active_mind();
        let requested = body
            .get("voice_bank")
            .or_else(|| body.get("bank"))
            .and_then(Value::as_str);
        let her_lang = m.character.her_lang().code();
        if let Some(bank_dir) = resolve_voice_bank_dir(&m.character, addon_id, requested) {
            let bank = VoiceBank::new(bank_dir);
            let ready_clips = bank.ready_count();
            let lines = bank.pack_lines();
            let available = ready_clips > 0;
            return Ok(json!({
                "ready_clips": ready_clips,
                "lines": lines,
                "available": available,
                "character": m.character.id,
                "her_lang": her_lang,
                "reason": if available { "ready" } else { "voice_bank_empty" },
            }));
        }
        Ok(json!({
            "ready_clips": 0,
            "lines": {},
            "available": false,
            "character": m.character.id,
            "her_lang": her_lang,
            "reason": "voice_bank_not_generated",
        }))
    }

    fn on_audio_result(
        &self,
        _addon_id: &str,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let turn_id = body.get("turn_id").and_then(Value::as_i64);
        let played = body.get("played").and_then(Value::as_bool).unwrap_or(false);
        let samples = body.get("samples").and_then(Value::as_u64).unwrap_or(0);
        let is_final = body.get("final").and_then(Value::as_bool).unwrap_or(true);
        let status = turn_id.and_then(|tid| {
            self.mind.record_remote_playback_receipt(
                crate::outputs::voice::voice_out::RemotePlaybackReceipt {
                    turn_id: tid,
                    played,
                    samples,
                    is_final,
                },
            )
        });
        Ok(json!({
            "ok": true,
            "turn_id": turn_id,
            "status": status,
        }))
    }

    fn on_context(&self, body: &Value) -> std::result::Result<Value, (u16, String)> {
        let limit = body
            .get("limit")
            .and_then(Value::as_u64)
            .map(|n| (n as usize).clamp(1, 200))
            .unwrap_or(20);
        let since = body
            .get("since")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.0);
        let mind = self.mind.active_mind();
        let rows = mind.db.events(None, 0, since, limit, None);
        let event_json = |r: &wife_mind::db::EventRow| {
            json!({
                "id": r.id,
                "at": r.at,
                "kind": r.kind,
                "speaker": r.speaker,
                "text": r.text,
                "meta": r.meta,
            })
        };
        let events: Vec<Value> = rows.iter().map(event_json).collect();
        let user: Vec<Value> = rows
            .iter()
            .filter(|r| r.kind == "user")
            .map(event_json)
            .collect();
        let replies: Vec<Value> = rows
            .iter()
            .filter(|r| r.kind == "self")
            .map(event_json)
            .collect();
        let preferences: Vec<Value> = mind
            .db
            .active_preferences()
            .into_iter()
            .map(|p| {
                json!({
                    "id": p.id,
                    "kind": p.kind,
                    "content": p.content,
                    "her_text": p.her_text,
                    "created_at": p.created_at,
                })
            })
            .collect();
        let expression = ExpressionSnapshot::from_mind(Some(&mind));
        Ok(json!({
            "available": true,
            "character": mind.character.id,
            "name": mind.character.name,
            "her_lang": mind.character.her_lang().code(),
            "expression": expression,
            "events": events,
            "user": user,
            "replies": replies,
            "preferences": preferences,
            "voice_active": self.voice_out.is_speaking(),
        }))
    }

    fn on_action_result(
        &self,
        addon_id: &str,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let payload = json!({
            "action_results": body.get("results").cloned().unwrap_or_else(|| json!([])),
        });
        let _ = self.game_world.ingest_state(addon_id, &payload, unix_now());
        Ok(json!({ "ok": true }))
    }

    fn on_mobile_audio_uplink(
        &self,
        chunk: crate::outputs::addons::MobileAudioUplinkChunk,
    ) {
        if chunk.pcm.len() == 1 {
            return;
        }
        let pcm_16k = if chunk.pcm.is_empty() {
            Vec::new()
        } else {
            decode_wav_or_pcm16_to_f32(&chunk.pcm)
        };
        let route = wife_mind::brain::TurnRoute::new(&chunk.addon_id, &chunk.session);
        let vp_required = self.policy.read().voiceprint_check;
        self.mic_voice
            .push_mobile_uplink_chunk(crate::senses::mic_voice::MobileUplinkStreamChunk {
                peer_id: chunk.peer_id,
                stream_id: chunk.stream_id,
                pcm_16k,
                route,
                voiceprint_required: vp_required,
                at: unix_now(),
            });
    }

    fn on_mobile_peer_disconnected(&self, peer_id: u64) {
        self.world.clear_latest_camera_frame();
        self.mic_voice.clear_mobile_uplink_peer(peer_id);
    }

    fn on_addon_disconnected(&self, addon_id: &str) {
        self.game_world.disconnect_addon(addon_id);
    }
}

struct BrainSelection {
    client: Arc<dyn BrainClient>,
    condenser: Option<Arc<dyn TextCondenser>>,
    image_semantic: Option<Arc<dyn ImageSemantic>>,
    kernel: Option<Arc<dyn NativeKernel>>,
    cloud: Option<Arc<CloudBrainClient>>,
    control_vectors: Vec<wife_mind::steering::ControlVectorEntry>,
    total_l1_cap: Option<f64>,
}

fn build_cloud_brain(
    wife_cfg: &WifeConfig,
    rt_handle: tokio::runtime::Handle,
    db: Arc<Database>,
) -> Result<Arc<CloudBrainClient>> {
    let base_url = wife_cfg
        .get_str("cloud_base_url")
        .trim()
        .trim_end_matches('/')
        .to_string();
    let model = wife_cfg.get_str("cloud_model").trim().to_string();
    let key_env = wife_cfg.get_str("cloud_key_env").trim();
    let address = url::Url::parse(&base_url).map_err(|_| {
        anyhow::anyhow!(
            "{}",
            wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcRtBadCloudUrl)
        )
    })?;
    anyhow::ensure!(
        address.scheme() == "https"
            || matches!(
                address.host_str(),
                Some("localhost" | "127.0.0.1" | "[::1]")
            ),
        "{}",
        wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcRtCloudHttps)
    );
    let api_key = if key_env.is_empty() {
        String::new()
    } else {
        std::env::var(key_env).unwrap_or_default()
    };
    anyhow::ensure!(
        !model.is_empty() && !api_key.is_empty(),
        "{}",
        wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcRtCloudKey)
    );
    let endpoint = CloudEndpoint {
        base_url,
        api_key,
        model,
    };
    Ok(Arc::new(CloudBrainClient::new(
        endpoint,
        rt_handle,
        db,
        wife_cfg.privacy_mode(),
        wife_cfg.redaction_level(),
    )))
}

struct SpeechEngineBundle {
    mic_vad: Option<Arc<Mutex<dyn VadEngine>>>,
    pc_vad: Option<Arc<Mutex<dyn VadEngine>>>,
    endpoint: Option<Arc<dyn TurnEndpointEngine>>,
    turn_sense: Option<Arc<TurnSenseOrt>>,
    semantic_turn: Option<Arc<dyn SemanticTurnEngine>>,
    livekit_turn: Option<Arc<crate::engines::livekit_turn::LiveKitTurnOrt>>,
    asr: Option<Arc<dyn AsrEngine>>,
    sensevoice: Option<Arc<SenseVoiceOrt>>,
    qwen3_asr: Option<Arc<Qwen3AsrOnnx>>,
    speaker: Option<Arc<dyn SpeakerEmbedder>>,
    campplus: Option<Arc<CamPlusPlusOrt>>,
    ced: Option<Arc<CedAudioTagger>>,
    ser: Option<Arc<dyn SpeechEmotionRecognizer>>,
    e4b: Option<Arc<dyn AudioUnderstander>>,
}

fn load_layer0_speech_engines(
    home: &AppHome,
    wife_cfg: &WifeConfig,
    asr_paths: &NativeAsrPaths,
    world: &LiveWorld,
) -> SpeechEngineBundle {
    let models = SpeechModels::default();
    let mut bundle = SpeechEngineBundle {
        mic_vad: None,
        pc_vad: None,
        endpoint: None,
        turn_sense: None,
        semantic_turn: None,
        livekit_turn: None,
        asr: None,
        sensevoice: None,
        qwen3_asr: None,
        speaker: None,
        campplus: None,
        ced: None,
        ser: None,
        e4b: None,
    };

    match models.vad_instance(asr_paths) {
        Ok(vad) => {
            bundle.mic_vad = Some(Arc::new(Mutex::new(vad)));
            if let Ok(vad2) = models.vad_instance(asr_paths) {
                bundle.pc_vad = Some(Arc::new(Mutex::new(vad2)));
            }
            world.set_health("engine.vad", CapabilityHealth::Active);
        }
        Err(e) => {
            world.set_health("engine.vad", CapabilityHealth::unavailable(e.to_string()));
        }
    }

    match models.turnsense(asr_paths) {
        Ok(ts) => {
            bundle.endpoint = Some(Arc::clone(&ts) as Arc<dyn TurnEndpointEngine>);
            bundle.turn_sense = Some(ts);
            world.set_health("engine.turnsense", CapabilityHealth::Active);
        }
        Err(e) => {
            world.set_health(
                "engine.turnsense",
                CapabilityHealth::unavailable(e.to_string()),
            );
        }
    }

    match models.livekit_turn(asr_paths) {
        Ok(lk) => {
            bundle.livekit_turn = Some(Arc::clone(&lk));
            bundle.semantic_turn = Some(lk as Arc<dyn SemanticTurnEngine>);
            world.set_health("engine.livekit_turn", CapabilityHealth::Active);
        }
        Err(e) => {
            world.set_health(
                "engine.livekit_turn",
                CapabilityHealth::unavailable(e.to_string()),
            );
        }
    }

    match models.sensevoice(asr_paths) {
        Ok(sv) => {
            bundle.asr = Some(Arc::clone(&sv) as Arc<dyn AsrEngine>);
            bundle.sensevoice = Some(sv);
            world.set_health("engine.asr", CapabilityHealth::Active);
        }
        Err(e) => {
            world.set_health("engine.asr", CapabilityHealth::unavailable(e.to_string()));
        }
    }

    match models.qwen3_asr(asr_paths) {
        Ok(q3) => {
            bundle.qwen3_asr = Some(q3);
            world.set_health("engine.qwen3_asr", CapabilityHealth::Active);
        }
        Err(e) => {
            world.set_health(
                "engine.qwen3_asr",
                CapabilityHealth::unavailable(e.to_string()),
            );
        }
    }

    match models.speaker(asr_paths) {
        Ok(sp) => {
            bundle.speaker = Some(Arc::clone(&sp) as Arc<dyn SpeakerEmbedder>);
            bundle.campplus = Some(sp);
            world.set_health("engine.speaker", CapabilityHealth::Active);
        }
        Err(e) => {
            world.set_health(
                "engine.speaker",
                CapabilityHealth::unavailable(e.to_string()),
            );
        }
    }

    match models.ced(asr_paths) {
        Ok(ced) => {
            bundle.ced = Some(ced);
            world.set_health("engine.ced_audio", CapabilityHealth::Active);
        }
        Err(e) => {
            world.set_health(
                "engine.ced_audio",
                CapabilityHealth::unavailable(e.to_string()),
            );
        }
    }

    match models.emotion2vec(asr_paths) {
        Ok(ser) => {
            bundle.ser = Some(ser as Arc<dyn SpeechEmotionRecognizer>);
            world.set_health("engine.ser", CapabilityHealth::Active);
        }
        Err(e) => {
            world.set_health("engine.ser", CapabilityHealth::unavailable(e.to_string()));
        }
    }

    match resolve_e4b_audio_config(home, wife_cfg) {
        None => {
            world.set_health("engine.e4b_audio", CapabilityHealth::DisabledByUser);
        }
        Some((e4b_manifest, e4b_threads)) if e4b_manifest.is_file() => {
            match E4bAudioFrontend::from_manifest(&e4b_manifest, e4b_threads) {
                Ok(fe) => {
                    bundle.e4b = Some(Arc::new(fe) as Arc<dyn AudioUnderstander>);
                    world.set_health("engine.e4b_audio", CapabilityHealth::Active);
                }
                Err(e) => world.set_health(
                    "engine.e4b_audio",
                    CapabilityHealth::unavailable(e.to_string()),
                ),
            }
        }
        Some((e4b_manifest, _)) => {
            world.set_health(
                "engine.e4b_audio",
                CapabilityHealth::unavailable(format!(
                    "gemma4_e4b manifest missing at {}",
                    e4b_manifest.display()
                )),
            );
        }
    }

    bundle
}

pub(crate) fn resolve_e4b_audio_config(
    home: &AppHome,
    wife_cfg: &WifeConfig,
) -> Option<(PathBuf, usize)> {
    if !wife_cfg.get_bool("e4b_audio_frontend", true) {
        return None;
    }
    let cfg_p = wife_cfg.get_str("e4b_manifest_path").trim();
    let manifest_path = if !cfg_p.is_empty() {
        wife_core::config::resolve_project_path(cfg_p, home.root())
    } else {
        home.root().join(DEFAULT_E4B_MANIFEST_REL)
    };
    let threads = wife_cfg.get_u64("e4b_audio_threads", 8).clamp(1, 32) as usize;
    Some((manifest_path, threads))
}

/// Top-level portable runtime assembled via strictly linear acyclic DAG bootstrap.
pub struct WifeRuntime {
    pub home: AppHome,
    pub bus: Bus,
    pub world: Arc<LiveWorld>,
    pub senses: Arc<SenseRegistry>,
    pub outputs: Arc<OutputRegistry>,
    pub subconscious: Arc<SubconsciousAttention>,
    pub coordinator: Arc<ContinuousMind>,
    pub addon: Arc<AddonApiServer>,
    pub bound_addon_addr: SocketAddr,
    pub tts_manager: Arc<TtsManager>,
    pub her_pc: Arc<HerPc>,
    pub voice_in_gate: Arc<RwLock<VoiceInputGate>>,
    pub audio_input: Arc<VoiceInputController>,
    pub thinking: Arc<ThinkingScheduler>,
    pub going_on: Arc<BoundedLoopScheduler>,
    pub early: Arc<BoundedLoopScheduler>,
    pub offline_memory: Arc<OfflineMemoryScheduler>,
    pub sleep_ambience: Arc<SleepAmbience>,
    pub sleep_runner: Arc<SleepAmbienceRunner>,
    pub clinging_breath: Arc<ClingingBreathPlayer>,
    pub vram_watcher: Option<VramModeWatcher>,
    policy: Arc<RwLock<PreferencePolicy>>,
    embed_cache: Option<Arc<EmbeddingCache>>,
    brain_kernel: Option<Arc<dyn NativeKernel>>,
    cloud_client: Option<Arc<CloudBrainClient>>,
    voice_out: Arc<VoiceOutPipeline>,
    mic_voice: Arc<MicVoiceSense>,
    pc_audio: Arc<PcAudioSense>,
    subconscious_pump: SubconsciousPump,
    silence_keeper: Mutex<Option<SilenceKeeper>>,
    _ai_speaking_sub: SubscriptionId,
    stopped: AtomicBool,
}

impl WifeRuntime {
    /// Linearly construct and start every production subsystem (0 Weak cycles, fail-fast bind).
    pub fn bootstrap(cfg: WifeRuntimeConfig) -> Result<Arc<Self>> {
        Self::bootstrap_with_brain(cfg, None)
    }

    /// Full production bootstrap accepting an optional injected `BrainClient` (for real end-to-end
    /// integration tests on GPU-less hosts while still running the entire production lifecycle).
    pub fn bootstrap_with_brain(
        cfg: WifeRuntimeConfig,
        brain_override: Option<Arc<dyn BrainClient>>,
    ) -> Result<Arc<Self>> {
        let _spec = ServicesSpec::global();
        let home = AppHome::from_root(&cfg.project_root);
        let wife_cfg = WifeConfig::load(home.root(), None)?;
        let bus = cfg.bus.clone().unwrap_or_else(Bus::new);

        // 1. LiveWorld (38/38 slots + explicit CapabilityHealth registry)
        let world = Arc::new(LiveWorld::new());

        // 2. Active Character + Mind DB
        let char_id = cfg
            .character_id
            .clone()
            .unwrap_or_else(|| wife_cfg.get_str("active_character").to_string());
        let mut character = if char_id.trim().is_empty() {
            load_character(&wife_cfg).context("load active character")?
        } else {
            let mut override_cfg = wife_cfg.clone();
            let resolved_profile = resolve_character_profile_value(&home, &char_id);
            override_cfg
                .values
                .insert("active_character_profile".into(), json!(resolved_profile));
            load_character(&override_cfg)
                .with_context(|| format!("load character {char_id:?}"))?
        };
        let db = Arc::new(Database::open(character.db_path())?);
        db.configure_desktop(&wife_cfg);
        let policy = Arc::new(RwLock::new(PreferencePolicy::from_db(&db)));
        world.set_source_enabled(FrameSource::Camera, policy.read().camera_enabled);
        world.set_source_enabled(FrameSource::Screen, policy.read().sees_screen);
        let tz = FixedOffset::east_opt(chrono::Local::now().offset().local_minus_utc())
            .unwrap_or_else(|| FixedOffset::east_opt(0).unwrap());

        // 3. Engines (Layer 0) publish explicit capability health.
        let embed_manifest = home
            .root()
            .join(crate::engines::memory_cache::default_gemma_embedding_manifest_rel());
        let embed_cache: Option<Arc<EmbeddingCache>> = if embed_manifest.is_file() {
            match EmbeddingCache::from_gemma_manifest(&embed_manifest, 4, 4096) {
                Ok(c) => {
                    world.set_health("engine.embedding", CapabilityHealth::Active);
                    Some(Arc::new(c))
                }
                Err(e) => {
                    world.set_health(
                        "engine.embedding",
                        CapabilityHealth::unavailable(format!("embedding load failed: {e}")),
                    );
                    None
                }
            }
        } else {
            world.set_health(
                "engine.embedding",
                CapabilityHealth::unavailable(format!(
                    "embedding manifest missing at {}",
                    embed_manifest.display()
                )),
            );
            None
        };

        // P0-8 + P1-4: Probe initial game/VRAM tier BEFORE loading local WifeBrainKernel,
        // and branch cleanly on `cognition_execution_mode == "full_cloud"`.
        let vram_setting = VramModeSetting::from_config(&wife_cfg)?;
        let initial_low_vram =
            VramAutoSwitcher::initial_low_vram(vram_setting, sample_vram_and_game());
        let is_full_cloud = wife_cfg.get_str("cognition_execution_mode") == "full_cloud";

        // Set his_lang BEFORE opening native WifeBrainKernel so initial masks/adapters match the user's real language.
        let initial_ui_lang = wife_cfg.ui_language();
        wife_i18n::global().set_his_lang(initial_ui_lang);

        let is_test_injected_brain = brain_override.is_some();
        let brain_sel = if let Some(injected) = brain_override {
            world.set_health("engine.brain", CapabilityHealth::Active);
            BrainSelection {
                client: injected,
                condenser: None,
                image_semantic: None,
                kernel: None,
                cloud: None,
                control_vectors: Vec::new(),
                total_l1_cap: None,
            }
        } else if is_full_cloud {
            let cloud = build_cloud_brain(&wife_cfg, cfg.rt_handle.clone(), Arc::clone(&db))?;
            world.set_health("engine.brain", CapabilityHealth::Active);
            BrainSelection {
                client: Arc::clone(&cloud) as Arc<dyn BrainClient>,
                condenser: Some(Arc::clone(&cloud) as Arc<dyn TextCondenser>),
                image_semantic: None,
                kernel: None,
                cloud: Some(cloud),
                control_vectors: Vec::new(),
                total_l1_cap: None,
            }
        } else {
            let manifest_path = match cfg.brain_manifest.clone() {
                Some(p) if p.is_dir() => p.join(models_shelf::BRAIN_MANIFEST_FILENAME),
                Some(p) => p,
                None => default_manifest_path(&home)?,
            };
            let mut manifest = models_shelf::read_manifest(&manifest_path)?;
            manifest.game_coexist_mode = Some(initial_low_vram);
            let control_vectors = manifest.control_vectors.clone();
            let total_l1_cap = manifest.total_l1_cap;
            let her_lang = character.her_lang();
            let kernel = native::open(
                &manifest_path,
                manifest,
                her_lang,
                initial_low_vram,
            )?;
            world.set_health("engine.brain", CapabilityHealth::Active);
            BrainSelection {
                client: Arc::clone(&kernel) as Arc<dyn BrainClient>,
                condenser: Some(Arc::clone(&kernel) as Arc<dyn TextCondenser>),
                image_semantic: Some(Arc::clone(&kernel) as Arc<dyn ImageSemantic>),
                kernel: Some(kernel),
                cloud: None,
                control_vectors,
                total_l1_cap,
            }
        };

        let brain_client = brain_sel.client;
        let text_condenser = brain_sel.condenser;
        let image_semantic = brain_sel.image_semantic;
        let multimodal_emb: Option<Arc<dyn MultimodalEmbedder>> = embed_cache
            .as_ref()
            .map(|c| Arc::clone(c) as Arc<dyn MultimodalEmbedder>);

        // Auto-compile pending user notes into a pure-Japanese Schema v6 card BEFORE first greeting.
        if crate::mind_loop::characters::profile_needs_card_compile(&character.profile) {
            if let Some(char_dir) = character.profile_path.parent() {
                bus.post(
                    Topic::Notify,
                    json!({
                        "kind": "card_compile_status",
                        "character_id": character.id,
                        "status": "compiling",
                    }),
                );
                let cancel = AtomicBool::new(false);
                match crate::mind_loop::characters::compile_character_card(
                    &*brain_client,
                    char_dir,
                    &cancel,
                ) {
                    Ok(true) => {
                        let mut reload_cfg = wife_cfg.clone();
                        reload_cfg.values.insert(
                            "active_character_profile".into(),
                            json!(character.profile_path.to_string_lossy().to_string()),
                        );
                        if let Ok(reloaded) = load_character(&reload_cfg) {
                            character = reloaded;
                        }
                        bus.post(
                            Topic::Notify,
                            json!({
                                "kind": "card_compile_status",
                                "character_id": character.id,
                                "status": "ready",
                            }),
                        );
                    }
                    Ok(false) => match crate::mind_loop::characters::load_profile(char_dir) {
                        Ok(latest)
                            if !crate::mind_loop::characters::profile_needs_card_compile(
                                &latest,
                            ) =>
                        {
                            let mut reload_cfg = wife_cfg.clone();
                            reload_cfg.values.insert(
                                "active_character_profile".into(),
                                json!(character.profile_path.to_string_lossy().to_string()),
                            );
                            if let Ok(reloaded) = load_character(&reload_cfg) {
                                character = reloaded;
                            }
                            bus.post(
                                Topic::Notify,
                                json!({
                                    "kind": "card_compile_status",
                                    "character_id": character.id,
                                    "status": "ready",
                                }),
                            );
                        }
                        Ok(_) => {
                            bus.post(
                                Topic::Notify,
                                json!({
                                    "kind": "card_compile_status",
                                    "character_id": character.id,
                                    "status": "pending",
                                }),
                            );
                        }
                        Err(err) => {
                            bus.post(
                                Topic::Notify,
                                json!({
                                    "kind": "card_compile_status",
                                    "character_id": character.id,
                                    "status": "failed",
                                    "error": err.to_string(),
                                }),
                            );
                        }
                    },
                    Err(err) => {
                        tracing::warn!(
                            character_id = %character.id,
                            "startup character card compilation failed: {err}"
                        );
                        bus.post(
                            Topic::Notify,
                            json!({
                                "kind": "card_compile_status",
                                "character_id": character.id,
                                "status": "failed",
                                "error": err.to_string(),
                            }),
                        );
                    }
                }
            }
        }

        // Mind core state
        let init_leanings = wife_mind::emotions::leaning(&character.profile["runtime_persona"]);
        let emotions = Arc::new(Emotions::new(
            Arc::clone(&db),
            Arc::new(|| false),
            Arc::new(move || init_leanings.clone()),
        ));
        let embed_for_mem = embed_cache
            .as_ref()
            .map(|c| Arc::clone(c) as Arc<dyn wife_mind::memory::EmbedClient>);
        let memory = Arc::new(Memory::new(Arc::clone(&db), embed_for_mem, true));
        let threads = Arc::new(Threads::new(Arc::clone(&db), tz.local_minus_utc()));
        let mind = Arc::new(Mind {
            character: character.clone(),
            db: Arc::clone(&db),
            memory,
            emotions,
            threads,
            tz,
        });

        // 4. Drivers & Output Sinks (Layers 1 + 2b)
        let shared_head_pose = Arc::new(SharedListenerHeadPose::new());
        let tts_cfg = TtsManagerConfig::new(home.root().to_path_buf());
        let tts_mgr = TtsManager::new(tts_cfg);
        if cfg.enable_tts {
            match tts_mgr.start() {
                Ok(true) => world.set_health("engine.tts", CapabilityHealth::Active),
                Ok(false) => world.set_health(
                    "engine.tts",
                    CapabilityHealth::unavailable("Zonos3 model assets not found on disk"),
                ),
                Err(e) => {
                    world.set_health(
                        "engine.tts",
                        CapabilityHealth::unavailable(format!("tts_manager.start failed: {e}")),
                    );
                }
            }
        } else {
            world.set_health("engine.tts", CapabilityHealth::DisabledByUser);
        }
        let tts_manager = Arc::new(tts_mgr);
        let tts_client: Option<TTSClient> = if tts_manager.client.is_ready_sync() {
            Some(tts_manager.client.clone())
        } else {
            None
        };

        let local_sink: Arc<dyn AudioSink> = if cfg.enable_tts {
            Arc::new(WaveOutPlayer::new())
        } else {
            Arc::new(NullAudioSink::new())
        };
        let sleep_local_sink: Arc<dyn AudioSink> = if cfg.enable_tts {
            Arc::new(WaveOutPlayer::new())
        } else {
            Arc::new(NullAudioSink::new())
        };
        let breath_local_sink: Arc<dyn AudioSink> = if cfg.enable_tts {
            Arc::new(WaveOutPlayer::new())
        } else {
            Arc::new(NullAudioSink::new())
        };

        let (inbound_tx, _inbound_rx) = mpsc::unbounded_channel();
        let addon_base = AddonApiServer::with_policy(
            cfg.addon_port,
            String::new(),
            Arc::clone(&policy),
            inbound_tx,
        );

        let configured_voice_sink = Arc::new(ConfiguredAudioSink::from_config(ConfiguredSinkConfig {
            inner: local_sink,
            volume_gain: 1.0,
            relay_downlink: true,
            sleep_track: false,
            transport: None,
        }));
        let configured_sleep_sink = Arc::new(ConfiguredAudioSink::from_config(ConfiguredSinkConfig {
            inner: sleep_local_sink,
            volume_gain: 0.75,
            relay_downlink: true,
            sleep_track: true,
            transport: None,
        }));

        // P0-4: Resolve active character voice_dir & ref_audio_path and wire head_pose + single-emitter UI.
        let active_voice_dir = resolve_active_voice_dir(&character.voice_dir, &character.id);
        let ref_audio_path = resolve_ref_audio_in_dir(&active_voice_dir);
        let speak_enabled = Arc::new(AtomicBool::new(cfg.enable_tts));
        let voice_out = Arc::new(
            VoiceOutPipeline::from_config(VoiceOutConfig {
                bus: bus.clone(),
                tts: tts_client,
                sink: Arc::clone(&configured_voice_sink) as Arc<dyn AudioSink>,
                ref_audio_path: ref_audio_path.clone(),
                speak_enabled,
                rt_handle: cfg.rt_handle.clone(),
            })
            .with_db(Arc::clone(&db)),
        );
        voice_out.set_project_root(home.root().to_path_buf());
        voice_out.set_voice_dir(active_voice_dir.to_string_lossy().to_string());
        voice_out.set_ref_audio(ref_audio_path);
        voice_out.set_head_pose(Some(Arc::clone(&shared_head_pose)));
        // P1-1: DesktopUiSink is the SINGLE authoritative emitter of Topic::Reply / Topic::Thought / Topic::ReplyCancel.
        voice_out.set_emit_bus_replies(false);

        let sleep_ambience = Arc::new(SleepAmbience::new(cfg.enable_tts));
        voice_out.set_sleep_ambience(Arc::clone(&sleep_ambience));
        let sleep_runner = Arc::new(SleepAmbienceRunner::new(
            Arc::clone(&sleep_ambience),
            Arc::clone(&configured_sleep_sink) as Arc<dyn AudioSink>,
        ));

        let tts_speaking = Arc::new(AtomicBool::new(false));
        let tts_speaking_sub = Arc::clone(&tts_speaking);
        let ai_speaking_sub = bus.subscribe(
            Topic::AiSpeaking,
            Arc::new(move |val| {
                if let Some(sp) = val.get("speaking").and_then(Value::as_bool) {
                    tts_speaking_sub.store(sp, Ordering::Release);
                }
            }),
        );

        let outputs = Arc::new(OutputRegistry::new(Arc::clone(&world)));
        outputs.plug(Arc::new(DesktopUiSink::new(bus.clone())));
        outputs.plug(Arc::new(VoiceOutputSink::new(Arc::clone(&voice_out))));

        // Tools (test-injected brain path uses MockInputBackend so tests never emit live OS SendInput/SMTC)
        let input_backend: Box<dyn InputBackend> = if is_test_injected_brain {
            Box::new(MockInputBackend::default())
        } else {
            Box::new(Win32InputBackend)
        };
        let pc_ctrl = Arc::new(PcController::with_policy(
            input_backend,
            policy.read().clone(),
        ));
        let her_pc = Arc::new(HerPc::new(
            home.data_dir().join("her_pc"),
            policy.read().clone(),
        ));
        let her_sandbox = Arc::new(HerSandbox::new(
            home.data_dir().join("her_sandbox"),
            home.root().to_path_buf(),
            policy.read().clone(),
        ));
        let her_world = HerWorldConfig::from_wife_config(&wife_cfg)
            .map(|wcfg| Arc::new(HerWorld::new(wcfg, policy.read().clone())));
        let user_location = Arc::new(UserLocationStore::load_or_new(
            home.data_dir().join("user_location.json"),
        ));
        let tool_ctx = ToolContext {
            pc_control: Some(pc_ctrl),
            her_pc: Some(Arc::clone(&her_pc)),
            her_sandbox: Some(her_sandbox),
            her_world,
            chrome_search: Some(Arc::new(ChromeGoogleSearch::new(
                home.data_dir().join("chrome_search_profile"),
            ))),
            bilibili: Some(Arc::new(BilibiliClient::new(
                home.data_dir().join("bilibili_cookies.bin"),
                false,
            ))),
            show_her_pc: None,
        };
        let initial_tool_dispatcher = Arc::new(
            ToolDispatcher::new(tool_ctx.clone())
                .with_rt_handle(cfg.rt_handle.clone())
                .with_user_location(Arc::clone(&user_location)),
        );

        // 5. Layer 3: SubconsciousAttention & ContinuousMind
        let intuition = embed_cache.as_ref().map(|c| {
            Arc::new(SensoryIntuition::new(
                Some(Arc::clone(c) as Arc<dyn wife_mind::intuition::IntuitionEmbedder>),
                None,
            ))
        });
        let subconscious = Arc::new(SubconsciousAttention::new(
            Arc::clone(&world),
            Arc::clone(&brain_client),
            multimodal_emb,
            intuition,
        ));
        let coordinator = Arc::new(ContinuousMind::new(ContinuousMindConfig {
            mind: Arc::clone(&mind),
            brain: Arc::clone(&brain_client),
            world: Arc::clone(&world),
            subconscious: Arc::clone(&subconscious),
            outputs: Arc::clone(&outputs),
            voice_out: Arc::clone(&voice_out),
            bus: bus.clone(),
            tools: initial_tool_dispatcher,
            tool_ctx: tool_ctx.clone(),
            rt_handle: cfg.rt_handle.clone(),
        }));
        coordinator.set_his_lang(wife_cfg.ui_language());
        coordinator.set_control_vectors(brain_sel.control_vectors, brain_sel.total_l1_cap);
        coordinator.set_context_tier(initial_low_vram);
        coordinator.attach_sleep_runner(Arc::clone(&sleep_runner));

        let foley_pool = resolve_foley_dir(Some(home.root()))
            .map(FoleyAssetPool::from_root)
            .unwrap_or_else(FoleyAssetPool::empty);
        let coord_for_breath = Arc::clone(&coordinator);
        let clinging_breath = Arc::new(ClingingBreathPlayer::new(
            breath_local_sink,
            foley_pool,
            Arc::new(move || coord_for_breath.clinging_breath_context()),
        ));
        clinging_breath.set_sidechain(voice_out.voice_sidechain());
        clinging_breath.set_room_tone_enabled(cfg.enable_tts);
        coordinator.attach_clinging_breath(Arc::clone(&clinging_breath));
        if cfg.enable_tts {
            clinging_breath.start();
        }

        // 6. Layer 2a: Plug-and-Play Senses with Real Layer-0 Engines (Wave A1 APIs!)
        let voice_in_gate = Arc::new(RwLock::new(VoiceInputGate::from_policy(&policy.read())));
        let asr_paths = NativeAsrPaths::from_env_or_base(home.root());
        let speech_engines = load_layer0_speech_engines(&home, &wife_cfg, &asr_paths, &world);
        if let Some(ref lk) = speech_engines.livekit_turn {
            coordinator.attach_livekit_turn(Arc::clone(lk));
        }

        let ocr_dir = NativeOcrEngine::default_model_dir_in(&home);
        let ocr_engine = Arc::new(NativeOcrEngine::new(&ocr_dir, 2));
        if ocr_engine.is_ready() {
            world.set_health("engine.ocr", CapabilityHealth::Active);
        } else {
            world.set_health(
                "engine.ocr",
                CapabilityHealth::unavailable(format!("OCR models missing or incomplete in {}", ocr_dir.display())),
            );
        }
        let siglip2 = Siglip2Config::default_discovered_in(&home)
            .map(Siglip2ImageEmbedder::new)
            .map(Arc::new);
        if siglip2.is_some() {
            world.set_health("engine.siglip2", CapabilityHealth::Active);
        } else {
            world.set_health(
                "engine.siglip2",
                CapabilityHealth::unavailable("SigLIP2 manifest not discovered"),
            );
        }
        let vision_gate = crate::senses::screen::OnDemandVisionGate::new(
            policy.read().sees_screen,
            ServicesSpec::global().screen.glance_cooldown_secs as f32,
        );
        let vision_pipe = Arc::new(Mutex::new(VisionPipeline::new(
            Arc::new(Win32GdiCapturer),
            vision_gate,
            Some(ocr_engine as Arc<dyn crate::engines::ort_vision::OcrReader>),
            siglip2,
        )));

        let screen_sense = Arc::new(ScreenSense::with_config(
            Arc::clone(&world),
            vision_pipe,
            image_semantic.clone(),
            ScreenSenseConfig {
                policy: Some(Arc::clone(&policy)),
                poll_interval: Duration::from_secs(2),
                is_busy: Some(coordinator.busy_flag()),
                foreground_provider: None,
                condenser: text_condenser.clone(),
            },
        ));
        let camera_sense = Arc::new(CameraSense::with_config(
            Arc::clone(&world),
            image_semantic.clone(),
            CameraSenseConfig {
                policy: Some(Arc::clone(&policy)),
                frame_source: None,
                poll_interval: Duration::from_secs(3),
                is_busy: Some(coordinator.busy_flag()),
                third_person_detector: None,
            },
        ));

        let ambient_sense = Arc::new(AmbientSense::with_ced_and_e4b(
            Arc::clone(&world),
            speech_engines.ced.clone(),
            speech_engines.e4b,
        ));
        ambient_sense.set_breathing_enabled(true);
        if let Ok(verifier) = SpeakerVerifier::load_dir(&asr_paths.speaker_dir) {
            if !verifier.prototypes.is_empty() {
                ambient_sense.set_master_templates(
                    verifier.prototypes.into_iter().map(|(_, v)| v).collect(),
                );
            }
        }
        let ambient_tx = ambient_sense.frame_sender();

        let enrollment_handle = Arc::new(VoiceprintEnrollmentHandle::new(
            asr_paths.speaker_dir.clone(),
        ));
        if let Some(ref q3) = speech_engines.qwen3_asr {
            let hotwords = format_character_hotwords(&character);
            if !hotwords.is_empty() {
                q3.set_hotwords(hotwords);
            }
        }
        // Loopback and interactive ASR share SenseVoice. The cancellable
        // high-accuracy refinement runs independently of audio capture.
        let pc_audio_asr = speech_engines.asr.clone();

        let mic_voice_sense = Arc::new(MicVoiceSense::with_config(
            Arc::clone(&world),
            MicVoiceEngines {
                vad: speech_engines.mic_vad,
                endpoint: speech_engines.endpoint,
                semantic_turn: speech_engines.semantic_turn,
                asr: speech_engines.asr.clone(),
                speaker: speech_engines.speaker,
                ser: speech_engines.ser,
                secondary_asr: None,
                turn_sense: speech_engines.turn_sense,
                sensevoice: speech_engines.sensevoice,
                high_accuracy_asr: speech_engines
                    .qwen3_asr
                    .map(|q| q as Arc<dyn HighAccuracyAsrEngine>),
                campplus: speech_engines.campplus,
            },
            MicVoiceConfig {
                paths: MicVoicePaths::from_dirs(
                    &character.state_dir,
                    asr_paths.speaker_dir.clone(),
                    asr_paths.phone_speaker_dir.clone(),
                    None,
                ),
                tuning: MicVoiceTuning::default(),
                gates: MicVoiceGates {
                    voice_in_gate: Some(Arc::clone(&voice_in_gate)),
                    policy: Some(Arc::clone(&policy)),
                    tts_speaking: Some(Arc::clone(&tts_speaking)),
                    enrollment: Some(Arc::clone(&enrollment_handle)),
                },
                ambient_sink: Some(Arc::new(move |pkt: MicAmbientPacket| match pkt {
                    MicAmbientPacket::PreAgcPcm {
                        pcm_i16,
                        sample_rate_hz,
                        speech_active,
                        at,
                    } => {
                        ambient_tx.send(AmbientFrame::BreathingPcm {
                            pcm_i16,
                            sample_rate_hz,
                            speech_active,
                            at,
                        });
                    }
                    MicAmbientPacket::NonSpeechBurst { samples_16k, at } => {
                        ambient_tx.send(AmbientFrame::CedPcm16k {
                            samples: samples_16k,
                            at,
                        });
                    }
                    MicAmbientPacket::SpeakerEmbedding {
                        embedding,
                        voiced_secs,
                        at,
                    } => {
                        ambient_tx.send(AmbientFrame::SpeakerEmbedding {
                            embedding,
                            voiced_secs,
                            origin: AudioOrigin::Mic,
                            at,
                        });
                    }
                })),
                source_factory: None,
            },
        )
        .with_tts_duck_flag(voice_out.backchannel_duck_flag()));
        let pc_audio_sense = Arc::new(PcAudioSense::with_config(
            Arc::clone(&world),
            text_condenser.clone(),
            speech_engines
                .ced
                .map(|c| c as Arc<dyn crate::engines::traits::AudioTagger>),
            PcAudioConfig {
                asr: pc_audio_asr,
                vad: speech_engines.pc_vad,
                policy: Some(Arc::clone(&policy)),
                voice_in_gate: Some(Arc::clone(&voice_in_gate)),
                segmentation: LoopbackSegmentConfig::default(),
                source_factory: None,
            },
        ));
        let watcher = Arc::new(PerceptionWatcher::new(
            bus.clone(),
            Some(policy.read().clone()),
        ));
        let desktop_os_sense = Arc::new(DesktopOsSense::new(Arc::clone(&world), watcher));
        desktop_os_sense.wire_native_process_classifier(
            home.data_dir().join("process_classifier_cache.json"),
            Arc::clone(&brain_client),
        );
        let mobile_sense = Arc::new(MobileSense::new(
            Arc::clone(&world),
            Some(Arc::clone(&shared_head_pose)),
        ));
        let game_world_sense = Arc::new(GameWorldSense::with_condenser(
            Arc::clone(&world),
            text_condenser,
        ));

        let senses = Arc::new(SenseRegistry::new(Arc::clone(&world)));
        senses.plug(screen_sense);
        senses.plug(Arc::clone(&camera_sense) as Arc<dyn crate::senses::SenseSocket>);
        senses.plug(Arc::clone(&mic_voice_sense) as Arc<dyn crate::senses::SenseSocket>);
        senses.plug(Arc::clone(&pc_audio_sense) as Arc<dyn crate::senses::SenseSocket>);
        senses.plug(ambient_sense);
        senses.plug(Arc::clone(&desktop_os_sense) as Arc<dyn crate::senses::SenseSocket>);
        senses.plug(Arc::clone(&mobile_sense) as Arc<dyn crate::senses::SenseSocket>);
        senses.plug(Arc::clone(&game_world_sense) as Arc<dyn crate::senses::SenseSocket>);

        // 7. Wire AddonApiServer linearly with BootstrapInboundSink + DownlinkAudioTransport + AddonToolDelegate
        let inbound_sink = Arc::new(BootstrapInboundSink {
            world: Arc::clone(&world),
            mind: Arc::clone(&coordinator),
            voice_out: Arc::clone(&voice_out),
            image_semantic,
            policy: Arc::clone(&policy),
            rt_handle: cfg.rt_handle.clone(),
            camera: camera_sense,
            mic_voice: Arc::clone(&mic_voice_sense),
            mobile: mobile_sense,
            game_world: game_world_sense,
            desktop_os: desktop_os_sense,
            avatar_cache: Mutex::new(AvatarCache::default()),
        });
        let addon = Arc::new(addon_base.with_inbound_sink(
            inbound_sink,
            Some(home.root().join("mobile/pc/data/devices.json")),
        ));
        let downlink_transport: Arc<dyn DownlinkAudioTransport> =
            Arc::clone(&addon) as Arc<dyn DownlinkAudioTransport>;
        configured_voice_sink.set_transport(Some(Arc::clone(&downlink_transport)));
        configured_sleep_sink.set_transport(Some(Arc::clone(&downlink_transport)));
        outputs.plug(Arc::new(AddonOutputSink::new(Arc::clone(&addon))));
        outputs.plug(Arc::new(MobileRelayOutputSink::new(Some(downlink_transport))));

        // Upgrade ToolDispatcher with real AddonToolDelegate + UserLocationStore + rt_handle!
        let wired_tool_dispatcher = Arc::new(
            ToolDispatcher::new(tool_ctx)
                .with_rt_handle(cfg.rt_handle.clone())
                .with_user_location(user_location)
                .with_addon_delegate(Arc::clone(&addon) as Arc<dyn AddonToolDelegate>),
        );
        coordinator.set_tool_backend(wired_tool_dispatcher);

        // P0-1 & P0-C: Bind AddonApiServer (fail fast!), provision/load `<AppHome>/addons/<port>/id-*.token`,
        // and start background addons!
        let addon_for_start = Arc::clone(&addon);
        let bound_addon_addr = block_on_safe(&cfg.rt_handle, async move {
            addon_for_start.start().await
        })
        .context("AddonApiServer TCP bind failed")?;
        let actual_port = bound_addon_addr.port();
        let addon_roots = vec![home.root().join("addons"), home.data_dir().join("addons")];
        let _ = addon.auth().load_tokens_from_dir(home.root(), actual_port);
        let _ = addon
            .auth()
            .provision_to_disk(home.root(), actual_port, MOBILE_ADDON_ID);
        let _ = addon
            .auth()
            .provision_to_disk(home.root(), actual_port, "touhou-little-maid");
        for discovered in discover_addons(&addon_roots, &[]).addons {
            let _ = addon
                .auth()
                .provision_to_disk(home.root(), actual_port, &discovered.addon_id);
        }
        let _ = start_background_addons(&addon, &addon_roots, &[]);

        // P0-1: Start ALL plugged senses AND spawn non-blocking SubconsciousPump subscribed to LiveWorld!
        let _ = senses.start_all();
        let subconscious_pump = SubconsciousPump::start(
            Arc::clone(&world),
            Arc::clone(&subconscious),
            Arc::clone(&coordinator),
            &cfg.rt_handle,
        );

        // P0-5: Start real bounded background schedulers (replacing hollow SchedulerGate)!
        let thinking = Arc::new(ThinkingScheduler::start(Arc::clone(&coordinator), true));
        let going_on = Arc::new(BoundedLoopScheduler::start_going_on(
            Arc::clone(&coordinator),
            false,
        ));
        let early = Arc::new(BoundedLoopScheduler::start_early(
            Arc::clone(&coordinator),
            false,
        ));
        let offline_memory = Arc::new(OfflineMemoryScheduler::start(Arc::clone(&coordinator)));

        // P1-4: Start VramModeWatcher with user config, is_busy turn guard, and ContextTier sync!
        let coord_for_tier = Arc::clone(&coordinator);
        let vram_watcher = if brain_sel.kernel.is_some() {
            Some(VramModeWatcher::start_with_config(VramWatcherConfig {
                brain: Arc::clone(&brain_client),
                setting: vram_setting,
                is_busy: Some(coordinator.busy_flag()),
                on_tier_changed: Some(Arc::new(move |low_vram| {
                    coord_for_tier.set_context_tier(low_vram);
                })),
                sampler: None,
            }))
        } else {
            None
        };

        let audio_input = Arc::new(VoiceInputController::new(
            mic_voice_sense.enrollment_handle(),
            Arc::clone(&mic_voice_sense),
        ));

        let initial_bt_keepalive = wife_cfg.get_bool("bluetooth_always_listen", false)
            || wife_cfg.get_bool("bluetooth_keepalive", false);
        let initial_bt_device = wife_cfg.get_str("audio_output_device").to_string();

        let runtime = Arc::new(Self {
            home,
            bus,
            world,
            senses,
            outputs,
            subconscious,
            coordinator,
            addon,
            bound_addon_addr,
            tts_manager,
            her_pc,
            voice_in_gate,
            audio_input,
            thinking,
            going_on,
            early,
            offline_memory,
            sleep_ambience,
            sleep_runner,
            clinging_breath,
            vram_watcher,
            policy,
            embed_cache,
            brain_kernel: brain_sel.kernel,
            cloud_client: brain_sel.cloud,
            voice_out,
            mic_voice: mic_voice_sense,
            pc_audio: pc_audio_sense,
            subconscious_pump,
            silence_keeper: Mutex::new(None),
            _ai_speaking_sub: ai_speaking_sub,
            stopped: AtomicBool::new(false),
        });
        if initial_bt_keepalive {
            runtime.set_bluetooth_keepalive(true, &initial_bt_device);
        }
        // Catch any mid-bootstrap character note edit or exhausted startup compile pass.
        runtime.coordinator.spawn_card_compile_if_needed();
        Ok(runtime)
    }

    pub fn verify_startup_health(&self) -> HashMap<String, CapabilityHealth> {
        self.world.health_snapshot()
    }

    pub fn has_cloud_brain(&self) -> bool {
        self.cloud_client.is_some()
    }

    pub fn active_voice_dir(&self) -> String {
        self.voice_out.voice_dir()
    }

    /// Toggle Bluetooth A2DP stereo keep-alive (`SilenceKeeper`) wired from desktop UI settings.
    pub fn set_bluetooth_keepalive(&self, enabled: bool, device_id: &str) {
        let mut guard = self.silence_keeper.lock();
        if let Some(prev) = guard.take() {
            prev.stop();
        }
        if enabled {
            let dev = (!device_id.trim().is_empty()).then(|| device_id.to_string());
            let keeper = SilenceKeeper::for_device(dev);
            keeper.start();
            *guard = Some(keeper);
        }
    }

    pub fn set_ui_language(&self, lang: wife_i18n::Lang) -> Result<()> {
        wife_i18n::global().set_his_lang(lang);
        self.coordinator.set_his_lang(lang);
        if let Some(ref kernel) = self.brain_kernel {
            kernel
                .set_his_language(lang)
                .map_err(|e| anyhow::anyhow!("brain set_his_language failed: {e}"))?;
        }
        self.addon.set_ui_lang(lang);
        Ok(())
    }

    pub fn reload_policy(&self) -> Result<()> {
        let active = self.coordinator.active_mind();
        let wife_cfg = WifeConfig::load(self.home.root(), None)?;
        self.set_ui_language(wife_cfg.ui_language())?;
        active.db.configure_desktop(&wife_cfg);
        let next = PreferencePolicy::from_db(&active.db);
        let live_caps = self.coordinator.derive_live_capabilities(&next, unix_now());
        self.world.set_source_enabled(FrameSource::Camera, next.camera_enabled);
        self.world.set_source_enabled(FrameSource::Screen, next.sees_screen);
        self.world.apply_capabilities(&live_caps);
        *self.policy.write() = next.clone();
        *self.voice_in_gate.write() = VoiceInputGate::from_policy(&next);
        self.voice_out.sync_policy(&next);
        self.addon.set_policy(next);
        if let Some(ref cc) = self.cloud_client {
            cc.set_privacy(wife_cfg.privacy_mode(), wife_cfg.redaction_level());
        }
        Ok(())
    }

    /// P1-5: Switch active character while retaining `embed_cache`, hot-switching `WifeBrainKernel`
    /// language pair, refreshing `VoiceOutPipeline` `voice_dir`/`ref_audio_path`, and clearing stale
    /// character-scoped slots in `LiveWorld` + `PcAudioSense`.
    pub fn switch_character(&self, char_id: &str) -> Result<Character> {
        let mut wife_cfg = WifeConfig::load(self.home.root(), None)?;
        let resolved_profile = resolve_character_profile_value(&self.home, char_id);
        wife_cfg
            .values
            .insert("active_character_profile".into(), json!(resolved_profile));
        let character = load_character(&wife_cfg)?;
        let db = Arc::new(Database::open(character.db_path())?);
        db.configure_desktop(&wife_cfg);
        let tz = self.coordinator.tz();
        let char_leanings = wife_mind::emotions::leaning(&character.profile["runtime_persona"]);
        let emotions = Arc::new(Emotions::new(
            Arc::clone(&db),
            Arc::new(|| false),
            Arc::new(move || char_leanings.clone()),
        ));
        let embed_for_mem = self
            .embed_cache
            .as_ref()
            .map(|c| Arc::clone(c) as Arc<dyn wife_mind::memory::EmbedClient>);
        let memory = Arc::new(Memory::new(Arc::clone(&db), embed_for_mem, true));
        let threads = Arc::new(Threads::new(Arc::clone(&db), tz.local_minus_utc()));
        let new_mind = Arc::new(Mind {
            character: character.clone(),
            db: Arc::clone(&db),
            memory,
            emotions,
            threads,
            tz,
        });

        let mut brain_switch_err: Option<String> = None;
        self.coordinator.replace_mind(new_mind, || {
            // Reset brain state for new character & sync cloud DB handle.
            let his_lang = wife_i18n::global().his().lang();
            if let Some(ref kernel) = self.brain_kernel {
                if let Err(e) = kernel.set_his_language(his_lang) {
                    brain_switch_err = Some(e);
                }
            }
            if let Some(ref cc) = self.cloud_client {
                cc.set_db(Arc::clone(&db));
            }

            // Refresh active character voice directory & reference audio.
            let active_voice_dir = resolve_active_voice_dir(&character.voice_dir, &character.id);
            let ref_audio_path = resolve_ref_audio_in_dir(&active_voice_dir);
            self.voice_out
                .set_voice_dir(active_voice_dir.to_string_lossy().to_string());
            self.voice_out.set_ref_audio(ref_audio_path);
            self.voice_out.set_db(Arc::clone(&db));

            // Clear stale character-scoped slots in LiveWorld & reset PcAudio rolling stream.
            for slot in [
                SlotId::HerMood,
                SlotId::HerBody,
                SlotId::HerSomatic,
                SlotId::IntimatePhase,
                SlotId::SleepCompanion,
                SlotId::InterruptedUnsaid,
                SlotId::PcAudio,
            ] {
                self.world.clear_slot(slot);
            }
            self.pc_audio.reset_stream();
            self.world.clear_latest_refined_asr();
            self.world.spatiotemporal().reset_observations_and_cooldowns();
            self.mic_voice
                .set_high_accuracy_hotwords(&format_character_hotwords(&character));

            let next = PreferencePolicy::from_db(&db);
            self.world.set_source_enabled(FrameSource::Camera, next.camera_enabled);
            self.world.set_source_enabled(FrameSource::Screen, next.sees_screen);
            *self.policy.write() = next;
        });
        if let Some(err) = brain_switch_err {
            anyhow::bail!("brain switch failed for character {char_id}: {err}");
        }
        self.reload_policy()?;
        self.coordinator.spawn_card_compile_if_needed();
        let active_after = self.coordinator.active_mind();
        let avatar_id = AvatarCache::default()
            .load(&active_after.character.state_dir)
            .map(|(id, _)| id)
            .unwrap_or_default();
        self.addon.publish(
            "character.changed",
            json!({
                "character": active_after.character.id,
                "name": active_after.character.name,
                "her_lang": active_after.character.her_lang().code(),
                "ui_lang": wife_i18n::global().his().lang().code(),
                "awake": true,
                "avatar_id": avatar_id,
                "sensory_gates": sensory_gates(&self.policy.read()),
                "expression": ExpressionSnapshot::from_mind(Some(&active_after)),
            }),
        );
        self.bus
            .post(Topic::Notify, json!({ "kind": "character_switched", "id": char_id }));
        Ok(character)
    }

    pub fn clear_voiceprint_templates(&self) -> Result<usize> {
        self.audio_input.clear_templates()
    }

    /// Explicit off-hot-path high-accuracy ASR transcription (`Qwen3-ASR-0.6B-ONNX-INT4` with
    /// active character/user hotwords applied). Returns `Ok(None)` when the model is not loaded
    /// or `pcm16k` is shorter than 0.25 s.
    pub fn refine_utterance_high_accuracy(&self, pcm16k: &[f32]) -> Result<Option<Qwen3AsrResult>> {
        let lang = self.policy.read().asr_language.clone();
        let effective_lang = if lang.trim().is_empty() {
            "auto"
        } else {
            lang.as_str()
        };
        self.mic_voice
            .refine_utterance_high_accuracy(pcm16k, effective_lang)
    }

    /// Hot-attaches or replaces the high-accuracy ASR engine (automatically syncing active
    /// character/user hotwords).
    pub fn set_high_accuracy_asr(&self, engine: Option<Arc<dyn HighAccuracyAsrEngine>>) {
        if let Some(ref eng) = engine {
            let active = self.coordinator.active_mind();
            eng.set_hotwords(&format_character_hotwords(&active.character));
        }
        self.mic_voice.set_high_accuracy_asr(engine);
    }

    /// Returns the active character/user hotwords string currently configured on `Qwen3-ASR`.
    pub fn high_accuracy_hotwords(&self) -> String {
        self.mic_voice.high_accuracy_hotwords()
    }

    pub fn stop(&self) {
        if self.stopped.swap(true, Ordering::SeqCst) {
            return;
        }
        // 1. Interrupt active turns, backchannel audio, and all output sinks FIRST so schedulers unblock immediately.
        let _ = self.coordinator.interrupt_active_turn(None);
        self.voice_out.interrupt_backchannel();
        self.outputs.abort_all(0);
        // 2. Stop pump and background schedulers.
        self.subconscious_pump.stop();
        self.thinking.stop();
        self.going_on.stop();
        self.early.stop();
        self.offline_memory.stop();
        // 3. Stop all senses (including DesktopOsSense -> PerceptionWatcher).
        self.senses.stop_all();
        // 4. Stop ambient, sleep, and breath audio beds.
        self.sleep_runner.stop();
        self.sleep_ambience.close();
        self.clinging_breath.stop();
        if let Some(keeper) = self.silence_keeper.lock().take() {
            keeper.stop();
        }
        // 5. Stop VRAM watcher, HerPC (kills Chrome CDP), tool child processes (Chrome search / HerWorld / HerSandbox),
        //    and Addon server (kills addon processes).
        if let Some(ref watcher) = self.vram_watcher {
            watcher.stop();
        }
        self.her_pc.stop();
        let tool_ctx = self.coordinator.tool_context();
        if let Some(ref cs) = tool_ctx.chrome_search {
            cs.close();
        }
        if let Some(ref hw) = tool_ctx.her_world {
            let _ = hw.stop(2);
        }
        if let Some(ref hs) = tool_ctx.her_sandbox {
            let _ = hs.stop();
        }
        self.addon.stop();
        // 6. Unsubscribe bus listeners.
        self.bus.unsubscribe(self._ai_speaking_sub);
    }
}

impl Drop for WifeRuntime {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Formats unique non-empty character & user-address hotwords for `Qwen3-ASR` context biasing.
pub fn format_character_hotwords(character: &Character) -> String {
    let mut terms: Vec<&str> = Vec::new();
    for raw in [
        character.name.as_str(),
        character.address.as_str(),
        character.initial_address.as_str(),
        character.intimate_address.as_str(),
    ] {
        let t = raw.trim();
        if !t.is_empty() && !terms.contains(&t) {
            terms.push(t);
        }
    }
    terms.join(", ")
}

#[cfg(test)]
mod e4b_bootstrap_tests {
    use super::*;

    #[test]
    fn resolve_e4b_audio_config_uses_default_rel_and_honors_config_keys() {
        let root = std::env::temp_dir().join(format!(
            "wife_e4b_bootstrap_test_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let home = AppHome::from_root(&root);
        let mut cfg = WifeConfig::load(&root, None).unwrap();

        // Default: enabled, DEFAULT_E4B_MANIFEST_REL, 8 threads.
        let (path, threads) = resolve_e4b_audio_config(&home, &cfg).expect("enabled by default");
        assert_eq!(path, root.join(DEFAULT_E4B_MANIFEST_REL));
        assert_eq!(threads, 8);

        // Custom threads + relative path override.
        cfg.values.insert("e4b_audio_threads".into(), json!(12));
        cfg.values.insert(
            "e4b_manifest_path".into(),
            json!("models/asr/custom-e4b/manifest.json"),
        );
        let (path2, threads2) = resolve_e4b_audio_config(&home, &cfg).unwrap();
        assert_eq!(path2, root.join("models/asr/custom-e4b/manifest.json"));
        assert_eq!(threads2, 12);

        // Disabled via e4b_audio_frontend = false.
        cfg.values.insert("e4b_audio_frontend".into(), json!(false));
        assert!(resolve_e4b_audio_config(&home, &cfg).is_none());

        let _ = std::fs::remove_dir_all(&root);
    }
}
