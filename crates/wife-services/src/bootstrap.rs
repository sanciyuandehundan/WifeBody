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

use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use chrono::FixedOffset;
use parking_lot::{Mutex, RwLock};
use serde_json::{json, Value};
use tokio::sync::{watch, Notify};
use wife_core::character::{load_character, Character};
use wife_core::config::{SharedListenerHeadPose, WifeConfig};
use wife_core::home::AppHome;
use wife_core::output_bus::{
    CapabilityHealth as BusCapabilityHealth, OutputBus, OutputEvent, OutputEventKind, OutputId,
    OutputSink, OutputSubscriptionId,
};
use wife_core::projection::{HostStateSnapshot as CoreHostSnapshot, UiProjection};
use wife_mind::brain::{BrainClient, Mind};
use wife_mind::db::Database;
use wife_mind::emotions::Emotions;
use wife_mind::intuition::SensoryIntuition;
use wife_mind::memory::Memory;
use wife_mind::policy::{CharacterPolicyOverrides, PolicyAuthority, SettingsState};
use wife_mind::provenance::{
    AddonInteraction, DesktopOwnerChannel, MobileOwnerChannel, TrustLevel, VerifiedOwnerUtterance,
};
use wife_mind::threads::Threads;

use crate::drivers::pc_control::{InputBackend, MockInputBackend, PcController, Win32InputBackend};
use crate::drivers::vram_nvml::{
    sample_vram_and_game, VramAutoSwitcher, VramModeSetting, VramModeWatcher, VramWatcherConfig,
};
use crate::drivers::wasapi_in::{encode_wav_pcm16, VoiceInputGate};
use crate::drivers::waveout_sink::{AudioSink, NullAudioSink, WaveOutPlayer};
use crate::drivers::win32_screen::Win32GdiCapturer;
use crate::mind_loop::affective_kernel::AffectiveKernel;
use crate::mind_loop::characters::VoiceBank;
use crate::mind_loop::continuous_mind::{
    ContinuousMind, ContinuousMindConfig, ContinuousMindExtras, InputKind, UserInputOptions,
};
use crate::mind_loop::preference_settings::{
    PreferenceSettingsWorker, SettingsUpdatedCallback,
};
use crate::mind_loop::proactive_arbiter::ProactiveArbiter;
use crate::mind_loop::schedulers::{
    OfflineMemoryScheduler, SubconsciousPump, ThinkingScheduler,
};
use crate::mind_loop::subconscious::{AudioIntuitionMode, PhoneSampleKind, SubconsciousAttention};
use crate::models::asr_qwen3::{HighAccuracyAsrEngine, Qwen3AsrOnnx, Qwen3AsrResult};
use crate::models::asr_sensevoice::SenseVoiceOrt;
use crate::models::audio_ced::CedAudioTagger;
use crate::models::catalog;
use crate::models::embed_gemma2::EmbeddingCache;
use crate::models::native::{self, NativeKernel};
use crate::models::rgb_frame::RgbFrame;
use crate::models::speaker_campplus::{CamPlusPlusOrt, SpeakerVerifier, VoiceprintCondition};
use crate::models::traits::{
    base64_encode, is_dark_image_bytes, AsrEngine, CapabilityHealth, ImageSemantic,
    MultimodalEmbedder, SemanticTurnEngine, ServicesSpec, SpeechEmotionRecognizer, TextCondenser,
    VadEngine,
};
use crate::models::tts_zonos3::TTSClient;
use crate::models::turn_sense::TurnSenseOrt;
use crate::models::vision_ocr::{NativeOcrEngine, OcrReader};
use crate::models::vision_siglip2::{Siglip2Config, Siglip2ImageEmbedder};
use crate::models::{NativeAsrPaths, SpeechModels};
use crate::outputs::addons::frame::{
    is_valid_addon_id, ExpressionSnapshot, SpatialAudioMeta, ADDON_MANIFEST_NAME,
};
use crate::outputs::addons::process_mgr::discover_addons;
use crate::outputs::addons::ws_server::{
    start_background_addons, AddonApiServer, AddonOutputSink,
};
use crate::outputs::addons::InboundSenseSink;
use crate::outputs::desktop_ui::DesktopUiSink;
use crate::outputs::mobile_relay::{
    CompositeDownlinkTransport, ConfiguredAudioSink, ConfiguredSinkConfig,
    DirectMobileDownlinkTransport, MobileRelayOutputSink,
};
use crate::outputs::tools::bilibili::BilibiliClient;
use crate::outputs::tools::chrome_search::ChromeGoogleSearch;
use crate::outputs::tools::her_pc::HerPc;
use crate::outputs::tools::her_sandbox::HerSandbox;
use crate::outputs::tools::her_world::{HerWorld, HerWorldConfig};
use crate::outputs::tools::lookup::UserLocationStore;
use crate::outputs::tools::registry::ToolRegistry;
use crate::outputs::tools::tool_dispatcher::{ToolContext, ToolDispatcher};
use crate::outputs::voice::binaural_physics::resolve_foley_dir;
use crate::outputs::voice::companionship_beds::{
    ClingingBreathConfig, ClingingBreathContext, ClingingBreathPlayer, SilenceKeeper,
    SleepAmbienceRunner,
};
use crate::outputs::voice::cue_manifest::{
    list_voice_versions, select_and_persist_voice_version, TtsManager, TtsManagerConfig,
    VoiceVersionEntry, VoiceVersionIndex,
};
use crate::outputs::voice::foley::FoleyAssetPool;
use crate::outputs::voice::sleep_ambience_dsp::SleepAmbience;
use crate::outputs::voice::voice_out::{VoiceOutConfig, VoiceOutPipeline};
use crate::outputs::{AddonToolDelegate, DownlinkAudioTransport};
use crate::senses::ambient::{
    AmbientFrame, AmbientSense, AmbientSenseConfig, AudioOrigin, DiarizationConfig,
};
use crate::senses::camera::{CameraFrameInput, CameraSense, CameraSenseConfig};
use crate::senses::desktop_os::{DesktopOsSense, PerceptionWatcher};
use crate::senses::game_world::GameWorldSense;
use crate::senses::mic_voice::{
    AsrBackend, MicAmbientPacket, MicVoiceConfig, MicVoiceEngines, MicVoiceGates, MicVoicePaths,
    MicVoiceSense, MicVoiceTuning, MobileUplinkPcmRequest, SpeakerBackend, TurnEndpointBackend,
    VoiceprintEnrollmentHandle,
};
use crate::senses::mobile::{
    DirectMobileHostSink, HostSnapshotMeta, MobileClient, MobileSense, MobileService,
};
use crate::senses::pc_audio::{LoopbackSegmentConfig, PcAudioConfig, PcAudioSense};
use crate::senses::screen::{ScreenSense, ScreenSenseConfig, VisionPipeline};
use crate::senses::world_state::{FrameSource, LiveWorld};
use crate::senses::SenseRegistry;

pub use crate::models::traits::{apply_f32_gain_soft_limit_pcm16, stereo_f32_block_to_pcm16};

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
    let shelves = catalog::brain_search_dirs(home.root(), Some(&cfg));
    if !active.is_empty() {
        let mut last_err: Option<anyhow::Error> = None;
        for shelf in &shelves {
            match catalog::resolve_active_brain(shelf, &active, home.root()) {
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
        for item in catalog::offered_brains(shelf)? {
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

fn load_master_voiceprint_templates(speaker_dir: &Path) -> Vec<Vec<f32>> {
    SpeakerVerifier::load_dir(speaker_dir)
        .map(|verifier| verifier.prototypes.into_iter().map(|(_, v)| v).collect())
        .unwrap_or_default()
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

fn configured_volume_gain(cfg: &WifeConfig) -> f32 {
    (cfg.get_u64("tts_output_volume_percent", 100).min(100) as f32) / 100.0
}

fn configured_sandbox_memory_mb(cfg: &WifeConfig) -> Option<u32> {
    cfg.values
        .get("her_sandbox_memory_mb")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&mb| mb > 0)
}

fn build_local_audio_sink(
    enable_tts: bool,
    device_id: &str,
) -> (Arc<dyn AudioSink>, Option<Arc<WaveOutPlayer>>) {
    if !enable_tts {
        return (Arc::new(NullAudioSink::new()), None);
    }
    let player = Arc::new(WaveOutPlayer::with_device(device_id.trim()));
    (Arc::clone(&player) as Arc<dyn AudioSink>, Some(player))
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
    pub output_bus: Option<OutputBus>,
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

    pub fn enrollment(&self) -> &Arc<VoiceprintEnrollmentHandle> {
        &self.handle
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

/// Layer-4 adapter implementing `InboundSenseSink` linearly (ZERO `Weak` cycles!).
struct BootstrapInboundSink {
    world: Arc<LiveWorld>,
    mind: Arc<ContinuousMind>,
    voice_out: Arc<VoiceOutPipeline>,
    image_semantic: Option<Arc<dyn ImageSemantic>>,
    policy: Arc<PolicyAuthority>,
    rt_handle: tokio::runtime::Handle,
    camera: Arc<CameraSense>,
    mic_voice: Arc<MicVoiceSense>,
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

    fn tts_ready(&self) -> bool {
        self.voice_out.tts.is_some()
    }

    fn llm_ready(&self) -> bool {
        true
    }

    fn on_user_message(
        &self,
        addon_id: &str,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let text = body.get("text").and_then(Value::as_str).unwrap_or("");
        let opts = UserInputOptions::from_packet(addon_id, body);
        let now = unix_now();
        let utterance = if body
            .get("verified_mobile")
            .and_then(Value::as_bool)
            .unwrap_or(addon_id == "wife-mobile")
        {
            let channel = match opts.input_kind {
                InputKind::Voice => MobileOwnerChannel::VoiceprintVerified,
                InputKind::Photo => MobileOwnerChannel::PairedPhoto,
                InputKind::Text => MobileOwnerChannel::PairedText,
            };
            VerifiedOwnerUtterance::from_verified_mobile(channel, &opts.route.session, text, now)
                .map_err(|e| (400, format!("invalid_mobile_utterance: {e}")))?
        } else {
            let channel = match opts.input_kind {
                InputKind::Voice => DesktopOwnerChannel::Voice,
                InputKind::Photo => DesktopOwnerChannel::Photo,
                InputKind::Text => DesktopOwnerChannel::Text,
            };
            VerifiedOwnerUtterance::from_desktop(channel, &opts.route.session, text, now)
                .map_err(|e| (400, format!("invalid_desktop_utterance: {e}")))?
        };
        let outcome = self
            .mind
            .handle_verified_owner_turn(utterance, opts)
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

    fn on_addon_turn(
        &self,
        addon_id: &str,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let text = body.get("text").and_then(Value::as_str).unwrap_or("");
        let trust = match body.get("trust").and_then(Value::as_str) {
            Some("app_fact") => TrustLevel::AppFact,
            _ => TrustLevel::UntrustedExternal,
        };
        let opts = UserInputOptions::from_packet(addon_id, body);
        let interaction =
            AddonInteraction::new(addon_id, &opts.route.session, text, trust, unix_now())
                .map_err(|e| (400, format!("invalid_addon_interaction: {e}")))?;
        let outcome = self
            .mind
            .handle_addon_interaction(interaction, opts)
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
        let photo_now = unix_now();
        let _ = self.mind.subconscious().absorb_phone_sample(
            &opts.route.session,
            &bytes,
            PhoneSampleKind::Camera,
            photo_now,
        );
        let utterance = VerifiedOwnerUtterance::from_verified_mobile(
            MobileOwnerChannel::PairedPhoto,
            &opts.route.session,
            caption,
            photo_now,
        )
        .map_err(|e| (400, format!("invalid_mobile_photo_utterance: {e}")))?;
        let outcome = self
            .mind
            .handle_verified_owner_turn(utterance, opts)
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
        let peer_id = body.get("peer_id").and_then(Value::as_u64).unwrap_or(1);
        let stamp = self.world.start_capture(FrameSource::Camera);
        let captured_at = unix_now();
        if is_dark_image_bytes(&bytes) {
            self.world.clear_mobile_peer_frames(peer_id);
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
        if !third_person {
            let session_id = body
                .get("session")
                .and_then(Value::as_str)
                .unwrap_or("mobile");
            let _ = self.mind.subconscious().absorb_phone_sample(
                session_id,
                &bytes,
                PhoneSampleKind::Camera,
                captured_at,
            );
        }
        let mut input = CameraFrameInput::mobile(
            peer_id,
            frame,
            body.get("description")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string),
            captured_at,
        );
        input.third_person_detected = third_person;
        let obs = self
            .camera
            .observe_captured(stamp, input)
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
        let prefs = self.policy.snapshot().preferences.clone();
        if !prefs.mic_enabled {
            return Err((403, "mic_disabled".into()));
        }
        let provided = body
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let transcript = if !provided.is_empty() {
            provided
        } else {
            let now = unix_now();
            let session = body.get("session").and_then(Value::as_str).unwrap_or("");
            if !bytes.is_empty() {
                let _ = self.mind.subconscious().absorb_phone_sample(
                    if session.is_empty() { "mobile" } else { session },
                    &bytes,
                    PhoneSampleKind::Audio,
                    now,
                );
            }
            let pcm_f32 = decode_wav_or_pcm16_to_f32(&bytes);
            let route = wife_mind::brain::TurnRoute::new("mobile", session);
            let voiceprint_required = prefs.voiceprint_check;
            self.mic_voice
                .ingest_mobile_uplink_pcm(MobileUplinkPcmRequest {
                    pcm_16k: pcm_f32,
                    route,
                    voiceprint_required,
                    at: now,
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
        _body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let prefs = self.policy.snapshot().preferences.clone();
        if !prefs.mic_enabled {
            return Err((403, "policy_disabled: mic_enabled".into()));
        }
        let pcm_f32 = decode_wav_or_pcm16_to_f32(&bytes);
        let vp_required = prefs.voiceprint_check;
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
        let _ = app_context;
        let accepted = self.game_world.ingest_events(addon_id, events, now);
        Ok(json!({
            "ok": true,
            "accepted": accepted,
            "actions": [],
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
        let _ = self
            .game_world
            .ingest_action_report(addon_id, body, unix_now());
        Ok(json!({ "ok": true }))
    }

    fn on_mobile_audio_uplink(
        &self,
        chunk: crate::senses::inbound::MobileAudioUplinkChunk,
    ) {
        if chunk.pcm.len() == 1 {
            return;
        }
        if !chunk.pcm.is_empty() && !self.policy.snapshot().preferences.mic_enabled {
            return;
        }
        let pcm_16k = if chunk.pcm.is_empty() {
            Vec::new()
        } else {
            decode_wav_or_pcm16_to_f32(&chunk.pcm)
        };
        let route = wife_mind::brain::TurnRoute::new(&chunk.addon_id, &chunk.session);
        let vp_required = self.policy.snapshot().preferences.voiceprint_check;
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
        // Strictly clears ONLY mobile-origin camera frames and uplink buffers for `peer_id`,
        // preserving desktop webcam frames and any other still-connected mobile peers.
        self.world.clear_mobile_peer_frames(peer_id);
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
    control_vectors: Vec<wife_mind::steering::ControlVectorEntry>,
    total_l1_cap: Option<f64>,
}

struct SharedSpeechEngines {
    turn_sense: Option<Arc<TurnSenseOrt>>,
    livekit_turn: Option<Arc<crate::models::turn_livekit::LiveKitTurnOrt>>,
    sensevoice: Option<Arc<SenseVoiceOrt>>,
    qwen3_asr: Option<Arc<Qwen3AsrOnnx>>,
    campplus: Option<Arc<CamPlusPlusOrt>>,
    ced: Option<Arc<CedAudioTagger>>,
    ser: Option<Arc<dyn SpeechEmotionRecognizer>>,
}

fn load_layer0_speech_engines(
    models: &SpeechModels,
    asr_paths: &NativeAsrPaths,
) -> (SharedSpeechEngines, HashMap<String, CapabilityHealth>) {
    let mut health = HashMap::new();
    let mut bundle = SharedSpeechEngines {
        turn_sense: None,
        livekit_turn: None,
        sensevoice: None,
        qwen3_asr: None,
        campplus: None,
        ced: None,
        ser: None,
    };

    match models.vad_instance(asr_paths) {
        Ok(_) => {
            health.insert("engine.vad".to_string(), CapabilityHealth::Active);
        }
        Err(e) => {
            health.insert(
                "engine.vad".to_string(),
                CapabilityHealth::unavailable(e.to_string()),
            );
        }
    }

    match models.turnsense(asr_paths) {
        Ok(ts) => {
            bundle.turn_sense = Some(ts);
            health.insert("engine.turnsense".to_string(), CapabilityHealth::Active);
        }
        Err(e) => {
            health.insert(
                "engine.turnsense".to_string(),
                CapabilityHealth::unavailable(e.to_string()),
            );
        }
    }

    match models.livekit_turn(asr_paths) {
        Ok(lk) => {
            bundle.livekit_turn = Some(lk);
            health.insert("engine.livekit_turn".to_string(), CapabilityHealth::Active);
        }
        Err(e) => {
            health.insert(
                "engine.livekit_turn".to_string(),
                CapabilityHealth::unavailable(e.to_string()),
            );
        }
    }

    match models.sensevoice(asr_paths) {
        Ok(sv) => {
            bundle.sensevoice = Some(sv);
            health.insert("engine.asr".to_string(), CapabilityHealth::Active);
        }
        Err(e) => {
            health.insert(
                "engine.asr".to_string(),
                CapabilityHealth::unavailable(e.to_string()),
            );
        }
    }

    match models.qwen3_asr(asr_paths) {
        Ok(q3) => {
            bundle.qwen3_asr = Some(q3);
            health.insert("engine.qwen3_asr".to_string(), CapabilityHealth::Active);
        }
        Err(e) => {
            health.insert(
                "engine.qwen3_asr".to_string(),
                CapabilityHealth::unavailable(e.to_string()),
            );
        }
    }

    match models.speaker(asr_paths) {
        Ok(sp) => {
            bundle.campplus = Some(sp);
            health.insert("engine.speaker".to_string(), CapabilityHealth::Active);
        }
        Err(e) => {
            health.insert(
                "engine.speaker".to_string(),
                CapabilityHealth::unavailable(e.to_string()),
            );
        }
    }

    match models.ced(asr_paths) {
        Ok(ced) => {
            bundle.ced = Some(ced);
            health.insert("engine.ced_audio".to_string(), CapabilityHealth::Active);
        }
        Err(e) => {
            health.insert(
                "engine.ced_audio".to_string(),
                CapabilityHealth::unavailable(e.to_string()),
            );
        }
    }

    match models.emotion2vec(asr_paths) {
        Ok(ser) => {
            bundle.ser = Some(ser as Arc<dyn SpeechEmotionRecognizer>);
            health.insert("engine.ser".to_string(), CapabilityHealth::Active);
        }
        Err(e) => {
            health.insert(
                "engine.ser".to_string(),
                CapabilityHealth::unavailable(e.to_string()),
            );
        }
    }

    (bundle, health)
}

fn to_bus_health(h: &CapabilityHealth) -> BusCapabilityHealth {
    match h {
        CapabilityHealth::Active => BusCapabilityHealth::Active,
        CapabilityHealth::Unavailable(r) => BusCapabilityHealth::Unavailable(r.clone()),
        CapabilityHealth::DisabledByUser => BusCapabilityHealth::DisabledByUser,
    }
}

/// Scope 1 (Process Lifetime): Hardware, CUDA `WifeBrainKernel`, `EmbeddingCache`, speech/vision
/// engines, `OutputBus`, `AddonApiServer`, `MobileService` (`DirectMobileHostSink`), and the single
/// shared `PolicyAuthority`.
pub struct HostHardwareContext {
    pub home: AppHome,
    pub rt_handle: tokio::runtime::Handle,
    pub output_bus: OutputBus,
    pub policy: Arc<PolicyAuthority>,
    pub brain_client: Arc<dyn BrainClient>,
    pub text_condenser: Option<Arc<dyn TextCondenser>>,
    pub image_semantic: Option<Arc<dyn ImageSemantic>>,
    pub brain_kernel: Option<Arc<dyn NativeKernel>>,
    pub control_vectors: Vec<wife_mind::steering::ControlVectorEntry>,
    pub total_l1_cap: Option<f64>,
    pub embed_cache: Option<Arc<EmbeddingCache>>,
    pub tts_manager: Arc<TtsManager>,
    pub asr_paths: NativeAsrPaths,
    pub speech_models: Arc<SpeechModels>,
    speech_engines: SharedSpeechEngines,
    speech_engine_health: HashMap<String, CapabilityHealth>,
    pub ocr_engine: Arc<NativeOcrEngine>,
    pub siglip2: Option<Arc<Siglip2ImageEmbedder>>,
    pub shared_head_pose: Arc<SharedListenerHeadPose>,
    pub configured_voice_sink: Arc<ConfiguredAudioSink>,
    pub configured_sleep_sink: Arc<ConfiguredAudioSink>,
    pub breath_local_sink: Arc<dyn AudioSink>,
    current_audio_output_device: RwLock<String>,
    voice_wave_player: RwLock<Option<Arc<WaveOutPlayer>>>,
    breath_wave_player: Option<Arc<WaveOutPlayer>>,
    downlink_transport: Arc<CompositeDownlinkTransport>,
    pub mobile_relay_sink: Arc<MobileRelayOutputSink>,
    pub addon: Arc<AddonApiServer>,
    pub bound_addon_addr: SocketAddr,
    pub mobile_direct_sink: Arc<DirectMobileHostSink>,
    mobile_service: Mutex<Option<MobileService>>,
    mobile_client: RwLock<Option<MobileClient>>,
    pub user_location: Arc<UserLocationStore>,
    vram_watcher: Mutex<Option<VramModeWatcher>>,
    vram_setting: RwLock<VramModeSetting>,
    silence_keeper: Mutex<Option<SilenceKeeper>>,
    pub her_own_feelings: Arc<AtomicBool>,
    pub low_vram: Arc<AtomicBool>,
    pub enable_tts: bool,
    pub is_test_injected_brain: bool,
}

/// Scope 2 (Per-Character Immutable Lifetime): Constructed in ONE single pass with ZERO post-init
/// `.set_*()`/`.attach_*()` patches. Dropping `CharacterSession` cleanly cancels all background
/// tasks, stops senses & schedulers, releases `PcController` held keys, and shuts down
/// `HerPc`/`HerSandbox`/`HerWorld`/`ChromeGoogleSearch`.
pub struct CharacterSession {
    pub session_epoch: u64,
    pub character: Character,
    pub db: Arc<Database>,
    pub world: Arc<LiveWorld>,
    pub policy: Arc<PolicyAuthority>,
    pub affective: Arc<AffectiveKernel>,
    pub proactive_arbiter: Arc<ProactiveArbiter>,
    pub subconscious: Arc<SubconsciousAttention>,
    pub coordinator: Arc<ContinuousMind>,
    pub voice_out: Arc<VoiceOutPipeline>,
    pub tool_registry: Arc<ToolRegistry>,
    pub her_pc_dir: PathBuf,
    pub her_pc: Arc<HerPc>,
    pub pc_control: Arc<PcController>,
    pub her_sandbox: Arc<HerSandbox>,
    pub her_world: Option<Arc<HerWorld>>,
    pub chrome_search: Option<Arc<ChromeGoogleSearch>>,
    pub voice_in_gate: Arc<RwLock<VoiceInputGate>>,
    pub audio_input: Arc<VoiceInputController>,
    pub mic_voice: Arc<MicVoiceSense>,
    pub pc_audio: Arc<PcAudioSense>,
    pub ambient_sense: Arc<AmbientSense>,
    pub screen_sense: Arc<ScreenSense>,
    pub camera_sense: Arc<CameraSense>,
    pub desktop_os: Arc<DesktopOsSense>,
    pub mobile_sense: Arc<MobileSense>,
    pub game_world: Arc<GameWorldSense>,
    pub senses: Arc<SenseRegistry>,
    pub sleep_ambience: Arc<SleepAmbience>,
    pub sleep_runner: Arc<SleepAmbienceRunner>,
    pub clinging_breath: Arc<ClingingBreathPlayer>,
    pub thinking: Arc<ThinkingScheduler>,
    pub offline_memory: Arc<OfflineMemoryScheduler>,
    subconscious_pump: SubconsciousPump,
    pref_settings_notify: Arc<Notify>,
    pref_settings_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
    policy_revocation_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
    mobile_expiry_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
    addon: Arc<AddonApiServer>,
    mobile_relay_sink: Arc<MobileRelayOutputSink>,
    output_bus: OutputBus,
    ai_speaking_sub: OutputSubscriptionId,
    voiceprint_enrolled_sub: OutputSubscriptionId,
    cancelled: Arc<AtomicBool>,
    stopped: AtomicBool,
}

/// Validated fallible preflight bundle built BEFORE tearing down an existing `CharacterSession`
/// so a failed `switch_character` never leaves the active character dead.
struct PreparedCharacterTarget {
    wife_cfg: WifeConfig,
    initial_ui_lang: wife_i18n::Lang,
    character: Character,
    db: Arc<Database>,
}

impl PreparedCharacterTarget {
    fn load(host: &Arc<HostHardwareContext>, char_id: Option<&str>) -> Result<Self> {
        let wife_cfg = WifeConfig::load(host.home.root(), None)?;
        let initial_ui_lang = wife_cfg.ui_language();

        let effective_char_id = char_id.map(str::trim).filter(|s| !s.is_empty());
        let mut character = match effective_char_id {
            None => load_character(&wife_cfg).context("load active character")?,
            Some(effective_char_id) => {
                let mut override_cfg = wife_cfg.clone();
                let resolved_profile =
                    resolve_character_profile_value(&host.home, effective_char_id);
                override_cfg
                    .values
                    .insert("active_character_profile".into(), json!(resolved_profile));
                load_character(&override_cfg)
                    .with_context(|| format!("load character {effective_char_id:?}"))?
            }
        };

        // Compile pending character user_notes into pure-JA Schema v6 card before constructing Mind.
        if crate::mind_loop::characters::profile_needs_card_compile(&character.profile) {
            if let Some(char_dir) = character.profile_path.parent() {
                host.output_bus.post(OutputEvent::Notify {
                    notice: "card_compile_status".into(),
                    payload: json!({
                        "kind": "card_compile_status",
                        "character_id": character.id,
                        "status": "compiling",
                    }),
                });
                let cancel = AtomicBool::new(false);
                match crate::mind_loop::characters::compile_character_card(
                    &*host.brain_client,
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
                        host.output_bus.post(OutputEvent::Notify {
                            notice: "card_compile_status".into(),
                            payload: json!({
                                "kind": "card_compile_status",
                                "character_id": character.id,
                                "status": "ready",
                            }),
                        });
                    }
                    Ok(false) => {
                        host.output_bus.post(OutputEvent::Notify {
                            notice: "card_compile_status".into(),
                            payload: json!({
                                "kind": "card_compile_status",
                                "character_id": character.id,
                                "status": "pending",
                            }),
                        });
                    }
                    Err(err) => {
                        tracing::warn!(
                            character_id = %character.id,
                            "character card compilation failed: {err}"
                        );
                        host.output_bus.post(OutputEvent::Notify {
                            notice: "card_compile_status".into(),
                            payload: json!({
                                "kind": "card_compile_status",
                                "character_id": character.id,
                                "status": "failed",
                                "error": err.to_string(),
                            }),
                        });
                    }
                }
            }
        }

        let db = Arc::new(Database::open(character.db_path())?);
        Ok(Self {
            wife_cfg,
            initial_ui_lang,
            character,
            db,
        })
    }
}

impl CharacterSession {
    fn build(
        host: &Arc<HostHardwareContext>,
        char_id: Option<&str>,
        session_epoch: u64,
        ui_projection_tx: &watch::Sender<Arc<UiProjection>>,
    ) -> Result<Arc<Self>> {
        let prepared = PreparedCharacterTarget::load(host, char_id)?;
        Ok(Self::build_from_prepared(
            host,
            prepared,
            session_epoch,
            ui_projection_tx,
        ))
    }

    fn build_from_prepared(
        host: &Arc<HostHardwareContext>,
        prepared: PreparedCharacterTarget,
        session_epoch: u64,
        ui_projection_tx: &watch::Sender<Arc<UiProjection>>,
    ) -> Arc<Self> {
        let PreparedCharacterTarget {
            wife_cfg,
            initial_ui_lang,
            character,
            db,
        } = prepared;
        wife_i18n::global().set_his_lang(initial_ui_lang);

        let cancelled = Arc::new(AtomicBool::new(false));
        let projection_dirty = Arc::new(Notify::new());

        // Single-source PolicyAuthority updated atomically from config + character DB overrides,
        // paired with PreferenceSettingsWorker so startup Pending rows and live edits both translate
        // through the native JSON-Schema FSM immediately.
        host.policy.update_from_config(&wife_cfg);
        host.policy.reload_overrides_from_store(db.as_ref());
        let on_pref_updated: SettingsUpdatedCallback = {
            let bus_cb = host.output_bus.clone();
            let db_cb = Arc::clone(&db);
            let dirty_cb = Arc::clone(&projection_dirty);
            let char_id_cb = character.id.clone();
            Arc::new(move || {
                dirty_cb.notify_one();
                let any_failed = db_cb
                    .active_preferences()
                    .iter()
                    .any(|r| r.settings_state == SettingsState::Failed);
                bus_cb.post(OutputEvent::Notify {
                    notice: "requirement_resolved".into(),
                    payload: json!({
                        "kind": "requirement_resolved",
                        "character_id": char_id_cb,
                        "ok": !any_failed,
                    }),
                });
            })
        };
        let pref_settings_worker = Arc::new(PreferenceSettingsWorker::new(
            Arc::clone(&db),
            Arc::clone(&host.policy),
            Arc::clone(&host.brain_client),
            Arc::clone(&cancelled),
            Some(on_pref_updated),
        ));
        let (pref_settings_notify, pref_settings_task) =
            pref_settings_worker.spawn(&host.rt_handle);
        {
            let policy_cb = Arc::clone(&host.policy);
            let db_cb = Arc::clone(&db);
            let notify_cb = Arc::clone(&pref_settings_notify);
            let reload: wife_mind::db::ChangedCallback = Arc::new(move || {
                policy_cb.reload_overrides_from_store(db_cb.as_ref());
                notify_cb.notify_one();
            });
            db.set_requirement_changed(Some(reload));
        }
        let eff_policy = host.policy.snapshot();

        let world = Arc::new(LiveWorld::new());
        for (key, status) in &host.speech_engine_health {
            world.set_health(key, status.clone());
        }
        world.set_health("engine.brain", CapabilityHealth::Active);
        world.set_health(
            "engine.embedding",
            if host.embed_cache.is_some() {
                CapabilityHealth::Active
            } else {
                CapabilityHealth::unavailable("embedding model unavailable")
            },
        );
        world.set_health(
            "engine.tts",
            if !host.enable_tts {
                CapabilityHealth::DisabledByUser
            } else if host.tts_manager.client.is_ready_sync() {
                CapabilityHealth::Active
            } else {
                CapabilityHealth::unavailable("Zonos3 TTS unavailable")
            },
        );
        world.set_health(
            "engine.ocr",
            if host.ocr_engine.is_ready() {
                CapabilityHealth::Active
            } else {
                CapabilityHealth::unavailable("OCR models missing")
            },
        );
        world.set_health(
            "engine.siglip2",
            if host.siglip2.is_some() {
                CapabilityHealth::Active
            } else {
                CapabilityHealth::unavailable("SigLIP2 manifest not discovered")
            },
        );
        world.set_source_enabled(FrameSource::Camera, eff_policy.preferences.camera_enabled);
        world.set_source_enabled(FrameSource::Screen, eff_policy.preferences.sees_screen);

        let tz = FixedOffset::east_opt(chrono::Local::now().offset().local_minus_utc())
            .unwrap_or_else(|| FixedOffset::east_opt(0).unwrap());
        host.her_own_feelings.store(
            wife_cfg.get_bool("her_own_feelings", true),
            Ordering::Release,
        );
        let init_leanings = wife_mind::emotions::leaning(&character.profile["runtime_persona"]);
        let her_own_feelings_flag = Arc::clone(&host.her_own_feelings);
        let emotions = Arc::new(Emotions::new(
            Arc::clone(&db),
            Arc::new(move || her_own_feelings_flag.load(Ordering::Acquire)),
            Arc::new(move || init_leanings.clone()),
        ));
        let embed_for_mem = host
            .embed_cache
            .as_ref()
            .map(|c| Arc::clone(c) as Arc<dyn wife_mind::memory::EmbedClient>);
        let memory = Arc::new(Memory::new(Arc::clone(&db), embed_for_mem, true));
        let threads = Arc::new(Threads::new(Arc::clone(&db), tz.local_minus_utc()));
        let mind = Arc::new(Mind {
            character: character.clone(),
            db: Arc::clone(&db),
            policy: Arc::clone(&host.policy),
            memory,
            emotions,
            threads,
            tz,
        });

        // VoiceOutPipeline (bound to PolicyAuthority + per-character voice_dir & ref_audio).
        let tts_client: Option<TTSClient> = if host.tts_manager.client.is_ready_sync() {
            Some(host.tts_manager.client.clone())
        } else {
            None
        };
        let active_voice_dir = resolve_active_voice_dir(&character.voice_dir, &character.id);
        let ref_audio_path = resolve_ref_audio_in_dir(&active_voice_dir);
        let speak_enabled = Arc::new(AtomicBool::new(host.enable_tts));
        let sleep_ambience = Arc::new(SleepAmbience::new(host.enable_tts));
        let voice_out = Arc::new(
            VoiceOutPipeline::from_config(VoiceOutConfig {
                output_bus: host.output_bus.clone(),
                tts: tts_client,
                sink: Arc::clone(&host.configured_voice_sink) as Arc<dyn AudioSink>,
                ref_audio_path,
                voice_dir: active_voice_dir.to_string_lossy().to_string(),
                project_root: Some(host.home.root().to_path_buf()),
                head_pose: Some(Arc::clone(&host.shared_head_pose)),
                emit_bus_replies: false,
                sleep_ambience: Some(Arc::clone(&sleep_ambience)),
                speak_enabled,
                rt_handle: host.rt_handle.clone(),
            })
            .with_policy_authority(Arc::clone(&host.policy)),
        );
        let sleep_runner = Arc::new(SleepAmbienceRunner::new(
            Arc::clone(&sleep_ambience),
            Arc::clone(&host.configured_sleep_sink) as Arc<dyn AudioSink>,
        ));

        let tts_speaking = Arc::new(AtomicBool::new(false));
        let tts_speaking_sub = Arc::clone(&tts_speaking);
        let ai_speaking_sub = host.output_bus.subscribe_kinds(
            &[OutputEventKind::AiSpeaking],
            Arc::new(move |ev| {
                if let OutputEvent::AiSpeaking { speaking, .. } = ev {
                    tts_speaking_sub.store(*speaking, Ordering::Release);
                }
            }),
        );
        host.output_bus
            .register_sink(Arc::clone(&voice_out) as Arc<dyn OutputSink>);

        // Domain 1 + Domain 6: Tool drivers wired directly to PolicyAuthority + unified ToolRegistry.
        let input_backend: Box<dyn InputBackend> = if host.is_test_injected_brain {
            Box::new(MockInputBackend::default())
        } else {
            Box::new(Win32InputBackend)
        };
        let pc_control = Arc::new(PcController::with_policy_authority(
            input_backend,
            Arc::clone(&host.policy),
        ));
        let her_pc_dir = character.state_dir.join("her_pc");
        let her_pc = Arc::new(HerPc::new(
            her_pc_dir.clone(),
            Arc::clone(&host.policy),
        ));
        let her_sandbox = Arc::new(
            HerSandbox::new(
                host.home.data_dir().join("her_sandbox"),
                host.home.root().to_path_buf(),
                Arc::clone(&host.policy),
            )
            .with_memory_mb(configured_sandbox_memory_mb(&wife_cfg)),
        );
        let her_world = HerWorldConfig::from_wife_config(&wife_cfg)
            .map(|wcfg| Arc::new(HerWorld::new(wcfg, Arc::clone(&host.policy))));
        let chrome_search = Some(Arc::new(ChromeGoogleSearch::new(
            host.home.data_dir().join("chrome_search_profile"),
        )));
        let watcher = Arc::new(PerceptionWatcher::with_policy_authority(
            host.output_bus.clone(),
            Arc::clone(&host.policy),
        ));
        let bus_for_her_pc = host.output_bus.clone();
        let policy_for_her_pc = Arc::clone(&host.policy);
        let session_char_for_her_pc = character.id.clone();
        let show_her_pc: Arc<dyn Fn(&str) -> Result<()> + Send + Sync> =
            Arc::new(move |char_id: &str| {
                let prefs = &policy_for_her_pc.snapshot().preferences;
                if !prefs.her_life_enabled || !prefs.her_pc_enabled {
                    anyhow::bail!("her_pc preview denied by user PreferencePolicy");
                }
                let target = if char_id.trim().is_empty() {
                    session_char_for_her_pc.as_str()
                } else {
                    char_id.trim()
                };
                bus_for_her_pc.post(OutputEvent::Notify {
                    notice: "open_her_pc".into(),
                    payload: json!({
                        "kind": "open_her_pc",
                        "character_id": target,
                    }),
                });
                Ok(())
            });
        let tool_ctx = ToolContext {
            pc_control: Some(Arc::clone(&pc_control)),
            her_pc: Some(Arc::clone(&her_pc)),
            her_sandbox: Some(Arc::clone(&her_sandbox)),
            her_world: her_world.clone(),
            chrome_search: chrome_search.clone(),
            bilibili: Some(Arc::new(BilibiliClient::new(
                host.home.data_dir().join("bilibili_cookies.bin"),
                false,
            ))),
            show_her_pc: Some(show_her_pc),
        };
        let watcher_for_game = Arc::clone(&watcher);
        let dispatcher = Arc::new(
            ToolDispatcher::new(tool_ctx)
                .with_rt_handle(host.rt_handle.clone())
                .with_user_location(Arc::clone(&host.user_location))
                .with_addon_delegate(Arc::clone(&host.addon) as Arc<dyn AddonToolDelegate>)
                .with_game_target_provider(Arc::new(move || {
                    watcher_for_game.game_target(unix_now())
                })),
        );
        host.output_bus
            .register_sink(Arc::clone(&dispatcher) as Arc<dyn OutputSink>);
        let tool_registry = Arc::new(ToolRegistry::new(dispatcher, Arc::clone(&host.policy)));

        // Domain 2: Single AffectiveKernel + Single ProactiveArbiter + SubconsciousAttention.
        let affective = Arc::new(AffectiveKernel::with_steering(
            Arc::clone(&world),
            Arc::clone(&host.brain_client),
            host.control_vectors.clone(),
            host.total_l1_cap,
        ));
        affective.sync_from_mind(
            &mind,
            eff_policy.preferences.relationship_stage_override,
            unix_now(),
        );
        let proactive_arbiter = Arc::new(ProactiveArbiter::new(
            Arc::clone(&host.policy),
            Arc::clone(&world),
            60.0,
        ));
        let multimodal_emb: Option<Arc<dyn MultimodalEmbedder>> = host
            .embed_cache
            .as_ref()
            .map(|c| Arc::clone(c) as Arc<dyn MultimodalEmbedder>);
        let intuition = host.embed_cache.as_ref().map(|c| {
            Arc::new(SensoryIntuition::new(
                Some(Arc::clone(c) as Arc<dyn wife_mind::intuition::IntuitionEmbedder>),
                None,
            ))
        });
        let subconscious = Arc::new(SubconsciousAttention::new(
            Arc::clone(&world),
            Arc::clone(&affective),
            multimodal_emb,
            intuition,
        ));

        // Build ClingingBreathPlayer cleanly via late-bound context slot so ContinuousMind receives
        // it in ONE single pass (ZERO post-init `.attach_clinging_breath()` patch!).
        let breath_ctx_provider: Arc<RwLock<Option<Arc<dyn Fn() -> ClingingBreathContext + Send + Sync>>>> =
            Arc::new(RwLock::new(None));
        let breath_ctx_read = Arc::clone(&breath_ctx_provider);
        let foley_pool = resolve_foley_dir(Some(host.home.root()))
            .map(FoleyAssetPool::from_root)
            .unwrap_or_else(FoleyAssetPool::empty);
        let clinging_breath = Arc::new(ClingingBreathPlayer::new(ClingingBreathConfig {
            sink: Arc::clone(&host.breath_local_sink),
            assets: foley_pool,
            state_provider: Arc::new(move || {
                breath_ctx_read
                    .read()
                    .as_ref()
                    .map(|f| f())
                    .unwrap_or_default()
            }),
            sidechain: Some(voice_out.voice_sidechain()),
            room_tone_enabled: host.enable_tts,
        }));

        // Domain 5: Immutable Single-Pass ContinuousMind construction (ZERO post-init patches!).
        let coordinator = Arc::new(ContinuousMind::new(ContinuousMindConfig {
            mind: Arc::clone(&mind),
            brain: Arc::clone(&host.brain_client),
            world: Arc::clone(&world),
            policy: Arc::clone(&host.policy),
            affective: Arc::clone(&affective),
            proactive_arbiter: Arc::clone(&proactive_arbiter),
            subconscious: Arc::clone(&subconscious),
            output_bus: host.output_bus.clone(),
            voice_out: Arc::clone(&voice_out),
            tool_registry: Arc::clone(&tool_registry),
            rt_handle: host.rt_handle.clone(),
            extras: ContinuousMindExtras {
                cvec_table: host.control_vectors.clone(),
                total_l1_cap: host.total_l1_cap,
                sleep_runner: Some(Arc::clone(&sleep_runner)),
                clinging_breath: Some(Arc::clone(&clinging_breath)),
                livekit_turn: host.speech_engines.livekit_turn.clone(),
                user_height_cm: Some(wife_cfg.user_height_cm()),
                doll_height_cm: Some(wife_cfg.doll_height_cm(Some(&character.profile))),
                his_lang: initial_ui_lang,
                sync_post_turn: false,
            },
        }));
        {
            let coord_weak = Arc::downgrade(&coordinator);
            *breath_ctx_provider.write() = Some(Arc::new(move || {
                coord_weak
                    .upgrade()
                    .map(|c| c.clinging_breath_context())
                    .unwrap_or_default()
            }));
        }
        if host.enable_tts {
            clinging_breath.start();
        }

        // Plug-and-play Senses wired cleanly to single-source PolicyAuthority & per-character state_dir.
        let voice_in_gate = Arc::new(RwLock::new(VoiceInputGate::from_policy(
            &eff_policy.preferences,
        )));
        let vision_gate = crate::senses::screen::OnDemandVisionGate::with_policy_authority(
            Arc::clone(&host.policy),
            ServicesSpec::global().screen.glance_cooldown_secs as f32,
        );
        let vision_pipe = Arc::new(Mutex::new(VisionPipeline::new(
            Arc::new(Win32GdiCapturer),
            vision_gate,
            Some(Arc::clone(&host.ocr_engine) as Arc<dyn OcrReader>),
            host.siglip2.clone(),
        )));

        let screen_sense = Arc::new(ScreenSense::with_config(
            Arc::clone(&world),
            vision_pipe,
            host.image_semantic.clone(),
            ScreenSenseConfig {
                policy: Some(Arc::clone(&host.policy)),
                poll_interval: Duration::from_secs(2),
                is_busy: Some(coordinator.busy_flag()),
                foreground_provider: None,
                condenser: host.text_condenser.clone(),
            },
        ));
        let camera_sense = Arc::new(CameraSense::with_config(
            Arc::clone(&world),
            host.image_semantic.clone(),
            CameraSenseConfig {
                policy: Some(Arc::clone(&host.policy)),
                frame_source: None,
                poll_interval: Duration::from_secs(3),
                is_busy: Some(coordinator.busy_flag()),
                third_person_detector: None,
            },
        ));

        // Pure CED-Mini ambient sense (gemma4-e4b-audio archived cleanly to WifeArchive).
        let master_templates = load_master_voiceprint_templates(&host.asr_paths.speaker_dir);
        let ambient_sense = Arc::new(
            AmbientSense::with_config(
                Arc::clone(&world),
                host.speech_engines.ced.clone(),
                AmbientSenseConfig {
                    breathing_enabled: true,
                    master_templates,
                    diarization: DiarizationConfig::default(),
                },
            )
            .with_policy(Arc::clone(&host.policy)),
        );
        let ambient_tx = ambient_sense.frame_sender();
        let ambient_for_vp = Arc::clone(&ambient_sense);
        let speaker_dir_for_vp = host.asr_paths.speaker_dir.clone();
        let voiceprint_enrolled_sub = host.output_bus.subscribe_kinds(
            &[OutputEventKind::Notify],
            Arc::new(move |ev| {
                if let OutputEvent::Notify { notice, payload } = ev {
                    let kind = payload
                        .get("kind")
                        .and_then(Value::as_str)
                        .unwrap_or(notice.as_str());
                    if kind == "voiceprint_enrolled" {
                        let templates = load_master_voiceprint_templates(&speaker_dir_for_vp);
                        ambient_for_vp.set_master_templates(templates);
                    }
                }
            }),
        );

        let enrollment_handle = Arc::new(VoiceprintEnrollmentHandle::new(
            host.asr_paths.speaker_dir.clone(),
        ));
        if let Some(ref q3) = host.speech_engines.qwen3_asr {
            let hotwords = format_character_hotwords(&character);
            if !hotwords.is_empty() {
                q3.set_hotwords(hotwords);
            }
        }
        let mic_vad = host
            .speech_models
            .vad_instance(&host.asr_paths)
            .ok()
            .map(|v| Arc::new(Mutex::new(v)) as Arc<Mutex<dyn VadEngine>>);
        let pc_vad = host
            .speech_models
            .vad_instance(&host.asr_paths)
            .ok()
            .map(|v| Arc::new(Mutex::new(v)) as Arc<Mutex<dyn VadEngine>>);

        // Wire Addon v2 ListenLease directly into MicVoiceSense (host_mic_blocked + publish_voice_final).
        let addon_for_lease = Arc::clone(&host.addon);
        let host_mic_blocked: Arc<dyn Fn() -> bool + Send + Sync> =
            Arc::new(move || addon_for_lease.listen().host_mic_blocked());
        let addon_for_final = Arc::clone(&host.addon);
        let on_voice_final: Arc<dyn Fn(&str, &str) + Send + Sync> = Arc::new(move |text, session| {
            let _ = addon_for_final.publish_voice_final(text, session);
        });

        // Per-character calibrator paths inside `character.state_dir` + configured input device.
        let initial_input_device = {
            let raw = wife_cfg.get_str("audio_input_device");
            let trimmed = raw.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        };
        let subconscious_audio = Arc::clone(&subconscious);
        let mic_voice = Arc::new(
            MicVoiceSense::with_config(
                Arc::clone(&world),
                MicVoiceEngines {
                    vad: mic_vad,
                    endpoint: host
                        .speech_engines
                        .turn_sense
                        .clone()
                        .map(TurnEndpointBackend::TurnSense),
                    semantic_turn: host
                        .speech_engines
                        .livekit_turn
                        .clone()
                        .map(|lk| lk as Arc<dyn SemanticTurnEngine>),
                    asr: host
                        .speech_engines
                        .sensevoice
                        .clone()
                        .map(AsrBackend::SenseVoice),
                    speaker: host
                        .speech_engines
                        .campplus
                        .clone()
                        .map(SpeakerBackend::CamPlusPlus),
                    ser: host.speech_engines.ser.clone(),
                    high_accuracy_asr: host
                        .speech_engines
                        .qwen3_asr
                        .clone()
                        .map(|q| q as Arc<dyn HighAccuracyAsrEngine>),
                },
                MicVoiceConfig {
                    paths: MicVoicePaths::from_dirs(
                        &character.state_dir,
                        host.asr_paths.speaker_dir.clone(),
                        host.asr_paths.phone_speaker_dir.clone(),
                        initial_input_device,
                    ),
                    tuning: MicVoiceTuning::default(),
                    gates: MicVoiceGates {
                        voice_in_gate: Some(Arc::clone(&voice_in_gate)),
                        policy: Some(Arc::clone(&host.policy)),
                        tts_speaking: Some(Arc::clone(&tts_speaking)),
                        enrollment: Some(Arc::clone(&enrollment_handle)),
                        host_mic_blocked: Some(host_mic_blocked),
                        on_voice_final: Some(on_voice_final),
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
                            if !samples_16k.is_empty() {
                                let pcm_bytes: Vec<u8> = samples_16k
                                    .iter()
                                    .flat_map(|&s| {
                                        ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                                            .to_le_bytes()
                                    })
                                    .collect();
                                let wav = encode_wav_pcm16(&pcm_bytes, 16_000, 1);
                                let _ = subconscious_audio.absorb_audio_bytes(
                                    &wav,
                                    AudioIntuitionMode::Background,
                                    at,
                                );
                            }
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
            .with_tts_duck_counter(voice_out.backchannel_duck_counter()),
        );

        let pc_audio = Arc::new(PcAudioSense::with_config(
            Arc::clone(&world),
            host.text_condenser.clone(),
            host.speech_engines
                .ced
                .clone()
                .map(|c| c as Arc<dyn crate::models::traits::AudioTagger>),
            PcAudioConfig {
                asr: host
                    .speech_engines
                    .sensevoice
                    .clone()
                    .map(|sv| sv as Arc<dyn AsrEngine>),
                vad: pc_vad,
                policy: Some(Arc::clone(&host.policy)),
                voice_in_gate: Some(Arc::clone(&voice_in_gate)),
                segmentation: LoopbackSegmentConfig::default(),
                source_factory: None,
            },
        ));
        let desktop_os = Arc::new(DesktopOsSense::new(Arc::clone(&world), watcher));
        desktop_os.wire_native_process_classifier(
            host.home.data_dir().join("process_classifier_cache.json"),
            Arc::clone(&host.brain_client),
        );
        let mobile_sense = Arc::new(MobileSense::new(
            Arc::clone(&world),
            Some(Arc::clone(&host.shared_head_pose)),
        ));
        let game_world = Arc::new(GameWorldSense::with_condenser(
            Arc::clone(&world),
            host.text_condenser.clone(),
        ));

        let senses = Arc::new(SenseRegistry::new(Arc::clone(&world)));
        senses.plug(Arc::clone(&screen_sense) as Arc<dyn crate::senses::SenseSocket>);
        senses.plug(Arc::clone(&camera_sense) as Arc<dyn crate::senses::SenseSocket>);
        senses.plug(Arc::clone(&mic_voice) as Arc<dyn crate::senses::SenseSocket>);
        senses.plug(Arc::clone(&pc_audio) as Arc<dyn crate::senses::SenseSocket>);
        senses.plug(Arc::clone(&ambient_sense) as Arc<dyn crate::senses::SenseSocket>);
        senses.plug(Arc::clone(&desktop_os) as Arc<dyn crate::senses::SenseSocket>);
        senses.plug(Arc::clone(&mobile_sense) as Arc<dyn crate::senses::SenseSocket>);
        senses.plug(Arc::clone(&game_world) as Arc<dyn crate::senses::SenseSocket>);

        // Bind session inbound sink directly into BOTH AddonApiServer AND DirectMobileHostSink (ZERO WS hop!).
        let inbound_sink: Arc<dyn InboundSenseSink> = Arc::new(BootstrapInboundSink {
            world: Arc::clone(&world),
            mind: Arc::clone(&coordinator),
            voice_out: Arc::clone(&voice_out),
            image_semantic: host.image_semantic.clone(),
            policy: Arc::clone(&host.policy),
            rt_handle: host.rt_handle.clone(),
            camera: Arc::clone(&camera_sense),
            mic_voice: Arc::clone(&mic_voice),
            game_world: Arc::clone(&game_world),
            desktop_os: Arc::clone(&desktop_os),
            avatar_cache: Mutex::new(AvatarCache::default()),
        });
        host.addon.set_inbound_sink(Some(Arc::clone(&inbound_sink)));
        host.mobile_direct_sink.bind_session(
            Some(inbound_sink),
            Some(Arc::clone(&mobile_sense)),
            Some(Arc::clone(&host.policy)),
        );

        // Push versioned HostStateSnapshot to paired mobile peers immediately.
        let (avatar_id, avatar_jpeg_b64) = AvatarCache::default()
            .load(&character.state_dir)
            .map(|(id, jpeg)| (id, Some(jpeg)))
            .unwrap_or_else(|| (String::new(), None));
        let snapshot_meta = HostSnapshotMeta {
            name: character.name.clone(),
            character: character.id.clone(),
            session_epoch,
            awake: true,
            away: false,
            avatar_id: avatar_id.clone(),
            avatar_jpeg_b64,
            sleep_supported: host.enable_tts,
            her_lang: character.her_lang().code().to_string(),
            ui_lang: initial_ui_lang.code().to_string(),
        };
        host.mobile_relay_sink.set_character_id(character.id.clone());
        host.mobile_direct_sink.push_host_state(snapshot_meta);

        // Start all senses + derive initial hardware-backed slot capabilities immediately
        // (keeps unconnected CameraScene / Hr powered Off with honest anti-hallucination notices).
        let _ = senses.start_all();
        let initial_caps = coordinator.derive_live_capabilities(&eff_policy.preferences, unix_now());
        world.apply_capabilities(&initial_caps);
        let subconscious_pump = SubconsciousPump::start(
            Arc::clone(&world),
            Arc::clone(&subconscious),
            Arc::clone(&coordinator),
            &host.rt_handle,
        );
        let thinking = Arc::new(ThinkingScheduler::start(Arc::clone(&coordinator), true));
        let offline_memory = Arc::new(OfflineMemoryScheduler::start(Arc::clone(&coordinator)));

        let audio_input = Arc::new(VoiceInputController::new(
            mic_voice.enrollment_handle(),
            Arc::clone(&mic_voice),
        ));

        // Periodic mobile heartbeat TTL expiry task (cancelled cleanly on CharacterSession::stop).
        let cancel_mobile_exp = Arc::clone(&cancelled);
        let mobile_sink_exp = Arc::clone(&host.mobile_direct_sink);
        let mobile_expiry_task = host.rt_handle.spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(30));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            ticker.tick().await;
            while !cancel_mobile_exp.load(Ordering::Acquire) {
                ticker.tick().await;
                if cancel_mobile_exp.load(Ordering::Acquire) {
                    break;
                }
                let _ = mobile_sink_exp.expire_stale_slots(unix_now());
            }
        });

        // Domain 1: Active Revocation Subscriber Task listening to `policy.subscribe()` & `projection_dirty`.
        let mut policy_rx = host.policy.subscribe();
        let cancel_rev = Arc::clone(&cancelled);
        let dirty_rev = Arc::clone(&projection_dirty);
        let pc_rev = Arc::clone(&pc_control);
        let her_pc_rev = Arc::clone(&her_pc);
        let sandbox_rev = Arc::clone(&her_sandbox);
        let her_world_rev = her_world.clone();
        let desktop_os_rev = Arc::clone(&desktop_os);
        let screen_rev = Arc::clone(&screen_sense);
        let camera_rev = Arc::clone(&camera_sense);
        let ambient_rev = Arc::clone(&ambient_sense);
        let pc_audio_rev = Arc::clone(&pc_audio);
        let mobile_sense_rev = Arc::clone(&mobile_sense);
        let voice_gate_rev = Arc::clone(&voice_in_gate);
        let mic_voice_rev = Arc::clone(&mic_voice);
        let voice_out_rev = Arc::clone(&voice_out);
        let audio_input_rev = Arc::clone(&audio_input);
        let addon_rev = Arc::clone(&host.addon);
        let mobile_rev = Arc::clone(&host.mobile_direct_sink);
        let world_rev = Arc::clone(&world);
        let coord_rev = Arc::clone(&coordinator);
        let proj_tx = ui_projection_tx.clone();
        let char_id_rev = character.id.clone();
        let char_name_rev = character.name.clone();
        let avatar_id_rev = avatar_id.clone();
        let her_lang_rev = character.her_lang();
        let policy_revocation_task = host.rt_handle.spawn(async move {
            while !cancel_rev.load(Ordering::Acquire) {
                let policy_changed = tokio::select! {
                    res = policy_rx.changed() => {
                        if res.is_err() {
                            break;
                        }
                        true
                    }
                    _ = dirty_rev.notified() => false,
                };
                if cancel_rev.load(Ordering::Acquire) {
                    break;
                }
                let eff = Arc::clone(&*policy_rx.borrow_and_update());
                if policy_changed {
                    // Immediate non-blocking in-memory & sense revocations across EVERY component.
                    world_rev
                        .set_source_enabled(FrameSource::Camera, eff.preferences.camera_enabled);
                    world_rev
                        .set_source_enabled(FrameSource::Screen, eff.preferences.sees_screen);
                    pc_rev.on_policy_update(&eff);
                    desktop_os_rev.on_policy_update(&eff);
                    screen_rev.on_policy_update(&eff);
                    camera_rev.on_policy_update(&eff);
                    ambient_rev.on_policy_update(&eff);
                    pc_audio_rev.on_policy_update(&eff);
                    mobile_sense_rev.on_policy_update(&eff);
                    voice_gate_rev.write().sync_policy(&eff.preferences);
                    if !eff.preferences.mic_enabled {
                        mic_voice_rev.clear_all_mobile_uplink_peers();
                    }
                    voice_out_rev.sync_policy(&eff.preferences);
                    addon_rev.on_policy_update(&eff);
                    mobile_rev.notify_policy_changed();

                    // Offload potentially blocking process/sandbox/world teardowns off Tokio async workers.
                    let her_pc_b = Arc::clone(&her_pc_rev);
                    let sandbox_b = Arc::clone(&sandbox_rev);
                    let her_world_b = her_world_rev.clone();
                    let addon_proc_b = Arc::clone(&addon_rev);
                    let eff_b = Arc::clone(&eff);
                    let _ = tokio::task::spawn_blocking(move || {
                        addon_proc_b.stop_disabled_processes(&eff_b);
                        her_pc_b.on_policy_update(&eff_b);
                        sandbox_b.on_policy_update(&eff_b);
                        if let Some(ref hw) = her_world_b {
                            hw.on_policy_update(&eff_b);
                        }
                    })
                    .await;
                }

                // Offload SQLite capability derivation and UiProjection queries off Tokio async workers.
                let coord_b = Arc::clone(&coord_rev);
                let world_b = Arc::clone(&world_rev);
                let addon_b = Arc::clone(&addon_rev);
                let voice_out_b = Arc::clone(&voice_out_rev);
                let audio_input_b = Arc::clone(&audio_input_rev);
                let eff_b = Arc::clone(&eff);
                let char_id_b = char_id_rev.clone();
                let char_name_b = char_name_rev.clone();
                let avatar_id_b = avatar_id_rev.clone();
                let proj_res = tokio::task::spawn_blocking(move || {
                    let now_rev = unix_now();
                    if policy_changed {
                        let live_caps =
                            coord_b.derive_live_capabilities(&eff_b.preferences, now_rev);
                        world_b.apply_capabilities(&live_caps);
                    }
                    let mut gates = BTreeMap::new();
                    for (k, v) in eff_b.to_sensory_gates_map() {
                        gates.insert(k, v);
                    }
                    let mut cap_health = BTreeMap::new();
                    for (k, v) in world_b.health_snapshot() {
                        cap_health.insert(k, to_bus_health(&v));
                    }
                    let active_rev = coord_b.active_mind();
                    let (hide_desktop_captions, hide_desktop_transcripts) =
                        addon_b.desktop_presentation_flags();
                    let pending_review_preferences = active_rev
                        .db
                        .active_preferences()
                        .iter()
                        .filter(|row| row.settings_state == SettingsState::Review)
                        .count();
                    Arc::new(UiProjection {
                        revision: eff_b.version,
                        host: CoreHostSnapshot {
                            session_epoch,
                            policy_version: eff_b.version,
                            her_lang: her_lang_rev,
                            ui_lang: eff_b.hardware.ui_language,
                            awake: true,
                            sensory_gates: gates,
                        },
                        character_id: char_id_b,
                        character_name: char_name_b,
                        avatar_id: avatar_id_b,
                        expression: ExpressionSnapshot::from_mind(Some(&active_rev)).mood,
                        tts_ready: voice_out_b.tts.is_some(),
                        llm_ready: true,
                        listening: eff_b.preferences.mic_enabled,
                        speaking: voice_out_b.is_speaking(),
                        enrolling: audio_input_b.enrollment().has_pending(),
                        hide_desktop_captions,
                        hide_desktop_transcripts,
                        active_turn_id: coord_b.active_turn_id(),
                        vram_mode: if coord_b.context_tier()
                            == wife_mind::context_epoch::ContextTier::Game32K
                        {
                            "game".into()
                        } else {
                            "daily".into()
                        },
                        recent_memories_count: active_rev.db.list_active_memories(now_rev, 100).len(),
                        open_threads_count: active_rev.threads.open_threads_at(32, None).len(),
                        pending_review_preferences,
                        capabilities_health: cap_health,
                    })
                })
                .await;
                if let Ok(proj) = proj_res {
                    let _ = proj_tx.send(proj);
                }
            }
        });

        let session = Arc::new(Self {
            session_epoch,
            character,
            db,
            world,
            policy: Arc::clone(&host.policy),
            affective,
            proactive_arbiter,
            subconscious,
            coordinator,
            voice_out,
            tool_registry,
            her_pc_dir,
            her_pc,
            pc_control,
            her_sandbox,
            her_world,
            chrome_search,
            voice_in_gate,
            audio_input,
            mic_voice,
            pc_audio,
            ambient_sense,
            screen_sense,
            camera_sense,
            desktop_os,
            mobile_sense,
            game_world,
            senses,
            sleep_ambience,
            sleep_runner,
            clinging_breath,
            thinking,
            offline_memory,
            subconscious_pump,
            pref_settings_notify,
            pref_settings_task: Mutex::new(Some(pref_settings_task)),
            policy_revocation_task: Mutex::new(Some(policy_revocation_task)),
            mobile_expiry_task: Mutex::new(Some(mobile_expiry_task)),
            addon: Arc::clone(&host.addon),
            mobile_relay_sink: Arc::clone(&host.mobile_relay_sink),
            output_bus: host.output_bus.clone(),
            ai_speaking_sub,
            voiceprint_enrolled_sub,
            cancelled,
            stopped: AtomicBool::new(false),
        });
        session
            .coordinator
            .apply_context_tier(host.low_vram.load(Ordering::Acquire));
        session.coordinator.spawn_card_compile_if_needed();
        session
    }

    pub fn build_ui_projection(&self) -> Arc<UiProjection> {
        let eff = self.policy.snapshot();
        let mut gates = BTreeMap::new();
        for (k, v) in eff.to_sensory_gates_map() {
            gates.insert(k, v);
        }
        let mut cap_health = BTreeMap::new();
        for (k, v) in self.world.health_snapshot() {
            cap_health.insert(k, to_bus_health(&v));
        }
        let avatar_id = AvatarCache::default()
            .load(&self.character.state_dir)
            .map(|(id, _)| id)
            .unwrap_or_default();
        let active = self.coordinator.active_mind();
        let now = unix_now();
        let (hide_desktop_captions, hide_desktop_transcripts) =
            self.addon.desktop_presentation_flags();
        let pending_review_preferences = active
            .db
            .active_preferences()
            .iter()
            .filter(|row| row.settings_state == SettingsState::Review)
            .count();
        Arc::new(UiProjection {
            revision: eff.version,
            host: CoreHostSnapshot {
                session_epoch: self.session_epoch,
                policy_version: eff.version,
                her_lang: self.character.her_lang(),
                ui_lang: eff.hardware.ui_language,
                awake: !self.stopped.load(Ordering::Acquire),
                sensory_gates: gates,
            },
            character_id: self.character.id.clone(),
            character_name: self.character.name.clone(),
            avatar_id,
            expression: ExpressionSnapshot::from_mind(Some(&active)).mood,
            tts_ready: self.voice_out.tts.is_some(),
            llm_ready: true,
            listening: eff.preferences.mic_enabled,
            speaking: self.voice_out.is_speaking(),
            enrolling: self.audio_input.enrollment().has_pending(),
            hide_desktop_captions,
            hide_desktop_transcripts,
            active_turn_id: self.coordinator.active_turn_id(),
            vram_mode: if self.coordinator.context_tier()
                == wife_mind::context_epoch::ContextTier::Game32K
            {
                "game".into()
            } else {
                "daily".into()
            },
            recent_memories_count: active.db.list_active_memories(now, 100).len(),
            open_threads_count: active.threads.open_threads_at(32, None).len(),
            pending_review_preferences,
            capabilities_health: cap_health,
        })
    }

    pub fn stop(&self) {
        if self.stopped.swap(true, Ordering::SeqCst) {
            return;
        }
        // Detach DB requirement callback FIRST so a late write on old_db can NEVER mutate
        // the newly active character's PolicyAuthority after switch_character or stop.
        self.db.set_requirement_changed(None);
        self.cancelled.store(true, Ordering::Release);
        self.pref_settings_notify.notify_one();
        if let Some(h) = self.pref_settings_task.lock().take() {
            h.abort();
        }
        if let Some(h) = self.policy_revocation_task.lock().take() {
            h.abort();
        }
        if let Some(h) = self.mobile_expiry_task.lock().take() {
            h.abort();
        }
        let _ = self.coordinator.interrupt_active_turn(None);
        self.coordinator.close_continuous_ticker();
        self.voice_out.stop();
        self.output_bus.abort_turn(0, "session_stop");
        self.subconscious_pump.stop();
        self.thinking.stop();
        self.offline_memory.stop();
        self.senses.stop_all();
        self.sleep_runner.stop();
        self.sleep_ambience.close();
        self.clinging_breath.stop();
        self.pc_control.safe_release();
        self.her_pc.stop();
        if let Some(ref cs) = self.chrome_search {
            cs.close();
        }
        if let Some(ref hw) = self.her_world {
            let _ = hw.stop(2);
        }
        let _ = self.her_sandbox.stop();
        self.mobile_relay_sink.set_character_id(String::new());
        self.output_bus.unsubscribe(self.ai_speaking_sub);
        self.output_bus.unsubscribe(self.voiceprint_enrolled_sub);
        self.output_bus.unregister_sink(OutputId::Voice, "session_stop");
        self.output_bus.unregister_sink(OutputId::Tools, "session_stop");
    }
}

impl Drop for CharacterSession {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Top-level portable runtime organized strictly into two immutable lifetime scopes:
/// 1. `HostHardwareContext` (process lifetime)
/// 2. `CharacterSession` (per-character immutable lifetime; replaced atomically on switch)
pub struct WifeRuntime {
    pub host: Arc<HostHardwareContext>,
    session: RwLock<Arc<CharacterSession>>,
    session_epoch_seq: AtomicU64,
    ui_projection_tx: watch::Sender<Arc<UiProjection>>,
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
        let output_bus = cfg.output_bus.clone().unwrap_or_else(OutputBus::new);

        // Layer 0 Engines (process lifetime).
        let embed_manifest = home
            .root()
            .join(crate::models::embed_gemma2::default_gemma_embedding_manifest_rel());
        let embed_cache: Option<Arc<EmbeddingCache>> = if embed_manifest.is_file() {
            EmbeddingCache::from_gemma_manifest(&embed_manifest, 4, 4096)
                .ok()
                .map(Arc::new)
        } else {
            None
        };

        let vram_setting = VramModeSetting::from_config(&wife_cfg)?;
        let initial_low_vram =
            VramAutoSwitcher::initial_low_vram(vram_setting, sample_vram_and_game());

        let initial_ui_lang = wife_cfg.ui_language();
        wife_i18n::global().set_his_lang(initial_ui_lang);

        let is_test_injected_brain = brain_override.is_some();
        let brain_sel = if let Some(injected) = brain_override {
            BrainSelection {
                client: injected,
                condenser: None,
                image_semantic: None,
                kernel: None,
                control_vectors: Vec::new(),
                total_l1_cap: None,
            }
        } else {
            let manifest_path = match cfg.brain_manifest.clone() {
                Some(p) if p.is_dir() => p.join(catalog::BRAIN_MANIFEST_FILENAME),
                Some(p) => p,
                None => default_manifest_path(&home)?,
            };
            let mut manifest = catalog::read_manifest(&manifest_path)?;
            manifest.game_coexist_mode = Some(initial_low_vram);
            let control_vectors = manifest.control_vectors.clone();
            let total_l1_cap = manifest.total_l1_cap;
            let kernel = native::open(&manifest_path, manifest, wife_i18n::Lang::Ja, initial_low_vram)?;
            BrainSelection {
                client: Arc::clone(&kernel) as Arc<dyn BrainClient>,
                condenser: Some(Arc::clone(&kernel) as Arc<dyn TextCondenser>),
                image_semantic: Some(Arc::clone(&kernel) as Arc<dyn ImageSemantic>),
                kernel: Some(kernel),
                control_vectors,
                total_l1_cap,
            }
        };

        let shared_head_pose = Arc::new(SharedListenerHeadPose::new());
        let tts_mgr = TtsManager::new(TtsManagerConfig::new(home.root().to_path_buf()));
        if cfg.enable_tts {
            let _ = tts_mgr.start();
        }
        let tts_manager = Arc::new(tts_mgr);

        let initial_audio_device = wife_cfg.get_str("audio_output_device").trim().to_string();
        let initial_volume_gain = configured_volume_gain(&wife_cfg);
        let (local_sink, voice_wave_player) =
            build_local_audio_sink(cfg.enable_tts, &initial_audio_device);
        let (sleep_local_sink, _) =
            build_local_audio_sink(cfg.enable_tts, &initial_audio_device);
        let (breath_local_sink, breath_wave_player) =
            build_local_audio_sink(cfg.enable_tts, &initial_audio_device);

        let policy = Arc::new(PolicyAuthority::from_config(
            &wife_cfg,
            CharacterPolicyOverrides::default(),
        ));
        let her_own_feelings = Arc::new(AtomicBool::new(
            wife_cfg.get_bool("her_own_feelings", true),
        ));
        let low_vram_flag = Arc::new(AtomicBool::new(initial_low_vram));

        // Addon Wire Protocol v2 server (`/v2/addon`, process lifetime).
        let addon = Arc::new(
            AddonApiServer::with_policy_authority(cfg.addon_port, String::new(), Arc::clone(&policy))
                .with_output_bus(output_bus.clone()),
        );
        let devices_path = home.root().join("data/mobile/devices.json");
        if devices_path.is_file() {
            let _ = addon.auth().load_paired_devices_file(&devices_path);
        }

        // Direct in-process MobileService + DirectMobileHostSink (ZERO localhost WS hop!).
        let mobile_direct_sink = Arc::new(DirectMobileHostSink::new());
        let mobile_enabled = policy.snapshot().hardware.mobile_enabled;
        let mobile_link_port = if is_test_injected_brain { Some(0) } else { None };
        let mobile_data_dir = home.data_dir().join("mobile");
        let mobile_service = if mobile_enabled {
            match MobileService::start_direct(
                mobile_data_dir,
                mobile_link_port,
                true,
                Arc::clone(&mobile_direct_sink),
                cfg.rt_handle.clone(),
            ) {
                Ok(svc) => Some(svc),
                Err(e) => {
                    tracing::warn!("embedded mobile bridge failed to start: {e:#}");
                    None
                }
            }
        } else {
            None
        };
        let mobile_client = mobile_service.as_ref().map(MobileService::client);
        let direct_mobile_downlink = mobile_client
            .as_ref()
            .map(|c| Arc::new(DirectMobileDownlinkTransport::new(c.handle().clone())));

        let downlink_transport = Arc::new(CompositeDownlinkTransport::new(
            direct_mobile_downlink,
            Some(Arc::clone(&addon) as Arc<dyn DownlinkAudioTransport>),
        ));
        let downlink_dyn: Arc<dyn DownlinkAudioTransport> =
            Arc::clone(&downlink_transport) as Arc<dyn DownlinkAudioTransport>;
        let configured_voice_sink = Arc::new(ConfiguredAudioSink::from_config(ConfiguredSinkConfig {
            inner: local_sink,
            volume_gain: initial_volume_gain,
            relay_downlink: true,
            sleep_track: false,
            transport: Some(Arc::clone(&downlink_dyn)),
        }));
        let configured_sleep_sink = Arc::new(ConfiguredAudioSink::from_config(ConfiguredSinkConfig {
            inner: sleep_local_sink,
            volume_gain: 0.75,
            relay_downlink: true,
            sleep_track: true,
            transport: Some(Arc::clone(&downlink_dyn)),
        }));

        let mobile_relay_sink = Arc::new(MobileRelayOutputSink::with_bridge(
            Some(downlink_dyn),
            mobile_client.as_ref().map(|c| c.handle().clone()),
            String::new(),
        ));
        output_bus.register_sink(Arc::new(DesktopUiSink::new(output_bus.clone())));
        output_bus.register_sink(Arc::new(AddonOutputSink::new(Arc::clone(&addon))));
        output_bus.register_sink(Arc::clone(&mobile_relay_sink) as Arc<dyn wife_core::output_bus::OutputSink>);

        let addon_for_start = Arc::clone(&addon);
        let bound_addon_addr = block_on_safe(&cfg.rt_handle, async move {
            addon_for_start.start().await
        })
        .context("AddonApiServer TCP bind failed")?;
        let actual_port = bound_addon_addr.port();
        let addon_roots = vec![home.root().join("addons"), home.data_dir().join("addons")];
        let registered_addons: Vec<PathBuf> = wife_cfg
            .get_string_list("registered_addons")
            .into_iter()
            .map(|s| {
                let path = wife_core::config::resolve_project_path(s, home.root());
                if path.is_dir() {
                    path.join(ADDON_MANIFEST_NAME)
                } else {
                    path
                }
            })
            .collect();
        let _ = addon.auth().load_tokens_from_dir(home.root(), actual_port);
        for discovered in discover_addons(&addon_roots, &registered_addons).addons {
            let _ = addon
                .auth()
                .provision_to_disk(home.root(), actual_port, &discovered.addon_id);
        }
        let _ = start_background_addons(&addon, &addon_roots, &registered_addons);

        let asr_paths = NativeAsrPaths::from_env_or_base(home.root());
        let speech_models = Arc::new(SpeechModels::default());
        let (speech_engines, speech_engine_health) =
            load_layer0_speech_engines(&speech_models, &asr_paths);
        let ocr_dir = NativeOcrEngine::default_model_dir_in(&home);
        let ocr_engine = Arc::new(NativeOcrEngine::new(&ocr_dir, 2));
        let siglip2 = Siglip2Config::default_discovered_in(&home)
            .map(Siglip2ImageEmbedder::new)
            .map(Arc::new);
        let user_location = Arc::new(UserLocationStore::load_or_new(
            home.data_dir().join("user_location.json"),
        ));

        let host = Arc::new(HostHardwareContext {
            home,
            rt_handle: cfg.rt_handle.clone(),
            output_bus,
            policy: Arc::clone(&policy),
            brain_client: Arc::clone(&brain_sel.client),
            text_condenser: brain_sel.condenser,
            image_semantic: brain_sel.image_semantic,
            brain_kernel: brain_sel.kernel,
            control_vectors: brain_sel.control_vectors,
            total_l1_cap: brain_sel.total_l1_cap,
            embed_cache,
            tts_manager,
            asr_paths,
            speech_models,
            speech_engines,
            speech_engine_health,
            ocr_engine,
            siglip2,
            shared_head_pose,
            configured_voice_sink,
            configured_sleep_sink,
            breath_local_sink,
            current_audio_output_device: RwLock::new(initial_audio_device),
            voice_wave_player: RwLock::new(voice_wave_player),
            breath_wave_player,
            downlink_transport,
            mobile_relay_sink,
            addon,
            bound_addon_addr,
            mobile_direct_sink,
            mobile_service: Mutex::new(mobile_service),
            mobile_client: RwLock::new(mobile_client),
            user_location,
            vram_watcher: Mutex::new(None),
            vram_setting: RwLock::new(vram_setting),
            silence_keeper: Mutex::new(None),
            her_own_feelings,
            low_vram: Arc::clone(&low_vram_flag),
            enable_tts: cfg.enable_tts,
            is_test_injected_brain,
        });

        let (ui_projection_tx, _rx) = watch::channel(Arc::new(UiProjection::default()));
        let session = CharacterSession::build(&host, cfg.character_id.as_deref(), 1, &ui_projection_tx)?;
        let _ = ui_projection_tx.send(session.build_ui_projection());

        let initial_bt_keepalive = wife_cfg.get_bool("bluetooth_always_listen", false);
        let initial_bt_device = wife_cfg.get_str("audio_output_device").to_string();

        let runtime = Arc::new(Self {
            host: Arc::clone(&host),
            session: RwLock::new(Arc::clone(&session)),
            session_epoch_seq: AtomicU64::new(1),
            ui_projection_tx: ui_projection_tx.clone(),
            stopped: AtomicBool::new(false),
        });

        if host.brain_kernel.is_some() {
            let rt_weak = Arc::downgrade(&runtime);
            let rt_weak_busy = Arc::downgrade(&runtime);
            let watcher = VramModeWatcher::start_with_config(VramWatcherConfig {
                brain: Arc::clone(&host.brain_client),
                setting: vram_setting,
                is_busy: Some(Arc::new(move || {
                    rt_weak_busy
                        .upgrade()
                        .is_some_and(|rt| rt.session().coordinator.is_busy())
                })),
                on_tier_changed: Some(Arc::new(move |low_vram| {
                    low_vram_flag.store(low_vram, Ordering::Release);
                    if let Some(rt) = rt_weak.upgrade() {
                        let s = rt.session();
                        s.coordinator.apply_context_tier(low_vram);
                        let _ = rt.ui_projection_tx.send(s.build_ui_projection());
                    }
                })),
                sampler: None,
            });
            *host.vram_watcher.lock() = Some(watcher);
        }
        if initial_bt_keepalive {
            runtime.set_bluetooth_keepalive(true, &initial_bt_device);
        }
        Ok(runtime)
    }

    pub fn session(&self) -> Arc<CharacterSession> {
        Arc::clone(&self.session.read())
    }

    pub fn home(&self) -> &AppHome {
        &self.host.home
    }

    pub fn output_bus(&self) -> &OutputBus {
        &self.host.output_bus
    }

    pub fn bound_addon_addr(&self) -> SocketAddr {
        self.host.bound_addon_addr
    }

    pub fn addon(&self) -> &Arc<AddonApiServer> {
        &self.host.addon
    }

    pub fn policy_authority(&self) -> &Arc<PolicyAuthority> {
        &self.host.policy
    }

    pub fn coordinator(&self) -> Arc<ContinuousMind> {
        Arc::clone(&self.session.read().coordinator)
    }

    pub fn world(&self) -> Arc<LiveWorld> {
        Arc::clone(&self.session.read().world)
    }

    pub fn thinking(&self) -> Arc<ThinkingScheduler> {
        Arc::clone(&self.session.read().thinking)
    }

    pub fn her_pc(&self) -> Arc<HerPc> {
        Arc::clone(&self.session.read().her_pc)
    }

    pub fn her_pc_dir(&self) -> PathBuf {
        self.session.read().her_pc_dir.clone()
    }

    pub fn sync_voiceprint_templates(&self) {
        let templates = load_master_voiceprint_templates(&self.host.asr_paths.speaker_dir);
        let session = self.session();
        let _ = session.mic_voice.reload_voiceprints();
        session.ambient_sense.set_master_templates(templates);
    }

    pub fn audio_input(&self) -> Arc<VoiceInputController> {
        Arc::clone(&self.session.read().audio_input)
    }

    pub fn mobile_client(&self) -> Option<MobileClient> {
        self.host.mobile_client.read().clone()
    }

    pub fn mobile_enabled_active(&self) -> bool {
        self.host.mobile_service.lock().is_some()
    }

    pub fn active_audio_output_device(&self) -> String {
        self.host.current_audio_output_device.read().clone()
    }

    pub fn active_waveout_device_id(&self) -> Option<String> {
        self.host
            .voice_wave_player
            .read()
            .as_ref()
            .and_then(|p| p.device_id())
    }

    pub fn vram_setting(&self) -> VramModeSetting {
        *self.host.vram_setting.read()
    }

    pub fn install_vram_watcher(&self, watcher: VramModeWatcher) {
        *self.host.vram_watcher.lock() = Some(watcher);
    }

    pub fn sync_mobile_enabled(&self, enabled: bool) {
        let mut svc_guard = self.host.mobile_service.lock();
        if enabled {
            if let Some(ref svc) = *svc_guard {
                svc.client().set_enabled(true);
                return;
            }
            let link_port = if self.host.is_test_injected_brain {
                Some(0)
            } else {
                None
            };
            match MobileService::start_direct(
                self.host.home.data_dir().join("mobile"),
                link_port,
                true,
                Arc::clone(&self.host.mobile_direct_sink),
                self.host.rt_handle.clone(),
            ) {
                Ok(svc) => {
                    let client = svc.client();
                    let handle = client.handle().clone();
                    *self.host.mobile_client.write() = Some(client);
                    self.host
                        .downlink_transport
                        .set_mobile(Some(Arc::new(DirectMobileDownlinkTransport::new(
                            handle.clone(),
                        ))));
                    self.host.mobile_relay_sink.set_bridge(Some(handle));
                    *svc_guard = Some(svc);
                    drop(svc_guard);
                    self.host.mobile_direct_sink.notify_policy_changed();
                }
                Err(e) => {
                    tracing::warn!("embedded mobile bridge failed to start on reload: {e:#}");
                }
            }
        } else {
            if let Some(mut svc) = svc_guard.take() {
                svc.stop();
            }
            *self.host.mobile_client.write() = None;
            self.host.downlink_transport.set_mobile(None);
            self.host.mobile_relay_sink.set_bridge(None);
            self.host.mobile_direct_sink.clear_bridge_handle();
        }
    }

    pub fn ui_projection_rx(&self) -> watch::Receiver<Arc<UiProjection>> {
        self.ui_projection_tx.subscribe()
    }

    pub fn refresh_ui_projection(&self) -> Arc<UiProjection> {
        let proj = self.session.read().build_ui_projection();
        let _ = self.ui_projection_tx.send(Arc::clone(&proj));
        proj
    }

    pub fn verify_startup_health(&self) -> HashMap<String, CapabilityHealth> {
        self.session.read().world.health_snapshot()
    }

    pub fn active_voice_dir(&self) -> String {
        self.session.read().voice_out.voice_dir()
    }

    /// List all persisted historical voice/cue snapshots for the active character.
    pub fn list_voice_versions(&self) -> Result<VoiceVersionIndex> {
        let session = self.session();
        let active = session.coordinator.active_mind();
        list_voice_versions(&active.character.voice_dir, &active.character.id)
    }

    /// Restore/select a persisted voice version snapshot by `version_id`, updating the live
    /// `VoiceOutPipeline` directory, invalidating cached TTS voice assets, and reloading the
    /// character's role-matched pre-speech cue pool.
    pub fn select_voice_version(&self, version_id: &str) -> Result<VoiceVersionEntry> {
        let session = self.session();
        let active = session.coordinator.active_mind();
        let (entry, active_dir) = select_and_persist_voice_version(
            &active.character.voice_dir,
            &active.character.id,
            version_id,
        )?;
        let ref_audio = resolve_ref_audio_in_dir(&active_dir);
        let _ = session.voice_out.set_active_voice_dir(&active_dir, ref_audio);
        Ok(entry)
    }

    pub fn set_bluetooth_keepalive(&self, enabled: bool, device_id: &str) {
        let mut guard = self.host.silence_keeper.lock();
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
        if let Some(ref kernel) = self.host.brain_kernel {
            if kernel.his_language() != lang {
                kernel
                    .set_his_language(lang)
                    .map_err(|e| anyhow::anyhow!("brain set_his_language failed: {e}"))?;
            }
        }
        let mut hw = self.host.policy.snapshot().hardware.clone();
        if hw.ui_language != lang {
            hw.ui_language = lang;
            self.host.policy.update_hardware(hw);
        }
        self.host.addon.set_ui_lang(lang);
        self.host.mobile_direct_sink.notify_policy_changed();
        let _ = self.refresh_ui_projection();
        Ok(())
    }

    pub fn reload_policy(&self) -> Result<()> {
        let session = self.session();
        let active = session.coordinator.active_mind();
        let wife_cfg = WifeConfig::load(self.host.home.root(), None)?;
        self.set_ui_language(wife_cfg.ui_language())?;
        self.host.policy.update_from_config(&wife_cfg);
        self.host
            .policy
            .reload_overrides_from_store(active.db.as_ref());
        let eff_policy = self.host.policy.snapshot();
        session
            .world
            .set_source_enabled(FrameSource::Camera, eff_policy.preferences.camera_enabled);
        session
            .world
            .set_source_enabled(FrameSource::Screen, eff_policy.preferences.sees_screen);
        let live_caps = session
            .coordinator
            .derive_live_capabilities(&eff_policy.preferences, unix_now());
        session.world.apply_capabilities(&live_caps);

        // Live-propagate runtime hardware/emotion/height/mobile/VRAM settings while awake.
        self.host.her_own_feelings.store(
            wife_cfg.get_bool("her_own_feelings", true),
            Ordering::Release,
        );
        self.host
            .configured_voice_sink
            .update_volume_gain(configured_volume_gain(&wife_cfg));

        let next_dev = wife_cfg.get_str("audio_output_device").trim().to_string();
        let dev_changed = {
            let mut cur = self.host.current_audio_output_device.write();
            if *cur != next_dev {
                *cur = next_dev.clone();
                true
            } else {
                false
            }
        };
        if dev_changed && self.host.enable_tts {
            let (voice_inner, voice_wave) = build_local_audio_sink(true, &next_dev);
            self.host.configured_voice_sink.swap_local_sink(voice_inner);
            *self.host.voice_wave_player.write() = voice_wave;
            let (sleep_inner, _) = build_local_audio_sink(true, &next_dev);
            self.host.configured_sleep_sink.swap_local_sink(sleep_inner);
            if let Some(ref bp) = self.host.breath_wave_player {
                bp.set_device((!next_dev.is_empty()).then(|| next_dev.clone()));
            }
        }
        let next_in_dev = {
            let raw = wife_cfg.get_str("audio_input_device");
            let trimmed = raw.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        };
        session.mic_voice.set_input_device(next_in_dev);

        let bt_enabled = wife_cfg.get_bool("bluetooth_always_listen", false);
        let keeper_running = self.host.silence_keeper.lock().is_some();
        if bt_enabled != keeper_running || (bt_enabled && dev_changed) {
            self.set_bluetooth_keepalive(bt_enabled, &next_dev);
        }

        if let Ok(vram_setting) = VramModeSetting::from_config(&wife_cfg) {
            *self.host.vram_setting.write() = vram_setting;
            if let Some(ref watcher) = *self.host.vram_watcher.lock() {
                watcher.set_setting(vram_setting);
                let _ = watcher.poll_once(unix_now());
            } else {
                match vram_setting {
                    VramModeSetting::Full => {
                        let _ = self.host.brain_client.set_vram_mode(false);
                        self.host.low_vram.store(false, Ordering::Release);
                        session.coordinator.apply_context_tier(false);
                    }
                    VramModeSetting::Low => {
                        let _ = self.host.brain_client.set_vram_mode(true);
                        self.host.low_vram.store(true, Ordering::Release);
                        session.coordinator.apply_context_tier(true);
                    }
                    VramModeSetting::Auto => {}
                }
            }
        }

        self.sync_mobile_enabled(self.host.policy.snapshot().hardware.mobile_enabled);
        session
            .her_sandbox
            .set_memory_mb(configured_sandbox_memory_mb(&wife_cfg));

        session.coordinator.set_heights_cm(
            wife_cfg.user_height_cm(),
            wife_cfg.doll_height_cm(Some(&session.character.profile)),
        );

        let _ = self.refresh_ui_projection();
        Ok(())
    }

    /// Domain 5: Cleanly switch character by validating the target character BEFORE stopping the
    /// old session, then constructing ONE brand-new immutable `CharacterSession` in a single pass
    /// with active VRAM tier & 20Hz cerebellum ticker!
    pub fn switch_character(&self, char_id: &str) -> Result<Character> {
        let prepared = PreparedCharacterTarget::load(&self.host, Some(char_id))?;
        let switch_cfg = prepared.wife_cfg.clone();
        let his_lang = prepared.initial_ui_lang;
        if let Some(ref kernel) = self.host.brain_kernel {
            if kernel.his_language() != his_lang {
                kernel
                    .set_his_language(his_lang)
                    .map_err(|e| anyhow::anyhow!("brain switch failed for character {char_id}: {e}"))?;
            } else {
                kernel
                    .reset_character_session()
                    .map_err(|e| anyhow::anyhow!("brain session reset failed for character {char_id}: {e}"))?;
            }
        }
        let next_epoch = self.session_epoch_seq.fetch_add(1, Ordering::AcqRel) + 1;
        // Detach inbound RPC sinks BEFORE stopping the old session so no late addon/mobile
        // request can hit a stopped CharacterSession during switch.
        self.host.addon.set_inbound_sink(None);
        self.host.mobile_direct_sink.clear_session();
        // Stop old session cleanly ONLY after preflight validation succeeded so failed switches
        // never leave the active character dead.
        {
            let old = self.session();
            old.stop();
        }
        let new_session = CharacterSession::build_from_prepared(
            &self.host,
            prepared,
            next_epoch,
            &self.ui_projection_tx,
        );
        if let Err(err) = new_session
            .coordinator
            .start_continuous_ticker_for_home(&self.host.home, &switch_cfg)
        {
            tracing::warn!("cerebellum 20Hz ticker failed to start after character switch: {err}");
        }
        let character = new_session.character.clone();
        let active_after = new_session.coordinator.active_mind();
        {
            let mut guard = self.session.write();
            *guard = Arc::clone(&new_session);
        }
        let _ = self.ui_projection_tx.send(new_session.build_ui_projection());
        let avatar_id = AvatarCache::default()
            .load(&active_after.character.state_dir)
            .map(|(id, _)| id)
            .unwrap_or_default();
        self.host.addon.publish(
            "character.changed",
            json!({
                "character": active_after.character.id,
                "name": active_after.character.name,
                "her_lang": active_after.character.her_lang().code(),
                "ui_lang": his_lang.code(),
                "awake": true,
                "avatar_id": avatar_id,
                "sensory_gates": self.host.policy.snapshot().to_sensory_gates_json(),
                "expression": ExpressionSnapshot::from_mind(Some(&active_after)),
            }),
        );
        self.host.output_bus.post(OutputEvent::Notify {
            notice: "character_switched".into(),
            payload: json!({ "kind": "character_switched", "id": char_id }),
        });
        Ok(character)
    }

    pub fn clear_voiceprint_templates(&self) -> Result<usize> {
        let session = self.session();
        let removed = session.audio_input.clear_templates()?;
        session.ambient_sense.set_master_templates(Vec::new());
        Ok(removed)
    }

    pub fn refine_utterance_high_accuracy(&self, pcm16k: &[f32]) -> Result<Option<Qwen3AsrResult>> {
        let lang = self.host.policy.snapshot().preferences.asr_language.clone();
        let effective_lang = if lang.trim().is_empty() {
            "auto"
        } else {
            lang.as_str()
        };
        self.session
            .read()
            .mic_voice
            .refine_utterance_high_accuracy(pcm16k, effective_lang)
    }

    pub fn set_high_accuracy_asr(&self, engine: Option<Arc<dyn HighAccuracyAsrEngine>>) {
        let session = self.session();
        if let Some(ref eng) = engine {
            eng.set_hotwords(&format_character_hotwords(&session.character));
        }
        session.mic_voice.set_high_accuracy_asr(engine);
    }

    pub fn high_accuracy_hotwords(&self) -> String {
        self.session.read().mic_voice.high_accuracy_hotwords()
    }

    pub fn stop(&self) {
        if self.stopped.swap(true, Ordering::SeqCst) {
            return;
        }
        self.host.addon.set_inbound_sink(None);
        self.host.mobile_direct_sink.clear_session();
        self.session.read().stop();
        if let Some(mut svc) = self.host.mobile_service.lock().take() {
            svc.stop();
        }
        if let Some(keeper) = self.host.silence_keeper.lock().take() {
            keeper.stop();
        }
        if let Some(watcher) = self.host.vram_watcher.lock().take() {
            watcher.stop();
        }
        for sink_id in self.host.output_bus.registered_sinks() {
            self.host
                .output_bus
                .unregister_sink(sink_id, "runtime_stop");
        }
        self.host.addon.stop();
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
