//! Layer 2b (`outputs/voice/cue_manifest`): Pre-synthesized cue manifest, shuffle-bag cache,
//! voice version index, and `TtsManager` lifecycle wiring `ZonosPresetPlanner` + `BinauralVoiceSpatializer`.

use anyhow::{bail, Context, Result};
use parking_lot::Mutex;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, UNIX_EPOCH};
use wife_core::config::write_text_atomic;
use wife_infer::zonos3_tts::{
    discover_zonos3_model_dir, discover_zonos3_studio_bundle, Zonos3Config, Zonos3ExecutionMode,
    Zonos3Runtime,
};

use crate::engines::traits::AudioChunk;
use crate::engines::tts_zonos::TTSClient;
use crate::outputs::voice::spatial_presence::BinauralVoiceSpatializer;
use crate::outputs::voice::vocal_presets::{
    leak_sv, tts_presets_meta, ZonosPresetPlanner, CUE_MANIFEST_REL_PATH, CUE_MAX_CLIPS_PER_SCENE,
    CUE_MIN_CLIPS_PER_SCENE, CUE_SCENE_COUNT, VOICE_VERSIONS_INDEX_FILE,
};


/// Multi-variant in-memory cache of pre-synthesized short cue clips for <1 ms instant playback,
/// backed by a non-repeating shuffle-bag rotator so cues cycle naturally across variants.
pub struct CueAudioCache {
    clips: Mutex<HashMap<(String, String), Vec<AudioChunk>>>,
    bags: Mutex<HashMap<(String, String), Vec<usize>>>,
    last_picked: Mutex<HashMap<(String, String), usize>>,
    rng: Mutex<rand::rngs::StdRng>,
}

impl Default for CueAudioCache {
    fn default() -> Self {
        Self::new()
    }
}

impl CueAudioCache {
    pub fn new() -> Self {
        use rand::SeedableRng;
        Self {
            clips: Mutex::new(HashMap::new()),
            bags: Mutex::new(HashMap::new()),
            last_picked: Mutex::new(HashMap::new()),
            rng: Mutex::new(rand::rngs::StdRng::seed_from_u64(0xC0E0_BA65)),
        }
    }

    pub fn insert(&self, cue: impl Into<String>, emotion: impl Into<String>, chunk: AudioChunk) {
        let key = (cue.into(), emotion.into());
        self.clips.lock().insert(key.clone(), vec![chunk]);
        self.bags.lock().remove(&key);
        self.last_picked.lock().remove(&key);
    }

    /// Append an additional variant for `(cue, emotion)` so `get` cycles across all takes via shuffle-bag.
    pub fn insert_variant(&self, cue: impl Into<String>, emotion: impl Into<String>, chunk: AudioChunk) {
        let key = (cue.into(), emotion.into());
        self.clips.lock().entry(key.clone()).or_default().push(chunk);
        self.bags.lock().remove(&key);
    }

    /// Load ready WAV clips from a character `CharacterCueManifest` into the multi-variant cue cache.
    pub fn load_from_cue_manifest(
        &self,
        voice_dir: &std::path::Path,
        manifest: &CharacterCueManifest,
    ) -> usize {
        use crate::outputs::voice::binaural_physics::stereo_f32_to_pcm16;
        use crate::outputs::voice::foley::load_wav_mono;
        let sr = wife_infer::zonos3_tts::ZONOS3_SAMPLE_RATE;
        let mut loaded = 0usize;
        for (scene_key, entries) in &manifest.scenes {
            for entry in entries.iter().filter(|e| e.ready) {
                let path = voice_dir.join(&entry.rel_wav_path);
                let Ok(mono) = load_wav_mono(&path, sr) else {
                    continue;
                };
                if mono.is_empty() {
                    continue;
                }
                let stereo: Vec<[f32; 2]> = mono.into_iter().map(|s| [s as f32, s as f32]).collect();
                let chunk = AudioChunk {
                    pcm: stereo_f32_to_pcm16(&stereo),
                    sample_rate: sr,
                    channels: 2,
                    spatial: None,
                    scene: None,
                };
                self.insert_variant(scene_key.clone(), entry.emotion.clone(), chunk);
                loaded += 1;
            }
        }
        loaded
    }

    pub fn get(&self, cue: &str, emotion: &str) -> Option<AudioChunk> {
        use rand::seq::SliceRandom;
        let map = self.clips.lock();
        let (key, list) = if let Some(v) = map.get(&(cue.to_string(), emotion.to_string())) {
            ((cue.to_string(), emotion.to_string()), v)
        } else if let Some(v) = map.get(&(cue.to_string(), "general".to_string())) {
            ((cue.to_string(), "general".to_string()), v)
        } else {
            return None;
        };
        if list.is_empty() {
            return None;
        }
        if list.len() == 1 {
            return Some(list[0].clone());
        }
        let mut bags = self.bags.lock();
        let bag = bags.entry(key.clone()).or_default();
        bag.retain(|&i| i < list.len());
        if bag.is_empty() {
            *bag = (0..list.len()).collect();
            let mut rng = self.rng.lock();
            bag.shuffle(&mut *rng);
            if let Some(&prev) = self.last_picked.lock().get(&key) {
                if bag.last() == Some(&prev) {
                    let last = bag.len() - 1;
                    bag.swap(0, last);
                }
            }
        }
        let idx = bag.pop().unwrap_or(0);
        self.last_picked.lock().insert(key, idx);
        Some(list[idx].clone())
    }

    pub fn variant_count(&self, cue: &str, emotion: &str) -> usize {
        self.clips
            .lock()
            .get(&(cue.to_string(), emotion.to_string()))
            .map(Vec::len)
            .unwrap_or(0)
    }

    pub fn len(&self) -> usize {
        self.clips.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.clips.lock().is_empty()
    }
}


#[derive(Debug, Clone)]
pub struct CueSceneSpec {
    pub key: &'static str,
    pub label: &'static str,
    pub preset_key: &'static str,
    pub emotion: &'static str,
    pub asmr_mode: bool,
    pub prompts_ja: &'static [&'static str],
}

fn cue_scene_specs() -> &'static [CueSceneSpec; CUE_SCENE_COUNT] {
    static SPECS: std::sync::OnceLock<[CueSceneSpec; CUE_SCENE_COUNT]> = std::sync::OnceLock::new();
    SPECS.get_or_init(|| {
        let meta = tts_presets_meta();
        [
            CueSceneSpec { key: "wake_greet", label: meta.cue_scenes["wake_greet"].label.as_str(), preset_key: "coquettish_hmm", emotion: "affectionate", asmr_mode: false, prompts_ja: leak_sv(meta.cue_scenes["wake_greet"].prompts_ja.clone()) },
            CueSceneSpec { key: "listen_ack", label: meta.cue_scenes["listen_ack"].label.as_str(), preset_key: "light_chuckle", emotion: "happy", asmr_mode: false, prompts_ja: leak_sv(meta.cue_scenes["listen_ack"].prompts_ja.clone()) },
            CueSceneSpec { key: "think_hold", label: meta.cue_scenes["think_hold"].label.as_str(), preset_key: "gentle_sigh", emotion: "puzzled", asmr_mode: false, prompts_ja: leak_sv(meta.cue_scenes["think_hold"].prompts_ja.clone()) },
            CueSceneSpec { key: "shy_react", label: meta.cue_scenes["shy_react"].label.as_str(), preset_key: "shy_breath", emotion: "shy", asmr_mode: false, prompts_ja: leak_sv(meta.cue_scenes["shy_react"].prompts_ja.clone()) },
            CueSceneSpec { key: "coquettish_cling", label: meta.cue_scenes["coquettish_cling"].label.as_str(), preset_key: "coquettish_hmm", emotion: "affectionate", asmr_mode: false, prompts_ja: leak_sv(meta.cue_scenes["coquettish_cling"].prompts_ja.clone()) },
            CueSceneSpec { key: "aggrieved_whimper", label: meta.cue_scenes["aggrieved_whimper"].label.as_str(), preset_key: "aggrieved_hum", emotion: "aggrieved", asmr_mode: false, prompts_ja: leak_sv(meta.cue_scenes["aggrieved_whimper"].prompts_ja.clone()) },
            CueSceneSpec { key: "sleepy_murmur", label: meta.cue_scenes["sleepy_murmur"].label.as_str(), preset_key: "gentle_sigh", emotion: "languid", asmr_mode: true, prompts_ja: leak_sv(meta.cue_scenes["sleepy_murmur"].prompts_ja.clone()) },
            CueSceneSpec { key: "ear_intimate_breath", label: meta.cue_scenes["ear_intimate_breath"].label.as_str(), preset_key: "nsfw_asmr_breath_2cm", emotion: "aroused", asmr_mode: true, prompts_ja: leak_sv(meta.cue_scenes["ear_intimate_breath"].prompts_ja.clone()) },
        ]
    })
}

pub fn all_cue_scene_specs() -> &'static [CueSceneSpec; CUE_SCENE_COUNT] {
    cue_scene_specs()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CueClipEntry {
    pub clip_id: String,
    pub text: String,
    pub preset_key: String,
    pub emotion: String,
    pub asmr_mode: bool,
    pub rel_wav_path: String,
    pub duration_ms: u32,
    pub seed: i64,
    pub ready: bool,
}

/// Persisted manifest for character pre-generated cue audio (`voice/cue_pool/cue_manifest.json`).
/// Invalidates and triggers regeneration whenever `voice_signature` changes due to voice switch, rollback, or prefix reroll.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CharacterCueManifest {
    pub character_id: String,
    pub primary_language: String,
    pub voice_signature: String,
    pub active_version_id: String,
    pub scenes: BTreeMap<String, Vec<CueClipEntry>>,
}

impl CharacterCueManifest {
    /// Builds a standard pre-synthesis plan of `8 scenes x (10..=20) clips` pinned strictly to Japanese (`ja`).
    pub fn build_generation_plan(
        character_id: &str,
        _primary_language: &str,
        voice_signature: &str,
        active_version_id: &str,
        clips_per_scene: usize,
    ) -> Self {
        let count = clips_per_scene.clamp(CUE_MIN_CLIPS_PER_SCENE, CUE_MAX_CLIPS_PER_SCENE);
        let mut scenes = BTreeMap::new();
        for (s_idx, spec) in cue_scene_specs().iter().enumerate() {
            let templates = spec.prompts_ja;
            let mut entries = Vec::with_capacity(count);
            for i in 0..count {
                let text = templates[i % templates.len()].to_string();
                let clip_id = format!("{}_{:02}", spec.key, i + 1);
                let rel_wav_path = format!("cue_pool/{}/{}.wav", spec.key, clip_id);
                let seed = 6200 + (s_idx as i64) * 100 + (i as i64) * 7;
                entries.push(CueClipEntry {
                    clip_id,
                    text,
                    preset_key: spec.preset_key.to_string(),
                    emotion: spec.emotion.to_string(),
                    asmr_mode: spec.asmr_mode,
                    rel_wav_path,
                    duration_ms: 0,
                    seed,
                    ready: false,
                });
            }
            scenes.insert(spec.key.to_string(), entries);
        }
        Self {
            character_id: character_id.to_string(),
            primary_language: wife_i18n::Lang::Ja.code().to_string(),
            voice_signature: voice_signature.to_string(),
            active_version_id: active_version_id.to_string(),
            scenes,
        }
    }

    /// Checks whether the cue cache requires regeneration (signature drift, missing scene, count outside 10..=20, or unready clip).
    pub fn needs_regeneration(&self, current_voice_signature: &str) -> bool {
        if self.voice_signature.is_empty() || self.voice_signature != current_voice_signature {
            return true;
        }
        for spec in cue_scene_specs() {
            let Some(list) = self.scenes.get(spec.key) else {
                return true;
            };
            if !(CUE_MIN_CLIPS_PER_SCENE..=CUE_MAX_CLIPS_PER_SCENE).contains(&list.len()) {
                return true;
            }
            if list.iter().any(|c| !c.ready) {
                return true;
            }
        }
        false
    }

    pub fn load(voice_dir: &Path) -> Result<Option<Self>> {
        let path = voice_dir.join(CUE_MANIFEST_REL_PATH);
        if !path.is_file() {
            return Ok(None);
        }
        let raw = std::fs::read_to_string(&path)
            .with_context(|| wife_i18n::his().fmt_error_svc_tts_cue_manifest(&path.display().to_string()).into_string())?;
        Ok(Some(serde_json::from_str(&raw)?))
    }

    pub fn save(&self, voice_dir: &Path) -> Result<PathBuf> {
        let path = voice_dir.join(CUE_MANIFEST_REL_PATH);
        write_text_atomic(&path, &serde_json::to_string_pretty(self)?)?;
        Ok(path)
    }
}

/// Computes the active character voice fingerprint (binds active version ID, reroll generation, and core reference/prefix metadata).
pub fn compute_voice_signature(
    voice_dir: &Path,
    active_version_id: &str,
    reroll_generation: u64,
) -> String {
    let mut parts = vec![format!("ver={active_version_id}"), format!("gen={reroll_generation}")];
    for rel in [
        "general/zonos_prefix.npy",
        "general/reference.wav",
        "asmr/zonos_prefix_breath.npy",
    ] {
        let p = voice_dir.join(rel);
        if let Ok(meta) = std::fs::metadata(&p) {
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            parts.push(format!("{rel}:{}:{mtime}", meta.len()));
        }
    }
    parts.join("|")
}

/// Shuffle-bag rotator across 8 cue scenes without consecutive repeats:
/// Reshuffles after draining all `10..=20` clips and never repeats the previous cycle's last `clip_id`.
pub struct CueClipRotator {
    rng: StdRng,
    bags: HashMap<String, Vec<usize>>,
    last_picked: HashMap<String, usize>,
}

impl CueClipRotator {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            bags: HashMap::new(),
            last_picked: HashMap::new(),
        }
    }

    pub fn invalidate_all(&mut self) {
        self.bags.clear();
        self.last_picked.clear();
    }

    pub fn next_clip<'a>(
        &mut self,
        manifest: &'a CharacterCueManifest,
        scene_key: &str,
    ) -> Option<&'a CueClipEntry> {
        let list = manifest.scenes.get(scene_key)?;
        let ready_indices: Vec<usize> = list
            .iter()
            .enumerate()
            .filter_map(|(idx, c)| if c.ready { Some(idx) } else { None })
            .collect();
        if ready_indices.is_empty() {
            return None;
        }
        if ready_indices.len() == 1 {
            let only = ready_indices[0];
            self.last_picked.insert(scene_key.to_string(), only);
            return Some(&list[only]);
        }

        let bag = self.bags.entry(scene_key.to_string()).or_default();
        bag.retain(|idx| ready_indices.contains(idx));
        if bag.is_empty() {
            *bag = ready_indices;
            bag.shuffle(&mut self.rng);
            if let Some(&last) = self.last_picked.get(scene_key) {
                if bag.last() == Some(&last) {
                    let len = bag.len();
                    bag.swap(0, len - 1);
                }
            }
        }
        let chosen = bag.pop()?;
        self.last_picked.insert(scene_key.to_string(), chosen);
        Some(&list[chosen])
    }
}

// -- In-app historical voice rendition rollback index ------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceVersionEntry {
    pub version_id: String,
    pub label: String,
    pub engine: String,
    /// Snapshot subdirectory relative to character `voice/` (`"."` for root, or `"versions/hana_orig_pace_a"` for archives).
    pub snapshot_rel_dir: String,
    /// Speaking pace multiplier (e.g. `1.0` for original-pace take A).
    pub pace_scale: f32,
    /// Representative preview utterance for this rendition.
    pub preview_text: String,
    pub preview_rel_wav: Option<String>,
    pub created_at: String,
    /// Pin protection: `true` prevents subsequent prefix rerolls or fine-tune upgrades from overwriting or deleting this rendition.
    pub pinned: bool,
    pub notes: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceVersionIndex {
    pub character_id: String,
    pub active_version_id: String,
    pub reroll_generation: u64,
    pub versions: Vec<VoiceVersionEntry>,
}

impl VoiceVersionIndex {
    pub fn new(character_id: impl Into<String>) -> Self {
        Self {
            character_id: character_id.into(),
            active_version_id: String::new(),
            reroll_generation: 0,
            versions: Vec::new(),
        }
    }

    pub fn load_or_default(voice_dir: &Path, character_id: &str) -> Result<Self> {
        let path = voice_dir.join(VOICE_VERSIONS_INDEX_FILE);
        if !path.is_file() {
            return Ok(Self::new(character_id));
        }
        let raw = std::fs::read_to_string(&path)
            .with_context(|| wife_i18n::his().fmt_error_svc_tts_versions_read(&path.display().to_string()).into_string())?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub fn save(&self, voice_dir: &Path) -> Result<PathBuf> {
        let path = voice_dir.join(VOICE_VERSIONS_INDEX_FILE);
        write_text_atomic(&path, &serde_json::to_string_pretty(self)?)?;
        Ok(path)
    }

    /// Register or update a rendition snapshot; entries with `pinned = true` are protected against overwriting by matching ID.
    pub fn register_version(&mut self, entry: VoiceVersionEntry, make_active: bool) -> Result<()> {
        if entry.version_id.trim().is_empty() {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcTtsVersionEmpty));
        }
        if let Some(existing) = self
            .versions
            .iter_mut()
            .find(|v| v.version_id == entry.version_id)
        {
            if existing.pinned && existing != &entry {
                bail!("{}", wife_i18n::his().fmt_error_svc_tts_version_pinned(&entry.version_id));
            }
            *existing = entry.clone();
        } else {
            self.versions.push(entry.clone());
        }
        if make_active || self.active_version_id.is_empty() {
            self.active_version_id = entry.version_id;
        }
        Ok(())
    }

    /// Roll back to any stored historical rendition in one step (auto-increments `reroll_generation` to refresh the cue pool).
    pub fn select_version(&mut self, version_id: &str) -> Result<&VoiceVersionEntry> {
        let pos = self
            .versions
            .iter()
            .position(|v| v.version_id == version_id)
            .with_context(|| wife_i18n::his().fmt_error_svc_tts_version_missing(version_id).into_string())?;
        if self.active_version_id != version_id {
            self.active_version_id = version_id.to_string();
            self.reroll_generation = self.reroll_generation.saturating_add(1);
        }
        Ok(&self.versions[pos])
    }

    /// Increments generation after prefix reroll or voice switch to drive cue pool refresh.
    pub fn bump_reroll(&mut self) -> u64 {
        self.reroll_generation = self.reroll_generation.saturating_add(1);
        self.reroll_generation
    }

    pub fn active_version(&self) -> Option<&VoiceVersionEntry> {
        self.versions
            .iter()
            .find(|v| v.version_id == self.active_version_id)
    }

    pub fn resolved_active_voice_dir(&self, base_voice_dir: &Path) -> PathBuf {
        match self.active_version() {
            Some(v) if !v.snapshot_rel_dir.is_empty() && v.snapshot_rel_dir != "." => {
                base_voice_dir.join(&v.snapshot_rel_dir)
            }
            _ => base_voice_dir.to_path_buf(),
        }
    }
}

// -- In-process Zonos3-Mini engine configuration & lifecycle --------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtsManagerConfig {
    pub project_root: PathBuf,
    pub model_search_dirs: Vec<PathBuf>,
    pub voice_assets_dir: Option<PathBuf>,
    pub model_dir: Option<PathBuf>,
    /// Optional explicit CPU worker count override; `None` lets `ECoreThreadPool` / `available_parallelism()` decide.
    pub cpu_threads: Option<usize>,
    pub preload_all: bool,
    /// Execution mode policy: `"auto"`, `"cpu"`, or `"cuda"`.
    pub device: String,
    /// When `true`, forces strictly 0-VRAM pure CPU AVX2/FMA execution.
    pub game_coexist_mode: bool,
}

impl TtsManagerConfig {
    pub fn new(project_root: PathBuf) -> Self {
        let model_dir = std::env::var("ZONOS3_MODEL_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| PathBuf::from(s.trim()));
        let device = std::env::var("TTS_DEVICE")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "auto".to_string());
        Self {
            project_root,
            model_search_dirs: Vec::new(),
            voice_assets_dir: None,
            model_dir,
            cpu_threads: None,
            preload_all: true,
            device,
            game_coexist_mode: false,
        }
    }

    pub fn resolved_model_dir(&self) -> PathBuf {
        self.resolve_under(&wife_core::home::AppHome::from_root(&self.project_root)
            .with_extra_model_dirs(self.model_search_dirs.clone()))
    }

    fn resolve_under(&self, home: &wife_core::home::AppHome) -> PathBuf {
        if let Some(custom) = &self.model_dir {
            return custom.clone();
        }
        let catalog_rel = crate::engines::model_downloader::slot_rel_dir("tts_engine")
            .unwrap_or_else(|| PathBuf::from(wife_infer::zonos3_tts::zonos3_catalog_rel_dir()));
        let leaf = catalog_rel
            .file_name()
            .map(PathBuf::from)
            .filter(|l| l != &catalog_rel);
        // Test complete directories in priority order. An empty download directory
        // must not shadow an already installed read-only overlay.
        std::iter::once(home.models_dir())
            .chain(home.extra_model_dirs().iter().cloned())
            .flat_map(|root| {
                let rel_path = root.join(&catalog_rel);
                let leaf_path = leaf.as_ref().map(|l| root.join(l));
                std::iter::once(rel_path).chain(leaf_path)
            })
            .find_map(|dir| discover_zonos3_model_dir(Some(&dir)))
            .unwrap_or_else(|| home.models_dir().join(&catalog_rel))
    }

    fn runtime_config(&self, home: &wife_core::home::AppHome) -> Zonos3Config {
        let model = self.resolve_under(home);
        let steering = home.cache_dir().join("steering");
        let whisper = steering.join("whisper_ja.json");
        let cached_bundle = steering.join("studio_bundle.json");
        let bundle = discover_zonos3_studio_bundle(&model)
            .or_else(|| cached_bundle.is_file().then_some(cached_bundle))
            .or_else(|| home.find_model_path("tts/steering/studio_bundle.json"));
        Zonos3Config {
            model_dir: Some(model),
            whisper_ja_path: whisper.is_file().then_some(whisper),
            embedded_whisper_ja: Some(wife_core::embedded_assets::WHISPER_JA_STEERING_JSON),
            studio_bundle_path: bundle,
            execution_mode: self.execution_mode(),
            game_mode: self.game_coexist_mode,
            cpu_threads: self.cpu_threads.filter(|&n| n > 0),
            ..Default::default()
        }
    }

    pub fn execution_mode(&self) -> Zonos3ExecutionMode {
        if self.game_coexist_mode || self.device.eq_ignore_ascii_case("cpu") {
            Zonos3ExecutionMode::CpuAvx2
        } else if self.device.eq_ignore_ascii_case("cuda") {
            Zonos3ExecutionMode::CudaIfBudget
        } else {
            Zonos3ExecutionMode::Auto
        }
    }
}

/// Pure in-process `Zonos3-Mini` lifecycle manager (zero Python subprocess, zero HTTP).
pub struct TtsManager {
    pub config: TtsManagerConfig,
    pub runtime: Arc<Zonos3Runtime>,
    pub client: TTSClient,
    game_coexist_mode: AtomicBool,
    voice_assets_dir: Mutex<Option<PathBuf>>,
    started: Arc<AtomicBool>,
}

impl TtsManager {
    pub fn new(config: TtsManagerConfig) -> Self {
        let initial_coexist = config.game_coexist_mode;
        let initial_voice_dir = config.voice_assets_dir.clone();
        let discovery = Instant::now();
        let home = wife_core::home::AppHome::from_root(&config.project_root)
            .with_extra_model_dirs(config.model_search_dirs.clone());
        let rt_cfg = config.runtime_config(&home);
        tracing::debug!(
            discovery_ms = discovery.elapsed().as_secs_f64() * 1000.0,
            studio_bundle = rt_cfg.studio_bundle_path.is_some(),
            "Zonos3 model and steering discovery"
        );
        let runtime = Arc::new(Zonos3Runtime::new(rt_cfg));
        let client = TTSClient::in_process(Arc::clone(&runtime)).with_voice_hooks(
            Arc::new(ZonosPresetPlanner),
            Arc::new(BinauralVoiceSpatializer),
        );
        Self {
            config,
            runtime,
            client,
            game_coexist_mode: AtomicBool::new(initial_coexist),
            voice_assets_dir: Mutex::new(initial_voice_dir),
            started: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn engine(&self) -> &'static str {
        "zonos3-mini-rust-native"
    }

    pub fn voice_assets_dir(&self) -> Option<PathBuf> {
        self.voice_assets_dir.lock().clone()
    }

    pub fn set_voice_assets_dir(&self, dir: Option<PathBuf>) {
        self.client.invalidate_voice();
        *self.voice_assets_dir.lock() = dir;
    }

    pub fn is_game_coexist_mode(&self) -> bool {
        self.game_coexist_mode.load(Ordering::Acquire)
    }

    /// Instant lock-free elastic switch between daily mode and 0-VRAM pure CPU game mode
    /// (zero process restart, zero dropped state).
    pub fn set_game_coexist_mode(&self, enabled: bool, _stop: &AtomicBool) -> Result<()> {
        self.game_coexist_mode.store(enabled, Ordering::Release);
        self.runtime.set_game_mode(enabled);
        Ok(())
    }

    pub fn is_available(&self) -> bool {
        self.runtime.is_available() || self.runtime.is_loaded()
    }

    pub fn is_running(&self) -> bool {
        self.started.load(Ordering::Acquire) || self.runtime.is_loaded()
    }

    pub fn start(&self) -> Result<bool> {
        if !self.is_available() {
            return Ok(false);
        }
        if !self.started.swap(true, Ordering::AcqRel) && self.config.preload_all && !self.runtime.is_loaded() {
            let runtime = Arc::clone(&self.runtime);
            let started = Arc::clone(&self.started);
            if let Err(err) = std::thread::Builder::new().name("tts-load".into()).spawn(move || {
                if let Err(err) = runtime.ensure_loaded() {
                    started.store(false, Ordering::Release);
                    tracing::warn!("Zonos3 preload failed: {err:#}");
                }
            }) {
                self.started.store(false, Ordering::Release);
                return Err(err.into());
            }
        }
        Ok(true)
    }

    /// Eagerly load safetensors mmap + tokenizer + steering bank on demand.
    pub fn ensure_loaded(&self) -> Result<()> {
        self.runtime.ensure_loaded()?;
        self.started.store(true, Ordering::Release);
        Ok(())
    }

    /// Extract a 192-d speaker embedding directly in-process via MECT-B2.
    pub fn embed_speaker(&self, wav_mono: &[f32], sample_rate: u32) -> Result<Vec<f32>> {
        self.runtime.embed_speaker(wav_mono, sample_rate)
    }

    pub async fn health(&self) -> Result<Value> {
        self.client.health().await
    }

    pub async fn wait_until_ready(&self, timeout: Duration) -> bool {
        if self.runtime.is_loaded() { return true; }
        if !self.is_available() { return false; }
        let runtime = Arc::clone(&self.runtime);
        let load = tokio::task::spawn_blocking(move || runtime.ensure_loaded());
        matches!(tokio::time::timeout(timeout, load).await, Ok(Ok(Ok(()))))
    }

    /// Synchronous wait helper with injectable health probe (for isolated tests).
    pub fn wait_until_ready_with(
        timeout: Duration,
        poll_interval: Duration,
        mut is_alive: impl FnMut() -> bool,
        mut probe_ready: impl FnMut() -> bool,
    ) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            if !is_alive() {
                return false;
            }
            if probe_ready() {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            if !poll_interval.is_zero() {
                std::thread::sleep(poll_interval);
            }
        }
    }

    pub fn stop(&self) -> bool {
        self.started.store(false, Ordering::Release);
        true
    }
}



#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::tts_zonos::TtsOptions;
    use crate::outputs::voice::vocal_presets::*;

    #[test]
    fn tts_portable_discovery_requires_a_complete_root_and_respects_overrides() {
        let root = std::env::temp_dir().join(format!("tts-portable-{}", std::process::id()));
        let overlay = root.join("overlay");
        let home = wife_core::home::AppHome::from_root(&root).with_extra_model_dirs(vec![overlay.clone()]);
        let local = home.models_tts_dir().join("zonos3-mini-hf");
        let alternate = overlay.join("zonos3-mini-hf");
        assert_ne!(std::env::current_dir().unwrap(), root);
        let mut cfg = TtsManagerConfig::new(root.clone());
        cfg.model_dir = None;
        cfg.preload_all = false;
        for dir in [&local, &alternate] {
            std::fs::create_dir_all(dir).unwrap();
            for file in ["config.json", "model.safetensors"] {
                std::fs::write(dir.join(file), [1]).unwrap();
            }
        }
        std::fs::write(local.join("tokenizer.json"), []).unwrap();
        std::fs::write(alternate.join("tokenizer.json"), [1]).unwrap();
        assert_eq!(cfg.resolve_under(&home), alternate);
        std::fs::write(local.join("tokenizer.json"), [1]).unwrap();
        std::fs::write(local.join("studio_bundle.json"), b"{}").unwrap();
        let runtime = cfg.runtime_config(&home);
        assert_eq!(runtime.model_dir.as_ref(), Some(&local));
        if std::env::var_os("ZONOS3_STUDIO_BUNDLE").is_none() {
            assert_eq!(runtime.studio_bundle_path, Some(local.join("studio_bundle.json")));
        }
        let manager = TtsManager::new(cfg.clone());
        assert!(manager.start().unwrap());
        assert_eq!(manager.runtime.model_dir().unwrap(), local);
        assert!(!manager.runtime.is_loaded());
        assert!(!home.cache_dir().exists());
        cfg.model_dir = Some(alternate.clone());
        assert_eq!(cfg.resolved_model_dir(), alternate);
        cfg.model_dir = Some(root.join("absent"));
        assert!(!TtsManager::new(cfg).is_available());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn test_emotion_specs_and_controls() {
        let all = all_emotion_specs();
        assert_eq!(all.len(), 15);

        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/tts_manager_cjk.json")).unwrap();
        let aroused = emotion_spec("aroused");
        assert_eq!(aroused.label, fx["aroused_label"].as_str().unwrap());
        assert_eq!(aroused.scene, "close_cry_left");
        assert_eq!(aroused.asmr_scene, "asmr_nsfw_2cm_right");
        assert_eq!(aroused.controls.get("emotions.desirous"), Some(&1.6));
        assert_eq!(aroused.controls.get("texture.husky"), Some(&0.45));
        assert_eq!(aroused.steer_hold, 0.85);

        let aggrieved = emotion_spec("aggrieved");
        assert_eq!(aggrieved.controls.get("mood.valence"), Some(&-0.8));
        assert!(aggrieved.controls.get("emotions.happy").copied().unwrap_or(0.0) < 0.0);
        assert!(aggrieved.asmr_controls.is_some());

        let fallback = emotion_spec("unknown_emotion");
        assert_eq!(fallback.key, "general");

        let asmr = asmr_emotion_spec();
        assert_eq!(asmr.controls.get("delivery.whisper"), Some(&2.0));
        let again = asmr_emotion_spec();
        assert!(std::ptr::eq(asmr.label, again.label));
        assert!(std::ptr::eq(asmr.description, again.description));
    }

    #[test]
    fn test_four_emotional_vocal_categories_and_anti_jitter_anti_laugh() {
        // 1. Cover all 4 categories.
        let daily = vocal_presets_by_category(EmotionalVocalCategory::DailyNonverbal);
        let crying = vocal_presets_by_category(EmotionalVocalCategory::Crying);
        let nsfw_v = vocal_presets_by_category(EmotionalVocalCategory::NsfwVoice);
        let nsfw_asmr = vocal_presets_by_category(EmotionalVocalCategory::NsfwAsmr);
        assert_eq!(daily.len(), 6);
        assert_eq!(crying.len(), 3);
        assert_eq!(nsfw_v.len(), 3);
        assert_eq!(nsfw_asmr.len(), 3);

        // All 6 daily nonverbal presets are retrievable.
        for k in [
            "coquettish_hmm",
            "light_chuckle",
            "shy_breath",
            "aggrieved_hum",
            "soft_gasp",
            "gentle_sigh",
        ] {
            assert!(vocal_expression_preset(k).is_some(), "missing daily nonverbal preset {k}");
        }

        // 3. NSFW ASMR 2cm invariants: L9.attn source=19, distance 2.0cm, strict long-vowel anti-jitter.
        for p in &nsfw_asmr {
            assert!((p.distance_cm - 2.0).abs() < 1e-4);
            assert!(p.whisper_ja.enabled);
            assert_eq!(p.whisper_ja.source_index, 19);
            assert!(!p.laci.enabled); // Dual CFG and LACI are mutually exclusive.
            assert!(p.cadence.max_vowel_repeat <= 2);
        }
        let ear2cm = vocal_expression_preset("nsfw_asmr_whisper_2cm").unwrap();

        let mut opts = TtsOptions::default();
        apply_vocal_preset_to_options(&ear2cm, "left", &mut opts);
        assert_eq!(opts.scene, "asmr_nsfw_2cm_left");
        assert!(opts.asmr_mode);
        assert_eq!(opts.closeness, Some(1.0));
    }

    #[test]
    fn test_cue_audio_8_scenes_dedup_rotation_and_voice_switch_regen() {
        assert_eq!(all_cue_scene_specs().len(), 8);
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/tts_manager_cjk.json")).unwrap();
        let mut manifest = CharacterCueManifest::build_generation_plan(
            "hana",
            fx["lang_ja"].as_str().unwrap(),
            "ver=zonos3_v1|gen=0",
            "zonos3_v1",
            14,
        );
        assert_eq!(manifest.primary_language, "ja");
        // Retired non-Japanese language inputs are strictly pinned to JA.
        let legacy_zh = CharacterCueManifest::build_generation_plan(
            "hana",
            "zh",
            "ver=zonos3_v1|gen=0",
            "zonos3_v1",
            14,
        );
        assert_eq!(legacy_zh.primary_language, "ja");
        assert_eq!(legacy_zh.scenes["wake_greet"][0].text, manifest.scenes["wake_greet"][0].text);
        assert_eq!(manifest.scenes.len(), 8);
        // Initially un-synthesized (ready=false), requires generation.
        assert!(manifest.needs_regeneration("ver=zonos3_v1|gen=0"));

        for entries in manifest.scenes.values_mut() {
            assert_eq!(entries.len(), 14);
            for e in entries.iter_mut() {
                e.ready = true;
            }
        }
        assert!(!manifest.needs_regeneration("ver=zonos3_v1|gen=0"));
        // Voice switch or reroll changes signature and immediately requires regeneration.
        assert!(manifest.needs_regeneration("ver=zonos3_v2|gen=1"));

        // Shuffle-bag pseudo-random rotation: 42 draws (3 cycles), no consecutive duplicates, first cycle covers all 14 clips.
        let mut rotator = CueClipRotator::new(20261208);
        let mut prev_id = String::new();
        let mut first_cycle = std::collections::HashSet::new();
        for step in 0..42 {
            let picked = rotator
                .next_clip(&manifest, "ear_intimate_breath")
                .expect("should pick cue");
            assert_ne!(picked.clip_id, prev_id, "consecutive duplicate cue clip: {}", picked.clip_id);
            prev_id = picked.clip_id.clone();
            if step < 14 {
                first_cycle.insert(picked.clip_id.clone());
            }
        }
        assert_eq!(first_cycle.len(), 14);
    }

    #[test]
    fn test_voice_version_index_hana_rollback_and_pin_guard() {
        let tmp = std::env::temp_dir().join(format!(
            "wife_tts_ver_idx_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/tts_manager_cjk.json")).unwrap();
        let s = |k: &str| fx[k].as_str().unwrap();
        let mut index = VoiceVersionIndex::new("hana_sample");
        let hana_a = VoiceVersionEntry {
            version_id: "hana_orig_pace_a".into(),
            label: s("hana_a_label").into(),
            engine: "zonos3-mini-fullmr".into(),
            snapshot_rel_dir: "versions/hana_orig_pace_a".into(),
            pace_scale: 1.0,
            preview_text: s("hana_a_preview").into(),
            preview_rel_wav: Some("versions/hana_orig_pace_a/preview_greet.wav".into()),
            created_at: "2026-11-28T10:00:00+08:00".into(),
            pinned: true,
            notes: s("hana_a_notes").into(),
        };
        index.register_version(hana_a, true).unwrap();

        let hana_b = VoiceVersionEntry {
            version_id: "hana_ prefix_reroll_b".replace(' ', ""),
            label: s("hana_b_label").into(),
            engine: "zonos3-mini-fullmr".into(),
            snapshot_rel_dir: ".".into(),
            pace_scale: 0.96,
            preview_text: s("hana_b_preview").into(),
            preview_rel_wav: None,
            created_at: "2026-12-08T20:00:00+08:00".into(),
            pinned: false,
            notes: s("hana_b_notes").into(),
        };
        index.register_version(hana_b, true).unwrap();
        assert_eq!(index.active_version_id, "hana_prefix_reroll_b");

        // Pin guard: attempting to overwrite pinned original-pace take A must fail.
        let tamper = VoiceVersionEntry {
            version_id: "hana_orig_pace_a".into(),
            label: s("tamper_label").into(),
            engine: "zonos3-mini-fullmr".into(),
            snapshot_rel_dir: ".".into(),
            pace_scale: 1.2,
            preview_text: "test".into(),
            preview_rel_wav: None,
            created_at: "2026-12-08T21:00:00+08:00".into(),
            pinned: false,
            notes: String::new(),
        };
        assert!(index.register_version(tamper, false).is_err());

        // In-app rollback to take A increments generation to refresh cue pool and round-trips through disk.
        let gen_before = index.reroll_generation;
        let selected = index.select_version("hana_orig_pace_a").unwrap();
        assert_eq!(selected.pace_scale, 1.0);
        assert!(selected.preview_text.contains(s("hana_a_substr")));
        assert_eq!(index.reroll_generation, gen_before + 1);
        assert_eq!(
            index.resolved_active_voice_dir(&tmp),
            tmp.join("versions/hana_orig_pace_a")
        );

        index.save(&tmp).unwrap();
        let reloaded = VoiceVersionIndex::load_or_default(&tmp, "hana_sample").unwrap();
        assert_eq!(reloaded, index);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_in_process_tts_manager_and_game_mode_toggle() {
        let root = std::env::temp_dir().join("wife_tts_manager_test");
        let mut cfg = TtsManagerConfig::new(root.clone());
        assert_eq!(cfg.execution_mode(), Zonos3ExecutionMode::Auto);
        assert_eq!(cfg.cpu_threads, None);
        let expected_rel = crate::engines::model_downloader::slot_rel_dir("tts_engine").unwrap();
        assert!(cfg.resolved_model_dir().ends_with(&expected_rel));
        let voice_dir = root.join(r"data\characters\Wife\voice");
        cfg.voice_assets_dir = Some(voice_dir.clone());

        let mgr = TtsManager::new(cfg);
        assert_eq!(mgr.engine(), "zonos3-mini-rust-native");
        assert_eq!(mgr.voice_assets_dir(), Some(voice_dir));
        assert!(!mgr.is_game_coexist_mode());

        let stop = AtomicBool::new(false);
        mgr.set_game_coexist_mode(true, &stop).unwrap();
        assert!(mgr.is_game_coexist_mode());
        assert!(mgr.runtime.is_game_mode());
        assert_eq!(mgr.runtime.stats().vram_bytes_used, 0);

        mgr.set_game_coexist_mode(false, &stop).unwrap();
        assert!(!mgr.is_game_coexist_mode());
        assert!(!mgr.runtime.is_game_mode());

        // Readiness probe succeeds on 3rd tick
        let mut ticks = 0;
        let ok = TtsManager::wait_until_ready_with(
            Duration::from_millis(50),
            Duration::ZERO,
            || true,
            || {
                ticks += 1;
                ticks >= 3
            },
        );
        assert!(ok);
        assert_eq!(ticks, 3);

        // Process died -> returns false immediately
        let dead = TtsManager::wait_until_ready_with(
            Duration::from_millis(50),
            Duration::ZERO,
            || false,
            || true,
        );
        assert!(!dead);
    }

    #[test]
    fn voice_mix_allows_aroused_as_secondary_layer() {
        let mut ctrl = wife_mind::protocol::Control::default();
        ctrl.tts_emotion = "affectionate".into();
        ctrl.voice_layers = vec![("affectionate".into(), 0.9), ("aroused".into(), 0.6)];
        let mixed = voice_mix(&ctrl, true);
        let secondary = mixed["secondary"]
            .as_object()
            .expect("secondary controls map");
        assert!(
            !secondary.is_empty(),
            "aroused must participate in secondary voice blending: {mixed}"
        );
        assert!(
            mixed["weight"].as_f64().unwrap_or(0.0) > 0.0,
            "secondary blend weight must be positive: {mixed}"
        );
    }
}
