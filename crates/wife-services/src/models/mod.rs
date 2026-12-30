//! Layer 0 (`models`): Pure capability traits and 1-model-1-module in-process runners.
//!
//! Strictly acyclic leaf layer: ZERO imports of `drivers/`, `senses/`, `outputs/`,
//! `mind_loop/`, or `bootstrap`.

pub mod asr_guard;
pub mod asr_qwen3;
pub mod asr_sensevoice;
pub mod audio_ced;
pub mod audio_dsp;
pub mod audio_gemma4_e4b;
#[cfg(not(cpu_only))]
pub mod brain_qwen4;
pub mod catalog;
pub mod downloader;
pub mod embed_gemma2;
pub mod gpu_mem;
pub mod native;
pub mod rgb_frame;
pub mod ser_emotion2vec;
pub mod speaker_campplus;
pub mod timing;
pub mod traits;
pub mod tts_zonos3;
pub mod turn_livekit;
pub mod turn_sense;
pub mod vad_firered;
pub mod vision_ocr;
pub mod vision_siglip2;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Result};
use wife_core::cpu_topology::CpuLane;
use wife_infer::cpu_simd::{ECoreThreadPool, WorkerLane};
use wife_infer::onnx_simd::NativeOnnxSession;

use self::asr_qwen3::{Qwen3AsrOnnx, Qwen3AsrPaths, QWEN3_ASR_CATALOG_SLOT};
use self::asr_sensevoice::SenseVoiceOrt;
use self::audio_ced::{CedAudioTagger, CED_CATALOG_SLOT};
use self::downloader::{embedded_catalog, ModelCatalog};
use self::ser_emotion2vec::{Emotion2VecOrt, EMOTION2VEC_CATALOG_SLOT};
use self::speaker_campplus::CamPlusPlusOrt;
use self::turn_livekit::{LiveKitTurnOrt, LiveKitTurnPaths};
use self::turn_sense::TurnSenseOrt;
use self::vad_firered::FireRedVadOrt;

#[inline]
fn to_worker_lane(lane: CpuLane) -> WorkerLane {
    match lane {
        CpuLane::Realtime => WorkerLane::Realtime,
        CpuLane::Background => WorkerLane::Background,
    }
}

/// Load a static-graph ONNX model directly onto `wife_infer::onnx_simd::NativeOnnxSession`
/// bound to the requested `CpuLane` (`Realtime` P-cores or `Background` E-cores, 0 VRAM).
pub fn load_onnx_session(
    model_path: impl AsRef<Path>,
    lane: CpuLane,
    intra_threads: usize,
) -> Result<NativeOnnxSession> {
    let model_path = model_path.as_ref();
    if !model_path.is_file() {
        bail!("ONNX model file not found: {}", model_path.display());
    }
    let worker_lane = to_worker_lane(lane);
    let pool = if intra_threads <= 1 {
        Arc::new(ECoreThreadPool::new_for_lane(worker_lane, Some(1)))
    } else {
        Arc::clone(ECoreThreadPool::global_for_lane(worker_lane))
    };
    NativeOnnxSession::load_with_pool(model_path, pool)
}

/// Dynamically resolved paths for all native CPU ONNX speech / VAD / turn / speaker / SER / tagging models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeAsrPaths {
    pub firered_vad_onnx: PathBuf,
    pub turnsense_onnx: PathBuf,
    pub turnsense_mvn: PathBuf,
    pub livekit_turn_onnx: PathBuf,
    pub livekit_turn_tokenizer: PathBuf,
    pub livekit_turn_languages: PathBuf,
    pub sensevoice_onnx: PathBuf,
    pub sensevoice_tokens: PathBuf,
    pub sensevoice_mvn: PathBuf,
    pub qwen3_asr_dir: PathBuf,
    pub campplus_onnx: PathBuf,
    pub ced_audio_onnx: PathBuf,
    pub emotion2vec_onnx: PathBuf,
    pub speaker_dir: PathBuf,
    pub phone_speaker_dir: PathBuf,
}

fn env_override(var: &str, fallback: PathBuf) -> PathBuf {
    match std::env::var(var) {
        Ok(val) if !val.trim().is_empty() => PathBuf::from(val.trim()),
        _ => fallback,
    }
}

fn catalog_asset_path(
    catalog: &ModelCatalog,
    models_root: &Path,
    slot: &str,
    suffix: &str,
) -> Option<PathBuf> {
    let entry = catalog.entries.iter().find(|e| e.slot.0 == slot)?;
    let file = entry
        .files
        .iter()
        .find(|f| f.rel_path.ends_with(suffix))
        .or_else(|| entry.files.first())?;
    Some(models_root.join(&entry.rel_dir).join(&file.rel_path))
}

impl NativeAsrPaths {
    /// Resolves all model paths strictly from `downloader::embedded_catalog()` + `AppHome`.
    pub fn from_base_dir(base_dir: impl AsRef<Path>) -> Self {
        let home = wife_core::home::AppHome::from_root(base_dir.as_ref());
        let models = home.models_dir();
        let speakers = home.speakers_dir().join("master");
        let catalog = embedded_catalog().expect("embedded model_catalog.json must be valid");

        let firered_vad_onnx = catalog_asset_path(&catalog, &models, "asr_vad", ".onnx")
            .expect("catalog missing asr_vad ONNX");
        let turnsense_onnx = catalog_asset_path(&catalog, &models, "asr_turn", ".onnx")
            .expect("catalog missing asr_turn ONNX");
        let turnsense_mvn = catalog_asset_path(&catalog, &models, "asr_turn", ".mvn")
            .expect("catalog missing asr_turn MVN");
        let livekit_turn_onnx =
            catalog_asset_path(&catalog, &models, "asr_turn_semantic", ".onnx")
                .expect("catalog missing asr_turn_semantic ONNX");
        let livekit_turn_tokenizer =
            catalog_asset_path(&catalog, &models, "asr_turn_semantic", "tokenizer.json")
                .expect("catalog missing asr_turn_semantic tokenizer");
        let livekit_turn_languages =
            catalog_asset_path(&catalog, &models, "asr_turn_semantic", "languages.json")
                .expect("catalog missing asr_turn_semantic languages");
        let sensevoice_onnx = catalog_asset_path(&catalog, &models, "asr_streaming", ".onnx")
            .expect("catalog missing asr_streaming ONNX");
        let sensevoice_tokens = catalog_asset_path(&catalog, &models, "asr_streaming", ".txt")
            .expect("catalog missing asr_streaming tokens");
        let sensevoice_mvn = catalog
            .entries
            .iter()
            .find(|e| e.slot.0 == "asr_streaming")
            .and_then(|e| {
                e.files
                    .iter()
                    .find(|f| f.rel_path.ends_with(".mvn"))
                    .map(|f| models.join(&e.rel_dir).join(&f.rel_path))
                    .or_else(|| {
                        turnsense_mvn
                            .file_name()
                            .map(|fname| models.join(&e.rel_dir).join(fname))
                    })
            })
            .expect("catalog missing asr_streaming entry");
        let qwen3_asr_dir = catalog
            .entries
            .iter()
            .find(|e| e.slot.0 == QWEN3_ASR_CATALOG_SLOT)
            .map(|e| models.join(&e.rel_dir))
            .expect("catalog missing asr_high_accuracy entry");
        let campplus_onnx = catalog_asset_path(&catalog, &models, "asr_speaker", ".onnx")
            .expect("catalog missing asr_speaker ONNX");
        let ced_audio_onnx = catalog_asset_path(&catalog, &models, CED_CATALOG_SLOT, ".onnx")
            .expect("catalog missing asr_audio_tagging ONNX");
        let emotion2vec_onnx =
            catalog_asset_path(&catalog, &models, EMOTION2VEC_CATALOG_SLOT, ".onnx")
                .expect("catalog missing asr_ser ONNX");
        let speaker_dir = speakers.join("campplus");
        let phone_speaker_dir = speakers.join("campplus-phone");

        Self {
            firered_vad_onnx,
            turnsense_onnx,
            turnsense_mvn,
            livekit_turn_onnx,
            livekit_turn_tokenizer,
            livekit_turn_languages,
            sensevoice_onnx,
            sensevoice_tokens,
            sensevoice_mvn,
            qwen3_asr_dir,
            campplus_onnx,
            ced_audio_onnx,
            emotion2vec_onnx,
            speaker_dir,
            phone_speaker_dir,
        }
    }

    /// Resolves paths from `base_dir`, honoring per-model `WIFE_*` environment overrides.
    pub fn from_env_or_base(base_dir: impl AsRef<Path>) -> Self {
        Self::from_home(&wife_core::home::AppHome::from_root(base_dir.as_ref()))
    }

    fn from_home(home: &wife_core::home::AppHome) -> Self {
        let mut p = Self::from_base_dir(home.root());
        let models = home.models_dir();
        if !home.extra_model_dirs().is_empty() {
            for asset in [
                &mut p.firered_vad_onnx,
                &mut p.turnsense_onnx,
                &mut p.turnsense_mvn,
                &mut p.livekit_turn_onnx,
                &mut p.livekit_turn_tokenizer,
                &mut p.livekit_turn_languages,
                &mut p.sensevoice_onnx,
                &mut p.sensevoice_tokens,
                &mut p.sensevoice_mvn,
                &mut p.campplus_onnx,
                &mut p.ced_audio_onnx,
                &mut p.emotion2vec_onnx,
            ] {
                if let Ok(relative) = asset.strip_prefix(&models) {
                    if let Some(found) = home.find_model_path(relative) {
                        *asset = found;
                    }
                }
            }
            if let Ok(rel_dir) = p.qwen3_asr_dir.strip_prefix(&models) {
                if let Some(found_cfg) = home.find_model_path(rel_dir.join("config.json")) {
                    if let Some(parent) = found_cfg.parent() {
                        p.qwen3_asr_dir = parent.to_path_buf();
                    }
                }
            }
        }
        p.firered_vad_onnx = env_override("WIFE_FIRERED_VAD_ONNX", p.firered_vad_onnx);
        p.turnsense_onnx = env_override("WIFE_TURNSENSE_ONNX", p.turnsense_onnx);
        p.turnsense_mvn = env_override("WIFE_TURNSENSE_MVN", p.turnsense_mvn);
        p.livekit_turn_onnx = env_override("WIFE_LIVEKIT_TURN_ONNX", p.livekit_turn_onnx);
        p.livekit_turn_tokenizer =
            env_override("WIFE_LIVEKIT_TURN_TOKENIZER", p.livekit_turn_tokenizer);
        p.livekit_turn_languages =
            env_override("WIFE_LIVEKIT_TURN_LANGUAGES", p.livekit_turn_languages);
        p.sensevoice_onnx = env_override("WIFE_SENSEVOICE_ONNX", p.sensevoice_onnx);
        p.sensevoice_tokens = env_override("WIFE_SENSEVOICE_TOKENS", p.sensevoice_tokens);
        p.sensevoice_mvn = env_override("WIFE_SENSEVOICE_MVN", p.sensevoice_mvn);
        p.qwen3_asr_dir = env_override("WIFE_QWEN3_ASR_DIR", p.qwen3_asr_dir);
        p.campplus_onnx = env_override("WIFE_CAMPPLUS_ONNX", p.campplus_onnx);
        p.ced_audio_onnx = env_override("WIFE_CED_AUDIO_ONNX", p.ced_audio_onnx);
        p.emotion2vec_onnx = env_override("WIFE_EMOTION2VEC_ONNX", p.emotion2vec_onnx);
        p.speaker_dir = env_override("WIFE_SPEAKER_DIR", p.speaker_dir);
        p.phone_speaker_dir = env_override("WIFE_PHONE_SPEAKER_DIR", p.phone_speaker_dir);
        p
    }
}

impl Default for NativeAsrPaths {
    fn default() -> Self {
        let root = ["WIFE_ASR_BASE_DIR", "WIFE_BASE_DIR"]
            .into_iter()
            .find_map(|key| {
                std::env::var(key)
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| PathBuf::from(s.trim()))
            });
        let home =
            wife_core::home::AppHome::resolve(root.as_deref()).expect("portable application home");
        Self::from_home(&home)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AssetIdentity(Vec<(PathBuf, Option<(u64, std::time::SystemTime)>)>);

impl AssetIdentity {
    fn read(paths: &[&Path]) -> Self {
        Self(
            paths
                .iter()
                .map(|path| {
                    let metadata = path
                        .metadata()
                        .ok()
                        .and_then(|m| Some((m.len(), m.modified().ok()?)));
                    (path.to_path_buf(), metadata)
                })
                .collect(),
        )
    }
}

struct SpeechGraph<T> {
    loaded: parking_lot::Mutex<Option<(AssetIdentity, Arc<T>)>>,
}

impl<T> Default for SpeechGraph<T> {
    fn default() -> Self {
        Self {
            loaded: parking_lot::Mutex::default(),
        }
    }
}

impl<T> SpeechGraph<T> {
    fn acquire(&self, paths: &[&Path], load: impl FnOnce() -> Result<T>) -> Result<Arc<T>> {
        let mut current = self.loaded.lock();
        let identity = AssetIdentity::read(paths);
        if let Some((key, graph)) = current.as_ref() {
            if *key == identity {
                return Ok(Arc::clone(graph));
            }
        }
        *current = None;
        let graph = Arc::new(load()?);
        anyhow::ensure!(
            AssetIdentity::read(paths) == identity,
            "ASR assets changed during load"
        );
        *current = Some((identity, Arc::clone(&graph)));
        Ok(graph)
    }
}

/// Process-local shared CPU speech ONNX model registry (weight sharing across captures, 0 VRAM).
#[derive(Default)]
pub struct SpeechModels {
    overlays: parking_lot::RwLock<Vec<PathBuf>>,
    vad: SpeechGraph<NativeOnnxSession>,
    turnsense: SpeechGraph<TurnSenseOrt>,
    livekit_turn: SpeechGraph<LiveKitTurnOrt>,
    sensevoice: SpeechGraph<SenseVoiceOrt>,
    qwen3_asr: SpeechGraph<Qwen3AsrOnnx>,
    speaker: SpeechGraph<CamPlusPlusOrt>,
    ced: SpeechGraph<CedAudioTagger>,
    emotion2vec: SpeechGraph<Emotion2VecOrt>,
}

impl SpeechModels {
    pub fn set_overlays(&self, paths: Vec<PathBuf>) {
        *self.overlays.write() = paths;
    }

    pub fn paths(&self, root: &Path) -> NativeAsrPaths {
        let home = wife_core::home::AppHome::from_root(root)
            .with_extra_model_dirs(self.overlays.read().clone());
        NativeAsrPaths::from_home(&home)
    }

    pub fn vad_session(&self, paths: &NativeAsrPaths) -> Result<Arc<NativeOnnxSession>> {
        self.vad.acquire(&[&paths.firered_vad_onnx], || {
            anyhow::ensure!(paths.firered_vad_onnx.is_file(), "FireRedVAD unavailable");
            // 1-thread VAD executes inline on caller thread (0 extra background OS threads).
            load_onnx_session(&paths.firered_vad_onnx, CpuLane::Realtime, 1)
        })
    }

    pub fn vad_instance(&self, paths: &NativeAsrPaths) -> Result<FireRedVadOrt> {
        Ok(FireRedVadOrt::from_session(self.vad_session(paths)?))
    }

    pub fn turnsense(&self, paths: &NativeAsrPaths) -> Result<Arc<TurnSenseOrt>> {
        self.turnsense
            .acquire(&[&paths.turnsense_onnx, &paths.turnsense_mvn], || {
                anyhow::ensure!(
                    paths.turnsense_onnx.is_file() && paths.turnsense_mvn.is_file(),
                    "TurnSense unavailable"
                );
                TurnSenseOrt::load(&paths.turnsense_onnx, &paths.turnsense_mvn)
            })
    }

    pub fn livekit_turn(&self, paths: &NativeAsrPaths) -> Result<Arc<LiveKitTurnOrt>> {
        self.livekit_turn.acquire(
            &[
                &paths.livekit_turn_onnx,
                &paths.livekit_turn_tokenizer,
                &paths.livekit_turn_languages,
            ],
            || {
                anyhow::ensure!(
                    paths.livekit_turn_onnx.is_file()
                        && paths.livekit_turn_tokenizer.is_file()
                        && paths.livekit_turn_languages.is_file(),
                    "LiveKit Turn unavailable"
                );
                let lk_paths = LiveKitTurnPaths {
                    model_onnx: paths.livekit_turn_onnx.clone(),
                    tokenizer_json: paths.livekit_turn_tokenizer.clone(),
                    languages_json: paths.livekit_turn_languages.clone(),
                };
                let threads = ECoreThreadPool::global().worker_count().max(2);
                LiveKitTurnOrt::load(&lk_paths, threads)
            },
        )
    }

    pub fn sensevoice(&self, paths: &NativeAsrPaths) -> Result<Arc<SenseVoiceOrt>> {
        self.sensevoice.acquire(
            &[
                &paths.sensevoice_onnx,
                &paths.sensevoice_tokens,
                &paths.sensevoice_mvn,
            ],
            || {
                anyhow::ensure!(
                    paths.sensevoice_onnx.is_file() && paths.sensevoice_tokens.is_file(),
                    "SenseVoice unavailable"
                );
                let threads = ECoreThreadPool::global().worker_count().max(2);
                SenseVoiceOrt::load(
                    &paths.sensevoice_onnx,
                    &paths.sensevoice_tokens,
                    Some(&paths.sensevoice_mvn),
                    threads,
                )
            },
        )
    }

    pub fn qwen3_asr(&self, paths: &NativeAsrPaths) -> Result<Arc<Qwen3AsrOnnx>> {
        let q_paths = Qwen3AsrPaths::from_dir(&paths.qwen3_asr_dir);
        self.qwen3_asr.acquire(
            &[
                &q_paths.config_json,
                &q_paths.tokenizer_json,
                &q_paths.encoder_onnx,
                &q_paths.decoder_onnx,
                &q_paths.embed_tokens_bin,
            ],
            || {
                anyhow::ensure!(
                    q_paths.is_complete(),
                    "Qwen3-ASR-0.6B ONNX assets unavailable"
                );
                let threads = ECoreThreadPool::global().worker_count().max(2);
                Qwen3AsrOnnx::load(&q_paths, threads)
            },
        )
    }

    pub fn speaker(&self, paths: &NativeAsrPaths) -> Result<Arc<CamPlusPlusOrt>> {
        self.speaker.acquire(&[&paths.campplus_onnx], || {
            anyhow::ensure!(
                paths.campplus_onnx.is_file(),
                "WeSpeaker CAM++ unavailable"
            );
            CamPlusPlusOrt::load(&paths.campplus_onnx)
        })
    }

    pub fn ced(&self, paths: &NativeAsrPaths) -> Result<Arc<CedAudioTagger>> {
        self.ced.acquire(&[&paths.ced_audio_onnx], || {
            anyhow::ensure!(
                paths.ced_audio_onnx.is_file(),
                "CED audio tagger unavailable"
            );
            let threads = ECoreThreadPool::global().worker_count().max(2);
            CedAudioTagger::load(&paths.ced_audio_onnx, threads)
        })
    }

    pub fn emotion2vec(&self, paths: &NativeAsrPaths) -> Result<Arc<Emotion2VecOrt>> {
        self.emotion2vec.acquire(&[&paths.emotion2vec_onnx], || {
            anyhow::ensure!(
                paths.emotion2vec_onnx.is_file(),
                "emotion2vec+ Large unavailable"
            );
            let threads = ECoreThreadPool::global().worker_count().max(2);
            Emotion2VecOrt::load(&paths.emotion2vec_onnx, threads)
        })
    }
}

/// VAD state and turn history are local to each capture source.
pub struct NativeAsrPipeline {
    pub vad: parking_lot::Mutex<FireRedVadOrt>,
    pub turnsense: Arc<TurnSenseOrt>,
    pub models: Arc<SpeechModels>,
    pub paths: NativeAsrPaths,
}

impl NativeAsrPipeline {
    pub fn load_default() -> Result<Self> {
        Self::load_from_paths(&NativeAsrPaths::default())
    }

    pub fn load_from_base_dir(base_dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_from_paths(&NativeAsrPaths::from_env_or_base(base_dir))
    }

    pub fn load_from_paths(paths: &NativeAsrPaths) -> Result<Self> {
        Self::load_with_models(paths, Arc::default())
    }

    pub(crate) fn load_with_models(
        paths: &NativeAsrPaths,
        models: Arc<SpeechModels>,
    ) -> Result<Self> {
        let vad = models.vad_instance(paths)?;
        let turnsense = models.turnsense(paths)?;
        Ok(Self {
            vad: parking_lot::Mutex::new(vad),
            turnsense,
            models,
            paths: paths.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::audio_dsp::load_wav_mono_16k_f32;
    use crate::models::vad_firered::VAD_CHUNK_SAMPLES;

    #[test]
    fn load_onnx_session_rejects_missing_file_on_both_lanes() {
        let missing = Path::new("nonexistent_wife_onnx_model_file.onnx");
        assert!(load_onnx_session(missing, CpuLane::Realtime, 1).is_err());
        assert!(load_onnx_session(missing, CpuLane::Background, 2).is_err());
    }

    #[test]
    fn voicehost_model_overlay_never_redirects_writable_templates() {
        let tmp = std::env::temp_dir().join(format!(
            "wife_overlay_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let root = tmp.join("app");
        let overlay = tmp.join("shared");
        let rel = Path::new("asr").join("firered-vad").join("model.onnx");
        std::fs::create_dir_all(overlay.join(rel.parent().unwrap())).unwrap();
        std::fs::write(overlay.join(&rel), b"x").unwrap();
        let models = SpeechModels::default();
        models.set_overlays(vec![overlay.clone()]);
        let paths = models.paths(&root);
        assert_eq!(paths.firered_vad_onnx, overlay.join(rel));
        assert!(paths.speaker_dir.starts_with(&root));
        assert!(paths.phone_speaker_dir.starts_with(&root));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn voicehost_graphs_coalesce_and_retry_asset_changes() {
        let tmp = std::env::temp_dir().join(format!(
            "wife_graph_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let asset = tmp.join("a.onnx");
        std::fs::write(&asset, b"1").unwrap();
        let cache = SpeechGraph::<usize>::default();
        let mut loads = 0usize;
        let first = cache
            .acquire(&[&asset], || {
                loads += 1;
                Ok(loads)
            })
            .unwrap();
        let second = cache
            .acquire(&[&asset], || {
                loads += 1;
                Ok(loads)
            })
            .unwrap();
        assert!(Arc::ptr_eq(&first, &second) && loads == 1);
        std::fs::write(&asset, b"12").unwrap();
        let third = cache
            .acquire(&[&asset], || {
                loads += 1;
                Ok(loads)
            })
            .unwrap();
        assert_eq!(*third, 2);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    #[ignore = "requires local ONNX models and WIFE_SPEECH_TEST_WAV"]
    fn real_shared_speech_graphs_keep_captures_independent() -> Result<()> {
        let root = std::env::var_os("WIFE_ASR_BASE_DIR")
            .or_else(|| std::env::var_os("WIFE_BASE_DIR"))
            .map(PathBuf::from)
            .ok_or_else(|| anyhow::anyhow!("set WIFE_ASR_BASE_DIR or WIFE_BASE_DIR"))?;
        let wav = PathBuf::from(
            std::env::var_os("WIFE_SPEECH_TEST_WAV")
                .ok_or_else(|| anyhow::anyhow!("set WIFE_SPEECH_TEST_WAV"))?,
        );
        let pcm = load_wav_mono_16k_f32(&wav)?;
        let models = Arc::new(SpeechModels::default());
        let paths = models.paths(&root);
        let first = NativeAsrPipeline::load_with_models(&paths, Arc::clone(&models))?;
        let second = NativeAsrPipeline::load_with_models(&paths, Arc::clone(&models))?;
        assert!(Arc::ptr_eq(&first.turnsense, &second.turnsense));
        assert!(Arc::ptr_eq(
            &models.sensevoice(&paths)?,
            &models.sensevoice(&paths)?
        ));
        assert!(Arc::ptr_eq(
            &models.speaker(&paths)?,
            &models.speaker(&paths)?
        ));
        assert!(Arc::ptr_eq(&models.ced(&paths)?, &models.ced(&paths)?));
        assert!(Arc::ptr_eq(
            &models.vad_session(&paths)?,
            &models.vad_session(&paths)?
        ));

        let mut speech_probs = Vec::new();
        let mut silence_probs = Vec::new();
        for chunk in pcm.chunks(VAD_CHUNK_SAMPLES).take(40) {
            speech_probs.push(first.vad.lock().process_chunk_512(chunk)?);
            silence_probs.push(second.vad.lock().process_chunk_512(&[0.0; VAD_CHUNK_SAMPLES])?);
        }
        let max_speech = speech_probs.into_iter().fold(0.0f32, f32::max);
        let max_silence = silence_probs.into_iter().fold(0.0f32, f32::max);
        assert!(max_speech > 0.5 && max_silence < 0.2);

        let a = Arc::clone(&models);
        let b = Arc::clone(&models);
        let pa = paths.clone();
        let pb = paths.clone();
        let pcm_a = pcm.clone();
        let pcm_b = pcm;
        let ha = std::thread::spawn(move || a.sensevoice(&pa)?.transcribe(&pcm_a, "auto", true));
        let hb = std::thread::spawn(move || b.sensevoice(&pb)?.transcribe(&pcm_b, "auto", true));
        let ra = ha.join().unwrap()?;
        let rb = hb.join().unwrap()?;
        assert_eq!(ra.text, rb.text);
        Ok(())
    }

    #[test]
    fn test_native_asr_paths_dynamic_base_dir_resolution() {
        let fake_root = PathBuf::from("base");
        let models = fake_root.join("models/asr");
        let ts_dir = models.join("turnsense-v1.1");
        let sv_dir = models.join("sensevoice-onnx");
        let paths = NativeAsrPaths::from_base_dir(&fake_root);
        assert_eq!(paths.firered_vad_onnx, models.join("firered-vad/model.onnx"));
        assert_eq!(paths.sensevoice_mvn, sv_dir.join("am.mvn"));
        assert_eq!(paths.turnsense_onnx, ts_dir.join("model_int8.onnx"));
        assert_eq!(paths.turnsense_mvn, ts_dir.join("am.mvn"));
        assert_eq!(paths.livekit_turn_onnx, models.join("livekit-turn/model_q8.onnx"));
        assert_eq!(paths.sensevoice_onnx, sv_dir.join("model.int8.onnx"));
        assert_eq!(paths.sensevoice_tokens, sv_dir.join("tokens.txt"));
        assert_eq!(paths.qwen3_asr_dir, models.join("qwen3-asr-0.6b-onnx"));
        assert_eq!(paths.speaker_dir, fake_root.join("speakers/master/campplus"));
        assert_eq!(paths.campplus_onnx, models.join("campplus/campplus.onnx"));
        assert_eq!(
            paths.emotion2vec_onnx,
            models.join("emotion2vec-plus-large/emotion2vec_plus_large.onnx")
        );

        let catalog = embedded_catalog().unwrap();
        let catalog_file = |slot: &str, idx: usize| -> PathBuf {
            let entry = catalog.entries.iter().find(|e| e.slot.0 == slot).unwrap();
            fake_root
                .join("models")
                .join(&entry.rel_dir)
                .join(&entry.files[idx].rel_path)
        };
        assert_eq!(paths.firered_vad_onnx, catalog_file("asr_vad", 0));
        assert_eq!(paths.sensevoice_onnx, catalog_file("asr_streaming", 0));
        assert_eq!(paths.sensevoice_tokens, catalog_file("asr_streaming", 1));
        assert_eq!(paths.turnsense_onnx, catalog_file("asr_turn", 0));
        assert_eq!(paths.turnsense_mvn, catalog_file("asr_turn", 1));
        assert_eq!(paths.livekit_turn_onnx, catalog_file("asr_turn_semantic", 0));
        assert_eq!(paths.campplus_onnx, catalog_file("asr_speaker", 0));
        assert_eq!(paths.ced_audio_onnx, catalog_file("asr_audio_tagging", 0));
        assert_eq!(paths.emotion2vec_onnx, catalog_file("asr_ser", 0));
    }
}
