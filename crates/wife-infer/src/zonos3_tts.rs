//! In-process native Rust `Zonos3-Mini` TTS engine (T2 Wave E3).
//!
//! Replaces the legacy external HTTP TTS daemon and speaker extractor
//! with a single zero-subprocess, zero-HTTP engine directly inside `wife-infer`:
//!   - Zero-bloat read-only `mmap` Safetensors loader (`model.safetensors`, `voices.safetensors`)
//!   - SuperBPE `tokenizer.json` encoder (byte-level BPE + BOS/EOS template)
//!   - Native `whisper_ja.json` (`source_index=19`) & optional `studio_bundle` `.npy` steering
//!   - `Zonos3MiniLM` (11 layers: 8 GDN + 3 GQA + Dense L0 + MoE 64e top-2 L1..L10)
//!   - `Zonos3MiniCodec` (Keep2_plain RVQ + 5-stage Moss + dual-res iSTFT 736/2208 + sinc 44160->44100)
//!   - True chunked streaming decode (`synthesize_stream`) with millisecond atomic cancel
//!   - `Zonos3MiniSpeakerEncoder` (Kaldi 80-bin Fbank + MECT-B2 + ASTP -> 192-d speaker embedding)
//!   - CPU execution with runtime SIMD selection and no device allocations

mod prefix;
mod speaker;
use prefix::{VoiceInput, VoiceStart};
use speaker::FeatureMap;
pub use speaker::{trim_leading_silence, ReferenceSilenceTrimConfig, TrimSilenceOutcome};

use std::collections::{BinaryHeap, HashMap};
use std::f32::consts::PI as PI_F32;
use std::f64::consts::PI as PI_F64;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use parking_lot::Mutex;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cpu_simd::experts::{ExpertProjection, ExpertRows};
use crate::cpu_simd::{
    bf16_to_f32, dot_f32_simd, gelu_erf_f32_simd, gelu_tanh_f32_simd, gemm_bf16_f32_par,
    gemm_f32_f32_par, gemv_bf16_f32_par, has_avx2_fma, layer_norm_f32_simd, rms_norm_f32_simd,
    project_channels, softmax_f32_simd, ECoreThreadPool, FftPlanF32,
};

pub const ZONOS3_SAMPLE_RATE: u32 = 44_100;
/// Bounds for cross-clause `decode_context` acoustic codec bridging (12-20 frames).
pub const ZONOS3_BRIDGE_MIN_FRAMES: usize = 12;
pub const ZONOS3_BRIDGE_DEFAULT_FRAMES: usize = 16;
pub const ZONOS3_BRIDGE_MAX_FRAMES: usize = 20;
pub const ZONOS3_INTERNAL_RATE: u32 = 44_160;
pub const ZONOS3_FRAME_HOP_SAMPLES: usize = 2_940;

/// Single source of truth for the `tts_engine` relative directory under `<AppHome>/models/`,
/// parsed directly from `resources/model_catalog.json`.
pub fn zonos3_catalog_rel_dir() -> &'static str {
    static REL_DIR: OnceLock<String> = OnceLock::new();
    REL_DIR
        .get_or_init(|| {
            let parsed: Value = serde_json::from_str(include_str!("../../../resources/model_catalog.json"))
                .expect("valid resources/model_catalog.json");
            parsed["entries"]
                .as_array()
                .and_then(|entries| {
                    entries
                        .iter()
                        .find(|e| e.get("slot").and_then(Value::as_str) == Some("tts_engine"))
                        .and_then(|e| e.get("rel_dir").and_then(Value::as_str))
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                })
                .expect("model_catalog.json must define tts_engine.rel_dir")
        })
        .as_str()
}

fn safetensors_header_payload_bytes(path: &Path) -> Result<u64> {
    use std::io::Read;
    let mut file = File::open(path)
        .with_context(|| format!("open safetensors header {}", path.display()))?;
    let file_len = file
        .metadata()
        .with_context(|| format!("stat safetensors {}", path.display()))?
        .len();
    ensure!(file_len >= 8, "truncated safetensors header: {}", path.display());
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let hdr_len = u64::from_le_bytes(len_buf);
    let data_base = 8u64
        .checked_add(hdr_len)
        .context("safetensors header length overflow")?;
    ensure!(
        data_base <= file_len,
        "safetensors header exceeds file size: {}",
        path.display()
    );
    let hdr_usize = usize::try_from(hdr_len).context("safetensors header length exceeds usize")?;
    let mut hdr_bytes = vec![0u8; hdr_usize];
    file.read_exact(&mut hdr_bytes)?;
    let hdr_val: Value = serde_json::from_slice(&hdr_bytes)
        .with_context(|| format!("parse safetensors header {}", path.display()))?;
    let obj = hdr_val
        .as_object()
        .context("safetensors header must be a JSON object")?;
    let mut total = 0u64;
    for (name, v) in obj {
        if name == "__metadata__" {
            continue;
        }
        let offs = v
            .get("data_offsets")
            .and_then(Value::as_array)
            .with_context(|| format!("tensor {name} missing data_offsets"))?;
        ensure!(offs.len() == 2, "tensor {name} data_offsets must have 2 entries");
        let start = offs[0]
            .as_u64()
            .with_context(|| format!("tensor {name} invalid start offset"))?;
        let end = offs[1]
            .as_u64()
            .with_context(|| format!("tensor {name} invalid end offset"))?;
        ensure!(start <= end, "tensor {name} reversed offsets: {start} > {end}");
        total = total
            .checked_add(end - start)
            .context("safetensors payload byte sum overflow")?;
    }
    Ok(total)
}

/// Dynamically compute exact Zonos3 weight bytes directly from `model.safetensors`
/// (and optional `voices.safetensors`) headers with zero static VRAM safety buffers.
pub fn estimate_zonos3_weight_bytes(model_dir: &Path) -> Result<u64> {
    let mut total = safetensors_header_payload_bytes(&model_dir.join("model.safetensors"))?;
    let voices = model_dir.join("voices.safetensors");
    if voices.is_file() {
        total = total
            .checked_add(safetensors_header_payload_bytes(&voices)?)
            .context("zonos3 weight bytes overflow")?;
    }
    Ok(total)
}

/// Query live free GPU VRAM in bytes via DXGI (`IDXGIAdapter3`) or CUDA (`cuMemGetInfo_v2`).
pub fn query_live_free_vram_bytes() -> Option<u64> {
    if let Some((budget, current_usage)) = crate::vram_guard::query_dxgi_video_memory_info() {
        return Some(budget.saturating_sub(current_usage));
    }
    #[cfg(not(cpu_only))]
    if let Ok((free, _total)) = crate::vmm::VmmPool::query_vram_info() {
        return Some(free as u64);
    }
    None
}

/// Returns `true` when the exact Zonos3 safetensors weight footprint fits within live free VRAM
/// (zero static VRAM reserve margin).
pub fn zonos3_fits_live_vram(model_dir: &Path) -> Result<bool> {
    let required = estimate_zonos3_weight_bytes(model_dir)?;
    Ok(query_live_free_vram_bytes().is_some_and(|free| free >= required))
}

// -- Public configuration & telemetry ----------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Zonos3ExecutionMode {
    /// Choose the fastest compiled backend supported by this CPU.
    #[default]
    Auto,
    /// Strictly 0 VRAM pure CPU AVX2/FMA execution (game mode default).
    CpuAvx2,
    /// Caller preference. This build provides CPU synthesis only.
    CudaIfBudget,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Zonos3ShortTextMode {
    #[default]
    Off,
    Auto,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Zonos3ControlSpan {
    /// Character offset start in `req.text` (0-based Unicode scalar index).
    pub start_char: usize,
    /// Character offset end in `req.text` (exclusive, 0-based Unicode scalar index).
    pub end_char: usize,
    /// Hidden-space steering controls applied across this span.
    pub controls: Vec<(String, f32)>,
    /// Optional explicit generated frame range `[start_frame, end_frame)` overriding character timing.
    pub frame_range: Option<(usize, usize)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Zonos3LaciOptions {
    pub enabled: bool,
    pub bin_tokens: usize,
    pub min_stall_frames: usize,
    pub max_retries: usize,
    pub stop_boost: f32,
    pub stop_boost_delay: usize,
}

impl Default for Zonos3LaciOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            bin_tokens: 8,
            min_stall_frames: 45,
            max_retries: 8,
            stop_boost: 3.0,
            stop_boost_delay: 6,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Zonos3Config {
    pub model_dir: Option<PathBuf>,
    pub whisper_ja_path: Option<PathBuf>,
    pub embedded_whisper_ja: Option<&'static str>,
    pub studio_bundle_path: Option<PathBuf>,
    /// Optional external codec safetensors override (e.g. `full_mr` decoder weights).
    pub codec_override_path: Option<PathBuf>,
    /// Optional JSON config accompanying `codec_override_path`.
    pub codec_override_config_path: Option<PathBuf>,
    /// Optional sidecar safetensors containing extra text embedding rows (`U+E002..U+E00A`).
    pub text_extra_rows_path: Option<PathBuf>,
    pub execution_mode: Zonos3ExecutionMode,
    pub game_mode: bool,
    pub cpu_threads: Option<usize>,
    pub first_chunk_frames: usize,
    pub stream_chunk_frames: usize,
    /// Optional explicit initial chunk ramp schedule (e.g. `[2, 2, 4, 8]` for tight 2-4 frame
    /// low-latency dry-chunk streaming before settling at `stream_chunk_frames`). Empty uses
    /// geometric doubling from `first_chunk_frames`.
    pub initial_chunk_ramp: Vec<usize>,
    /// Optional default early partial-frame codebook count (`1..=10`); `None` decodes complete frames unless set per request.
    pub stream_codebooks: Option<usize>,
    /// Whether early partial-frame decode applies to the first chunk only (upstream default `true`).
    pub stream_codebooks_first_only: bool,
    /// Trim leading dead-air silence when preparing raw speaker reference WAV audio (opt-out with
    /// `false` for exact raw-waveform parity tests).
    pub trim_reference_silence: bool,
    /// Detailed deterministic RMS threshold & pre-roll fade-in settings for reference silence trim.
    pub reference_trim_config: ReferenceSilenceTrimConfig,
}

impl Default for Zonos3Config {
    fn default() -> Self {
        Self {
            model_dir: None,
            whisper_ja_path: None,
            embedded_whisper_ja: None,
            studio_bundle_path: None,
            codec_override_path: None,
            codec_override_config_path: None,
            text_extra_rows_path: None,
            execution_mode: Zonos3ExecutionMode::Auto,
            game_mode: false,
            cpu_threads: None,
            first_chunk_frames: 1,
            stream_chunk_frames: 15,
            initial_chunk_ramp: Vec::new(),
            stream_codebooks: None,
            stream_codebooks_first_only: true,
            trim_reference_silence: true,
            reference_trim_config: ReferenceSilenceTrimConfig::default(),
        }
    }
}

impl Zonos3Config {
    /// Configure a tight 2-4 frame initial dry-chunk ramp before settling into
    /// `stream_chunk_frames`, preserving click-free overlap-add seam continuity and RTF parity.
    pub fn with_tight_chunk_ramp(mut self, first_frames: usize) -> Self {
        let first = first_frames.clamp(2, 4);
        self.first_chunk_frames = first;
        self.initial_chunk_ramp = match first {
            2 => vec![2, 2, 4, 8],
            3 => vec![3, 3, 6, 12],
            _ => vec![4, 4, 8],
        };
        self
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Zonos3VoiceInfo {
    pub language: String,
    pub style: String,
    pub gender: String,
}

#[derive(Clone, Debug, Default)]
pub struct Zonos3VoiceAssets {
    /// Reference codec codes `[frames, 10]`.
    pub reference_codes: Option<(Vec<i32>, usize)>,
    /// 192-dim speaker embedding.
    pub speaker_embedding: Option<Vec<f32>>,
    /// Optional raw speaker audio `(mono_samples, sample_rate)`.
    pub speaker_audio: Option<(Vec<f32>, u32)>,
    /// Built-in voice name from `voices.json`.
    pub voice_name: Option<String>,
    /// `"reference"` or `"embedding"`.
    pub speaker_mode: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Zonos3SynthRequest {
    pub text: String,
    pub language: String,
    pub voice: Zonos3VoiceAssets,
    /// Identity of the validated voice asset revision, shared across adjacent clauses.
    pub voice_revision: Option<Arc<()>>,
    pub speaker_cfg_scale: f32,
    /// Upstream `cfg_kind = "controls"` twin scale (`1.0` = disabled; mutually exclusive with `speaker_cfg_scale != 1.0`).
    pub controls_cfg_scale: f32,
    pub condition_values: Option<[Option<f32>; 3]>,
    pub condition_buckets: Option<[Option<usize>; 3]>,
    pub silence_prefill_frames: Option<usize>,
    /// Prepend reference tail codes before silence prefill on codec stream call 0.
    pub decode_context: bool,
    /// Number of reference tail frames for codec left context (`None` or `Some(0)` uses engine `decode_context_frames`, default 30).
    pub decode_context_frames: Option<usize>,
    /// Optional utterance/turn session id enabling automatic cross-clause acoustic bridging
    /// (`12..=20` trailing codec frames passed from clause N to clause N+1 while keeping LM
    /// speaker identity anchored to the static reference).
    pub bridge_session_id: Option<u64>,
    /// Optional explicit cross-clause acoustic codec tail `(flat_codes, frames)` overriding
    /// the static reference tail for codec `decode_context` only (never alters LM speaker prefix).
    pub bridge_context_codes: Option<(Vec<i32>, usize)>,
    /// Early partial-frame decode codebook count (`1..=10`); `None` inherits config/complete frames.
    pub stream_codebooks: Option<usize>,
    /// Apply early partial-frame decode to chunk 0 only when `true`.
    pub stream_codebooks_first_only: bool,
    pub temperature: Option<f32>,
    pub topk: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub repetition_window: Option<usize>,
    pub repetition_codebooks: Option<usize>,
    pub max_new_frames: Option<usize>,
    pub min_eoa_frames: usize,
    pub seed: Option<u64>,
    pub headroom_db: Option<f32>,
    pub fade_out_ms: f32,
    /// Native `whisper_ja` (`source_index=19`) dose when Japanese near-ear mode is active.
    pub whisper_ja_dose: f32,
    /// Optional `studio_bundle` control axes (e.g. `("emotions.happy", 1.2)`).
    pub controls: Vec<(String, f32)>,
    /// Mid-utterance steering spans with 3-frame linear ramps.
    pub control_spans: Vec<Zonos3ControlSpan>,
    /// Character rate (frames per char) for rate-scheduled `control_spans`.
    pub control_span_rate: Option<f32>,
    /// Follow LACI alignment head reading position for `control_spans` when heads exist.
    pub control_span_follow_reading: bool,
    /// Token lead for reading-following `control_spans` (upstream default `1.0`).
    pub control_span_lead: f32,
    /// Token lag for reading-following `control_spans` (upstream default `0.0`).
    pub control_span_lag: f32,
    /// Steering hold factor in `[0, 1]`.
    pub steer_hold: f32,
    /// Optional explicit steering overrides `(source_index, delta_1024)`.
    pub extra_steering: Vec<(usize, Vec<f32>)>,
    /// Native LACI (Localized Attention-Constrained Inference) options; strictly disabled whenever CFG is active.
    pub laci: Zonos3LaciOptions,
    /// Short-text filler + silence-cut mode (activates automatically when extra pause rows are present).
    pub short_text: Zonos3ShortTextMode,
    /// Prepend `U+E002` start marker when extra start row is present.
    pub start_immediately: bool,
    /// When `false` (e.g. Route-B JA `voice_kana` exact reading), bypasses prompt/text normalization.
    pub text_normalization: bool,
    /// Per-request override for speaker reference leading-silence trimming (`None` inherits config).
    pub trim_reference_silence: Option<bool>,
    /// Per-request override for initial dry chunk frame count (`None` inherits config).
    pub first_chunk_frames: Option<usize>,
    /// Per-request override for initial dry chunk ramp schedule (`None` inherits config).
    pub initial_chunk_ramp: Option<Vec<usize>>,
}

impl Default for Zonos3SynthRequest {
    fn default() -> Self {
        Self {
            text: String::new(),
            language: String::new(),
            voice: Zonos3VoiceAssets::default(),
            voice_revision: None,
            speaker_cfg_scale: 1.0,
            controls_cfg_scale: 1.0,
            condition_values: None,
            condition_buckets: None,
            silence_prefill_frames: None,
            decode_context: false,
            decode_context_frames: None,
            bridge_session_id: None,
            bridge_context_codes: None,
            stream_codebooks: None,
            stream_codebooks_first_only: true,
            temperature: None,
            topk: None,
            top_p: None,
            min_p: None,
            repetition_penalty: None,
            repetition_window: None,
            repetition_codebooks: None,
            max_new_frames: None,
            min_eoa_frames: 0,
            seed: None,
            headroom_db: None,
            fade_out_ms: 0.0,
            whisper_ja_dose: 0.0,
            controls: Vec::new(),
            control_spans: Vec::new(),
            control_span_rate: None,
            control_span_follow_reading: false,
            control_span_lead: 1.0,
            control_span_lag: 0.0,
            steer_hold: 0.75,
            extra_steering: Vec::new(),
            laci: Zonos3LaciOptions::default(),
            short_text: Zonos3ShortTextMode::Off,
            start_immediately: false,
            text_normalization: true,
            trim_reference_silence: None,
            first_chunk_frames: None,
            initial_chunk_ramp: None,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Zonos3Stats {
    pub active_backend: String,
    pub game_mode: bool,
    pub vram_bytes_used: u64,
    #[serde(default)]
    pub discovery_ms: f64,
    pub load_ms: f64,
    #[serde(default)]
    pub last_prefix_hit: bool,
    pub last_prefill_ms: f64,
    pub last_lm_frames: usize,
    pub last_lm_ms: f64,
    pub last_codec_ms: f64,
    pub last_ttfa_ms: f64,
    pub last_samples: usize,
    pub voices_count: usize,
    pub steering_controls_count: usize,
    pub has_whisper_ja: bool,
    #[serde(default)]
    pub last_laci_active: bool,
    #[serde(default)]
    pub last_laci_retries: usize,
    #[serde(default)]
    pub last_short_text_active: bool,
    #[serde(default)]
    pub has_text_extra_rows: bool,
    #[serde(default)]
    pub codec_variant: String,
}

/// Validate the files opened unconditionally. Built-in voices are optional.
pub fn discover_zonos3_model_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    let complete = |dir: &Path| {
        ["config.json", "model.safetensors", "tokenizer.json"].iter()
            .all(|file| dir.join(file).metadata().is_ok_and(|m| m.is_file() && m.len() > 0))
    };
    if let Some(dir) = explicit {
        return complete(dir).then(|| dir.to_owned());
    }
    if let Ok(value) = std::env::var("ZONOS3_MODEL_DIR") {
        if !value.trim().is_empty() {
            let dir = PathBuf::from(value.trim());
            return complete(&dir).then_some(dir);
        }
    }
    // Standalone inference callers have no CLI home. The host passes its
    // resolved AppHome explicitly, including any CLI override.
    let home = std::env::var("WIFE_HOME").ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| PathBuf::from(s.trim()))
        .or_else(|| std::env::current_exe().ok()?.parent().map(Path::to_owned));
    let extra = std::env::var_os("WIFE_EXTRA_MODEL_DIRS").unwrap_or_default();
    let rel_dir = Path::new(zonos3_catalog_rel_dir());
    let leaf = rel_dir.file_name().map(Path::new).filter(|l| *l != rel_dir);
    home.into_iter().map(|p| p.join("models"))
        .chain(std::env::split_paths(&extra).filter(|p| !p.as_os_str().is_empty()))
        .flat_map(|root| {
            std::iter::once(root.join(rel_dir))
                .chain(leaf.into_iter().map(move |l| root.join(l)))
        })
        .find(|p| complete(p))
}

/// Named controls are optional and must come from a real bundle manifest.
pub fn discover_zonos3_studio_bundle(model: &Path) -> Option<PathBuf> {
    std::env::var("ZONOS3_STUDIO_BUNDLE")
        .ok()
        .filter(|p| !p.trim().is_empty())
        .map(|p| PathBuf::from(p.trim()))
        .or_else(|| {
            ["studio_bundle.json", "steering/studio_bundle.json", "studio_bundle/studio_bundle.json",
             "studio_bundle_mect60k_x10.json", "steering/studio_bundle_mect60k_x10.json"]
                .into_iter()
                .map(|rel| model.join(rel))
                .find(|p| p.is_file())
        })
}

// -- Compact read-only `mmap` Safetensors reader -----------------------------

#[derive(Clone, Debug)]
struct StTensorMeta {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

struct SafetensorsMmap {
    mmap: Mmap,
    data_base: usize,
    tensors: HashMap<String, StTensorMeta>,
}

fn safetensors_dtype_bytes(dtype: &str) -> Result<usize> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" => Ok(1),
        "F16" | "BF16" | "I16" | "U16" => Ok(2),
        "F32" | "I32" | "U32" => Ok(4),
        "F64" | "I64" | "U64" => Ok(8),
        other => bail!("unsupported safetensors dtype {other}"),
    }
}

impl SafetensorsMmap {
    // Establish the read-only mappings on the loading thread. A cold
    // parallel expert or codec pass otherwise faults thousands of pages
    // on competing workers during the first audible response.
    fn populate(&self, cancel: &AtomicBool) -> Result<()> {
        for span in self.mmap.chunks(1 << 20) {
            check_cancel(cancel)?;
            for page in span.chunks(4096) {
                std::hint::black_box(page[0]);
            }
        }
        Ok(())
    }

    fn open(path: &Path) -> Result<Self> {
        let file =
            File::open(path).with_context(|| format!("open safetensors {}", path.display()))?;
        let mmap = unsafe {
            Mmap::map(&file).with_context(|| format!("mmap safetensors {}", path.display()))?
        };
        ensure!(mmap.len() >= 8, "truncated safetensors header");
        let hdr_len = u64::from_le_bytes(mmap[..8].try_into().unwrap()) as usize;
        let data_base = 8usize
            .checked_add(hdr_len)
            .context("safetensors header length overflow")?;
        ensure!(data_base <= mmap.len(), "safetensors header exceeds file size");
        let hdr_val: Value = serde_json::from_slice(&mmap[8..data_base])
            .with_context(|| format!("parse safetensors header {}", path.display()))?;
        let obj = hdr_val
            .as_object()
            .context("safetensors header must be a JSON object")?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let obj_t = v
                .as_object()
                .with_context(|| format!("safetensors entry {name} must be an object"))?;
            let dtype = obj_t
                .get("dtype")
                .and_then(|x| x.as_str())
                .with_context(|| format!("tensor {name} missing string dtype"))?
                .to_string();
            let elem_bytes = safetensors_dtype_bytes(&dtype)?;
            let shape_arr = obj_t
                .get("shape")
                .and_then(|x| x.as_array())
                .with_context(|| format!("tensor {name} missing shape array"))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            let mut n_elems = 1usize;
            for dim_val in shape_arr {
                let d_u64 = dim_val
                    .as_u64()
                    .with_context(|| format!("tensor {name} has invalid/negative dimension {dim_val}"))?;
                let d = usize::try_from(d_u64)
                    .with_context(|| format!("tensor {name} dimension overflows usize: {d_u64}"))?;
                n_elems = n_elems
                    .checked_mul(d)
                    .with_context(|| format!("tensor {name} element count overflow"))?;
                shape.push(d);
            }
            let offs = obj_t
                .get("data_offsets")
                .and_then(|x| x.as_array())
                .with_context(|| format!("tensor {name} missing data_offsets"))?;
            ensure!(
                offs.len() == 2,
                "tensor {name} data_offsets must have exactly 2 entries, got {}",
                offs.len()
            );
            let start_u64 = offs[0]
                .as_u64()
                .with_context(|| format!("tensor {name} invalid start offset"))?;
            let end_u64 = offs[1]
                .as_u64()
                .with_context(|| format!("tensor {name} invalid end offset"))?;
            let start = usize::try_from(start_u64)
                .with_context(|| format!("tensor {name} start offset overflow"))?;
            let end = usize::try_from(end_u64)
                .with_context(|| format!("tensor {name} end offset overflow"))?;
            ensure!(start <= end, "tensor {name} data_offsets reversed: {start} > {end}");
            let abs_end = data_base
                .checked_add(end)
                .with_context(|| format!("tensor {name} end offset overflows file offset"))?;
            ensure!(
                abs_end <= mmap.len(),
                "tensor {name} out of bounds: {abs_end} > {}",
                mmap.len()
            );
            let expected_bytes = n_elems
                .checked_mul(elem_bytes)
                .with_context(|| format!("tensor {name} byte size overflow"))?;
            let actual_bytes = end - start;
            ensure!(
                actual_bytes == expected_bytes,
                "tensor {name} byte length mismatch: expected {expected_bytes} ({shape:?} * {dtype}), got {actual_bytes}"
            );
            tensors.insert(name.clone(), StTensorMeta { dtype, shape, start, end });
        }
        Ok(Self {
            mmap,
            data_base,
            tensors,
        })
    }

    fn meta(&self, name: &str) -> Result<&StTensorMeta> {
        self.tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))
    }

    fn raw(&self, name: &str) -> Result<(&StTensorMeta, &[u8])> {
        let m = self.meta(name)?;
        Ok((m, &self.mmap[self.data_base + m.start..self.data_base + m.end]))
    }

    fn bf16_cow(&self, name: &str) -> Result<(&StTensorMeta, CowSlice<'_, u16>)> {
        let (m, bytes) = self.raw(name)?;
        ensure!(m.dtype == "BF16", "tensor {name} expected BF16 got {}", m.dtype);
        ensure!(bytes.len() % 2 == 0, "tensor {name} odd byte length");
        if (bytes.as_ptr() as usize) % std::mem::align_of::<u16>() == 0 {
            let s = unsafe {
                std::slice::from_raw_parts(bytes.as_ptr() as *const u16, bytes.len() / 2)
            };
            Ok((m, CowSlice::Borrowed(s)))
        } else {
            let v: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            Ok((m, CowSlice::Owned(v)))
        }
    }

    fn f32_cow(&self, name: &str) -> Result<(&StTensorMeta, CowSlice<'_, f32>)> {
        let (m, bytes) = self.raw(name)?;
        if m.dtype == "BF16" {
            let v: Vec<f32> = bytes
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            return Ok((m, CowSlice::Owned(v)));
        }
        ensure!(m.dtype == "F32", "tensor {name} expected F32 got {}", m.dtype);
        ensure!(bytes.len() % 4 == 0, "tensor {name} unaligned F32 length");
        if (bytes.as_ptr() as usize) % std::mem::align_of::<f32>() == 0 {
            let s = unsafe {
                std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4)
            };
            Ok((m, CowSlice::Borrowed(s)))
        } else {
            let v: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok((m, CowSlice::Owned(v)))
        }
    }

    fn i32_vec(&self, name: &str) -> Result<(Vec<usize>, Vec<i32>)> {
        let (m, bytes) = self.raw(name)?;
        match m.dtype.as_str() {
            "I32" => {
                ensure!(bytes.len() % 4 == 0, "tensor {name} unaligned I32 length");
                Ok((
                    m.shape.clone(),
                    bytes
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                ))
            }
            "I64" => {
                ensure!(bytes.len() % 8 == 0, "tensor {name} unaligned I64 length");
                let mut out = Vec::with_capacity(bytes.len() / 8);
                for (i, c) in bytes.chunks_exact(8).enumerate() {
                    let v = i64::from_le_bytes(c.try_into().unwrap());
                    let iv = i32::try_from(v)
                        .with_context(|| format!("tensor {name} element {i} overflows i32: {v}"))?;
                    out.push(iv);
                }
                Ok((m.shape.clone(), out))
            }
            other => bail!("tensor {name} expected I32/I64 got {other}"),
        }
    }
}

enum CowSlice<'a, T> {
    Borrowed(&'a [T]),
    Owned(Vec<T>),
}

impl<'a, T> CowSlice<'a, T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            CowSlice::Borrowed(s) => s,
            CowSlice::Owned(v) => v.as_slice(),
        }
    }
}

impl<'a, T> std::ops::Deref for CowSlice<'a, T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

/// Owned compact BF16 view backed directly by the `Arc<SafetensorsMmap>` (zero copy!).
#[derive(Clone)]
struct Bf16Ref {
    ptr: *const u16,
    len: usize,
    _keepalive: Option<Arc<SafetensorsMmap>>,
    _owned: Option<Arc<[u16]>>,
}

unsafe impl Send for Bf16Ref {}
unsafe impl Sync for Bf16Ref {}

impl Bf16Ref {
    fn from_mmap(st: &Arc<SafetensorsMmap>, name: &str) -> Result<(Vec<usize>, Self)> {
        let (m, slice) = st.bf16_cow(name)?;
        let shape = m.shape.clone();
        match slice {
            CowSlice::Borrowed(s) => Ok((
                shape,
                Self {
                    ptr: s.as_ptr(),
                    len: s.len(),
                    _keepalive: Some(Arc::clone(st)),
                    _owned: None,
                },
            )),
            CowSlice::Owned(v) => {
                let arc: Arc<[u16]> = Arc::from(v);
                Ok((
                    shape,
                    Self {
                        ptr: arc.as_ptr(),
                        len: arc.len(),
                        _keepalive: None,
                        _owned: Some(arc),
                    },
                ))
            }
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u16] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    fn to_f32_vec(&self) -> Vec<f32> {
        self.as_slice().iter().map(|&b| bf16_to_f32(b)).collect()
    }
}

/// Owned compact F32 view backed directly by the `Arc<SafetensorsMmap>` (zero copy!).
#[derive(Clone)]
struct F32Ref {
    ptr: *const f32,
    len: usize,
    _keepalive: Option<Arc<SafetensorsMmap>>,
    _owned: Option<Arc<[f32]>>,
}

unsafe impl Send for F32Ref {}
unsafe impl Sync for F32Ref {}

impl F32Ref {
    fn from_mmap(st: &Arc<SafetensorsMmap>, name: &str) -> Result<(Vec<usize>, Self)> {
        let (m, slice) = st.f32_cow(name)?;
        let shape = m.shape.clone();
        match slice {
            CowSlice::Borrowed(s) => Ok((
                shape,
                Self {
                    ptr: s.as_ptr(),
                    len: s.len(),
                    _keepalive: Some(Arc::clone(st)),
                    _owned: None,
                },
            )),
            CowSlice::Owned(v) => {
                let arc: Arc<[f32]> = Arc::from(v);
                Ok((
                    shape,
                    Self {
                        ptr: arc.as_ptr(),
                        len: arc.len(),
                        _keepalive: None,
                        _owned: Some(arc),
                    },
                ))
            }
        }
    }

    #[inline]
    fn as_slice(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

// -- Minimal NPY v1/v2/v3 parser ---------------------------------------------

struct NpyArray {
    descr: String,
    fortran_order: bool,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn npy_descr_bytes(descr: &str) -> Result<usize> {
    match descr {
        "<f4" | "f4" | "<i4" | "i4" => Ok(4),
        "<f8" | "f8" | "<i8" | "i8" => Ok(8),
        "<f2" | "f2" => Ok(2),
        other => bail!("unsupported npy dtype {other}"),
    }
}

fn npy_elem_count(shape: &[usize]) -> Result<usize> {
    let mut n = 1usize;
    for &d in shape {
        n = n.checked_mul(d).context("npy shape element count overflow")?;
    }
    Ok(n)
}

fn read_npy(path: &Path) -> Result<NpyArray> {
    let raw = std::fs::read(path).with_context(|| format!("read npy {}", path.display()))?;
    ensure!(raw.len() >= 10 && &raw[..6] == b"\x93NUMPY", "invalid npy magic");
    let major = raw[6];
    let (hdr_len, hdr_off) = if major == 1 {
        (u16::from_le_bytes([raw[8], raw[9]]) as usize, 10usize)
    } else if major == 2 || major == 3 {
        ensure!(raw.len() >= 12, "truncated npy v{major} header");
        (
            u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize,
            12usize,
        )
    } else {
        bail!("unsupported npy major version {major}");
    };
    let data_off = hdr_off.checked_add(hdr_len).context("npy header overflow")?;
    ensure!(data_off <= raw.len(), "npy header out of bounds");
    let hdr = std::str::from_utf8(&raw[hdr_off..data_off]).context("npy header utf8")?;
    let extract_quoted = |key: &str| -> Option<String> {
        let marker = format!("'{key}'");
        let after_key = &hdr[hdr.find(&marker)? + marker.len()..];
        let after_colon = after_key.trim_start().strip_prefix(':')?.trim_start();
        let after_quote = after_colon.strip_prefix('\'')?;
        let end = after_quote.find('\'')?;
        Some(after_quote[..end].to_string())
    };
    let descr = extract_quoted("descr").context("npy missing descr")?;
    let fortran_order = {
        let after_key = &hdr[hdr.find("'fortran_order'").context("npy missing fortran_order")? + 15..];
        let after_colon = after_key.trim_start().strip_prefix(':').context("npy bad fortran_order")?.trim_start();
        if after_colon.starts_with("True") {
            true
        } else if after_colon.starts_with("False") {
            false
        } else {
            bail!("npy missing or invalid fortran_order");
        }
    };
    let shape_str = {
        let after_key = &hdr[hdr.find("'shape'").context("npy missing shape")? + 7..];
        let after_colon = after_key.trim_start().strip_prefix(':').context("npy bad shape")?.trim_start();
        let after_lp = after_colon.strip_prefix('(').context("npy bad shape tuple")?;
        let end = after_lp.find(')').context("npy unclosed shape tuple")?;
        after_lp[..end].to_string()
    };
    let mut shape = Vec::new();
    let trimmed = shape_str.trim();
    if !trimmed.is_empty() {
        for (i, part) in trimmed.split(',').enumerate() {
            let t = part.trim();
            if t.is_empty() {
                // Allow a single trailing comma in 1-D tuple notation `(N,)`.
                ensure!(i > 0 && i == trimmed.split(',').count() - 1, "npy invalid empty dim in shape ({shape_str})");
                continue;
            }
            let dim = t
                .parse::<usize>()
                .with_context(|| format!("npy invalid shape dimension {t:?} in ({shape_str})"))?;
            shape.push(dim);
        }
    }
    let elem_bytes = npy_descr_bytes(&descr)?;
    let n_elems = npy_elem_count(&shape)?;
    let expected_bytes = n_elems
        .checked_mul(elem_bytes)
        .context("npy expected byte size overflow")?;
    let data = raw[data_off..].to_vec();
    ensure!(
        data.len() == expected_bytes,
        "npy byte length mismatch: expected {expected_bytes} ({shape:?} * {descr}), got {}",
        data.len()
    );
    if fortran_order && shape.len() > 2 {
        bail!("npy fortran_order=True not supported for rank {}", shape.len());
    }
    Ok(NpyArray {
        descr,
        fortran_order,
        shape,
        data,
    })
}

/// Load a 1-D float vector from `.npy` (`<f4`, `<f8`, `<f2`).
pub fn load_npy_f32_1d(path: &Path) -> Result<Vec<f32>> {
    let arr = read_npy(path)?;
    ensure!(arr.shape.len() == 1, "expected 1D float npy, got {:?}", arr.shape);
    let out = match arr.descr.as_str() {
        "<f4" | "f4" => arr
            .data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        "<f8" | "f8" => arr
            .data
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
            .collect(),
        "<f2" | "f2" => arr
            .data
            .chunks_exact(2)
            .map(|c| crate::cpu_simd::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        other => bail!("unsupported npy float dtype {other}"),
    };
    Ok(out)
}

/// Load a 2-D codec prefix matrix `[frames, n_codebooks]` from `.npy`.
pub fn load_npy_i32_2d(path: &Path) -> Result<(Vec<i32>, usize)> {
    let arr = read_npy(path)?;
    ensure!(arr.shape.len() == 2, "expected 2D prefix npy, got {:?}", arr.shape);
    let rows = arr.shape[0];
    let cols = arr.shape[1];
    let raw_vals: Vec<i32> = match arr.descr.as_str() {
        "<i4" | "i4" => arr
            .data
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        "<i8" | "i8" => {
            let mut v = Vec::with_capacity(arr.data.len() / 8);
            for (i, c) in arr.data.chunks_exact(8).enumerate() {
                let x = i64::from_le_bytes(c.try_into().unwrap());
                v.push(
                    i32::try_from(x)
                        .with_context(|| format!("npy i64 element {i} overflows i32: {x}"))?,
                );
            }
            v
        }
        other => bail!("unsupported npy int dtype {other}"),
    };
    let vals = if arr.fortran_order && rows > 0 && cols > 0 {
        let mut row_major = vec![0i32; rows * cols];
        for c in 0..cols {
            for r in 0..rows {
                row_major[r * cols + c] = raw_vals[c * rows + r];
            }
        }
        row_major
    } else {
        raw_vals
    };
    Ok((vals, cols))
}

// -- SuperBPE tokenizer (`tokenizer.json`) -----------------------------------

struct Zonos3Tokenizer {
    vocab: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    special_by_str: Vec<(String, u32)>,
    byte_to_unicode: [char; 256],
    bos_id: u32,
    eos_id: u32,
}

fn zonos_pretokenize_find(chunk: &str, start: usize) -> Option<(usize, usize)> {
    let bytes = chunk.as_bytes();
    let mut pos = start;
    while pos < bytes.len() {
        let mut chars = chunk[pos..].char_indices();
        let (_, c0) = chars.next()?;
        let n0 = pos + c0.len_utf8();
        // One to three numeric characters.
        if c0.is_numeric() {
            let mut end = n0;
            let mut count = 1usize;
            while count < 3 && end < bytes.len() {
                if let Some(c) = chunk[end..].chars().next() {
                    if c.is_numeric() {
                        end += c.len_utf8();
                        count += 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            return Some((pos, end));
        }
        // Punctuation runs with optional surrounding separators.
        let p_start = if c0 == ' ' { n0 } else { pos };
        let mut p_end = p_start;
        let mut sym_count = 0usize;
        while p_end < bytes.len() {
            if let Some(c) = chunk[p_end..].chars().next() {
                if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                    p_end += c.len_utf8();
                    sym_count += 1;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        if sym_count >= 2 {
            while p_end < bytes.len() {
                if let Some(c) = chunk[p_end..].chars().next() {
                    if matches!(c, '\r' | '\n' | '/') {
                        p_end += c.len_utf8();
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            return Some((pos, p_end));
        }
        // Consecutive spaces.
        if c0 == ' ' {
            let mut end = n0;
            while end < bytes.len() && bytes[end] == b' ' {
                end += 1;
            }
            return Some((pos, end));
        }
        pos = n0;
    }
    None
}

fn build_gpt2_byte_to_unicode() -> [char; 256] {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        b2u[b as usize] = char::from_u32(c).unwrap();
    }
    b2u
}

// Private-Use-Area control marker codepoints (pure numeric u32, zero regex, zero CJK literals).
const PHONEME_OPEN_CP: u32 = 0xE000;
const PHONEME_CLOSE_CP: u32 = 0xE001;
const START_MARKER_CP: u32 = 0xE002;
const PAUSE_MARKER_FIRST_CP: u32 = 0xE003;
const PAUSE_MARKER_LAST_CP: u32 = 0xE00A;

#[derive(Clone, Debug)]
struct TextExtraSpec {
    start_id: Option<u32>,
    pause_ids: Vec<u32>,
}

impl TextExtraSpec {
    fn has_pause_marker_cp(&self, cp: u32) -> bool {
        if !(PAUSE_MARKER_FIRST_CP..=PAUSE_MARKER_LAST_CP).contains(&cp) {
            return false;
        }
        ((cp - PAUSE_MARKER_FIRST_CP) as usize) < self.pause_ids.len()
    }

    fn pause_id_for_cp(&self, cp: u32) -> Option<u32> {
        if !(PAUSE_MARKER_FIRST_CP..=PAUSE_MARKER_LAST_CP).contains(&cp) {
            return None;
        }
        self.pause_ids.get((cp - PAUSE_MARKER_FIRST_CP) as usize).copied()
    }
}

impl Zonos3Tokenizer {
    fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read tokenizer {}", path.display()))?;
        let tj: Value = serde_json::from_str(&raw)?;
        let mut vocab = HashMap::new();
        if let Some(obj) = tj["model"]["vocab"].as_object() {
            for (k, v) in obj {
                if let Some(id) = v.as_u64() {
                    vocab.insert(k.clone(), id as u32);
                }
            }
        }
        let mut merges = HashMap::new();
        if let Some(arr) = tj["model"]["merges"].as_array() {
            for (rank, entry) in arr.iter().enumerate() {
                if let Some(pair) = entry.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merges.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                } else if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }
        let mut special_by_str = Vec::new();
        if let Some(added) = tj["added_tokens"].as_array() {
            for item in added {
                if let (Some(id), Some(content)) = (item["id"].as_u64(), item["content"].as_str()) {
                    if !content.is_empty() {
                        vocab.insert(content.to_string(), id as u32);
                        special_by_str.push((content.to_string(), id as u32));
                    }
                }
            }
        }
        special_by_str.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        let bos_id = *vocab.get("<|zonos_bos|>").unwrap_or(&2);
        let eos_id = *vocab.get("<|zonos_eos|>").unwrap_or(&3);
        Ok(Self {
            vocab,
            merges,
            special_by_str,
            byte_to_unicode: build_gpt2_byte_to_unicode(),
            bos_id,
            eos_id,
        })
    }

    #[allow(dead_code)]
    fn encode_with_bos_eos(&self, text: &str) -> Vec<u32> {
        self.encode_with_bos_eos_and_offsets(text, None).0
    }

    fn encode_payload_with_offsets(
        &self,
        text: &str,
        extra: Option<&TextExtraSpec>,
    ) -> (Vec<u32>, Vec<(usize, usize)>) {
        let mut ids = Vec::with_capacity(text.len());
        let mut ranges = Vec::with_capacity(text.len());
        // Split by numeric PUA control markers (U+E002 start, U+E003..=U+E00A pause) without regex.
        let mut seg_byte_start = 0usize;
        let mut seg_char_start = 0usize;
        let mut char_idx = 0usize;
        for (byte_idx, ch) in text.char_indices() {
            let cp = ch as u32;
            let is_start = cp == START_MARKER_CP;
            let is_pause = (PAUSE_MARKER_FIRST_CP..=PAUSE_MARKER_LAST_CP).contains(&cp);
            if is_start || is_pause {
                if byte_idx > seg_byte_start {
                    self.encode_special_and_plain(
                        &text[seg_byte_start..byte_idx],
                        seg_char_start,
                        &mut ids,
                        &mut ranges,
                    );
                }
                if is_start {
                    if let Some(sid) = extra.and_then(|e| e.start_id) {
                        ids.push(sid);
                        ranges.push((char_idx, char_idx + 1));
                    }
                } else if let Some(pid) = extra.and_then(|e| e.pause_id_for_cp(cp)) {
                    ids.push(pid);
                    ranges.push((char_idx, char_idx + 1));
                }
                seg_byte_start = byte_idx + ch.len_utf8();
                seg_char_start = char_idx + 1;
            }
            char_idx += 1;
        }
        if seg_byte_start < text.len() {
            self.encode_special_and_plain(
                &text[seg_byte_start..],
                seg_char_start,
                &mut ids,
                &mut ranges,
            );
        }
        (ids, ranges)
    }

    fn encode_with_bos_eos_and_offsets(
        &self,
        text: &str,
        extra: Option<&TextExtraSpec>,
    ) -> (Vec<u32>, Vec<(usize, usize)>) {
        let char_len = text.chars().count();
        let (payload_ids, payload_ranges) = self.encode_payload_with_offsets(text, extra);
        let mut ids = Vec::with_capacity(payload_ids.len() + 2);
        let mut ranges = Vec::with_capacity(payload_ranges.len() + 2);
        ids.push(self.bos_id);
        ranges.push((0, 0));
        ids.extend(payload_ids);
        ranges.extend(payload_ranges);
        ids.push(self.eos_id);
        ranges.push((char_len, char_len));
        (ids, ranges)
    }

    fn encode_special_and_plain(
        &self,
        chunk: &str,
        base_char: usize,
        out: &mut Vec<u32>,
        ranges: &mut Vec<(usize, usize)>,
    ) {
        let mut rest = chunk;
        let mut cur_char = base_char;
        while !rest.is_empty() {
            if let Some((sp, id)) = self
                .special_by_str
                .iter()
                .find(|(s, _)| rest.starts_with(s.as_str()))
            {
                let sp_chars = sp.chars().count();
                out.push(*id);
                ranges.push((cur_char, cur_char + sp_chars));
                rest = &rest[sp.len()..];
                cur_char += sp_chars;
                continue;
            }
            let next_sp = self
                .special_by_str
                .iter()
                .filter_map(|(s, _)| rest.find(s.as_str()))
                .min()
                .unwrap_or(rest.len());
            let sub = &rest[..next_sp];
            let sub_chars = sub.chars().count();
            self.encode_plain_with_offsets(sub, cur_char, out, ranges);
            rest = &rest[next_sp..];
            cur_char += sub_chars;
        }
    }

    fn encode_plain_with_offsets(
        &self,
        chunk: &str,
        base_char: usize,
        out: &mut Vec<u32>,
        ranges: &mut Vec<(usize, usize)>,
    ) {
        // Match HF Sequence([Split(Isolated), ByteLevel(use_regex=False)]).
        let mut pos = 0usize;
        let mut cur_char = base_char;
        while pos < chunk.len() {
            let Some((m_start, m_end)) = zonos_pretokenize_find(chunk, pos) else {
                self.bpe_encode_with_offsets(&chunk[pos..], cur_char, out, ranges);
                break;
            };
            if m_start > pos {
                let s = &chunk[pos..m_start];
                self.bpe_encode_with_offsets(s, cur_char, out, ranges);
                cur_char += s.chars().count();
            }
            let matched = &chunk[m_start..m_end];
            let mut end = m_end;
            if matched.bytes().all(|b| b == b' ') {
                if end < chunk.len() && !chunk[end..].starts_with(char::is_whitespace) {
                    if matched.len() > 1 {
                        end -= 1;
                        let s = &chunk[m_start..end];
                        self.bpe_encode_with_offsets(s, cur_char, out, ranges);
                        cur_char += s.chars().count();
                    } else {
                        let next_m = zonos_pretokenize_find(chunk, end);
                        let seg_end = next_m.map(|(ns, _)| ns).unwrap_or(chunk.len());
                        if seg_end > end {
                            let s = &chunk[m_start..seg_end];
                            self.bpe_encode_with_offsets(s, cur_char, out, ranges);
                            cur_char += s.chars().count();
                            pos = seg_end;
                            continue;
                        }
                        self.bpe_encode_with_offsets(matched, cur_char, out, ranges);
                        cur_char += matched.chars().count();
                    }
                    pos = end;
                    continue;
                }
            }
            let s = &chunk[m_start..end];
            self.bpe_encode_with_offsets(s, cur_char, out, ranges);
            cur_char += s.chars().count();
            pos = end;
        }
    }

    fn bpe_encode_with_offsets(
        &self,
        seg: &str,
        base_char: usize,
        out: &mut Vec<u32>,
        ranges: &mut Vec<(usize, usize)>,
    ) {
        if seg.is_empty() {
            return;
        }
        // Track byte-to-char mapping so every emitted BPE piece maps to its exact Unicode char span.
        let mut byte_to_char = Vec::with_capacity(seg.len() + 1);
        for (c_off, ch) in seg.chars().enumerate() {
            for _ in 0..ch.len_utf8() {
                byte_to_char.push(base_char + c_off);
            }
        }
        let end_char = base_char + seg.chars().count();
        byte_to_char.push(end_char);

        let mut pieces: Vec<String> = seg
            .bytes()
            .map(|b| self.byte_to_unicode[b as usize].to_string())
            .collect();
        let mut piece_byte_lens: Vec<usize> = vec![1usize; pieces.len()];
        let n = pieces.len();
        if n > 1 {
            let mut next: Vec<usize> = (1..=n).collect();
            let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
            let mut heap = BinaryHeap::new();
            let rank = |a: usize, b: usize, p: &[String]| {
                self.merges.get(&(p[a].clone(), p[b].clone())).copied()
            };
            for i in 1..n {
                if let Some(r) = rank(i - 1, i, &pieces) {
                    heap.push(std::cmp::Reverse((r, i - 1, i)));
                }
            }
            while let Some(std::cmp::Reverse((r, i, j))) = heap.pop() {
                if next[i] != j || rank(i, j, &pieces) != Some(r) {
                    continue;
                }
                let right = std::mem::take(&mut pieces[j]);
                pieces[i].push_str(&right);
                piece_byte_lens[i] += piece_byte_lens[j];
                piece_byte_lens[j] = 0;
                next[i] = next[j];
                next[j] = n;
                if next[i] < n {
                    prev[next[i]] = i;
                }
                for a in [prev[i], i] {
                    if a < n && next[a] < n {
                        if let Some(nr) = rank(a, next[a], &pieces) {
                            heap.push(std::cmp::Reverse((nr, a, next[a])));
                        }
                    }
                }
            }
        }
        let mut b_cur = 0usize;
        for (p, blen) in pieces.into_iter().zip(piece_byte_lens.into_iter()) {
            if p.is_empty() || blen == 0 {
                continue;
            }
            let b_end = (b_cur + blen).min(seg.len());
            if let Some(&id) = self.vocab.get(&p) {
                let c_start = byte_to_char[b_cur];
                let mut c_end = byte_to_char[b_end];
                if c_end <= c_start && b_end > b_cur {
                    c_end = (c_start + 1).min(end_char);
                }
                out.push(id);
                ranges.push((c_start, c_end));
            }
            b_cur = b_end;
        }
    }
}

// -- Native steering bank (`whisper_ja.json` + optional `studio_bundle`) -----

// Only the published directions used by the host are embedded, along with
// the upstream revision, file checksums and license. Explicit studio assets
// remain a single independent bank.
const ZONOS3_CONTROLS: &str = include_str!("../../../resources/steering/zonos3_controls.json");
const ZONOS3_WHISPER_JA: &str = include_str!("../../../resources/steering/whisper_ja.json");
const ZONOS3_LACI_HEADS_JA: &str =
    include_str!("../../../resources/steering/zonos3_mini_heads_ja.json");
const ZONOS3_SHORT_TEXT_JSON: &str =
    include_str!("../../../resources/steering/short_text.json");

const SPAN_RAMP_FRAMES: f32 = 3.0;
const DEFAULT_FRAMES_PER_CHAR: f32 = 1.0;

#[derive(Clone, Debug)]
struct ResolvedControlSpan {
    start_frame: f32,
    end_frame: f32,
    ramp_frames: f32,
    token_range: Option<(usize, usize)>,
    deltas: HashMap<usize, Vec<f32>>,
}

struct SteeringBank {
    speaker_controls: HashMap<String, Vec<f32>>,
    whisper_ja: Option<(usize, Vec<f32>)>,
    controls: HashMap<String, (usize, Vec<f32>)>,
    timing: HashMap<String, Vec<(f32, f32)>>,
    release_onset_s: f32,
    release_ramp_s: f32,
    release_exempt: Vec<String>,
}

impl SteeringBank {
    fn load(cfg: &Zonos3Config, dim: usize, layers: usize, speaker_dim: usize) -> Result<Self> {
        let mut bank = Self {
            speaker_controls: HashMap::new(),
            whisper_ja: None,
            controls: HashMap::new(),
            timing: HashMap::new(),
            release_onset_s: 4.0,
            release_ramp_s: 1.0,
            release_exempt: vec!["delivery.tempo".into(), "delivery.whisper".into()],
        };
        let valid = |v: &[f32]| {
            v.len() == dim && v.iter().all(|x| x.is_finite()) && v.iter().any(|&x| x != 0.0)
        };
        let source = |v: &Value| {
            usize::try_from(v["source_index"].as_u64()?).ok().filter(|&i| i <= 2 * layers)
        };
        let disk = cfg.whisper_ja_path.as_ref().and_then(|p| std::fs::read_to_string(p).ok());
        bank.whisper_ja = disk
            .as_deref()
            .into_iter()
            .chain(cfg.embedded_whisper_ja)
            .chain(std::iter::once(ZONOS3_WHISPER_JA))
            .find_map(|raw| {
            let v: Value = serde_json::from_str(raw).ok()?;
            let index = source(&v)?;
            let delta = serde_json::from_value::<Vec<f32>>(v["vector"].clone()).ok()?;
            valid(&delta).then_some((index, delta))
        });

        let read_json = |path: &Path| -> Option<Value> {
            serde_json::from_reader(File::open(path).ok()?).ok()
        };
        let bundle = if let Some(path) = cfg.studio_bundle_path.as_deref() {
            read_json(path).context("unreadable studio bundle")?
        } else {
            serde_json::from_str(ZONOS3_CONTROLS)?
        };
        if let Some(timing_obj) = bundle["timing"].as_object() {
            for (k, arr) in timing_obj {
                if let Some(pairs) = arr.as_array() {
                    let mut pts: Vec<(f32, f32)> = pairs
                        .iter()
                        .filter_map(|p| {
                            let a = p.as_array()?;
                            if a.len() == 2 {
                                Some((a[0].as_f64()? as f32, a[1].as_f64()? as f32))
                            } else {
                                None
                            }
                        })
                        .collect();
                    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                    if !pts.is_empty() {
                        bank.timing.insert(k.clone(), pts);
                    }
                }
            }
        }
        let release = &bundle["steer_release"];
        if let Some(onset) = release["onset_seconds"].as_f64() {
            bank.release_onset_s = onset as f32;
        }
        if let Some(ramp) = release["ramp_seconds"].as_f64() {
            bank.release_ramp_s = ramp as f32;
        }
        if let Some(exempt) = release["exempt"].as_array() {
            bank.release_exempt = exempt.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect();
        }
        ensure!(bank.release_onset_s.is_finite() && bank.release_onset_s >= 0.0
            && bank.release_ramp_s.is_finite() && bank.release_ramp_s >= 0.0, "invalid steering schedule");
        let speaker_vector = |v: &[f32]| v.len() == speaker_dim
            && v.iter().all(|x| x.is_finite()) && v.iter().any(|&x| x != 0.0);
        let Some(path) = cfg.studio_bundle_path.as_deref() else {
            use base64::Engine;
            let rows = bundle["directions"].as_object().context("missing studio directions")?;
            for (name, entry) in rows {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(entry["f32_le"].as_str().context("missing studio vector")?)?;
                ensure!(bytes.len() % 4 == 0, "invalid studio vector bytes");
                let delta: Vec<_> = bytes.chunks_exact(4)
                    .map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect();
                match entry["space"].as_str() {
                    Some("attnres_source") if valid(&delta) => {
                        let index = source(entry).context("invalid studio layer")?;
                        bank.controls.insert(name.clone(), (index, delta));
                    }
                    Some("raw") if speaker_vector(&delta) => {
                        bank.speaker_controls.insert(name.clone(), delta);
                    }
                    _ => bail!("invalid packaged steering direction {name}"),
                }
            }
            return Ok(bank);
        };
        let sets = bundle["sets"].as_object().context("missing studio sets")?;
        for (name, rel) in sets {
            let Some(dir) = rel.as_str().map(|p| path.with_file_name(p)) else { continue };
            let Some(manifest) = read_json(&dir.join("manifest.json")) else { continue };
            let raw = manifest["space"] == "raw";
            if !raw && manifest["space"] != "attnres_source" { continue; }
            let index = source(&manifest);
            let Ok(entries) = std::fs::read_dir(dir) else { continue };
            for entry in entries.flatten() {
                let file = entry.path();
                if !file.extension().is_some_and(|e| e == "npy") {
                    continue;
                }
                let Some(axis) = file.file_stem().and_then(|s| s.to_str()) else { continue };
                if let Ok(delta) = load_npy_f32_1d(&file) {
                    if raw && speaker_vector(&delta) {
                        bank.speaker_controls.insert(format!("{name}.{axis}"), delta);
                    } else if !raw && valid(&delta) {
                        if let Some(index) = index {
                            bank.controls.insert(format!("{name}.{axis}"), (index, delta));
                        }
                    }
                }
            }
        }
        // Upstream studio bundle UI control "calm" maps to "emotions.serene".
        if !bank.controls.contains_key("emotions.calm") {
            if let Some(serene) = bank.controls.get("emotions.serene").cloned() {
                bank.controls.insert("emotions.calm".to_string(), serene);
            }
        }
        Ok(bank)
    }

    fn duration_factor(&self, controls: &[(String, f32)]) -> f32 {
        let mut factor = 1.0f32;
        for (did, table) in &self.timing {
            let dose: f32 = controls
                .iter()
                .filter(|(k, _)| k == did)
                .map(|(_, v)| *v)
                .sum();
            if dose.abs() < 1e-7 || table.is_empty() {
                continue;
            }
            let interp = if dose <= table[0].0 {
                table[0].1
            } else if dose >= table[table.len() - 1].0 {
                table[table.len() - 1].1
            } else {
                let mut val = 1.0f32;
                for w in table.windows(2) {
                    if dose >= w[0].0 && dose <= w[1].0 {
                        let span = (w[1].0 - w[0].0).max(1e-6);
                        let t = (dose - w[0].0) / span;
                        val = w[0].1 + (w[1].1 - w[0].1) * t;
                        break;
                    }
                }
                val
            };
            factor *= interp;
        }
        factor
    }

    fn hidden_deltas_for(&self, doses: &[(String, f32)]) -> Result<HashMap<usize, Vec<f32>>> {
        let mut out: HashMap<usize, Vec<f32>> = HashMap::new();
        for (name, strength) in doses {
            ensure!(strength.is_finite(), "control span dose for {name} must be finite");
            if strength.abs() < 1e-7 {
                continue;
            }
            if self.speaker_controls.contains_key(name) {
                bail!("raw speaker control {name} cannot vary inside control_spans");
            }
            if let Some((src_idx, ref v)) = self.controls.get(name) {
                let dst = out.entry(*src_idx).or_insert_with(|| vec![0.0f32; v.len()]);
                for (d, &val) in dst.iter_mut().zip(v.iter()) {
                    *d += val * *strength;
                }
            }
        }
        Ok(out)
    }

    fn resolve_control_spans(
        &self,
        req: &Zonos3SynthRequest,
        text: &str,
        token_char_ranges: &[(usize, usize)],
    ) -> Result<Vec<ResolvedControlSpan>> {
        if req.control_spans.is_empty() {
            return Ok(Vec::new());
        }
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let base_rate = req.control_span_rate.unwrap_or(DEFAULT_FRAMES_PER_CHAR)
            * self.duration_factor(&req.controls);
        ensure!(base_rate.is_finite() && base_rate > 0.0, "control_span_rate must be positive");

        let mut char_spans: Vec<(usize, usize, &Zonos3ControlSpan)> = Vec::new();
        let mut out = Vec::new();
        for s in &req.control_spans {
            let deltas = self.hidden_deltas_for(&s.controls)?;
            if deltas.is_empty() {
                continue;
            }
            if let Some((sf, ef)) = s.frame_range {
                ensure!(sf < ef, "control span frame_range [{sf}, {ef}) must be non-empty");
                out.push(ResolvedControlSpan {
                    start_frame: sf as f32,
                    end_frame: ef as f32,
                    ramp_frames: SPAN_RAMP_FRAMES,
                    token_range: None,
                    deltas,
                });
            } else {
                ensure!(
                    s.start_char < s.end_char && s.end_char <= n,
                    "control span [{}, {}) outside text length {n}",
                    s.start_char,
                    s.end_char
                );
                char_spans.push((s.start_char, s.end_char, s));
            }
        }
        if char_spans.is_empty() {
            return Ok(out);
        }
        char_spans.sort_by_key(|&(a, b, _)| (a, b));
        for w in char_spans.windows(2) {
            ensure!(
                w[1].0 >= w[0].1,
                "overlapping control spans [{}, {}) and [{}, {})",
                w[0].0,
                w[0].1,
                w[1].0,
                w[1].1
            );
        }
        let mut per_char = vec![base_rate; n];
        for &(a, b, s) in &char_spans {
            let local_rate = base_rate * self.duration_factor(&s.controls);
            for slot in &mut per_char[a..b] {
                *slot = local_rate;
            }
        }
        let mut frame_at = Vec::with_capacity(n + 1);
        frame_at.push(0.0f32);
        let mut acc = 0.0f32;
        for &r in &per_char {
            acc += r;
            frame_at.push(acc);
        }
        let trimmed_toks: Vec<(usize, usize)> = token_char_ranges
            .iter()
            .map(|&(mut a, mut b)| {
                while a < b && a < n && chars[a].is_whitespace() {
                    a += 1;
                }
                while b > a && b <= n && chars[b - 1].is_whitespace() {
                    b -= 1;
                }
                (a, b)
            })
            .collect();
        for (a, b, s) in char_spans {
            let deltas = self.hidden_deltas_for(&s.controls)?;
            if deltas.is_empty() {
                continue;
            }
            let mut ta = a;
            let mut tb = b;
            while ta < tb && ta < n && chars[ta].is_whitespace() {
                ta += 1;
            }
            while tb > ta && tb <= n && chars[tb - 1].is_whitespace() {
                tb -= 1;
            }
            let hits: Vec<usize> = trimmed_toks
                .iter()
                .enumerate()
                .filter_map(|(i, &(lo, hi))| (lo < hi && lo < tb && ta < hi).then_some(i))
                .collect();
            let tok_range = if let (Some(&first), Some(&last)) = (hits.first(), hits.last()) {
                (first, last + 1)
            } else {
                let first = trimmed_toks
                    .iter()
                    .enumerate()
                    .find_map(|(i, &(lo, hi))| (lo < hi && hi > ta).then_some(i))
                    .unwrap_or(trimmed_toks.len().saturating_sub(1));
                (first, first)
            };
            out.push(ResolvedControlSpan {
                start_frame: frame_at[a].round(),
                end_frame: frame_at[b].round(),
                ramp_frames: SPAN_RAMP_FRAMES,
                token_range: Some(tok_range),
                deltas,
            });
        }
        Ok(out)
    }

    // Raw directions live in the speaker space and must never reach a
    // hidden layer or replace an identity supplied by reference codes.
    fn move_speaker(&self, speaker: &mut [f32], controls: &[(String, f32)]) -> Result<()> {
        let mut delta = Vec::new();
        for (name, dose) in controls {
            let Some(direction) = self.speaker_controls.get(name) else { continue; };
            if *dose == 0.0 { continue; }
            ensure!(direction.len() == speaker.len() && dose.is_finite(), "invalid speaker direction");
            if delta.is_empty() { delta.resize(speaker.len(), 0.0); }
            for (dst, v) in delta.iter_mut().zip(direction) { *dst += v * dose; }
        }
        if delta.is_empty() { return Ok(()); }
        let norm = |x: &[f32]| dot_f32_simd(x, x).sqrt();
        let original = norm(speaker);
        for (v, change) in speaker.iter_mut().zip(delta) { *v += change; }
        let moved = norm(speaker);
        ensure!(original.is_finite() && moved.is_finite() && moved > 0.0, "invalid speaker norm");
        let scale = original / moved;
        for x in speaker { *x *= scale; }
        Ok(())
    }

    fn resolve_frame_deltas(
        &self,
        req: &Zonos3SynthRequest,
        frame: usize,
    ) -> HashMap<usize, Vec<f32>> {
        let mut out: HashMap<usize, Vec<f32>> = HashMap::new();
        let mut add = |src_idx: usize, vec: &[f32], scale: f32| {
            if scale.abs() < 1e-7 {
                return;
            }
            let dst = out.entry(src_idx).or_insert_with(|| vec![0.0f32; vec.len()]);
            for (d, &v) in dst.iter_mut().zip(vec.iter()) {
                *d += v * scale;
            }
        };
        if req.whisper_ja_dose.abs() > 1e-6 {
            if let Some((src_idx, ref v)) = self.whisper_ja {
                add(src_idx, v, req.whisper_ja_dose);
            }
        }
        let t_s = frame as f32 / 15.0;
        let onset = self.release_onset_s;
        let ramp = self.release_ramp_s;
        let hold = req.steer_hold.clamp(0.0, 1.0);
        let release_gain = if t_s < onset {
            1.0
        } else if t_s >= onset + ramp {
            hold
        } else {
            let p = (t_s - onset) / ramp;
            1.0 + (hold - 1.0) * p
        };
        for (name, strength) in &req.controls {
            if let Some((src_idx, ref v)) = self.controls.get(name) {
                let g = if self.release_exempt.iter().any(|e| e == name) {
                    1.0
                } else {
                    release_gain
                };
                add(*src_idx, v, *strength * g);
            }
        }
        for (src_idx, v) in &req.extra_steering {
            add(*src_idx, v, 1.0);
        }
        out
    }

    fn add_span_deltas(
        dst: &mut HashMap<usize, Vec<f32>>,
        spans: &[ResolvedControlSpan],
        frame: usize,
        follower: Option<&mut SpanFollower>,
    ) {
        let mut add = |src_idx: usize, vec: &[f32], scale: f32| {
            if scale.abs() < 1e-7 {
                return;
            }
            let entry = dst.entry(src_idx).or_insert_with(|| vec![0.0f32; vec.len()]);
            for (d, &v) in entry.iter_mut().zip(vec.iter()) {
                *d += v * scale;
            }
        };
        if let Some(foll) = follower {
            let weights = foll.weights(frame);
            for (span, &w) in spans.iter().zip(weights.iter()) {
                if w > 0.0 {
                    for (&src_idx, vec) in &span.deltas {
                        add(src_idx, vec, w);
                    }
                }
            }
            return;
        }
        let f = frame as f32;
        for span in spans {
            let r = span.ramp_frames.max(1.0);
            let up = (f - (span.start_frame - r)) / r;
            let down = ((span.end_frame + r) - f) / r;
            let w = up.min(down).clamp(0.0, 1.0);
            if w > 0.0 {
                for (&src_idx, vec) in &span.deltas {
                    add(src_idx, vec, w);
                }
            }
        }
    }
}

// -- Native LACI (Localized Attention-Constrained Inference) & SpanFollower --

#[derive(Clone, Debug)]
struct LaciHeads {
    heads: Vec<(usize, usize)>,
    radius: HashMap<(usize, usize), usize>,
    frames_per_token: f32,
}

impl LaciHeads {
    fn from_json_str(raw: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(raw)?;
        let arr = v["heads"].as_array().context("laci heads missing")?;
        ensure!(!arr.is_empty(), "laci heads empty");
        let mut heads = Vec::with_capacity(arr.len());
        let mut radius = HashMap::with_capacity(arr.len());
        for h in arr {
            let layer = h["layer"].as_u64().context("laci layer")? as usize;
            let head = h["head"].as_u64().context("laci head")? as usize;
            let rad = h["radius"].as_u64().unwrap_or(6) as usize;
            heads.push((layer, head));
            radius.insert((layer, head), rad);
        }
        let frames_per_token = v["frames_per_token"].as_f64().unwrap_or(3.0) as f32;
        Ok(Self {
            heads,
            radius,
            frames_per_token,
        })
    }

    fn window_for(&self, center: usize, text_len: usize) -> HashMap<(usize, usize), (usize, usize)> {
        let max_idx = text_len.saturating_sub(1);
        let mut out = HashMap::with_capacity(self.radius.len());
        for (&h, &r) in &self.radius {
            let lo = center.saturating_sub(r.saturating_sub(1)).min(max_idx);
            let hi = (center + r.saturating_sub(1)).min(max_idx).max(lo);
            out.insert(h, (lo, hi));
        }
        out
    }
}

fn laci_heads_key(language: &str) -> Option<&'static str> {
    match language.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "ja" | "jp" | "japanese" => Some("ja"),
        _ => None,
    }
}

fn laci_heads_bank() -> &'static HashMap<&'static str, LaciHeads> {
    static BANK: OnceLock<HashMap<&'static str, LaciHeads>> = OnceLock::new();
    BANK.get_or_init(|| {
        let mut m = HashMap::new();
        if let Ok(h) = LaciHeads::from_json_str(ZONOS3_LACI_HEADS_JA) {
            m.insert("ja", h);
        }
        m
    })
}

#[derive(Clone, Debug)]
struct AlignProbeState {
    text_start: usize,
    text_len: usize,
    heads: Vec<(usize, usize)>,
    mask: Option<HashMap<(usize, usize), (usize, usize)>>,
    acc: Vec<f32>,
}

impl AlignProbeState {
    fn new(text_start: usize, text_len: usize, heads: Vec<(usize, usize)>) -> Self {
        Self {
            text_start,
            text_len,
            heads,
            mask: None,
            acc: vec![0.0f32; text_len],
        }
    }

    fn reset_step(&mut self) {
        self.acc.fill(0.0);
    }

    fn readout(&self) -> (usize, f32) {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut sum = 0.0f32;
        let mut weighted = 0.0f32;
        for (i, &p) in self.acc.iter().enumerate() {
            if p > best_val {
                best_val = p;
                best_idx = i;
            }
            sum += p;
            weighted += p * (i as f32);
        }
        let centroid = weighted / sum.max(1e-30);
        (best_idx, centroid)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LaciFailureKind {
    Skip,
    Hallucination,
    Truncation,
    ShortRunOn,
}

#[derive(Clone, Debug)]
struct LaciFailure {
    kind: LaciFailureKind,
    #[allow(dead_code)]
    detect_row: usize,
    #[allow(dead_code)]
    onset_row: usize,
    rollback_row: usize,
    #[allow(dead_code)]
    bin: usize,
    frontier: usize,
}

#[derive(Clone, Debug)]
struct LaciDetector {
    text_len: usize,
    prior: f32,
    bin_tokens: usize,
    cover_frac: f32,
    skip_frac: f32,
    stall_factor: f32,
    min_stall_frames: usize,
    #[allow(dead_code)]
    tail_frames: usize,
    rollback_margin_frames: usize,
    pace_window_bins: usize,
    warmup_bins: usize,
    min_rollback_row: usize,
    nb: usize,
    obs_rows: Vec<usize>,
    obs_pos: Vec<usize>,
    bumps: Vec<usize>,
    counts: Vec<usize>,
    first_row: Vec<Option<usize>>,
    frontier: usize,
    last_advance_row: Option<usize>,
    done_row: Option<usize>,
    read_row: Option<usize>,
}

impl LaciDetector {
    fn new(
        text_len: usize,
        frames_per_token_prior: f32,
        opts: &Zonos3LaciOptions,
        min_rollback_row: usize,
    ) -> Self {
        let bin_tokens = opts.bin_tokens.max(1);
        let nb = text_len.max(1).div_ceil(bin_tokens);
        Self {
            text_len: text_len.max(1),
            prior: frames_per_token_prior.max(0.5),
            bin_tokens,
            cover_frac: 0.5,
            skip_frac: 0.15,
            stall_factor: 3.0,
            min_stall_frames: opts.min_stall_frames.max(8),
            tail_frames: 15,
            rollback_margin_frames: 8,
            pace_window_bins: 16,
            warmup_bins: 2,
            min_rollback_row,
            nb,
            obs_rows: Vec::new(),
            obs_pos: Vec::new(),
            bumps: Vec::new(),
            counts: vec![0; nb],
            first_row: vec![None; nb],
            frontier: 0,
            last_advance_row: None,
            done_row: None,
            read_row: None,
        }
    }

    fn reset_derived(&mut self) {
        self.counts.fill(0);
        self.first_row.fill(None);
        self.frontier = 0;
        self.last_advance_row = None;
        self.done_row = None;
        self.read_row = None;
    }

    fn tokens_in_bin(&self, b: usize) -> usize {
        self.bin_tokens.min(self.text_len.saturating_sub(b * self.bin_tokens)).max(1)
    }

    fn pace_tok(&self) -> f32 {
        let lo = self.frontier.saturating_sub(self.pace_window_bins);
        let mut rates: Vec<f32> = (lo..self.frontier)
            .map(|x| self.counts[x] as f32 / self.tokens_in_bin(x) as f32)
            .collect();
        if rates.len() < self.warmup_bins {
            return self.prior;
        }
        rates.sort_by(|a, b| a.total_cmp(b));
        let mid = rates.len() / 2;
        if rates.len() % 2 == 1 {
            rates[mid]
        } else {
            0.5 * (rates[mid - 1] + rates[mid])
        }
    }

    fn share(&self, b: usize) -> f32 {
        self.pace_tok() * self.tokens_in_bin(b) as f32
    }

    fn rollback(&self, onset: usize) -> usize {
        onset.saturating_sub(self.rollback_margin_frames).max(self.min_rollback_row)
    }

    fn last_pos_before(&self, row: usize) -> usize {
        let i = self.obs_rows.partition_point(|&r| r < row);
        if i > 0 { self.obs_pos[i - 1] } else { 0 }
    }

    #[allow(dead_code)]
    fn stop_row(&self) -> Option<usize> {
        self.done_row.map(|d| d + self.tail_frames)
    }

    fn commit_row(&self, next_row: usize) -> usize {
        if self.done_row.is_some() {
            return usize::MAX;
        }
        let mut min_onset = self.last_advance_row.unwrap_or(next_row).min(next_row);
        if self.frontier + 2 < self.nb {
            for &fr in &self.first_row[self.frontier + 2..] {
                if let Some(r) = fr {
                    min_onset = min_onset.min(r);
                }
            }
        }
        self.rollback(min_onset)
    }

    fn observe(&mut self, row: usize, pos: usize) -> Option<LaciFailure> {
        let clamped_pos = pos.min(self.text_len - 1);
        self.obs_rows.push(row);
        self.obs_pos.push(clamped_pos);
        self.step(row, clamped_pos)
    }

    fn step(&mut self, row: usize, pos: usize) -> Option<LaciFailure> {
        let b = (pos / self.bin_tokens).min(self.nb - 1);
        self.counts[b] += 1;
        if self.first_row[b].is_none() {
            self.first_row[b] = Some(row);
        }
        if self.last_advance_row.is_none() {
            self.last_advance_row = Some(row);
        }

        if b > self.frontier && (self.counts[b] as f32) >= self.cover_frac * self.share(b) {
            for x in (self.frontier + 1)..b {
                if (self.counts[x] as f32) < self.skip_frac * self.share(x) {
                    let onset = self.first_row[(x + 1)..self.nb]
                        .iter()
                        .flatten()
                        .copied()
                        .min()
                        .unwrap_or(row);
                    return Some(LaciFailure {
                        kind: LaciFailureKind::Skip,
                        detect_row: row,
                        onset_row: onset,
                        rollback_row: self.rollback(onset),
                        bin: x,
                        frontier: b,
                    });
                }
            }
            self.frontier = b;
            self.last_advance_row = Some(row);
        }

        if self.done_row.is_none() {
            let limit = (self.stall_factor * self.pace_tok() * self.bin_tokens as f32)
                .max(self.min_stall_frames as f32);
            let last_adv = self.last_advance_row.unwrap_or(row);
            if row.saturating_sub(last_adv) as f32 > limit {
                return Some(LaciFailure {
                    kind: LaciFailureKind::Hallucination,
                    detect_row: row,
                    onset_row: last_adv,
                    rollback_row: self.rollback(last_adv),
                    bin: self.frontier + 1,
                    frontier: self.frontier,
                });
            }
        }

        if self.read_row.is_none() && pos + 1 >= self.text_len {
            self.read_row = Some(row);
        }
        if self.done_row.is_none()
            && self.read_row.is_some()
            && self.frontier + 2 >= self.nb
            && (self.counts[self.nb - 1] as f32) >= self.share(self.nb - 1)
        {
            self.done_row = Some(row);
        }
        None
    }

    fn on_eos(&self, row: usize) -> Option<LaciFailure> {
        if self.frontier + 2 < self.nb {
            Some(LaciFailure {
                kind: LaciFailureKind::Truncation,
                detect_row: row,
                onset_row: row,
                rollback_row: self.rollback(row),
                bin: self.frontier + 1,
                frontier: self.frontier,
            })
        } else {
            None
        }
    }

    fn truncate(&mut self, row: usize) {
        let keep = self.obs_rows.partition_point(|&r| r < row);
        let rows = self.obs_rows[..keep].to_vec();
        let poss = self.obs_pos[..keep].to_vec();
        let bumps: Vec<usize> = self.bumps.iter().copied().filter(|&r| r < row).collect();
        self.obs_rows.clear();
        self.obs_pos.clear();
        self.reset_derived();
        let mut bi = 0usize;
        for (r, p) in rows.into_iter().zip(poss.into_iter()) {
            while bi < bumps.len() && r > bumps[bi] {
                if let Some(ref mut la) = self.last_advance_row {
                    *la = (*la).max(bumps[bi]);
                }
                bi += 1;
            }
            self.obs_rows.push(r);
            self.obs_pos.push(p);
            let _ = self.step(r, p);
        }
        if let Some(ref mut la) = self.last_advance_row {
            *la = (*la).max(row);
        }
        let mut next_bumps = bumps;
        next_bumps.push(row);
        self.bumps = next_bumps;
    }
}

#[derive(Clone, Debug)]
struct AciCenter {
    text_len: usize,
    c0: usize,
    d: Vec<f32>,
    center: usize,
}

impl AciCenter {
    fn new(c0: usize, text_len: usize) -> Self {
        let max_idx = text_len.saturating_sub(1);
        let clamped = c0.min(max_idx);
        Self {
            text_len: text_len.max(1),
            c0: clamped,
            d: vec![0.0f32],
            center: clamped,
        }
    }

    fn update(&mut self, m: f32) -> usize {
        if self.c0 + self.d.len() < self.text_len {
            self.d.push(f32::INFINITY);
        }
        for i in (1..self.d.len()).rev() {
            let diff = m - (self.c0 + i) as f32;
            self.d[i] = self.d[i].min(self.d[i - 1]) + diff * diff;
        }
        let diff0 = m - self.c0 as f32;
        self.d[0] += diff0 * diff0;
        let mut best = 0usize;
        for i in 1..self.d.len() {
            if self.d[i] < self.d[best] {
                best = i;
            }
        }
        self.center = (self.c0 + best).max(self.center).min(self.center + 1);
        self.center
    }
}

#[derive(Clone, Debug)]
struct SpanFollower {
    ranges: Vec<(usize, usize)>,
    lead: f32,
    lag: f32,
    smooth: usize,
    ramp: usize,
    frames: Vec<usize>,
    pos: Vec<usize>,
    best: f32,
    enter: Vec<Option<(usize, isize)>>,
    exit: Vec<Option<(usize, isize)>>,
    weights_cache: HashMap<usize, Vec<f32>>,
}

impl SpanFollower {
    fn new(ranges: Vec<(usize, usize)>, lead: f32, lag: f32) -> Self {
        let k = ranges.len();
        Self {
            ranges,
            lead,
            lag,
            smooth: 3,
            ramp: SPAN_RAMP_FRAMES as usize,
            frames: Vec::new(),
            pos: Vec::new(),
            best: 0.0,
            enter: vec![None; k],
            exit: vec![None; k],
            weights_cache: HashMap::new(),
        }
    }

    fn observe(&mut self, frame: usize, pos: usize) {
        if self.frames.last().is_some_and(|&last| frame <= last) {
            return;
        }
        self.frames.push(frame);
        self.pos.push(pos);
        self.advance(self.pos.len());
    }

    fn advance(&mut self, n: usize) {
        let start = n.saturating_sub(self.smooth);
        let mut slice: Vec<usize> = self.pos[start..n].to_vec();
        slice.sort_unstable();
        let mid = slice.len() / 2;
        let med = if slice.len() % 2 == 1 {
            slice[mid] as f32
        } else {
            0.5 * (slice[mid - 1] + slice[mid]) as f32
        };
        self.best = self.best.max(med).min(self.best + 1.0);
    }

    fn weights(&mut self, frame: usize) -> Vec<f32> {
        if let Some(w) = self.weights_cache.get(&frame) {
            return w.clone();
        }
        let s = self.best;
        let ramp = self.ramp.max(1) as isize;
        for (k, &(a, b)) in self.ranges.iter().enumerate() {
            if a >= b {
                continue;
            }
            if self.enter[k].is_none() && s >= (a as f32) - self.lead {
                let anchor = if self.frames.is_empty() {
                    frame as isize - ramp + 1
                } else {
                    frame as isize
                };
                self.enter[k] = Some((frame, anchor));
            }
            if self.enter[k].is_some() && self.exit[k].is_none() && s >= (b as f32) + self.lag {
                self.exit[k] = Some((frame, frame as isize));
            }
        }
        let mut w = Vec::with_capacity(self.ranges.len());
        let rf = ramp as f32;
        for k in 0..self.ranges.len() {
            let Some((_, anchor)) = self.enter[k] else {
                w.push(0.0);
                continue;
            };
            let up = ((frame as isize - anchor + 1) as f32) / rf;
            let down = match self.exit[k] {
                None => 1.0,
                Some((_, ex)) => ((ex + ramp - 1 - frame as isize) as f32) / rf,
            };
            w.push(up.min(down).clamp(0.0, 1.0));
        }
        self.weights_cache.insert(frame, w.clone());
        w
    }

    fn truncate(&mut self, frame: usize) {
        let keep = self.frames.partition_point(|&f| f < frame);
        self.frames.truncate(keep);
        self.pos.truncate(keep);
        self.best = 0.0;
        for n in 1..=keep {
            self.advance(n);
        }
        for e in &mut self.enter {
            if e.is_some_and(|(f, _)| f >= frame) {
                *e = None;
            }
        }
        for e in &mut self.exit {
            if e.is_some_and(|(f, _)| f >= frame) {
                *e = None;
            }
        }
        self.weights_cache.retain(|&f, _| f < frame);
    }
}

// -- Short-text filler + codes-only silence classifier (`short_text.json`) ---

struct ShortTextRegistry {
    pause_marker_cp: u32,
    max_words: usize,
    max_ratio: (usize, usize),
    lookback: usize,
    min_voiced: usize,
    max_frames: usize,
    max_retries: usize,
    n_codebooks: usize,
    codebook_size: usize,
    threshold: i32,
    weights: Vec<i8>,
    fillers: HashMap<String, String>,
}

impl ShortTextRegistry {
    fn global() -> &'static Self {
        static REG: OnceLock<ShortTextRegistry> = OnceLock::new();
        REG.get_or_init(|| {
            use base64::Engine;
            let d: Value =
                serde_json::from_str(ZONOS3_SHORT_TEXT_JSON).expect("valid short_text.json");
            let pause_marker_cp = d["pause_marker"]
                .as_str()
                .and_then(|s| s.chars().next())
                .map(|c| c as u32)
                .unwrap_or(0xE004);
            let s = &d["silence"];
            let cut = &d["cut"];
            let n_codebooks = s["n_codebooks"].as_u64().unwrap_or(10) as usize;
            let codebook_size = s["codebook_size"].as_u64().unwrap_or(4096) as usize;
            let threshold = s["threshold"].as_i64().unwrap_or(102) as i32;
            let raw = base64::engine::general_purpose::STANDARD
                .decode(s["weights"].as_str().unwrap_or(""))
                .unwrap_or_default();
            let weights: Vec<i8> = raw.into_iter().map(|b| b as i8).collect();
            let mut fillers = HashMap::new();
            if let Some(obj) = d["fillers"].as_object() {
                for (k, v) in obj {
                    if let Some(fv) = v.as_str() {
                        fillers.insert(k.clone(), fv.to_string());
                    }
                }
            }
            ShortTextRegistry {
                pause_marker_cp,
                max_words: d["max_words"].as_u64().unwrap_or(2) as usize,
                max_ratio: (
                    d["max_ratio"][0].as_u64().unwrap_or(2) as usize,
                    d["max_ratio"][1].as_u64().unwrap_or(5) as usize,
                ),
                lookback: cut["lookback"].as_u64().unwrap_or(2) as usize,
                min_voiced: cut["min_voiced"].as_u64().unwrap_or(3) as usize,
                max_frames: cut["max_frames"].as_u64().unwrap_or(15) as usize,
                max_retries: cut["max_retries"].as_u64().unwrap_or(2) as usize,
                n_codebooks,
                codebook_size,
                threshold,
                weights,
                fillers,
            }
        })
    }

    fn filler_for(&self, language: &str) -> Option<&str> {
        let norm = language.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "ja" | "jp" | "japanese" => self.fillers.get("ja").map(String::as_str),
            _ => None,
        }
    }

    fn maybe_wrap_prompt(
        &self,
        text: &str,
        language: &str,
        tokenizer: &Zonos3Tokenizer,
        extra: Option<&TextExtraSpec>,
    ) -> Option<(String, usize)> {
        let extra = extra?;
        if !extra.has_pause_marker_cp(self.pause_marker_cp) {
            return None;
        }
        let filler = self.filler_for(language)?;
        // Reject texts containing phoneme, start, or pause PUA markers.
        if text.chars().any(|c| {
            let cp = c as u32;
            cp == PHONEME_OPEN_CP
                || cp == PHONEME_CLOSE_CP
                || cp == START_MARKER_CP
                || (PAUSE_MARKER_FIRST_CP..=PAUSE_MARKER_LAST_CP).contains(&cp)
        }) {
            return None;
        }
        if text.split_whitespace().count() > self.max_words {
            return None;
        }
        let (n_ids, _) = tokenizer.encode_payload_with_offsets(text, Some(extra));
        let (f_ids, _) = tokenizer.encode_payload_with_offsets(filler, Some(extra));
        if n_ids.is_empty() || n_ids.len() * self.max_ratio.1 > f_ids.len() * self.max_ratio.0 {
            return None;
        }
        let pause_ch = char::from_u32(self.pause_marker_cp)?;
        let text_chars = text.chars().count();
        let full = format!("{text}{pause_ch}{filler}");
        let full_chars: Vec<char> = full.chars().collect();
        let (_, ranges) = tokenizer.encode_with_bos_eos_and_offsets(&full, Some(extra));
        for (i, &(a, b)) in ranges.iter().enumerate() {
            if a > text_chars
                && b > a
                && full_chars[a..b.min(full_chars.len())].iter().any(|c| !c.is_whitespace())
            {
                return Some((full, i));
            }
        }
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShortCutDecision {
    Cut(usize),
    RunOn(usize),
}

#[derive(Clone, Debug)]
struct ShortCut {
    filler_token: usize,
    n_codebooks: usize,
    enter: Option<usize>,
    decided: Option<ShortCutDecision>,
    rows: Vec<Vec<i32>>,
    silent: Vec<bool>,
}

impl ShortCut {
    fn new(filler_token: usize, n_codebooks: usize) -> Self {
        Self {
            filler_token,
            n_codebooks,
            enter: None,
            decided: None,
            rows: Vec::new(),
            silent: Vec::new(),
        }
    }

    fn truncate(&mut self, n: usize) {
        self.rows.truncate(n);
        self.silent.truncate(n.saturating_sub(self.n_codebooks.saturating_sub(1)));
        if self.enter.is_some_and(|e| e >= n) {
            self.enter = None;
        }
        self.decided = None;
        self.decide();
    }

    fn observe_reading(&mut self, frame: usize, pos: usize) {
        if self.enter.is_none() && pos >= self.filler_token {
            self.enter = Some(frame);
            self.decide();
        }
    }

    fn observe_row(&mut self, row: &[i32]) {
        self.rows.push(row[..self.n_codebooks].to_vec());
        if self.rows.len() >= self.n_codebooks {
            let f = self.rows.len() - self.n_codebooks;
            let is_sil = self.is_silent_frame(f);
            self.silent.push(is_sil);
            self.decide();
        }
    }

    fn is_silent_frame(&self, f: usize) -> bool {
        let reg = ShortTextRegistry::global();
        if reg.weights.len() < reg.n_codebooks * reg.codebook_size || self.n_codebooks > reg.n_codebooks {
            return false;
        }
        let mut sum = 0i32;
        for k in 0..self.n_codebooks {
            let c = self.rows[f + k][k];
            if c < 0 || (c as usize) >= reg.codebook_size {
                return false;
            }
            sum += reg.weights[k * reg.codebook_size + c as usize] as i32;
        }
        sum > reg.threshold
    }

    fn decide(&mut self) {
        let (None, Some(enter)) = (self.decided, self.enter) else {
            return;
        };
        let reg = ShortTextRegistry::global();
        let mut voiced = 0usize;
        for (f, &sil) in self.silent.iter().enumerate() {
            if !sil {
                voiced += 1;
            }
            if f < enter.saturating_sub(reg.lookback) {
                continue;
            }
            if f + 1 > enter + reg.max_frames {
                self.decided = Some(ShortCutDecision::RunOn(enter));
                return;
            }
            if sil && voiced >= reg.min_voiced {
                self.decided = Some(ShortCutDecision::Cut(f + 1));
                return;
            }
        }
    }
}

// -- Mixed-radix FFT for `n_fft = 736 (32*23)` and `2208 (32*3*23)` ----------

struct MixedRadixFftF32 {
    n: usize,
    factors: Vec<usize>,
    tw_inv: Vec<(f32, f32)>,
}

impl MixedRadixFftF32 {
    fn try_new(n: usize) -> Result<Self> {
        ensure!(n >= 2 && n % 2 == 0, "unsupported FFT length {n} (must be even and >= 2)");
        let mut x = n;
        let mut factors = Vec::new();
        for p in [2usize, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31] {
            while x % p == 0 {
                factors.push(p);
                x /= p;
            }
        }
        ensure!(x == 1, "unsupported FFT length {n} (remaining prime factor {x} > 31)");
        let mut tw_inv = Vec::with_capacity(n);
        let step = 2.0 * PI_F64 / (n as f64);
        for k in 0..n {
            let ang = step * (k as f64);
            tw_inv.push((ang.cos() as f32, ang.sin() as f32));
        }
        Ok(Self { n, factors, tw_inv })
    }

    #[cfg(test)]
    fn new(n: usize) -> Self {
        Self::try_new(n).expect("valid FFT length")
    }

    /// Inverse complex FFT (unnormalized sum or scaled by `1/n` when `normalize=true`).
    fn irfft_real_out(
        &self,
        mag_re: &[f32],
        mag_im: &[f32],
        out: &mut [f32],
        scratch_re: &mut [f32],
        scratch_im: &mut [f32],
        tmp_re: &mut [f32],
        tmp_im: &mut [f32],
    ) {
        let n = self.n;
        let half = n / 2;
        for k in 0..=half {
            scratch_re[k] = mag_re[k];
            scratch_im[k] = mag_im[k];
        }
        for k in (half + 1)..n {
            let mirror = n - k;
            scratch_re[k] = mag_re[mirror];
            scratch_im[k] = -mag_im[mirror];
        }
        // Stockham autosort mixed-radix inverse FFT: exact for 736 and 2208.
        let mut m = 1usize; // current sub-DFT stride
        let mut in_re = scratch_re;
        let mut in_im = scratch_im;
        let mut out_re = tmp_re;
        let mut out_im = tmp_im;
        for &r in &self.factors {
            let mh = n / (m * r);
            // Input interpreted as [mh, r, m], output as [mh, m, r] wait:
            // Standard Stockham DIT: input[q*mh + j] -> output[q'*m + j]
            let tw_stride = n / (m * r);
            for j in 0..mh {
                for k in 0..m {
                    // Load r points from input: indices (p * mh + j) * m + k?
                    // Use textbook Stockham: stage spans blocks of length `m * r`,
                    // butterfly reads input at `a = p * (n / r) + j * m + k`, writes output at `b = (j * r + p) * m + k`.
                    let mut sum_re = [0.0f32; 32];
                    let mut sum_im = [0.0f32; 32];
                    if r <= 32 {
                        let mut xre = [0.0f32; 32];
                        let mut xim = [0.0f32; 32];
                        let base_step = mh * m;
                        for p in 0..r {
                            let idx = p * base_step + j * m + k;
                            let tw_idx = (p * k * tw_stride) % n;
                            let (wr, wi) = self.tw_inv[tw_idx];
                            let sr = in_re[idx];
                            let si = in_im[idx];
                            xre[p] = sr * wr - si * wi;
                            xim[p] = sr * wi + si * wr;
                        }
                        if r == 2 {
                            sum_re[0] = xre[0] + xre[1];
                            sum_im[0] = xim[0] + xim[1];
                            sum_re[1] = xre[0] - xre[1];
                            sum_im[1] = xim[0] - xim[1];
                        } else if r == 3 {
                            const C: f32 = -0.5;
                            const S: f32 = 0.866_025_4;
                            let t1r = xre[1] + xre[2];
                            let t1i = xim[1] + xim[2];
                            let t2r = xre[1] - xre[2];
                            let t2i = xim[1] - xim[2];
                            sum_re[0] = xre[0] + t1r;
                            sum_im[0] = xim[0] + t1i;
                            let mr = xre[0] + C * t1r;
                            let mi = xim[0] + C * t1i;
                            sum_re[1] = mr - S * t2i;
                            sum_im[1] = mi + S * t2r;
                            sum_re[2] = mr + S * t2i;
                            sum_im[2] = mi - S * t2r;
                        } else {
                            let sub_step = n / r;
                            for q in 0..r {
                                let mut ar = 0.0f32;
                                let mut ai = 0.0f32;
                                for p in 0..r {
                                    let (wr, wi) = self.tw_inv[(p * q * sub_step) % n];
                                    ar += xre[p] * wr - xim[p] * wi;
                                    ai += xre[p] * wi + xim[p] * wr;
                                }
                                sum_re[q] = ar;
                                sum_im[q] = ai;
                            }
                        }
                        for q in 0..r {
                            let oidx = (j * r + q) * m + k;
                            out_re[oidx] = sum_re[q];
                            out_im[oidx] = sum_im[q];
                        }
                    } else {
                        let base_step = mh * m;
                        let sub_step = n / r;
                        for q in 0..r {
                            let mut ar = 0.0f32;
                            let mut ai = 0.0f32;
                            for p in 0..r {
                                let idx = p * base_step + j * m + k;
                                let (wr, wi) = self.tw_inv[((p * k * tw_stride) + (p * q * sub_step)) % n];
                                ar += in_re[idx] * wr - in_im[idx] * wi;
                                ai += in_re[idx] * wi + in_im[idx] * wr;
                            }
                            let oidx = (j * r + q) * m + k;
                            out_re[oidx] = ar;
                            out_im[oidx] = ai;
                        }
                    }
                }
            }
            std::mem::swap(&mut in_re, &mut out_re);
            std::mem::swap(&mut in_im, &mut out_im);
            m *= r;
        }
        let inv_n = 1.0f32 / (n as f32);
        for i in 0..n {
            out[i] = in_re[i] * inv_n;
        }
    }
}

// -- Math helpers ------------------------------------------------------------

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn parallel_chunks<F>(pool: Option<&ECoreThreadPool>, dst: &mut [f32], grain: usize, run: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    if let Some(pool) = pool.filter(|_| dst.len() > grain) {
        pool.for_chunks_mut(dst, grain, run);
    } else {
        run(0, dst);
    }
}

fn rope_interleaved_inplace(x: &mut [f32], seq: usize, heads: usize, hd: usize, pos0: usize, theta: f32) {
    let half = hd / 2;
    let freqs: Vec<_> = (0..half).map(|i| theta.powf(-((2 * i) as f32) / hd as f32)).collect();
    for t in 0..seq {
        let pos = (pos0 + t) as f32;
        for (i, &freq) in freqs.iter().enumerate() {
            let (s, c) = (pos * freq).sin_cos();
            for h in 0..heads {
                let base = (t * heads + h) * hd + 2 * i;
                let a = x[base];
                let b = x[base + 1];
                x[base] = a * c - b * s;
                x[base + 1] = a * s + b * c;
            }
        }
    }
}

fn bf16_row_into_f32(w: &[u16], cols: usize, row: usize, dst: &mut [f32]) {
    let src = &w[row * cols..(row + 1) * cols];
    for (d, &b) in dst.iter_mut().zip(src.iter()) {
        *d = bf16_to_f32(b);
    }
}

fn bf16_row_add_into_f32(w: &[u16], cols: usize, row: usize, dst: &mut [f32]) {
    let src = &w[row * cols..(row + 1) * cols];
    for (d, &b) in dst.iter_mut().zip(src.iter()) {
        *d += bf16_to_f32(b);
    }
}

// -- Zonos3MiniLM (11 layers: 8 GDN + 3 GQA + Dense L0 + MoE L1..L10) -------

struct GdnWeights {
    in_proj: Bf16Ref,
    conv: Vec<f32>,
    out_weight: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    wo: Bf16Ref,
}

struct AttnWeights {
    wq: Bf16Ref,
    wkv: Bf16Ref,
    wo: Bf16Ref,
    temp_abs: Vec<f32>,
    gater: Bf16Ref,
}

enum LmAttn {
    Gdn(GdnWeights),
    Global(AttnWeights),
}

struct DenseWeights {
    w_in: Bf16Ref,
    w_out: Bf16Ref,
}

struct MoeWeights {
    rmsnorm_eda: Vec<f32>,
    router_linear: Bf16Ref,
    balancing_biases: Vec<f32>,
    latent_down: Bf16Ref,
    latent_up: Bf16Ref,
    gate_up_proj: Bf16Ref, // [64, 3072, 256]
    down_proj: Bf16Ref,    // [64, 256, 1536]
}

enum LmFfn {
    Dense(DenseWeights),
    Moe(MoeWeights),
}

struct LmLayer {
    attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    attn: LmAttn,
    ffn: LmFfn,
}

#[derive(Clone)]
struct LmConfig {
    dim: usize,
    n_layers: usize,
    n_codebooks: usize,
    codebook_size: usize,
    audio_pad_id: i32,
    eoa_id: i32,
    text_vocab: i32,
    audio_vocab: usize,
    max_seqlen: usize,
    norm_eps: f32,
    rope_theta: f32,
    loss_softcap: f32,
    gdn_heads: usize,
    gdn_head_dim: usize,
    gdn_kernel: usize,
    gdn_period: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    ffn_hidden: usize,
    n_experts: usize,
    moe_topk: usize,
    moe_hidden: usize,
    moe_routed_dim: usize,
    speaker_embedding_dim: usize,
    reference_max_frames: usize,
    condition_names: Vec<String>,
    condition_bucket_counts: Vec<usize>,
    condition_edges: HashMap<String, Vec<f32>>,
}

struct Zonos3Lm {
    cfg: LmConfig,
    embedders: Vec<Bf16Ref>,
    /// Optional extra text embedding rows appended past `text_vocab + 1` (sidecar or merged `text_extra_rows`).
    extra_text_rows: Vec<f32>,
    text_extra_spec: Option<TextExtraSpec>,
    layers: Vec<LmLayer>,
    out_norm: Vec<f32>,
    multi_output: Bf16Ref,
    block_attnres_queries: Vec<f32>, // [23, 1024]
    speaker_proj_w: Bf16Ref,
    speaker_proj_b: Vec<f32>,
    condition_embeddings: Vec<Bf16Ref>,
}

#[derive(Default)]
struct FfnScratch {
    normed: Vec<f32>,
    logits: Vec<f32>,
    latent: Vec<f32>,
    routed: Vec<f32>,
    grouped: Vec<Vec<(usize, usize)>>,
    batches: Vec<ExpertRows>,
    weights: Vec<f32>,
    projected: Vec<f32>,
    inputs: Vec<f32>,
    gate_up: Vec<f32>,
    hidden: Vec<f32>,
    outputs: Vec<f32>,
}

fn stable_top_two(logits: &[f32], biases: &[f32]) -> [usize; 2] {
    let score = |i: usize| logits[i] - biases[i];
    let mut first = 0;
    let mut second = 1;
    if score(second) > score(first) {
        std::mem::swap(&mut first, &mut second);
    }
    for i in 2..logits.len() {
        let value = score(i);
        if value > score(first) {
            second = first;
            first = i;
        } else if value > score(second) {
            second = i;
        }
    }
    [first, second]
}

#[derive(Clone)]
struct LmCache {
    position: usize,
    kv_k: Vec<Vec<f32>>,      // indexed by layer (only global layers populated)
    kv_v: Vec<Vec<f32>>,
    gdn_state: Vec<Vec<f32>>, // [4 * 128 * 128]
    conv_state: Vec<Vec<f32>>, // [1536 * 3]
}

impl LmCache {
    fn new(cfg: &LmConfig) -> Self {
        let gdn_inner = cfg.gdn_heads * cfg.gdn_head_dim;
        let mut kv_k = Vec::with_capacity(cfg.n_layers);
        let mut kv_v = Vec::with_capacity(cfg.n_layers);
        let mut gdn_state = Vec::with_capacity(cfg.n_layers);
        let mut conv_state = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            kv_k.push(Vec::new());
            kv_v.push(Vec::new());
            if (l + 1) % cfg.gdn_period != 0 {
                gdn_state.push(vec![0.0f32; cfg.gdn_heads * cfg.gdn_head_dim * cfg.gdn_head_dim]);
                conv_state.push(vec![0.0f32; 3 * gdn_inner * cfg.gdn_kernel.saturating_sub(1)]);
            } else {
                gdn_state.push(Vec::new());
                conv_state.push(Vec::new());
            }
        }
        Self {
            position: 0,
            kv_k,
            kv_v,
            gdn_state,
            conv_state,
        }
    }
}

impl Zonos3Lm {
    fn load(
        st: &Arc<SafetensorsMmap>,
        lm_val: &Value,
        extra_rows_path: Option<&Path>,
    ) -> Result<Self> {
        let codebook_size = lm_val["codebook_size"].as_u64().context("codebook_size")? as usize;
        let mut condition_edges = HashMap::new();
        if let Some(obj) = lm_val["condition_edges"].as_object() {
            for (k, arr) in obj {
                if let Some(a) = arr.as_array() {
                    condition_edges.insert(
                        k.clone(),
                        a.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect(),
                    );
                }
            }
        }
        let cfg = LmConfig {
            dim: lm_val["dim"].as_u64().context("dim")? as usize,
            n_layers: lm_val["n_layers"].as_u64().context("n_layers")? as usize,
            n_codebooks: lm_val["n_codebooks"].as_u64().context("n_codebooks")? as usize,
            codebook_size,
            audio_pad_id: lm_val["audio_pad_id"].as_i64().context("audio_pad_id")? as i32,
            eoa_id: lm_val["eoa_id"].as_i64().context("eoa_id")? as i32,
            text_vocab: lm_val["text_vocab"].as_i64().context("text_vocab")? as i32,
            audio_vocab: codebook_size + 2,
            max_seqlen: lm_val["max_seqlen"].as_u64().unwrap_or(32768) as usize,
            norm_eps: lm_val["norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            rope_theta: lm_val["rope_theta"].as_f64().unwrap_or(10000.0) as f32,
            loss_softcap: lm_val["loss_softcap"].as_f64().unwrap_or(15.0) as f32,
            gdn_heads: lm_val["gdn_heads"].as_u64().context("gdn_heads")? as usize,
            gdn_head_dim: lm_val["gdn_head_dim"].as_u64().context("gdn_head_dim")? as usize,
            gdn_kernel: lm_val["gdn_kernel"].as_u64().context("gdn_kernel")? as usize,
            gdn_period: lm_val["gdn_period"].as_u64().context("gdn_period")? as usize,
            n_heads: lm_val["n_heads"].as_u64().context("n_heads")? as usize,
            n_kv_heads: lm_val["n_kv_heads"].as_u64().context("n_kv_heads")? as usize,
            head_dim: lm_val["head_dim"].as_u64().context("head_dim")? as usize,
            ffn_hidden: lm_val["ffn_hidden"].as_u64().context("ffn_hidden")? as usize,
            n_experts: lm_val["n_experts"].as_u64().context("n_experts")? as usize,
            moe_topk: lm_val["moe_topk"].as_u64().context("moe_topk")? as usize,
            moe_hidden: lm_val["moe_hidden"].as_u64().context("moe_hidden")? as usize,
            moe_routed_dim: lm_val["moe_routed_dim"].as_u64().context("moe_routed_dim")? as usize,
            speaker_embedding_dim: lm_val["speaker_embedding_dim"].as_u64().unwrap_or(192) as usize,
            reference_max_frames: lm_val["reference_max_frames"].as_u64().unwrap_or(900) as usize,
            condition_names: lm_val["condition_names"]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                .unwrap_or_default(),
            condition_bucket_counts: lm_val["condition_bucket_counts"]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|v| v as usize)).collect())
                .unwrap_or_default(),
            condition_edges,
        };

        ensure!(cfg.gdn_kernel >= 1, "gdn_kernel must be >= 1, got {}", cfg.gdn_kernel);
        ensure!(cfg.gdn_period >= 1, "gdn_period must be >= 1, got {}", cfg.gdn_period);
        ensure!(cfg.moe_topk > 0 && cfg.moe_topk <= cfg.n_experts, "invalid expert count");
        ensure!(cfg.n_codebooks >= 1, "n_codebooks must be >= 1");
        ensure!(cfg.codebook_size >= 1, "codebook_size must be >= 1");
        let mut embedders = Vec::with_capacity(cfg.n_codebooks + 1);
        let mut text_emb_rows = 0usize;
        for cb in 0..=cfg.n_codebooks {
            let (shape, ref_w) =
                Bf16Ref::from_mmap(st, &format!("lm.multi_embedder.embedders.{cb}.weight"))?;
            if cb == cfg.n_codebooks {
                text_emb_rows = shape.first().copied().unwrap_or(0);
            }
            embedders.push(ref_w);
        }
        let base_text_rows = (cfg.text_vocab as usize) + 1;
        let mut extra_text_rows = Vec::new();
        let mut text_extra_spec: Option<TextExtraSpec> = None;
        if text_emb_rows > base_text_rows {
            let extra_n = text_emb_rows - base_text_rows;
            let start_id = (extra_n >= 1).then_some(base_text_rows as u32);
            let pause_n = extra_n.saturating_sub(1).min(8);
            let pause_ids = (0..pause_n)
                .map(|j| (base_text_rows + 1 + j) as u32)
                .collect();
            text_extra_spec = Some(TextExtraSpec { start_id, pause_ids });
        } else if let Some(extra_path) = extra_rows_path {
            if extra_path.is_file() {
                if let Ok(est) = SafetensorsMmap::open(extra_path) {
                    let tensor_name = est
                        .tensors
                        .keys()
                        .find(|k| {
                            let shape = &est.tensors[*k].shape;
                            shape.len() == 2 && shape[1] == cfg.dim && shape[0] >= 1
                        })
                        .cloned();
                    if let Some(tname) = tensor_name {
                        if let Ok((meta, slice)) = est.f32_cow(&tname) {
                            let extra_n = meta.shape[0];
                            if slice.len() == extra_n * cfg.dim && slice.iter().all(|v| v.is_finite()) {
                                extra_text_rows = slice.to_vec();
                                let start_id = (extra_n >= 1).then_some(base_text_rows as u32);
                                let pause_n = extra_n.saturating_sub(1).min(8);
                                let pause_ids = (0..pause_n)
                                    .map(|j| (base_text_rows + 1 + j) as u32)
                                    .collect();
                                text_extra_spec = Some(TextExtraSpec { start_id, pause_ids });
                            }
                        }
                    }
                }
            }
        }
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = format!("lm.layers.{l}");
            let attention_norm = Bf16Ref::from_mmap(st, &format!("{p}.attention_norm.weight"))?.1.to_f32_vec();
            let ffn_norm = Bf16Ref::from_mmap(st, &format!("{p}.ffn_norm.weight"))?.1.to_f32_vec();
            let attn = if (l + 1) % cfg.gdn_period != 0 {
                LmAttn::Gdn(GdnWeights {
                    in_proj: Bf16Ref::from_mmap(st, &format!("{p}.attention.in_proj.weight"))?.1,
                    conv: Bf16Ref::from_mmap(st, &format!("{p}.attention.conv.weight"))?.1.to_f32_vec(),
                    out_weight: Bf16Ref::from_mmap(st, &format!("{p}.attention.out_weight"))?.1.to_f32_vec(),
                    a_log: Bf16Ref::from_mmap(st, &format!("{p}.attention.A_log"))?.1.to_f32_vec(),
                    dt_bias: Bf16Ref::from_mmap(st, &format!("{p}.attention.dt_bias"))?.1.to_f32_vec(),
                    wo: Bf16Ref::from_mmap(st, &format!("{p}.attention.wo.weight"))?.1,
                })
            } else {
                let temp_abs = Bf16Ref::from_mmap(st, &format!("{p}.attention.temp"))?
                    .1
                    .to_f32_vec()
                    .into_iter()
                    .map(f32::abs)
                    .collect();
                LmAttn::Global(AttnWeights {
                    wq: Bf16Ref::from_mmap(st, &format!("{p}.attention.wq.weight"))?.1,
                    wkv: Bf16Ref::from_mmap(st, &format!("{p}.attention.wkv.weight"))?.1,
                    wo: Bf16Ref::from_mmap(st, &format!("{p}.attention.wo.weight"))?.1,
                    temp_abs,
                    gater: Bf16Ref::from_mmap(st, &format!("{p}.attention.gater.weight"))?.1,
                })
            };
            let ffn = if l == 0 {
                LmFfn::Dense(DenseWeights {
                    w_in: Bf16Ref::from_mmap(st, &format!("{p}.feed_forward.w_in.weight"))?.1,
                    w_out: Bf16Ref::from_mmap(st, &format!("{p}.feed_forward.w_out.weight"))?.1,
                })
            } else {
                LmFfn::Moe(MoeWeights {
                    rmsnorm_eda: Bf16Ref::from_mmap(st, &format!("{p}.feed_forward.router.rmsnorm_eda.weight"))?.1.to_f32_vec(),
                    router_linear: Bf16Ref::from_mmap(st, &format!("{p}.feed_forward.router.router_linear.weight"))?.1,
                    balancing_biases: st.f32_cow(&format!("{p}.feed_forward.router.balancing_biases"))?.1.to_vec(),
                    latent_down: Bf16Ref::from_mmap(st, &format!("{p}.feed_forward.latent_down.weight"))?.1,
                    latent_up: Bf16Ref::from_mmap(st, &format!("{p}.feed_forward.latent_up.weight"))?.1,
                    gate_up_proj: Bf16Ref::from_mmap(st, &format!("{p}.feed_forward.experts.gate_up_proj"))?.1,
                    down_proj: Bf16Ref::from_mmap(st, &format!("{p}.feed_forward.experts.down_proj"))?.1,
                })
            };
            layers.push(LmLayer {
                attention_norm,
                ffn_norm,
                attn,
                ffn,
            });
        }
        let out_norm = Bf16Ref::from_mmap(st, "lm.out_norm.weight")?.1.to_f32_vec();
        let multi_output = Bf16Ref::from_mmap(st, "lm.multi_output.weight")?.1;
        let block_attnres_queries = Bf16Ref::from_mmap(st, "lm.block_attnres_queries")?.1.to_f32_vec();
        let speaker_proj_w = Bf16Ref::from_mmap(st, "lm.speaker_projection.weight")?.1;
        let speaker_proj_b = Bf16Ref::from_mmap(st, "lm.speaker_projection.bias")?.1.to_f32_vec();
        let mut condition_embeddings = Vec::with_capacity(cfg.condition_bucket_counts.len());
        for i in 0..cfg.condition_bucket_counts.len() {
            condition_embeddings.push(
                Bf16Ref::from_mmap(st, &format!("lm.condition_embeddings.{i}.weight"))?.1,
            );
        }
        Ok(Self {
            cfg,
            embedders,
            extra_text_rows,
            text_extra_spec,
            layers,
            out_norm,
            multi_output,
            block_attnres_queries,
            speaker_proj_w,
            speaker_proj_b,
            condition_embeddings,
        })
    }

    fn full_attnres_route(
        sources: &[Vec<f32>],
        norm_sources: &[Vec<f32>],
        query: &[f32],
        out: &mut [f32],
        pool: Option<&ECoreThreadPool>,
    ) {
        let n_src = sources.len();
        if n_src == 1 {
            out.copy_from_slice(&sources[0]);
            return;
        }
        let dim = query.len();
        parallel_chunks(pool, out, 4 * dim, |start, part| {
            let mut scores = vec![0.0f32; n_src];
            for (t, dst) in part.chunks_exact_mut(dim).enumerate() {
                let off = start + t * dim;
                for s in 0..n_src {
                    scores[s] = dot_f32_simd(&norm_sources[s][off..off + dim], query);
                }
                softmax_f32_simd(&mut scores);
                dst.fill(0.0);
                for s in 0..n_src {
                    let src = &sources[s][off..off + dim];
                    for (v, &x) in dst.iter_mut().zip(src) {
                        *v += scores[s] * x;
                    }
                }
            }
        });
    }

    fn push_source(
        sources: &mut Vec<Vec<f32>>,
        norm_sources: &mut Vec<Vec<f32>>,
        mut val: Vec<f32>,
        seq: usize,
        dim: usize,
        eps: f32,
        deltas: Option<&HashMap<usize, Vec<f32>>>,
        steer_twin_row: bool,
    ) {
        let idx = sources.len();
        if let Some(ds) = deltas {
            if let Some(d) = ds.get(&idx) {
                let rows_to_steer = if !steer_twin_row && seq == 2 { 1 } else { seq };
                for t in 0..rows_to_steer {
                    let off = t * dim;
                    for i in 0..dim {
                        val[off + i] += d[i];
                    }
                }
            }
        }
        let mut nval = vec![0.0f32; seq * dim];
        for t in 0..seq {
            let off = t * dim;
            rms_norm_f32_simd(&val[off..off + dim], None, eps, &mut nval[off..off + dim]);
        }
        sources.push(val);
        norm_sources.push(nval);
    }

    fn forward_gdn(
        &self,
        x: &[f32],
        seq: usize,
        layer: usize,
        w: &GdnWeights,
        cache: &mut LmCache,
        pool: Option<&ECoreThreadPool>,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>> {
        let d = self.cfg.dim;
        let heads = self.cfg.gdn_heads;
        let hd = self.cfg.gdn_head_dim;
        let kernel = self.cfg.gdn_kernel;
        let inner = heads * hd;
        let ch = 3 * inner;
        let proj_dim = 4 * inner + 2 * heads;
        let mut proj = vec![0.0f32; seq * proj_dim];
        gemm_bf16_f32_par(w.in_proj.as_slice(), x, &mut proj, seq, proj_dim, d, pool);

        let hist_len = kernel - 1;
        let conv_state = &mut cache.conv_state[layer];
        let mut conv_out = vec![0.0f32; seq * ch];
        parallel_chunks(pool, &mut conv_out, ch * 2, |start, part| {
            for (i, out) in part.chunks_exact_mut(ch).enumerate() {
                let t = start / ch + i;
                let row_qkv = &proj[t * proj_dim..t * proj_dim + ch];
                for c in 0..ch {
                    let kbase = c * kernel;
                    let hbase = c * hist_len;
                    let mut acc = 0.0f32;
                    for j in 0..hist_len {
                        let sample = if t + j < hist_len {
                            conv_state[hbase + t + j]
                        } else {
                            proj[(t + j - hist_len) * proj_dim + c]
                        };
                        acc += sample * w.conv[kbase + j];
                    }
                    acc += row_qkv[c] * w.conv[kbase + hist_len];
                    out[c] = silu(acc);
                }
            }
        });
        // Update conv history with last `hist_len` raw qkv rows (dynamic buffer, L04).
        if hist_len > 0 {
            let mut next_h = vec![0.0f32; hist_len];
            for c in 0..ch {
                let hbase = c * hist_len;
                for j in 0..hist_len {
                    let src_t = seq + j;
                    next_h[j] = if src_t < hist_len {
                        conv_state[hbase + src_t]
                    } else {
                        proj[(src_t - hist_len) * proj_dim + c]
                    };
                }
                conv_state[hbase..hbase + hist_len].copy_from_slice(&next_h);
            }
        }

        let state = &mut cache.gdn_state[layer];
        let scale = 1.0f32 / (hd as f32).sqrt();
        let a_exp: Vec<f32> = w.a_log.iter().map(|v| -v.exp()).collect();
        let mut gated = vec![0.0f32; seq * inner];
        ensure!(state.len() == heads * hd * hd, "invalid GDN recurrent state size");
        let ptr = gated.as_mut_ptr() as usize;
        // Heads are independent. Keep each recurrent matrix on one worker
        // for the complete prefix, advancing it in the original time order.
        parallel_chunks(pool.filter(|_| seq > 1), state, hd * hd, |offset, states| {
            let mut head_out = vec![0.0f32; hd];
            let mut norm_out = vec![0.0f32; hd];
            for (index, st) in states.chunks_exact_mut(hd * hd).enumerate() {
                let h = offset / (hd * hd) + index;
                for t in 0..seq {
                    if cancel.load(Ordering::Relaxed) { return; }
                    let crow = &conv_out[t * ch..(t + 1) * ch];
                    let zrow = &proj[t * proj_dim + ch..t * proj_dim + ch + inner];
                    let arow = &proj[t * proj_dim + ch + inner..t * proj_dim + ch + inner + heads];
                    let brow = &proj[t * proj_dim + ch + inner + heads..t * proj_dim + proj_dim];
                    let q_src = &crow[h * hd..(h + 1) * hd];
                    let k_src = &crow[inner + h * hd..inner + (h + 1) * hd];
                    let v_src = &crow[2 * inner + h * hd..2 * inner + (h + 1) * hd];
                    let q_inv = 1.0f32 / (q_src.iter().map(|&v| v * v).sum::<f32>() + 1e-6).sqrt();
                    let k_inv = 1.0f32 / (k_src.iter().map(|&v| v * v).sum::<f32>() + 1e-6).sqrt();
                    let g = a_exp[h] * softplus(arow[h] + w.dt_bias[h]);
                    let decay = g.exp();
                    let beta = sigmoid(brow[h]);

                    crate::cpu_simd::delta::DeltaHead {
                        query: q_src,
                        key: k_src,
                        value: v_src,
                        query_norm: q_inv,
                        key_norm: k_inv,
                        scale,
                        decay,
                        beta,
                    }.advance(st, &mut head_out);
                    rms_norm_f32_simd(&head_out, Some(&w.out_weight), 1e-5, &mut norm_out);
                    let z = &zrow[h * hd..(h + 1) * hd];
                    // SAFETY: each state chunk owns exactly head h of every
                    // timestep. The complete state extent was checked above.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((ptr as *mut f32).add(t * inner + h * hd), hd)
                    };
                    for v_i in 0..hd {
                        dst[v_i] = norm_out[v_i] * silu(z[v_i]);
                    }
                }
            }
        });
        check_cancel(cancel)?;
        let mut out = vec![0.0f32; seq * d];
        gemm_bf16_f32_par(w.wo.as_slice(), &gated, &mut out, seq, d, inner, pool);
        Ok(out)
    }

    fn forward_global_attn(
        &self,
        x: &[f32],
        seq: usize,
        layer: usize,
        w: &AttnWeights,
        cache: &mut LmCache,
        pool: Option<&ECoreThreadPool>,
        cancel: &AtomicBool,
        mut align_probe: Option<&mut AlignProbeState>,
    ) -> Result<Vec<f32>> {
        let d = self.cfg.dim;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let qdim = nh * hd;
        let kvdim = nkv * hd;
        let mut q = vec![0.0f32; seq * qdim];
        let mut kv = vec![0.0f32; seq * 2 * kvdim];
        let mut gates = vec![0.0f32; seq * nh];
        gemm_bf16_f32_par(w.wq.as_slice(), x, &mut q, seq, qdim, d, pool);
        gemm_bf16_f32_par(w.wkv.as_slice(), x, &mut kv, seq, 2 * kvdim, d, pool);
        gemm_bf16_f32_par(w.gater.as_slice(), x, &mut gates, seq, nh, d, pool);
        for g in &mut gates {
            *g = sigmoid(*g);
        }

        let mut k_new = vec![0.0f32; seq * kvdim];
        let mut v_new = vec![0.0f32; seq * kvdim];
        let mut tmp = vec![0.0f32; hd];
        for t in 0..seq {
            for h in 0..nh {
                let qh = &mut q[t * qdim + h * hd..t * qdim + (h + 1) * hd];
                rms_norm_f32_simd(qh, None, 1e-6, &mut tmp);
                let temp = w.temp_abs[h];
                for i in 0..hd {
                    qh[i] = tmp[i] * temp;
                }
            }
            let src_k = &kv[t * 2 * kvdim..t * 2 * kvdim + kvdim];
            let src_v = &kv[t * 2 * kvdim + kvdim..(t + 1) * 2 * kvdim];
            v_new[t * kvdim..(t + 1) * kvdim].copy_from_slice(src_v);
            for h in 0..nkv {
                let kh = &src_k[h * hd..(h + 1) * hd];
                rms_norm_f32_simd(kh, None, 1e-6, &mut k_new[t * kvdim + h * hd..t * kvdim + (h + 1) * hd]);
            }
        }
        rope_interleaved_inplace(&mut q, seq, nh, hd, cache.position, self.cfg.rope_theta);
        rope_interleaved_inplace(&mut k_new, seq, nkv, hd, cache.position, self.cfg.rope_theta);
        cache.kv_k[layer].extend_from_slice(&k_new);
        cache.kv_v[layer].extend_from_slice(&v_new);
        let total_kv = cache.kv_k[layer].len() / kvdim;
        let rep = nh / nkv;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut ctx = vec![0.0f32; seq * qdim];
        let mut scores = vec![0.0f32; total_kv];
        let mut text_scores = Vec::new();
        for t in 0..seq {
            check_cancel(cancel)?;
            let valid = (cache.position + t + 1).min(total_kv);
            let probe_this_step = t + 1 == seq;
            for h in 0..nh {
                let kvh = h / rep;
                let qh = &q[t * qdim + h * hd..t * qdim + (h + 1) * hd];
                for kt in 0..valid {
                    let kh = &cache.kv_k[layer][kt * kvdim + kvh * hd..kt * kvdim + (kvh + 1) * hd];
                    scores[kt] = dot_f32_simd(qh, kh) * scale;
                }
                if probe_this_step {
                    if let Some(ref mut probe) = align_probe {
                        let t0 = probe.text_start;
                        let tl = probe.text_len;
                        if tl > 0 && t0 + tl <= valid {
                            let window = probe
                                .mask
                                .as_ref()
                                .and_then(|m| m.get(&(layer, h)).copied());
                            // ACI hard window masking: mask text keys outside [lo, hi] with -inf (non-text keys never masked).
                            if let Some((lo, hi)) = window {
                                for tidx in 0..tl {
                                    if tidx < lo || tidx > hi {
                                        scores[t0 + tidx] = f32::NEG_INFINITY;
                                    }
                                }
                            }
                            if probe.heads.contains(&(layer, h)) {
                                text_scores.clear();
                                text_scores.extend_from_slice(&scores[t0..t0 + tl]);
                                softmax_f32_simd(&mut text_scores);
                                for tidx in 0..tl {
                                    probe.acc[tidx] += text_scores[tidx];
                                }
                            }
                        }
                    }
                }
                softmax_f32_simd(&mut scores[..valid]);
                let out_h = &mut ctx[t * qdim + h * hd..t * qdim + (h + 1) * hd];
                out_h.fill(0.0);
                for kt in 0..valid {
                    let p = scores[kt];
                    let vh = &cache.kv_v[layer][kt * kvdim + kvh * hd..kt * kvdim + (kvh + 1) * hd];
                    for i in 0..hd {
                        out_h[i] += p * vh[i];
                    }
                }
                let gate = gates[t * nh + h];
                for i in 0..hd {
                    out_h[i] *= gate;
                }
            }
        }
        let mut out = vec![0.0f32; seq * d];
        gemm_bf16_f32_par(w.wo.as_slice(), &ctx, &mut out, seq, d, qdim, pool);
        Ok(out)
    }

    fn forward_ffn(
        &self,
        x: &[f32],
        seq: usize,
        ffn: &LmFfn,
        pool: Option<&ECoreThreadPool>,
        scratch: &mut FfnScratch,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>> {
        let d = self.cfg.dim;
        check_cancel(cancel)?;
        match ffn {
            LmFfn::Dense(w) => {
                let h = self.cfg.ffn_hidden;
                scratch.gate_up.resize(seq * 2 * h, 0.0);
                let flat = &mut scratch.gate_up;
                gemm_bf16_f32_par(w.w_in.as_slice(), x, flat, seq, 2 * h, d, pool);
                scratch.hidden.resize(seq * h, 0.0);
                let mid = &mut scratch.hidden;
                // Modeling reference: Dense uses flat[:, :h] * silu(flat[:, h:]).
                for t in 0..seq {
                    let row = &flat[t * 2 * h..(t + 1) * 2 * h];
                    let m = &mut mid[t * h..(t + 1) * h];
                    for i in 0..h {
                        m[i] = row[i] * silu(row[h + i]);
                    }
                }
                let mut out = vec![0.0f32; seq * d];
                gemm_bf16_f32_par(w.w_out.as_slice(), mid, &mut out, seq, d, h, pool);
                Ok(out)
            }
            LmFfn::Moe(w) => {
                let ne = self.cfg.n_experts;
                let topk = self.cfg.moe_topk;
                let half = self.cfg.moe_hidden;
                let rd = self.cfg.moe_routed_dim;
                let FfnScratch {
                    normed, logits, latent, routed, grouped, batches, weights, projected,
                    inputs, gate_up, hidden, outputs,
                } = scratch;
                normed.resize(seq * d, 0.0);
                logits.resize(seq * ne, 0.0);
                latent.resize(seq * rd, 0.0);
                routed.resize(seq * rd, 0.0);
                grouped.resize_with(ne, Vec::new);
                for routes in grouped.iter_mut() { routes.clear(); }
                weights.resize(seq * topk, 0.0);
                projected.resize(seq * topk * rd, 0.0);
                for t in 0..seq {
                    rms_norm_f32_simd(
                        &x[t * d..(t + 1) * d],
                        Some(&w.rmsnorm_eda),
                        self.cfg.norm_eps,
                        &mut normed[t * d..(t + 1) * d],
                    );
                }
                gemm_bf16_f32_par(w.router_linear.as_slice(), normed, logits, seq, ne, d, pool);
                gemm_bf16_f32_par(w.latent_down.as_slice(), x, latent, seq, rd, d, pool);
                for (t, row) in logits.chunks_exact(ne).enumerate() {
                    let ws = &mut weights[t * topk..(t + 1) * topk];
                    let mut route = |rank: usize, expert: usize| {
                        grouped[expert].push((t, t * topk + rank));
                        ws[rank] = row[expert];
                    };
                    if topk == 2 && row.iter().all(|v| v.is_finite()) {
                        for (rank, e) in stable_top_two(row, &w.balancing_biases).into_iter().enumerate() {
                            route(rank, e);
                        }
                    } else {
                        let mut ids: Vec<_> = (0..ne).collect();
                        let score = |i: usize| row[i] - w.balancing_biases[i];
                        ids.sort_by(|&a, &b| score(b).partial_cmp(&score(a)).unwrap_or(std::cmp::Ordering::Equal));
                        for (rank, e) in ids.into_iter().take(topk).enumerate() {
                            route(rank, e);
                        }
                    }
                    softmax_f32_simd(ws);
                }
                // Group every route once. Publish all active experts in a
                // single dispatch for each projection, including CFG twins.
                let count = seq * topk;
                batches.clear();
                inputs.clear();
                for (expert, routes) in grouped.iter().enumerate() {
                    if routes.is_empty() { continue; }
                    let first = inputs.len() / rd;
                    for &(t, _) in routes {
                        inputs.extend_from_slice(&latent[t * rd..(t + 1) * rd]);
                    }
                    batches.push(ExpertRows { expert, range: first..first + routes.len() });
                }
                gate_up.resize(count * 2 * half, 0.0);
                hidden.resize(count * half, 0.0);
                outputs.resize(count * rd, 0.0);
                let up = ExpertProjection {
                    weights: w.gate_up_proj.as_slice(), input: inputs, cols: rd, rows: 2 * half,
                };
                up.run(batches, gate_up, pool, cancel);
                check_cancel(cancel)?;
                let activate = |start: usize, part: &mut [f32]| {
                    for (row, dst) in gate_up[2 * start..].chunks_exact(2 * half).zip(part.chunks_exact_mut(half)) {
                        for i in 0..half {
                            dst[i] = silu(row[i]) * row[half + i];
                        }
                    }
                };
                if let Some(pool) = pool.filter(|_| count >= 4) {
                    pool.for_chunks_mut(hidden, half * 2, activate);
                } else {
                    activate(0, hidden);
                }
                let down = ExpertProjection {
                    weights: w.down_proj.as_slice(), input: hidden, cols: half, rows: rd,
                };
                down.run(batches, outputs, pool, cancel);
                check_cancel(cancel)?;
                for (&(_, slot), row) in grouped.iter().flatten().zip(outputs.chunks_exact(rd)) {
                    projected[slot * rd..(slot + 1) * rd].copy_from_slice(row);
                }
                // Accumulate in original router order even if experts ran out of order.
                routed.fill(0.0);
                for (slot, &weight) in weights.iter().enumerate() {
                    let t = slot / topk;
                    for i in 0..rd {
                        routed[t * rd + i] += weight * projected[slot * rd + i];
                    }
                }
                let mut out = vec![0.0f32; seq * d];
                gemm_bf16_f32_par(w.latent_up.as_slice(), routed, &mut out, seq, d, rd, pool);
                Ok(out)
            }
        }
    }

    fn forward(
        &self,
        ids: &[i32], // [seq * (n_codebooks + 1)]
        seq: usize,
        cache: &mut LmCache,
        speaker_row: Option<(usize, &[f32])>,
        condition_rows: &[(usize, usize)],
        steering: Option<&HashMap<usize, Vec<f32>>>,
        logits_to_keep: usize,
        pool: Option<&ECoreThreadPool>,
        scratch: &mut FfnScratch,
        cancel: &AtomicBool,
        mut twin: Option<&mut LmCache>,
        steer_twin: bool,
        mut align_probe: Option<&mut AlignProbeState>,
    ) -> Result<Vec<f32>> {
        check_cancel(cancel)?;
        let steps = seq;
        if let Some(other) = twin.as_ref() {
            ensure!(steps == 1 && other.position < self.cfg.max_seqlen, "invalid CFG decode position");
        }
        if let Some(ref mut probe) = align_probe {
            probe.reset_step();
        }
        let d = self.cfg.dim;
        let width = self.cfg.n_codebooks + 1;
        let base_text_rows = (self.cfg.text_vocab as usize) + 1;
        let lo = cache.position;
        ensure!(
            lo + seq <= self.cfg.max_seqlen,
            "zonos3 context overflow: {} > {}",
            lo + seq,
            self.cfg.max_seqlen
        );
        let mut x = vec![0.0f32; seq * d];
        for t in 0..seq {
            let row_ids = &ids[t * width..(t + 1) * width];
            let dst = &mut x[t * d..(t + 1) * d];
            for cb in 0..width {
                let tok = row_ids[cb].max(0) as usize;
                let emb = self.embedders[cb].as_slice();
                let emb_rows = emb.len() / d;
                if cb == self.cfg.n_codebooks && tok >= emb_rows {
                    let extra_idx = tok.saturating_sub(base_text_rows);
                    let extra_n = self.extra_text_rows.len() / d;
                    if extra_idx < extra_n {
                        let src = &self.extra_text_rows[extra_idx * d..(extra_idx + 1) * d];
                        if cb == 0 {
                            dst.copy_from_slice(src);
                        } else {
                            for (dv, &sv) in dst.iter_mut().zip(src.iter()) {
                                *dv += sv;
                            }
                        }
                        continue;
                    }
                    let fallback = self.cfg.text_vocab as usize;
                    if cb == 0 {
                        bf16_row_into_f32(emb, d, fallback, dst);
                    } else {
                        bf16_row_add_into_f32(emb, d, fallback, dst);
                    }
                    continue;
                }
                let safe_tok = tok.min(emb_rows.saturating_sub(1));
                if cb == 0 {
                    bf16_row_into_f32(emb, d, safe_tok, dst);
                } else {
                    bf16_row_add_into_f32(emb, d, safe_tok, dst);
                }
            }
        }
        if let Some((abs_row, spk_vec)) = speaker_row {
            if abs_row >= lo && abs_row < lo + seq {
                let dst = &mut x[(abs_row - lo) * d..(abs_row - lo + 1) * d];
                gemv_bf16_f32_par(
                    self.speaker_proj_w.as_slice(),
                    spk_vec,
                    dst,
                    d,
                    self.cfg.speaker_embedding_dim,
                    pool,
                );
                for i in 0..d {
                    dst[i] += self.speaker_proj_b[i];
                }
            }
        }
        for (table, &(abs_row, bucket)) in condition_rows.iter().enumerate() {
            if table < self.condition_embeddings.len() && abs_row >= lo && abs_row < lo + seq {
                let dst = &mut x[(abs_row - lo) * d..(abs_row - lo + 1) * d];
                bf16_row_into_f32(self.condition_embeddings[table].as_slice(), d, bucket, dst);
            }
        }
        // Decode shares one sampled input. Keep attention histories independent
        // while batching both FFN rows and the vocabulary projection.
        if twin.is_some() {
            x.extend_from_within(..);
        }
        let seq = if twin.is_some() { 2 } else { steps };
        let mut x_norm = vec![0.0f32; seq * d];
        for t in 0..seq {
            rms_norm_f32_simd(
                &x[t * d..(t + 1) * d],
                None,
                self.cfg.norm_eps,
                &mut x_norm[t * d..(t + 1) * d],
            );
        }

        let mut sources = Vec::with_capacity(2 * self.cfg.n_layers + 1);
        let mut norm_sources = Vec::with_capacity(2 * self.cfg.n_layers + 1);
        Self::push_source(&mut sources, &mut norm_sources, x_norm, seq, d, self.cfg.norm_eps, steering, steer_twin);

        let mut mixed = vec![0.0f32; seq * d];
        let mut block_in = vec![0.0f32; seq * d];
        for (l, block) in self.layers.iter().enumerate() {
            check_cancel(cancel)?;
            let q_attn = &self.block_attnres_queries[(2 * l) * d..(2 * l + 1) * d];
            Self::full_attnres_route(&sources, &norm_sources, q_attn, &mut mixed, pool);
            for t in 0..seq {
                rms_norm_f32_simd(
                    &mixed[t * d..(t + 1) * d],
                    Some(&block.attention_norm),
                    self.cfg.norm_eps,
                    &mut block_in[t * d..(t + 1) * d],
                );
            }
            let mut attn_out = match &block.attn {
                LmAttn::Gdn(gw) => self.forward_gdn(&block_in[..steps * d], steps, l, gw, cache, pool, cancel)?,
                LmAttn::Global(aw) => self.forward_global_attn(
                    &block_in[..steps * d],
                    steps,
                    l,
                    aw,
                    cache,
                    pool,
                    cancel,
                    align_probe.as_deref_mut(),
                )?,
            };
            if let Some(other) = twin.as_deref_mut() {
                let twin_attn = match &block.attn {
                    LmAttn::Gdn(gw) => self.forward_gdn(&block_in[d..], steps, l, gw, other, pool, cancel)?,
                    LmAttn::Global(aw) => self.forward_global_attn(
                        &block_in[d..],
                        steps,
                        l,
                        aw,
                        other,
                        pool,
                        cancel,
                        None,
                    )?,
                };
                attn_out.extend(twin_attn);
            }
            Self::push_source(&mut sources, &mut norm_sources, attn_out, seq, d, self.cfg.norm_eps, steering, steer_twin);

            let q_ffn = &self.block_attnres_queries[(2 * l + 1) * d..(2 * l + 2) * d];
            Self::full_attnres_route(&sources, &norm_sources, q_ffn, &mut mixed, pool);
            for t in 0..seq {
                rms_norm_f32_simd(
                    &mixed[t * d..(t + 1) * d],
                    Some(&block.ffn_norm),
                    self.cfg.norm_eps,
                    &mut block_in[t * d..(t + 1) * d],
                );
            }
            let ffn_out = self.forward_ffn(&block_in, seq, &block.ffn, pool, scratch, cancel)?;
            Self::push_source(&mut sources, &mut norm_sources, ffn_out, seq, d, self.cfg.norm_eps, steering, steer_twin);
        }

        check_cancel(cancel)?;
        cache.position = lo + steps;
        if let Some(other) = twin {
            other.position += steps;
        }
        if logits_to_keep == 0 {
            return Ok(Vec::new());
        }
        let q_last = &self.block_attnres_queries[(2 * self.cfg.n_layers) * d..];
        Self::full_attnres_route(&sources, &norm_sources, q_last, &mut mixed, pool);
        let keep = seq.min(logits_to_keep);
        let start = seq - keep;
        let mut out_n = vec![0.0f32; keep * d];
        for t in 0..keep {
            rms_norm_f32_simd(
                &mixed[(start + t) * d..(start + t + 1) * d],
                Some(&self.out_norm),
                self.cfg.norm_eps,
                &mut out_n[t * d..(t + 1) * d],
            );
        }
        let vocab_all = self.cfg.n_codebooks * self.cfg.audio_vocab;
        let mut logits = vec![0.0f32; keep * vocab_all];
        gemm_bf16_f32_par(self.multi_output.as_slice(), &out_n, &mut logits, keep, vocab_all, d, pool);
        let sc = self.cfg.loss_softcap;
        let inv_sc = 1.0 / sc;
        for v in &mut logits {
            *v = sc * (*v * inv_sc).tanh();
        }
        Ok(logits)
    }
}

// -- Delay triangle & sampler ------------------------------------------------

fn shear_rows(codes: &[i32], frames: usize, n: usize, pad: i32, length: usize) -> Vec<i32> {
    let mut out = vec![pad; length * n];
    for j in 0..n {
        let end = length.min(frames + j);
        for r in j..end {
            out[r * n + j] = codes[(r - j) * n + j];
        }
    }
    out
}

fn undelay(buf: &[i32], rows_total: usize, start: usize, end: usize, n: usize, pad: i32) -> (Vec<i32>, usize) {
    let hi = rows_total.min(end + n - 1);
    if start >= end || start >= hi {
        return (Vec::new(), 0);
    }
    let out_frames = end - start;
    let mut out = vec![pad; out_frames * n];
    let avail = hi - start;
    for f in 0..out_frames {
        for j in 0..n {
            if f + j < avail {
                out[f * n + j] = buf[(start + f + j) * n + j];
            }
        }
    }
    (out, out_frames)
}

#[derive(Clone, Debug)]
struct SamplingParams {
    temperature: f32,
    topk: usize,
    top_p: f32,
    min_p: f32,
    repetition_window: usize,
    repetition_penalty: f32,
    repetition_codebooks: usize,
}

fn sample_row(
    logits: &mut [f32], // [n_codebooks * audio_vocab]
    n_cb: usize,
    vocab: usize,
    codebook_size: usize,
    pad: i32,
    stop: i32,
    text_vocab: i32,
    s: &SamplingParams,
    history: &[i32],
    hist_rows: usize,
    generated: usize,
    rng: &mut StdRng,
) -> Vec<i32> {
    let mut row = vec![text_vocab; n_cb + 1];
    let active = if s.repetition_window > 0 && s.repetition_penalty > 1.0 && s.repetition_codebooks > 0 {
        s.repetition_window.min(generated)
    } else {
        0
    };
    let pen = s.repetition_penalty.max(1.0);
    let temp = s.temperature.max(1e-6);
    let mut probs = vec![0.0f32; vocab];
    let mut order: Vec<usize> = Vec::with_capacity(vocab);
    let width = (stop.max(pad) as usize + 1).min(vocab);

    for cb in 0..n_cb {
        let lg = &mut logits[cb * vocab..(cb + 1) * vocab];
        for tok in 0..vocab {
            if tok as i32 == pad || (tok >= codebook_size && tok as i32 != stop) {
                lg[tok] = f32::NEG_INFINITY;
            }
        }
        if active > 0 && cb < s.repetition_codebooks {
            let start_r = hist_rows.saturating_sub(active);
            let mut seen = vec![false; vocab];
            for r in start_r..hist_rows {
                let id = history[r * n_cb + cb];
                if id >= 0 && (id as usize) < codebook_size {
                    seen[id as usize] = true;
                }
            }
            for tok in 0..codebook_size {
                if seen[tok] && lg[tok].is_finite() {
                    lg[tok] = if lg[tok] > 0.0 {
                        lg[tok] / pen
                    } else {
                        lg[tok] * pen
                    };
                }
            }
        }
        let mut argmax = 0usize;
        let mut max_v = f32::NEG_INFINITY;
        for tok in 0..vocab {
            lg[tok] /= temp;
            if lg[tok] > max_v {
                max_v = lg[tok];
                argmax = tok;
            }
        }
        if s.topk > 0 && s.topk < vocab {
            order.clear();
            order.extend(0..vocab);
            order.select_nth_unstable_by(s.topk - 1, |&a, &b| {
                lg[b].partial_cmp(&lg[a]).unwrap_or(std::cmp::Ordering::Equal)
            });
            let kth = lg[order[s.topk - 1]];
            for v in lg.iter_mut() {
                if *v < kth {
                    *v = f32::NEG_INFINITY;
                }
            }
        }
        let mut sum = 0.0f32;
        for tok in 0..vocab {
            let p = if lg[tok].is_finite() {
                (lg[tok] - max_v).exp()
            } else {
                0.0
            };
            probs[tok] = p;
            sum += p;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for p in &mut probs {
                *p *= inv;
            }
        }
        if s.top_p > 0.0 && s.top_p < 1.0 {
            order.clear();
            order.extend(0..vocab);
            order.sort_unstable_by(|&a, &b| {
                probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut cum = 0.0f32;
            for &idx in &order {
                let p = probs[idx];
                if cum > s.top_p {
                    probs[idx] = 0.0;
                }
                cum += p;
            }
            let s2: f32 = probs.iter().sum();
            if s2 > 1e-8 {
                let inv = 1.0 / s2;
                for p in &mut probs {
                    *p *= inv;
                }
            }
        }
        if s.min_p > 0.0 {
            let top = probs.iter().copied().fold(0.0f32, f32::max);
            let thresh = s.min_p * top;
            for p in &mut probs {
                if *p < thresh {
                    *p = 0.0;
                }
            }
            let s2: f32 = probs.iter().sum();
            if s2 > 1e-8 {
                let inv = 1.0 / s2;
                for p in &mut probs {
                    *p *= inv;
                }
            }
        }
        let total: f32 = probs[..width].iter().sum();
        if total <= 0.0 || !total.is_finite() {
            row[cb] = argmax as i32;
        } else {
            let target = rng.gen::<f32>() * total;
            let mut acc = 0.0f32;
            let mut picked = argmax;
            for tok in 0..width {
                acc += probs[tok];
                if acc >= target {
                    picked = tok;
                    break;
                }
            }
            row[cb] = picked as i32;
        }
    }
    row
}

// -- Zonos3MiniCodec (Keep2_plain dual-res iSTFT + stateful streaming) ------

struct QuantizerWeights {
    codebook: F32Ref, // [4096, 8]
    codebook_dim: usize,
    out_w: Vec<f32>, // [out, 8]
    out_b: Vec<f32>, // [out]
}

struct ConvNeXtWeights {
    width: usize,
    hidden: usize,
    dw_w: Vec<f32>, // [width, 7]
    dw_b: Vec<f32>, // [width]
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
    pw1_w: Vec<f32>, // [hidden, width]
    pw1_b: Vec<f32>,
    pw2_w: Vec<f32>, // [width, hidden]
    pw2_b: Vec<f32>,
}

struct MossLayerWeights {
    heads: usize,
    head_dim: usize,
    context: usize,
    ffn_dim: usize,
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    qkv_w: F32Ref,
    attn_out_w: F32Ref,
    ffn0_w: F32Ref,
    ffn3_w: F32Ref,
    attn_scale: Vec<f32>,
    ffn_scale: Vec<f32>,
}

struct MossStageWeights {
    in_dim: usize,
    d_model: usize,
    out_dim: Option<usize>,
    input_proj_w: F32Ref,
    layers: Vec<MossLayerWeights>,
    output_proj_w: Option<F32Ref>,
}

struct IstftBranch {
    n_fft: usize,
    fft: MixedRadixFftF32,
    window: Vec<f32>,
    window_sq: Vec<f32>,
    out_w: F32Ref,
    out_b: Vec<f32>,
}

struct Zonos3Codec {
    quantizers: Vec<QuantizerWeights>,
    semantic_blocks: Vec<ConvNeXtWeights>,
    semantic_out_w: Vec<f32>,
    semantic_out_b: Vec<f32>,
    latent_dim: usize,
    semantic_width: usize,
    stages: Vec<MossStageWeights>,
    head_blocks: Vec<ConvNeXtWeights>,
    head_norm_w: Vec<f32>,
    head_norm_b: Vec<f32>,
    head_hop: usize,
    branches: Vec<IstftBranch>,
    mixer_w: Vec<f32>, // [2 * fir_kernel]
    fir_kernel: usize,
    resample_kernel: F32Ref, // [resample_new, resample_klen]
    resample_orig: usize,
    resample_new: usize,
    resample_width: usize,
    resample_klen: usize,
    hop_external: usize,
}

#[derive(Clone)]
struct CodecStreamState {
    sem_hist: Vec<Vec<f32>>,      // [width * 6]
    head_hist: Vec<Vec<f32>>,     // [width * 6]
    stage_pos: Vec<usize>,
    stage_kv_k: Vec<Vec<Vec<f32>>>,
    stage_kv_v: Vec<Vec<Vec<f32>>>,
    /// Already-emitted head frames retained strictly as left context for iSTFT/FIR/resample seams (H02).
    left_ctx_head_frames: Vec<f32>,
    /// Deferred not-yet-emitted head frames waiting for right lookahead / final flush (H01).
    tail_head_frames: Vec<f32>,
    total_codec_frames: usize,
    total_head_frames: usize,
    emitted_head_frames: usize,
    emitted_samples: usize,
}

impl CodecStreamState {
    fn new(codec: &Zonos3Codec) -> Self {
        let sem_hist = codec
            .semantic_blocks
            .iter()
            .map(|b| vec![0.0f32; b.width * 6])
            .collect();
        let head_hist = codec
            .head_blocks
            .iter()
            .map(|b| vec![0.0f32; b.width * 6])
            .collect();
        let stage_kv_k = codec
            .stages
            .iter()
            .map(|s| vec![Vec::new(); s.layers.len()])
            .collect();
        let stage_kv_v = codec
            .stages
            .iter()
            .map(|s| vec![Vec::new(); s.layers.len()])
            .collect();
        Self {
            sem_hist,
            head_hist,
            stage_pos: vec![0; codec.stages.len()],
            stage_kv_k,
            stage_kv_v,
            left_ctx_head_frames: Vec::new(),
            tail_head_frames: Vec::new(),
            total_codec_frames: 0,
            total_head_frames: 0,
            emitted_head_frames: 0,
            emitted_samples: 0,
        }
    }

    fn has_pending(&self) -> bool {
        !self.tail_head_frames.is_empty()
    }
}

impl Zonos3Codec {
    fn load_convnext(st: &Arc<SafetensorsMmap>, prefix: &str, width: usize, hidden: usize) -> Result<ConvNeXtWeights> {
        Ok(ConvNeXtWeights {
            width,
            hidden,
            dw_w: st.f32_cow(&format!("{prefix}.dwconv.weight"))?.1.to_vec(),
            dw_b: st.f32_cow(&format!("{prefix}.dwconv.bias"))?.1.to_vec(),
            ln_w: st.f32_cow(&format!("{prefix}.norm.weight"))?.1.to_vec(),
            ln_b: st.f32_cow(&format!("{prefix}.norm.bias"))?.1.to_vec(),
            pw1_w: st.f32_cow(&format!("{prefix}.pwconv1.weight"))?.1.to_vec(),
            pw1_b: st.f32_cow(&format!("{prefix}.pwconv1.bias"))?.1.to_vec(),
            pw2_w: st.f32_cow(&format!("{prefix}.pwconv2.weight"))?.1.to_vec(),
            pw2_b: st.f32_cow(&format!("{prefix}.pwconv2.bias"))?.1.to_vec(),
        })
    }

    #[cfg(test)]
    fn load(st: &Arc<SafetensorsMmap>, c: &Value) -> Result<Self> {
        let (codec, _, _) = Self::load_with_override(st, c, None, None)?;
        Ok(codec)
    }

    fn load_with_override(
        base_st: &Arc<SafetensorsMmap>,
        base_c: &Value,
        override_path: Option<&Path>,
        override_cfg_path: Option<&Path>,
    ) -> Result<(Self, Option<Arc<SafetensorsMmap>>, String)> {
        let mut owned_override_st: Option<Arc<SafetensorsMmap>> = None;
        let mut owned_override_cfg: Option<Value> = None;
        let st = if let Some(path) = override_path.filter(|p| p.is_file()) {
            let ext = Arc::new(SafetensorsMmap::open(path)?);
            owned_override_st = Some(Arc::clone(&ext));
            ext
        } else {
            Arc::clone(base_st)
        };
        if let Some(cfg_path) = override_cfg_path.filter(|p| p.is_file()) {
            let parsed: Value = serde_json::from_str(&std::fs::read_to_string(cfg_path)?)?;
            owned_override_cfg = Some(parsed.get("codec").cloned().unwrap_or(parsed));
        }
        let c = owned_override_cfg.as_ref().unwrap_or(base_c);
        let pfx = if st.meta("codec.quantizers.0.codebook").is_ok() {
            "codec."
        } else {
            ""
        };

        let codebook_dim = c["codebook_dim"].as_u64().context("codebook_dim")? as usize;
        let latent_dim = c["latent_dim"].as_u64().context("latent_dim")? as usize;
        let semantic_width = c["semantic_width"].as_u64().context("semantic_width")? as usize;
        let semantic_depth = c["semantic_depth"].as_u64().context("semantic_depth")? as usize;
        let semantic_hidden = c["semantic_hidden"].as_u64().context("semantic_hidden")? as usize;
        let residual_cbs = c["residual_codebooks"].as_u64().context("residual_codebooks")? as usize;

        let mut quantizers = Vec::with_capacity(1 + residual_cbs);
        for i in 0..=residual_cbs {
            quantizers.push(QuantizerWeights {
                codebook: F32Ref::from_mmap(&st, &format!("{pfx}quantizers.{i}.codebook"))?.1,
                codebook_dim,
                out_w: st.f32_cow(&format!("{pfx}quantizers.{i}.out_proj.weight"))?.1.to_vec(),
                out_b: st.f32_cow(&format!("{pfx}quantizers.{i}.out_proj.bias"))?.1.to_vec(),
            });
        }
        let mut semantic_blocks = Vec::with_capacity(semantic_depth);
        for i in 0..semantic_depth {
            semantic_blocks.push(Self::load_convnext(
                &st,
                &format!("{pfx}semantic_head.{i}"),
                semantic_width,
                semantic_hidden,
            )?);
        }
        let semantic_out_w = st.f32_cow(&format!("{pfx}semantic_head.{semantic_depth}.weight"))?.1.to_vec();
        let semantic_out_b = st.f32_cow(&format!("{pfx}semantic_head.{semantic_depth}.bias"))?.1.to_vec();

        let stage_specs = c["stages"].as_array().context("codec stages")?;
        let mut stages = Vec::with_capacity(stage_specs.len());
        let mut max_stage_layers = 0usize;
        for (i, sp) in stage_specs.iter().enumerate() {
            // In modeling_zonos3.py `_Patch` sits at odd indices 1, 3, 5, 7.
            let mod_idx = i * 2;
            let prefix = format!("{pfx}stages.{mod_idx}");
            let in_dim = sp["input_dimension"].as_u64().context("input_dimension")? as usize;
            let d_model = sp["d_model"].as_u64().context("d_model")? as usize;
            let num_heads = sp["num_heads"].as_u64().context("num_heads")? as usize;
            let context = sp["context_frames"].as_u64().context("context_frames")? as usize;
            let ffn_dim = sp["dim_feedforward"].as_u64().context("dim_feedforward")? as usize;
            let cfg_layers = sp["num_layers"].as_u64().context("num_layers")? as usize;
            // Discover actual layer count dynamically from safetensors keys so full_mr (e.g. 32/12 layers)
            // overrides work without requiring a separate config edit.
            let mut discovered_layers = 0usize;
            while st
                .meta(&format!("{prefix}.layers.{discovered_layers}.norm1.weight"))
                .is_ok()
            {
                discovered_layers += 1;
            }
            let num_layers = if discovered_layers > 0 {
                discovered_layers
            } else {
                cfg_layers
            };
            max_stage_layers = max_stage_layers.max(num_layers);
            let out_dim = sp["output_dimension"].as_u64().map(|v| v as usize);
            let input_proj_w = F32Ref::from_mmap(&st, &format!("{prefix}.input_proj.weight"))?.1;
            let output_proj_w = if out_dim.is_some() {
                Some(F32Ref::from_mmap(&st, &format!("{prefix}.output_proj.weight"))?.1)
            } else {
                None
            };
            let mut layers = Vec::with_capacity(num_layers);
            for li in 0..num_layers {
                let lp = format!("{prefix}.layers.{li}");
                layers.push(MossLayerWeights {
                    heads: num_heads,
                    head_dim: d_model / num_heads,
                    context,
                    ffn_dim,
                    norm1_w: st.f32_cow(&format!("{lp}.norm1.weight"))?.1.to_vec(),
                    norm1_b: st.f32_cow(&format!("{lp}.norm1.bias"))?.1.to_vec(),
                    norm2_w: st.f32_cow(&format!("{lp}.norm2.weight"))?.1.to_vec(),
                    norm2_b: st.f32_cow(&format!("{lp}.norm2.bias"))?.1.to_vec(),
                    qkv_w: F32Ref::from_mmap(&st, &format!("{lp}.qkv.weight"))?.1,
                    attn_out_w: F32Ref::from_mmap(&st, &format!("{lp}.attention_out.weight"))?.1,
                    ffn0_w: F32Ref::from_mmap(&st, &format!("{lp}.ffn.0.weight"))?.1,
                    ffn3_w: F32Ref::from_mmap(&st, &format!("{lp}.ffn.3.weight"))?.1,
                    attn_scale: st.f32_cow(&format!("{lp}.attention_scale"))?.1.to_vec(),
                    ffn_scale: st.f32_cow(&format!("{lp}.ffn_scale"))?.1.to_vec(),
                });
            }
            stages.push(MossStageWeights {
                in_dim,
                d_model,
                out_dim,
                input_proj_w,
                layers,
                output_proj_w,
            });
        }

        let head_dim_last = stages.last().context("last stage")?.d_model;
        let head_depth = c["head_depth"].as_u64().context("head_depth")? as usize;
        let head_hidden = c["head_hidden"].as_u64().context("head_hidden")? as usize;
        let head_hop = c["head_hop"].as_u64().context("head_hop")? as usize;
        ensure!(head_hop > 0, "codec head_hop must be > 0");
        let hop_external = c["hop"].as_u64().unwrap_or(2940) as usize;
        ensure!(hop_external > 0, "codec hop must be > 0");
        let resample_orig = c["resample_orig"].as_u64().unwrap_or(736) as usize;
        let resample_new = c["resample_new"].as_u64().unwrap_or(735) as usize;
        let resample_width = c["resample_width"].as_u64().unwrap_or(17) as usize;
        ensure!(resample_orig > 0 && resample_new > 0, "codec resample ratios must be > 0: {resample_orig}->{resample_new}");
        let fir_kernel = c["fir_kernel"].as_u64().context("fir_kernel")? as usize;
        ensure!(fir_kernel >= 1 && fir_kernel % 2 == 1, "codec fir_kernel must be odd and >= 1, got {fir_kernel}");

        let mut head_blocks = Vec::with_capacity(head_depth);
        for i in 0..head_depth {
            head_blocks.push(Self::load_convnext(
                &st,
                &format!("{pfx}head.blocks.{i}"),
                head_dim_last,
                head_hidden,
            )?);
        }
        let head_norm_w = st.f32_cow(&format!("{pfx}head.norm.weight"))?.1.to_vec();
        let head_norm_b = st.f32_cow(&format!("{pfx}head.norm.bias"))?.1.to_vec();
        let n_ffts_arr = c["n_ffts"].as_array().context("n_ffts")?;
        ensure!(!n_ffts_arr.is_empty(), "codec n_ffts must not be empty");
        let mut n_ffts = Vec::with_capacity(n_ffts_arr.len());
        for (i, val) in n_ffts_arr.iter().enumerate() {
            let nf = val
                .as_u64()
                .with_context(|| format!("codec n_ffts[{i}] must be a non-negative integer, got {val}"))?
                as usize;
            ensure!(nf >= 2, "codec n_ffts[{i}] invalid FFT length {nf}");
            n_ffts.push(nf);
        }
        let mut branches = Vec::with_capacity(n_ffts.len());
        for (i, &nf) in n_ffts.iter().enumerate() {
            let fft = MixedRadixFftF32::try_new(nf)
                .with_context(|| format!("codec n_ffts[{i}] unsupported length {nf}"))?;
            let expected_proj = 2 * (nf / 2 + 1);
            let (out_w_shape, out_w) = F32Ref::from_mmap(&st, &format!("{pfx}head.outs.{i}.weight"))?;
            ensure!(
                out_w_shape.len() == 2 && out_w_shape[0] == expected_proj && out_w_shape[1] == head_dim_last,
                "codec.head.outs.{i}.weight shape mismatch: expected [{expected_proj}, {head_dim_last}], got {out_w_shape:?}"
            );
            let out_b = st.f32_cow(&format!("{pfx}head.outs.{i}.bias"))?.1.to_vec();
            ensure!(
                out_b.len() == expected_proj,
                "codec.head.outs.{i}.bias len mismatch: expected {expected_proj}, got {}",
                out_b.len()
            );
            let window: Vec<f32> = (0..nf)
                .map(|j| 0.5 * (1.0 - (2.0 * PI_F64 * j as f64 / nf as f64).cos()) as f32)
                .collect();
            let window_sq: Vec<f32> = window.iter().map(|&v| v * v).collect();
            branches.push(IstftBranch {
                n_fft: nf,
                fft,
                window,
                window_sq,
                out_w,
                out_b,
            });
        }
        let mixer_w = st.f32_cow(&format!("{pfx}head.mixer.weight"))?.1.to_vec();
        ensure!(
            mixer_w.len() == branches.len() * fir_kernel,
            "codec.head.mixer.weight len mismatch: expected {}, got {}",
            branches.len() * fir_kernel,
            mixer_w.len()
        );
        let rk_key = if st.meta(&format!("{pfx}to_external_kernel")).is_ok() {
            format!("{pfx}to_external_kernel")
        } else {
            "codec.to_external_kernel".to_string()
        };
        let (rk_shape, resample_kernel) = if st.meta(&rk_key).is_ok() {
            F32Ref::from_mmap(&st, &rk_key)?
        } else {
            F32Ref::from_mmap(base_st, "codec.to_external_kernel")?
        };
        let resample_klen = *rk_shape.last().context("resample kernel shape")?;
        ensure!(resample_klen > 0, "codec resample kernel length must be > 0");
        ensure!(
            resample_kernel.len == resample_new * resample_klen,
            "codec.to_external_kernel len mismatch: expected {}, got {}",
            resample_new * resample_klen,
            resample_kernel.len
        );
        let variant = if owned_override_st.is_some() || max_stage_layers > 2 {
            "full_mr".to_string()
        } else {
            "keep2_plain".to_string()
        };
        Ok((
            Self {
                quantizers,
                semantic_blocks,
                semantic_out_w,
                semantic_out_b,
                latent_dim,
                semantic_width,
                stages,
                head_blocks,
                head_norm_w,
                head_norm_b,
                head_hop,
                branches,
                mixer_w,
                fir_kernel,
                resample_kernel,
                resample_orig,
                resample_new,
                resample_width,
                resample_klen,
                hop_external,
            },
            owned_override_st,
            variant,
        ))
    }

    // Normalize frames independently. Each frame keeps the reference
    // FP64 mean and variance traversal and its FP32 affine operation.
    fn normalize_frames(
        src: &[f32], dst: &mut [f32], affine: (&[f32], &[f32]), eps: f32,
        pool: Option<&ECoreThreadPool>,
    ) {
        let (weight, bias) = affine;
        let d = weight.len();
        parallel_chunks(pool, dst, 4 * d, |offset, rows| {
            for (x, y) in src[offset..].chunks_exact(d).zip(rows.chunks_exact_mut(d)) {
                layer_norm_f32_simd(x, Some(weight), Some(bias), eps, y);
            }
        });
    }

    /// Run causal `_ConvNeXt` on channel-last `[t, width]` in place, updating `hist [width * 6]`.
    fn run_convnext(
        b: &ConvNeXtWeights,
        x_tc: &mut [f32],
        t_len: usize,
        hist: &mut [f32],
        pool: Option<&ECoreThreadPool>,
    ) {
        let w = b.width;
        let h = b.hidden;
        // History is immutable until every output row is complete.
        // Normalize the local depthwise result before retiring it.
        let mut ln = vec![0.0f32; t_len * w];
        parallel_chunks(pool, &mut ln, 4 * w, |offset, rows| {
            let mut dw = vec![0.0f32; w];
            for (r, out) in rows.chunks_exact_mut(w).enumerate() {
                let t = offset / w + r;
                for (c, v) in dw.iter_mut().enumerate() {
                    let weights = &b.dw_w[c * 7..c * 7 + 7];
                    let mut acc = b.dw_b[c];
                    for j in 0..6 {
                        let s = if t + j < 6 {
                            hist[c * 6 + t + j]
                        } else {
                            x_tc[(t + j - 6) * w + c]
                        };
                        acc += s * weights[j];
                    }
                    *v = acc + x_tc[t * w + c] * weights[6];
                }
                layer_norm_f32_simd(&dw, Some(&b.ln_w), Some(&b.ln_b), 1e-6, out);
            }
        });
        // Update history
        for c in 0..w {
            let hbase = c * 6;
            let mut nxt = [0.0f32; 6];
            for j in 0..6 {
                let st = t_len + j;
                nxt[j] = if st < 6 {
                    hist[hbase + st]
                } else {
                    x_tc[(st - 6) * w + c]
                };
            }
            hist[hbase..hbase + 6].copy_from_slice(&nxt);
        }
        let mut mid = vec![0.0f32; t_len * h];
        gemm_f32_f32_par(&ln, &b.pw1_w, &mut mid, t_len, w, h, false, true, 1.0, pool);
        parallel_chunks(pool, &mut mid, h * 2, |_, part| {
            for row in part.chunks_exact_mut(h) {
                for (v, &bias) in row.iter_mut().zip(&b.pw1_b) { *v += bias; }
                gelu_erf_f32_simd(row);
            }
        });
        let mut out2 = vec![0.0f32; t_len * w];
        gemm_f32_f32_par(&mid, &b.pw2_w, &mut out2, t_len, h, w, false, true, 1.0, pool);
        for t in 0..t_len {
            let dst = &mut x_tc[t * w..(t + 1) * w];
            let src = &out2[t * w..(t + 1) * w];
            for i in 0..w {
                dst[i] += src[i] + b.pw2_b[i];
            }
        }
    }

    fn patch_2x_tc(x_tc: &[f32], t_len: usize, c: usize) -> (Vec<f32>, usize, usize) {
        // Channel-last equivalent of `[c, t] -> [c/2, 2t]` where `out[2*i+p, ch] = x[i, 2*ch+p]`.
        let new_c = c / 2;
        let new_t = t_len * 2;
        let mut out = vec![0.0f32; new_t * new_c];
        for i in 0..t_len {
            for ch in 0..new_c {
                out[(2 * i) * new_c + ch] = x_tc[i * c + 2 * ch];
                out[(2 * i + 1) * new_c + ch] = x_tc[i * c + 2 * ch + 1];
            }
        }
        (out, new_t, new_c)
    }

    fn run_moss_stage(
        stage: &MossStageWeights,
        x_tc: &[f32],
        t_len: usize,
        pos0: &mut usize,
        kv_k: &mut [Vec<f32>],
        kv_v: &mut [Vec<f32>],
        pool: Option<&ECoreThreadPool>,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>> {
        let d = stage.d_model;
        let mut h = vec![0.0f32; t_len * d];
        gemm_f32_f32_par(x_tc, stage.input_proj_w.as_slice(), &mut h, t_len, stage.in_dim, d, false, true, 1.0, pool);
        let mut nbuf = vec![0.0f32; t_len * d];
        let mut qkv = vec![0.0f32; t_len * 3 * d];
        let mut attn_ctx = vec![0.0f32; t_len * d];
        let mut attn_out = vec![0.0f32; t_len * d];

        for (li, layer) in stage.layers.iter().enumerate() {
            check_cancel(cancel)?;
            Self::normalize_frames(&h, &mut nbuf, (&layer.norm1_w, &layer.norm1_b), 1e-5, pool);
            gemm_f32_f32_par(&nbuf, layer.qkv_w.as_slice(), &mut qkv, t_len, d, 3 * d, false, true, 1.0, pool);
            let mut q = vec![0.0f32; t_len * d];
            let mut k = vec![0.0f32; t_len * d];
            let mut v = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                let row = &qkv[t * 3 * d..(t + 1) * 3 * d];
                q[t * d..(t + 1) * d].copy_from_slice(&row[..d]);
                k[t * d..(t + 1) * d].copy_from_slice(&row[d..2 * d]);
                v[t * d..(t + 1) * d].copy_from_slice(&row[2 * d..3 * d]);
            }
            let hd = layer.head_dim;
            let heads = layer.heads;
            ensure!(heads * hd == d, "invalid codec attention width");
            rope_interleaved_inplace(&mut q, t_len, heads, hd, *pos0, 10_000.0);
            rope_interleaved_inplace(&mut k, t_len, heads, hd, *pos0, 10_000.0);

            kv_k[li].extend_from_slice(&k);
            kv_v[li].extend_from_slice(&v);
            let cached_len = kv_k[li].len() / d;
            let scale = 1.0f32 / (hd as f32).sqrt();
            let ctx_win = layer.context;
            let keys = &kv_k[li];
            let values = &kv_v[li];
            parallel_chunks(pool, &mut attn_ctx, d * 2, |offset, part| {
                let mut scores = vec![0.0f32; ctx_win];
                for (r, row) in part.chunks_exact_mut(d).enumerate() {
                    if cancel.load(Ordering::Relaxed) { return; }
                    let t = offset / d + r;
                    let abs_k = cached_len - t_len + t;
                    let left = (abs_k + 1).saturating_sub(ctx_win);
                    let win_len = abs_k + 1 - left;
                    for (head, dst) in row.chunks_exact_mut(hd).enumerate() {
                        let start = t * d + head * hd;
                        let qh = &q[start..start + hd];
                        for (j, score) in scores[..win_len].iter_mut().enumerate() {
                            let pos = (left + j) * d + head * hd;
                            *score = dot_f32_simd(qh, &keys[pos..pos + hd]) * scale;
                        }
                        softmax_f32_simd(&mut scores[..win_len]);
                        dst.fill(0.0);
                        for (j, &p) in scores[..win_len].iter().enumerate() {
                            let pos = (left + j) * d + head * hd;
                            let vh = &values[pos..pos + hd];
                            for i in 0..hd { dst[i] += p * vh[i]; }
                        }
                    }
                }
            });
            check_cancel(cancel)?;
            // Trim KV cache to last `ctx_win - 1` frames so streaming memory stays bounded.
            let keep = ctx_win.saturating_sub(1);
            if cached_len > keep {
                let drop_n = (cached_len - keep) * d;
                kv_k[li].drain(..drop_n);
                kv_v[li].drain(..drop_n);
            }
            gemm_f32_f32_par(&attn_ctx, layer.attn_out_w.as_slice(), &mut attn_out, t_len, d, d, false, true, 1.0, pool);
            for t in 0..t_len {
                let dst = &mut h[t * d..(t + 1) * d];
                let src = &attn_out[t * d..(t + 1) * d];
                for i in 0..d {
                    dst[i] += layer.attn_scale[i] * src[i];
                }
            }

            // FFN
            Self::normalize_frames(&h, &mut nbuf, (&layer.norm2_w, &layer.norm2_b), 1e-5, pool);
            check_cancel(cancel)?;
            let mut mid = vec![0.0f32; t_len * layer.ffn_dim];
            gemm_f32_f32_par(&nbuf, layer.ffn0_w.as_slice(), &mut mid, t_len, d, layer.ffn_dim, false, true, 1.0, pool);
            parallel_chunks(pool, &mut mid, 4096, |_, part| gelu_erf_f32_simd(part));
            gemm_f32_f32_par(&mid, layer.ffn3_w.as_slice(), &mut attn_out, t_len, layer.ffn_dim, d, false, true, 1.0, pool);
            for t in 0..t_len {
                let dst = &mut h[t * d..(t + 1) * d];
                let src = &attn_out[t * d..(t + 1) * d];
                for i in 0..d {
                    dst[i] += layer.ffn_scale[i] * src[i];
                }
            }
        }
        *pos0 += t_len;
        if let (Some(od), Some(ref ow)) = (stage.out_dim, &stage.output_proj_w) {
            let mut out = vec![0.0f32; t_len * od];
            gemm_f32_f32_par(&h, ow.as_slice(), &mut out, t_len, d, od, false, true, 1.0, pool);
            Ok(out)
        } else {
            Ok(h)
        }
    }

    fn run_istft_head_and_resample(
        &self,
        h_tc: &[f32],
        frames: usize,
        is_final: bool,
        pool: Option<&ECoreThreadPool>,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>> {
        if frames == 0 {
            return Ok(Vec::new());
        }
        let d = self.stages.last().unwrap().d_model;
        let mut normed = vec![0.0f32; frames * d];
        Self::normalize_frames(h_tc, &mut normed, (&self.head_norm_w, &self.head_norm_b), 1e-6, pool);
        let out_len = frames * self.head_hop;
        let max_mag = 100.0f32.ln();
        let mut branches_wav = vec![vec![0.0f32; out_len]; self.branches.len()];
        for (bi, br) in self.branches.iter().enumerate() {
            check_cancel(cancel)?;
            let nf = br.n_fft;
            let bins = nf / 2 + 1;
            let mut proj = vec![0.0f32; frames * 2 * bins];
            gemm_f32_f32_par(&normed, br.out_w.as_slice(), &mut proj, frames, d, 2 * bins, false, true, 1.0, pool);
            for f in 0..frames {
                let row = &mut proj[f * 2 * bins..(f + 1) * 2 * bins];
                for k in 0..(2 * bins) {
                    row[k] += br.out_b[k];
                }
            }
            let pad = nf / 2;
            let buf_len = out_len + nf;
            let mut acc = vec![0.0f32; buf_len];
            let mut wsum = vec![0.0f32; buf_len];
            if let Some(i) = proj.iter().position(|v| !v.is_finite()) {
                let frame = i / (2 * bins);
                let component = if i % (2 * bins) < bins { "log magnitude" } else { "phase" };
                bail!("non-finite iSTFT {component} {} at branch {bi} frame {frame} bin {}", proj[i], i % bins);
            }
            // FFTs have independent scratch. Keep overlap-add in chronological
            // order to preserve the exact f32 sum at every output sample.
            let mut waves = vec![0.0f32; frames * nf];
            parallel_chunks(pool, &mut waves, nf * 4, |offset, part| {
                let mut re = vec![0.0f32; bins];
                let mut im = vec![0.0f32; bins];
                let mut sr = vec![0.0f32; nf];
                let mut si = vec![0.0f32; nf];
                let mut tr = vec![0.0f32; nf];
                let mut ti = vec![0.0f32; nf];
                for (r, frame_td) in part.chunks_exact_mut(nf).enumerate() {
                    if cancel.load(Ordering::Relaxed) { return; }
                    let f = offset / nf + r;
                    let row = &proj[f * 2 * bins..(f + 1) * 2 * bins];
                    for k in 0..bins {
                        let mag = row[k].min(max_mag).exp();
                        let (s, c) = row[bins + k].sin_cos();
                        re[k] = mag * c;
                        im[k] = mag * s;
                    }
                    br.fft.irfft_real_out(&re, &im, frame_td, &mut sr, &mut si, &mut tr, &mut ti);
                }
            });
            check_cancel(cancel)?;
            for (f, frame_td) in waves.chunks_exact(nf).enumerate() {
                let start = f * self.head_hop;
                for j in 0..nf {
                    acc[start + j] += frame_td[j] * br.window[j];
                    wsum[start + j] += br.window_sq[j];
                }
            }
            let dst = &mut branches_wav[bi];
            for i in 0..out_len {
                let denom = wsum[pad + i];
                let v = if denom > 1e-11 { acc[pad + i] / denom } else { 0.0 };
                ensure!(v.is_finite(), "non-finite iSTFT sample {v} at branch {bi} sample {i}");
                dst[i] = v;
            }
        }
        // 127-tap FIR mixer (Conv1d(2, 1, k=127, padding=63, bias=False))
        let k = self.fir_kernel;
        let pad = (k - 1) / 2;
        let mut mixed = vec![0.0f32; out_len];
        parallel_chunks(pool, &mut mixed, 512, |start, part| {
            if cancel.load(Ordering::Relaxed) { return; }
            for (ch, samples) in branches_wav.iter().enumerate() {
                let weights = &self.mixer_w[ch * k..(ch + 1) * k];
                for (j, &weight) in weights.iter().enumerate() {
                    let left = pad.saturating_sub(start + j).min(part.len());
                    let src = (start + left + j).saturating_sub(pad).min(out_len);
                    let count = (part.len() - left).min(out_len - src);
                    for (dst, &v) in part[left..left + count].iter_mut().zip(&samples[src..src + count]) {
                        *dst += v * weight;
                    }
                }
            }
        });
        check_cancel(cancel)?;
        if let Some(i) = mixed.iter().position(|v| !v.is_finite()) {
            bail!("non-finite FIR mixed sample {} at sample {i}", mixed[i]);
        }
        self.resample_44160_to_44100_aligned(&mixed, is_final, pool, cancel)
    }

    fn resample_44160_to_44100_aligned(
        &self,
        x: &[f32],
        is_final: bool,
        pool: Option<&ECoreThreadPool>,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>> {
        if x.is_empty() {
            return Ok(Vec::new());
        }
        let orig = self.resample_orig;
        let new = self.resample_new;
        let width = self.resample_width;
        let klen = self.resample_klen;
        let kernel = self.resample_kernel.as_slice();
        let right_pad = if is_final { width + orig } else { 0 };
        let padded_len = x.len() + width + right_pad;
        let mut padded = vec![0.0f32; padded_len];
        // At t=0 the leading zeros are real padding. On aligned interior
        // chunks they lie entirely inside the skipped context.
        padded[width..width + x.len()].copy_from_slice(x);
        let n_blocks = if padded_len >= klen {
            (padded_len - klen) / orig + 1
        } else {
            0
        };
        let target_len = if is_final {
            ((new * x.len()) + orig - 1) / orig
        } else {
            n_blocks * new
        };
        let mut out = vec![0.0; target_len.min(n_blocks * new)];
        parallel_chunks(pool, &mut out, new, |offset, part| {
            for (r, block) in part.chunks_mut(new).enumerate() {
                if cancel.load(Ordering::Relaxed) { return; }
                let start = (offset / new + r) * orig;
                let src = &padded[start..start + klen];
                for (v, taps) in block.iter_mut().zip(kernel.chunks_exact(klen)) {
                    *v = dot_f32_simd(src, taps);
                }
            }
        });
        check_cancel(cancel)?;
        if let Some(i) = out.iter().position(|v| !v.is_finite()) {
            bail!("non-finite resampled PCM {} at sample {i}", out[i]);
        }
        Ok(out)
    }

    /// Decode codes `[frames, 10]` completely.
    fn decode_full(&self, codes: &[i32], frames: usize, pool: Option<&ECoreThreadPool>) -> Result<Vec<f32>> {
        if frames == 0 {
            return Ok(Vec::new());
        }
        let mut state = CodecStreamState::new(self);
        let mut out = self.decode_stream_chunk(codes, frames, true, &mut state, pool, &AtomicBool::new(false))?;
        out.truncate(frames * self.hop_external);
        Ok(out)
    }

    fn head_resample_align(&self) -> usize {
        fn gcd(mut a: usize, mut b: usize) -> usize {
            while b != 0 {
                let t = b;
                b = a % b;
                a = t;
            }
            a
        }
        let g = gcd(self.resample_orig, self.head_hop).max(1);
        self.resample_orig / g
    }

    /// Stateful streaming chunk decode (H01 + H02):
    /// - Keeps emitted `left_ctx_head_frames` (aligned to `736` samples = 4 head frames, >=16 head frames)
    ///   separately from pending `tail_head_frames`.
    /// - Emits strictly by cumulative global sample cursor (`emitted_samples`), right-zero-padding ONLY
    ///   when `is_final == true` (including empty final flush `frames == 0, is_final == true`).
    fn decode_stream_chunk(
        &self,
        codes: &[i32],
        frames: usize,
        is_final: bool,
        state: &mut CodecStreamState,
        pool: Option<&ECoreThreadPool>,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>> {
        check_cancel(cancel)?;
        let n_cb = self.quantizers.len();
        let cur_c_last = self.stages.last().unwrap().d_model;
        let expected_codes = frames.checked_mul(n_cb).context("codec codes length overflow")?;
        ensure!(
            codes.len() == expected_codes,
            "codec codes len mismatch: expected {expected_codes} ({frames} * {n_cb}), got {}",
            codes.len()
        );

        if frames > 0 {
            let sw = self.semantic_width;
            let ld = self.latent_dim;
            // 1. Semantic codebook 0 + 4 causal ConvNeXt + linear -> latent
            let mut sem = vec![0.0f32; frames * sw];
            let q0 = &self.quantizers[0];
            for f in 0..frames {
                let cid = codes[f * n_cb];
                ensure!(cid >= 0 && (cid as usize) < 4096, "invalid codec token {cid}");
                let emb = &q0.codebook.as_slice()[cid as usize * q0.codebook_dim..(cid as usize + 1) * q0.codebook_dim];
                let dst = &mut sem[f * sw..(f + 1) * sw];
                for r in 0..sw {
                    dst[r] = dot_f32_simd(emb, &q0.out_w[r * q0.codebook_dim..(r + 1) * q0.codebook_dim]) + q0.out_b[r];
                }
            }
            for (bi, blk) in self.semantic_blocks.iter().enumerate() {
                check_cancel(cancel)?;
                Self::run_convnext(blk, &mut sem, frames, &mut state.sem_hist[bi], pool);
            }
            let mut z = vec![0.0f32; frames * ld];
            gemm_f32_f32_par(&sem, &self.semantic_out_w, &mut z, frames, sw, ld, false, true, 1.0, pool);
            for f in 0..frames {
                let row = &mut z[f * ld..(f + 1) * ld];
                for i in 0..ld {
                    row[i] += self.semantic_out_b[i];
                }
            }
            // Add residual codebooks 1..9 (allow cid == -1 for early partial-frame decode).
            for cb in 1..n_cb {
                check_cancel(cancel)?;
                let q = &self.quantizers[cb];
                for f in 0..frames {
                    let cid = codes[f * n_cb + cb];
                    if cid == -1 {
                        continue;
                    }
                    ensure!(cid >= 0 && (cid as usize) < 4096, "invalid codec token {cid}");
                    let emb = &q.codebook.as_slice()[cid as usize * q.codebook_dim..(cid as usize + 1) * q.codebook_dim];
                    let dst = &mut z[f * ld..(f + 1) * ld];
                    for r in 0..ld {
                        dst[r] += dot_f32_simd(emb, &q.out_w[r * q.codebook_dim..(r + 1) * q.codebook_dim]) + q.out_b[r];
                    }
                }
            }

            // 2. 5 Moss stages interleaved with 2x _Patch
            let mut x = z;
            let mut cur_t = frames;
            let mut cur_c = ld;
            for (si, stage) in self.stages.iter().enumerate() {
                check_cancel(cancel)?;
                if si > 0 {
                    let (nx, nt, nc) = Self::patch_2x_tc(&x, cur_t, cur_c);
                    x = nx;
                    cur_t = nt;
                    debug_assert_eq!(nc, stage.in_dim);
                }
                x = Self::run_moss_stage(
                    stage,
                    &x,
                    cur_t,
                    &mut state.stage_pos[si],
                    &mut state.stage_kv_k[si],
                    &mut state.stage_kv_v[si],
                    pool,
                    cancel,
                )?;
                cur_c = stage.out_dim.unwrap_or(stage.d_model);
            }
            debug_assert_eq!(cur_c, cur_c_last);

            // 3. 8 causal ConvNeXt head blocks
            for (bi, blk) in self.head_blocks.iter().enumerate() {
                check_cancel(cancel)?;
                Self::run_convnext(blk, &mut x, cur_t, &mut state.head_hist[bi], pool);
            }

            state.total_codec_frames += frames;
            state.total_head_frames += cur_t;
            state.tail_head_frames.extend_from_slice(&x);
        }

        let left_len = state.left_ctx_head_frames.len() / cur_c_last;
        let tail_len = state.tail_head_frames.len() / cur_c_last;
        if tail_len == 0 {
            if is_final {
                state.left_ctx_head_frames.clear();
            }
            return Ok(Vec::new());
        }

        let align_head = self.head_resample_align(); // 4 head frames (4 * 184 = 736)
        let left_ctx_head = ((16 + align_head - 1) / align_head) * align_head; // 16 head frames
        let right_lookahead_head = ((8 + align_head - 1) / align_head) * align_head; // 8 head frames (1470 ext samples)
        let emit_end_head = if is_final {
            state.total_head_frames
        } else {
            if state.total_head_frames <= state.emitted_head_frames + right_lookahead_head {
                return Ok(Vec::new());
            }
            let raw_end = state.total_head_frames - right_lookahead_head;
            let aligned_end = (raw_end / align_head) * align_head;
            if aligned_end <= state.emitted_head_frames {
                return Ok(Vec::new());
            }
            aligned_end
        };

        let buf_start_head = state.emitted_head_frames - left_len;
        debug_assert_eq!(buf_start_head % align_head, 0);
        let buf_start_sample = ((buf_start_head * self.head_hop) / self.resample_orig) * self.resample_new;
        let combined_frames = left_len + tail_len;
        let mut combined = Vec::with_capacity(combined_frames * cur_c_last);
        combined.extend_from_slice(&state.left_ctx_head_frames);
        combined.extend_from_slice(&state.tail_head_frames);

        let full_pcm = self.run_istft_head_and_resample(
            &combined,
            combined_frames,
            is_final,
            pool,
            cancel,
        )?;

        let global_end_sample = if is_final {
            state.total_codec_frames * self.hop_external
        } else {
            (emit_end_head * self.head_hop * self.resample_new) / self.resample_orig
        };
        let skip = state.emitted_samples.saturating_sub(buf_start_sample);
        let local_end = global_end_sample
            .saturating_sub(buf_start_sample)
            .min(full_pcm.len());
        let emit = if local_end > skip {
            full_pcm[skip..local_end].to_vec()
        } else {
            Vec::new()
        };

        state.emitted_samples += emit.len();
        state.emitted_head_frames = emit_end_head;

        if is_final {
            state.left_ctx_head_frames.clear();
            state.tail_head_frames.clear();
        } else {
            let new_left_start = (emit_end_head.saturating_sub(left_ctx_head) / align_head) * align_head;
            let rel_left_start = new_left_start - buf_start_head;
            let rel_emit_end = emit_end_head - buf_start_head;
            state.left_ctx_head_frames =
                combined[rel_left_start * cur_c_last..rel_emit_end * cur_c_last].to_vec();
            state.tail_head_frames = combined[rel_emit_end * cur_c_last..].to_vec();
        }
        Ok(emit)
    }
}

// -- Speaker encoder (Kaldi 80-bin Fbank + MECT-B2 + ASTP -> 192-d) ----------

fn sinc_resample_to_16k(wav: &[f32], orig: u32, new: u32) -> Result<Vec<f32>> {
    ensure!(orig > 0 && new > 0, "speaker resample sample rate must be > 0 (orig={orig}, new={new})");
    if orig == new || wav.is_empty() {
        return Ok(wav.to_vec());
    }
    fn gcd(mut a: usize, mut b: usize) -> usize {
        while b != 0 {
            let t = b;
            b = a % b;
            a = t;
        }
        a
    }
    let g = gcd(orig as usize, new as usize);
    let o = orig as usize / g;
    let n = new as usize / g;
    let lowpass_w = 6.0f64;
    let rolloff = 0.99f64;
    let base_freq = (o.min(n) as f64) * rolloff;
    let width = (lowpass_w * o as f64 / base_freq).ceil() as usize;
    let klen = 2 * width + o;
    let mut kernels = vec![0.0f32; n * klen];
    for k in 0..n {
        let base_t = -(k as f64) / (n as f64);
        for j in 0..klen {
            let idx = (j as isize - width as isize) as f64 / (o as f64);
            let mut t = (base_t + idx) * base_freq;
            if t < -lowpass_w {
                t = -lowpass_w;
            } else if t > lowpass_w {
                t = lowpass_w;
            }
            let win = (t * PI_F64 / lowpass_w / 2.0).cos();
            let win2 = win * win;
            let tp = t * PI_F64;
            let sinc = if tp.abs() < 1e-12 { 1.0 } else { tp.sin() / tp };
            kernels[k * klen + j] = (sinc * win2 * (base_freq / o as f64)) as f32;
        }
    }
    let mut padded = vec![0.0f32; wav.len() + 2 * width + o];
    padded[width..width + wav.len()].copy_from_slice(wav);
    let n_blocks = (padded.len().saturating_sub(klen)) / o + 1;
    let target_len = (n * wav.len() + o - 1) / o;
    let mut out = Vec::with_capacity(target_len);
    for b in 0..n_blocks {
        let src = &padded[b * o..b * o + klen];
        for k in 0..n {
            let v = dot_f32_simd(src, &kernels[k * klen..(k + 1) * klen]);
            ensure!(v.is_finite(), "non-finite resampled speaker sample {v} at index {}", out.len());
            out.push(v);
            if out.len() >= target_len {
                return Ok(out);
            }
        }
    }
    Ok(out)
}

fn kaldi_fbank_80(wav: &[f32], sample_rate: f32) -> Result<(Vec<f32>, usize)> {
    ensure!(
        sample_rate.is_finite() && sample_rate > 0.0,
        "fbank sample_rate must be finite and > 0, got {sample_rate}"
    );
    if let Some((i, v)) = wav.iter().copied().enumerate().find(|(_, s)| !s.is_finite()) {
        bail!("non-finite fbank PCM sample {v} at index {i}");
    }
    let shift = (sample_rate * 0.010) as usize;
    let size = (sample_rate * 0.025) as usize;
    ensure!(shift >= 1 && size >= 2, "invalid fbank window/shift ({size}/{shift}) for sample_rate={sample_rate}");
    ensure!(wav.len() >= size, "speaker clip too short: {} < {size}", wav.len());
    let padded = size.next_power_of_two();
    let n_frames = 1 + (wav.len() - size) / shift;
    let num_mel = 80usize;
    let half = padded / 2;

    let window: Vec<f32> = (0..size)
        .map(|i| 0.54 - 0.46 * (2.0 * PI_F64 * i as f64 / (size - 1) as f64).cos() as f32)
        .collect();
    let mel_low = 1127.0f32 * (1.0f32 + 20.0 / 700.0).ln();
    let mel_high = 1127.0f32 * (1.0f32 + 0.5 * sample_rate / 700.0).ln();
    let delta = (mel_high - mel_low) / (num_mel as f32 + 1.0);
    let bin_w = sample_rate / (padded as f32);
    let mut banks = vec![0.0f32; num_mel * (half + 1)];
    for m in 0..num_mel {
        let left = mel_low + m as f32 * delta;
        let center = mel_low + (m as f32 + 1.0) * delta;
        let right = mel_low + (m as f32 + 2.0) * delta;
        for k in 0..half {
            let mel = 1127.0f32 * (1.0f32 + bin_w * k as f32 / 700.0).ln();
            let v = ((mel - left) / (center - left)).min((right - mel) / (right - center)).max(0.0);
            banks[m * (half + 1) + k] = v;
        }
    }

    let plan = FftPlanF32::new(padded);
    let mut re = vec![0.0f32; padded];
    let mut im = vec![0.0f32; padded];
    let mut power = vec![0.0f32; half + 1];
    // Output `[num_mel, n_frames]` (channels-first for MECT)
    let mut feats = vec![0.0f32; num_mel * n_frames];
    let eps = f32::EPSILON;

    for f in 0..n_frames {
        let src = &wav[f * shift..f * shift + size];
        let mean = src.iter().sum::<f32>() / (size as f32);
        ensure!(mean.is_finite(), "non-finite fbank frame mean at frame {f}");
        re.fill(0.0);
        im.fill(0.0);
        let first = src[0] - mean;
        re[0] = (first - 0.97 * first) * window[0];
        for i in 1..size {
            let cur = src[i] - mean;
            let prev = src[i - 1] - mean;
            re[i] = (cur - 0.97 * prev) * window[i];
        }
        plan.forward_inplace(&mut re, &mut im);
        for k in 0..=half {
            let p = re[k] * re[k] + im[k] * im[k];
            ensure!(p.is_finite() && p >= 0.0, "invalid fbank power spectrum {p} at frame {f} bin {k}");
            power[k] = p;
        }
        for m in 0..num_mel {
            let e = dot_f32_simd(&power, &banks[m * (half + 1)..(m + 1) * (half + 1)]);
            ensure!(e.is_finite() && e >= 0.0, "invalid fbank energy {e} at frame {f} mel {m}");
            let lv = e.max(eps).ln();
            ensure!(lv.is_finite(), "non-finite fbank log energy {lv} at frame {f} mel {m}");
            feats[m * n_frames + f] = lv;
        }
    }
    // CMN per mel bin across time
    for m in 0..num_mel {
        let row = &mut feats[m * n_frames..(m + 1) * n_frames];
        let mean = row.iter().sum::<f32>() / (n_frames as f32);
        for v in row {
            *v -= mean;
        }
    }
    Ok((feats, n_frames))
}

struct BnParams {
    scale: Vec<f32>, // fused w / sqrt(var + eps)
    shift: Vec<f32>, // fused b - mean * scale
}

impl BnParams {
    fn load(st: &Arc<SafetensorsMmap>, prefix: &str, eps: f32) -> Result<Self> {
        let w = st.f32_cow(&format!("{prefix}.weight"))?.1;
        let b = st.f32_cow(&format!("{prefix}.bias"))?.1;
        let mean = st.f32_cow(&format!("{prefix}.running_mean"))?.1;
        let var = st.f32_cow(&format!("{prefix}.running_var"))?.1;
        let mut scale = Vec::with_capacity(w.len());
        let mut shift = Vec::with_capacity(w.len());
        for i in 0..w.len() {
            let sc = w[i] / (var[i] + eps).sqrt();
            scale.push(sc);
            shift.push(b[i] - mean[i] * sc);
        }
        Ok(Self { scale, shift })
    }

    fn apply_cf(&self, x: &mut [f32], ch: usize, spatial: usize) {
        for c in 0..ch {
            let sc = self.scale[c];
            let sh = self.shift[c];
            let row = &mut x[c * spatial..(c + 1) * spatial];
            for v in row {
                *v = *v * sc + sh;
            }
        }
    }
}

struct ResBlockW {
    cin: usize,
    cout: usize,
    stride_f: usize,
    stride_t: usize,
    conv1_w: Vec<f32>,
    conv1_groups: usize,
    pw1_w: Vec<f32>,
    pw1_b: Vec<f32>,
    bn1: BnParams,
    conv2_w: Vec<f32>,
    conv2_groups: usize,
    pw2_w: Vec<f32>,
    pw2_b: Vec<f32>,
    bn2: BnParams,
    shortcut: Option<(Vec<f32>, BnParams)>,
}

struct MectBlockW {
    scale_f: usize,
    scale_t: usize,
    cin: usize,
    cout: usize,
    hidden: usize,
    num_experts: usize,
    cnns: Vec<ResBlockW>,
    reduce_conv: Option<(Vec<f32>, Vec<f32>, BnParams, usize)>,
    red_proj_w: Vec<f32>,
    red_proj_b: Vec<f32>,
    red_ln_w: Vec<f32>,
    red_ln_b: Vec<f32>,
    pos_dw_w: Vec<f32>,
    pos_dw_b: Vec<f32>,
    pos_kernel: usize,
    pos_bn: BnParams,
    pos_pw_w: Vec<f32>,
    pos_pw_b: Vec<f32>,
    q_w: Vec<f32>,
    q_b: Vec<f32>,
    k_w: Vec<f32>,
    k_b: Vec<f32>,
    v_w: Vec<f32>,
    v_b: Vec<f32>,
    o_w: Vec<f32>,
    o_b: Vec<f32>,
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    moe_gate_w: Vec<f32>,
    moe_exp_w: Vec<f32>,
    ffn_out_w: Vec<f32>,
    ffn_out_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    exp_proj_w: Vec<f32>,
    exp_proj_b: Vec<f32>,
}

struct Zonos3SpeakerEncoder {
    sample_rate: u32,
    max_seconds: f32,
    waveform_scale: f32,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
    head_bn: BnParams,
    stages: Vec<Vec<MectBlockW>>,
    dense_weights: Vec<f32>, // softmaxed across stages: [n_stages, 2560]
    astp_w1: Vec<f32>,
    astp_b1: Vec<f32>,
    astp_w2: Vec<f32>,
    astp_b2: Vec<f32>,
    astp_bottleneck: usize,
    bn: BnParams,
    linear_w: Vec<f32>, // [192, 5120]
    embed_dim: usize,
    feat_dim: usize,
    in_channels: usize,
}

impl Zonos3SpeakerEncoder {
    fn load(st: &Arc<SafetensorsMmap>, c: &Value) -> Result<Self> {
        let in_channels = c["in_channels"].as_u64().context("in_channels")? as usize;
        let feat_dim = c["feat_dim"].as_u64().context("feat_dim")? as usize;
        let hidden = c["hidden_dim"].as_u64().context("hidden_dim")? as usize;
        let num_experts = c["num_experts"].as_u64().context("num_experts")? as usize;
        let bottleneck = c["bottleneck_dim"].as_u64().context("bottleneck_dim")? as usize;
        let embed_dim = c["embed_dim"].as_u64().context("embed_dim")? as usize;

        let fe = "speaker_encoder.feature_extractor";
        let head_w = st.f32_cow(&format!("{fe}.head.0.weight"))?.1.to_vec();
        let head_b = st.f32_cow(&format!("{fe}.head.0.bias"))?.1.to_vec();
        let head_bn = BnParams::load(st, &format!("{fe}.head.1"), 1e-5)?;

        let stages_val = c["stages"].as_array().context("speaker stages")?;
        let mut stages = Vec::with_capacity(stages_val.len());
        let mut cur_ch = in_channels;
        for (si, sv) in stages_val.iter().enumerate() {
            let mut blocks = Vec::new();
            for (bi, bv) in sv.as_array().context("stage blocks")?.iter().enumerate() {
                let arr = bv.as_array().context("block tuple")?;
                let cnn_num = arr[0].as_u64().unwrap() as usize;
                let cout = arr[1].as_u64().unwrap() as usize;
                let sf = arr[2].as_u64().unwrap() as usize;
                let st_t = arr[3].as_u64().unwrap() as usize;
                let exp = arr[4].as_u64().unwrap() as usize;
                let bp = format!("{fe}.mect_block{}.{bi}", si + 1);

                let mut ch = cur_ch;
                let mut cnns = Vec::with_capacity(cnn_num);
                for ci in 0..cnn_num {
                    let cp = format!("{bp}.cnn_block.{ci}");
                    let (sf_i, st_i) = if ci == 0 { (sf, st_t) } else { (1, 1) };
                    let target_ch = cout * exp;
                    let (c1m, c1w) = st.f32_cow(&format!("{cp}.conv1.weight"))?;
                    let c1g = ch / c1m.shape[1];
                    let pw1_w = st.f32_cow(&format!("{cp}.conv_pw1.weight"))?.1.to_vec();
                    let pw1_b = st.f32_cow(&format!("{cp}.conv_pw1.bias"))?.1.to_vec();
                    let bn1 = BnParams::load(st, &format!("{cp}.bn1"), 1e-5)?;
                    let (c2m, c2w) = st.f32_cow(&format!("{cp}.conv2.weight"))?;
                    let c2g = target_ch / c2m.shape[1];
                    let pw2_w = st.f32_cow(&format!("{cp}.conv_pw2.weight"))?.1.to_vec();
                    let pw2_b = st.f32_cow(&format!("{cp}.conv_pw2.bias"))?.1.to_vec();
                    let bn2 = BnParams::load(st, &format!("{cp}.bn2"), 1e-5)?;
                    let shortcut = if sf_i != 1 || st_i != 1 || ch != target_ch {
                        Some((
                            st.f32_cow(&format!("{cp}.shortcut.0.weight"))?.1.to_vec(),
                            BnParams::load(st, &format!("{cp}.shortcut.1"), 1e-5)?,
                        ))
                    } else {
                        None
                    };
                    cnns.push(ResBlockW {
                        cin: ch,
                        cout: target_ch,
                        stride_f: sf_i,
                        stride_t: st_i,
                        conv1_w: c1w.to_vec(),
                        conv1_groups: c1g,
                        pw1_w,
                        pw1_b,
                        bn1,
                        conv2_w: c2w.to_vec(),
                        conv2_groups: c2g,
                        pw2_w,
                        pw2_b,
                        bn2,
                        shortcut,
                    });
                    ch = target_ch;
                }
                let reduce_conv = if exp > 1 {
                    Some((
                        st.f32_cow(&format!("{bp}.reduce_conv.0.weight"))?.1.to_vec(),
                        st.f32_cow(&format!("{bp}.reduce_conv.0.bias"))?.1.to_vec(),
                        BnParams::load(st, &format!("{bp}.reduce_conv.1"), 1e-5)?,
                        cur_ch * sf,
                    ))
                } else {
                    None
                };
                let (pdm, pdw) = st.f32_cow(&format!("{bp}.pos_conv.pos_conv.0.weight"))?;
                let pos_kernel = pdm.shape[2];
                blocks.push(MectBlockW {
                    scale_f: sf,
                    scale_t: st_t,
                    cin: cur_ch,
                    cout,
                    hidden,
                    num_experts,
                    cnns,
                    reduce_conv,
                    red_proj_w: st.f32_cow(&format!("{bp}.reduce_project.0.weight"))?.1.to_vec(),
                    red_proj_b: st.f32_cow(&format!("{bp}.reduce_project.0.bias"))?.1.to_vec(),
                    red_ln_w: st.f32_cow(&format!("{bp}.reduce_project.1.weight"))?.1.to_vec(),
                    red_ln_b: st.f32_cow(&format!("{bp}.reduce_project.1.bias"))?.1.to_vec(),
                    pos_dw_w: pdw.to_vec(),
                    pos_dw_b: st.f32_cow(&format!("{bp}.pos_conv.pos_conv.0.bias"))?.1.to_vec(),
                    pos_kernel,
                    pos_bn: BnParams::load(st, &format!("{bp}.pos_conv.pos_conv.1"), 1e-5)?,
                    pos_pw_w: st.f32_cow(&format!("{bp}.pos_conv.pos_conv.3.weight"))?.1.to_vec(),
                    pos_pw_b: st.f32_cow(&format!("{bp}.pos_conv.pos_conv.3.bias"))?.1.to_vec(),
                    q_w: st.f32_cow(&format!("{bp}.transformer.attention.q_proj.weight"))?.1.to_vec(),
                    q_b: st.f32_cow(&format!("{bp}.transformer.attention.q_proj.bias"))?.1.to_vec(),
                    k_w: st.f32_cow(&format!("{bp}.transformer.attention.k_proj.weight"))?.1.to_vec(),
                    k_b: st.f32_cow(&format!("{bp}.transformer.attention.k_proj.bias"))?.1.to_vec(),
                    v_w: st.f32_cow(&format!("{bp}.transformer.attention.v_proj.weight"))?.1.to_vec(),
                    v_b: st.f32_cow(&format!("{bp}.transformer.attention.v_proj.bias"))?.1.to_vec(),
                    o_w: st.f32_cow(&format!("{bp}.transformer.attention.out_proj.weight"))?.1.to_vec(),
                    o_b: st.f32_cow(&format!("{bp}.transformer.attention.out_proj.bias"))?.1.to_vec(),
                    ln1_w: st.f32_cow(&format!("{bp}.transformer.layer_norm.weight"))?.1.to_vec(),
                    ln1_b: st.f32_cow(&format!("{bp}.transformer.layer_norm.bias"))?.1.to_vec(),
                    moe_gate_w: st
                        .f32_cow(&format!(
                            "{bp}.transformer.feed_forward.intermediate_dense.token_moe.gate.weight"
                        ))?
                        .1
                        .to_vec(),
                    moe_exp_w: st
                        .f32_cow(&format!(
                            "{bp}.transformer.feed_forward.intermediate_dense.token_moe.experts.weight"
                        ))?
                        .1
                        .to_vec(),
                    ffn_out_w: st.f32_cow(&format!("{bp}.transformer.feed_forward.output_dense.weight"))?.1.to_vec(),
                    ffn_out_b: st.f32_cow(&format!("{bp}.transformer.feed_forward.output_dense.bias"))?.1.to_vec(),
                    ln2_w: st.f32_cow(&format!("{bp}.transformer.final_layer_norm.weight"))?.1.to_vec(),
                    ln2_b: st.f32_cow(&format!("{bp}.transformer.final_layer_norm.bias"))?.1.to_vec(),
                    exp_proj_w: st.f32_cow(&format!("{bp}.expansion_project.0.weight"))?.1.to_vec(),
                    exp_proj_b: st.f32_cow(&format!("{bp}.expansion_project.0.bias"))?.1.to_vec(),
                });
                cur_ch = cout;
            }
            stages.push(blocks);
        }

        let n_stages = stages.len();
        let dim = in_channels * feat_dim;
        let dw_raw = st.f32_cow(&format!("{fe}.dense3.inputs_weights"))?.1;
        let mut dense_weights = vec![0.0f32; n_stages * dim];
        for i in 0..dim {
            let mut col: Vec<f32> = (0..n_stages).map(|s| dw_raw[s * dim + i]).collect();
            softmax_f32_simd(&mut col);
            for s in 0..n_stages {
                dense_weights[s * dim + i] = col[s];
            }
        }
        Ok(Self {
            sample_rate: c["sample_rate"].as_u64().unwrap_or(16000) as u32,
            max_seconds: c["max_seconds"].as_f64().unwrap_or(60.0) as f32,
            waveform_scale: c["waveform_scale"].as_f64().unwrap_or(32768.0) as f32,
            head_w,
            head_b,
            head_bn,
            stages,
            dense_weights,
            astp_w1: st.f32_cow("speaker_encoder.encoding_layers.linear1.weight")?.1.to_vec(),
            astp_b1: st.f32_cow("speaker_encoder.encoding_layers.linear1.bias")?.1.to_vec(),
            astp_w2: st.f32_cow("speaker_encoder.encoding_layers.linear2.weight")?.1.to_vec(),
            astp_b2: st.f32_cow("speaker_encoder.encoding_layers.linear2.bias")?.1.to_vec(),
            astp_bottleneck: bottleneck,
            bn: BnParams::load(st, "speaker_encoder.bn", 1e-5)?,
            linear_w: st.f32_cow("speaker_encoder.linear.weight")?.1.to_vec(),
            embed_dim,
            feat_dim,
            in_channels,
        })
    }

    fn run_mect_block(
        b: &MectBlockW, x: &[f32], f_in: usize, t_in: usize, pool: &ECoreThreadPool,
    ) -> (Vec<f32>, usize, usize) {
        let mut h = std::borrow::Cow::Borrowed(x);
        let mut cf = f_in;
        let mut ct = t_in;
        let mut cc = b.cin;
        for r in &b.cnns {
            let input = FeatureMap { channels: r.cin, freq: cf, time: ct, pool };
            let stride = (r.stride_f, r.stride_t);
            let (c1, f1, t1) = input.spatial(&h, &r.conv1_w, r.conv1_groups, stride);
            let mut p1 = project_channels(&c1, &r.pw1_w, Some(&r.pw1_b), f1 * t1, pool);
            r.bn1.apply_cf(&mut p1, r.cout, f1 * t1);
            for v in &mut p1 {
                *v = v.max(0.0);
            }
            let inner = FeatureMap { channels: r.cout, freq: f1, time: t1, pool };
            let (c2, _, _) = inner.spatial(&p1, &r.conv2_w, r.conv2_groups, (1, 1));
            let mut p2 = project_channels(&c2, &r.pw2_w, Some(&r.pw2_b), f1 * t1, pool);
            r.bn2.apply_cf(&mut p2, r.cout, f1 * t1);
            let residual = if let Some((ref sw, ref sbn)) = r.shortcut {
                let mut s = input.shortcut(&h, sw, stride);
                sbn.apply_cf(&mut s, r.cout, f1 * t1);
                std::borrow::Cow::Owned(s)
            } else {
                h
            };
            pool.for_chunks_mut(&mut p2, 32_768, |start, part| {
                for (y, &skip) in part.iter_mut().zip(&residual[start..]) {
                    *y = (*y + skip).max(0.0);
                }
            });
            h = std::borrow::Cow::Owned(p2);
            cf = f1;
            ct = t1;
            cc = r.cout;
        }
        if let Some((ref rw, ref rb, ref rbn, r_out)) = b.reduce_conv {
            let mut rc = project_channels(&h, rw, Some(rb), cf * ct, pool);
            rbn.apply_cf(&mut rc, r_out, cf * ct);
            h = std::borrow::Cow::Owned(rc);
            cc = r_out;
        }
        // Permute [c, f, t] -> [f, c, t] => [fcdims, ct]
        let fcd = cc * cf;
        let mut x2 = vec![0.0f32; fcd * ct];
        for c in 0..cc {
            for f in 0..cf {
                let src = &h[(c * cf + f) * ct..(c * cf + f + 1) * ct];
                let dst = &mut x2[(f * cc + c) * ct..(f * cc + c + 1) * ct];
                dst.copy_from_slice(src);
            }
        }
        // reduce_project: Conv1d(fcd, hidden, 1) + ChannelsFirstLayerNorm
        let hd = b.hidden;
        let mut rp = project_channels(&x2, &b.red_proj_w, Some(&b.red_proj_b), ct, pool);
        for t in 0..ct {
            let mut mean = 0.0f32;
            for c in 0..hd {
                mean += rp[c * ct + t];
            }
            mean /= hd as f32;
            let mut var = 0.0f32;
            for c in 0..hd {
                let d = rp[c * ct + t] - mean;
                var += d * d;
            }
            let inv = 1.0 / (var / hd as f32 + 1e-6).sqrt();
            for c in 0..hd {
                rp[c * ct + t] = (rp[c * ct + t] - mean) * inv * b.red_ln_w[c] + b.red_ln_b[c];
            }
        }
        // pos_conv
        let pk = b.pos_kernel;
        let ppad = pk / 2;
        let mut pdw = vec![0.0f32; hd * ct];
        for c in 0..hd {
            let kb = &b.pos_dw_w[c * pk..(c + 1) * pk];
            let bias = b.pos_dw_b[c];
            for t in 0..ct {
                let mut acc = bias;
                for k in 0..pk {
                    let ti = t as isize + k as isize - ppad as isize;
                    if ti >= 0 && (ti as usize) < ct {
                        acc += rp[c * ct + ti as usize] * kb[k];
                    }
                }
                pdw[c * ct + t] = acc;
            }
        }
        b.pos_bn.apply_cf(&mut pdw, hd, ct);
        gelu_erf_f32_simd(&mut pdw);
        let pos = project_channels(&pdw, &b.pos_pw_w, Some(&b.pos_pw_b), ct, pool);
        for (v, &p) in rp.iter_mut().zip(&pos) { *v += p; }
        // Transformer (post-norm, 4 heads, TokenSMoE with _new_gelu tanh)
        let mut tok = vec![0.0f32; ct * hd];
        for t in 0..ct {
            for c in 0..hd {
                tok[t * hd + c] = rp[c * ct + t];
            }
        }
        let lin_b = |inp: &[f32], w: &[f32], bs: &[f32], out_d: usize, in_d: usize| -> Vec<f32> {
            let mut o = vec![0.0f32; ct * out_d];
            gemm_f32_f32_par(inp, w, &mut o, ct, in_d, out_d, false, true, 1.0, Some(pool));
            for row in o.chunks_exact_mut(out_d) {
                for (y, &bias) in row.iter_mut().zip(bs) { *y += bias; }
            }
            o
        };
        let q = lin_b(&tok, &b.q_w, &b.q_b, hd, hd);
        let k = lin_b(&tok, &b.k_w, &b.k_b, hd, hd);
        let v = lin_b(&tok, &b.v_w, &b.v_b, hd, hd);
        let n_heads = 4usize;
        let hdim = hd / n_heads;
        let scale = 1.0 / (hdim as f32).sqrt();
        let mut ctx = vec![0.0f32; ct * hd];
        pool.for_chunks_mut(&mut ctx, 4 * hd, |start, part| {
            let mut scores = vec![0.0f32; ct];
            for (i, row) in part.chunks_exact_mut(hd).enumerate() {
                let t = start / hd + i;
                for (hh, dst) in row.chunks_exact_mut(hdim).enumerate() {
                    let offset = hh * hdim;
                    let base = t * hd + offset;
                    let qh = &q[base..base + hdim];
                    for (s, key) in scores.iter_mut().zip(k.chunks_exact(hd)) {
                        *s = dot_f32_simd(qh, &key[offset..offset + hdim]) * scale;
                    }
                    softmax_f32_simd(&mut scores);
                    for (&p, value) in scores.iter().zip(v.chunks_exact(hd)) {
                        for (out, &x) in dst.iter_mut().zip(&value[offset..offset + hdim]) {
                            *out += p * x;
                        }
                    }
                }
            }
        });
        let ao = lin_b(&ctx, &b.o_w, &b.o_b, hd, hd);
        let mut x1 = vec![0.0f32; ct * hd];
        for t in 0..ct {
            let mut sum = vec![0.0f32; hd];
            for i in 0..hd {
                sum[i] = tok[t * hd + i] + ao[t * hd + i];
            }
            layer_norm_f32_simd(&sum, Some(&b.ln1_w), Some(&b.ln1_b), 1e-6, &mut x1[t * hd..(t + 1) * hd]);
        }
        // TokenSMoE
        let ne = b.num_experts;
        let mut moe_mid = vec![0.0f32; ct * hd];
        let mut gate_s = vec![0.0f32; ne];
        let mut exp_all = vec![0.0f32; ne * hd];
        for t in 0..ct {
            let row = &x1[t * hd..(t + 1) * hd];
            for e in 0..ne {
                gate_s[e] = dot_f32_simd(row, &b.moe_gate_w[e * hd..(e + 1) * hd]);
            }
            softmax_f32_simd(&mut gate_s);
            for r in 0..ne * hd {
                exp_all[r] = dot_f32_simd(row, &b.moe_exp_w[r * hd..(r + 1) * hd]);
            }
            gelu_tanh_f32_simd(&mut exp_all);
            let dst = &mut moe_mid[t * hd..(t + 1) * hd];
            dst.fill(0.0);
            for e in 0..ne {
                let wt = gate_s[e];
                for i in 0..hd {
                    dst[i] += wt * exp_all[e * hd + i];
                }
            }
            gelu_tanh_f32_simd(dst);
        }
        let ffn_o = lin_b(&moe_mid, &b.ffn_out_w, &b.ffn_out_b, hd, hd);
        let mut x_out = vec![0.0f32; ct * hd];
        for t in 0..ct {
            let mut sum = vec![0.0f32; hd];
            for i in 0..hd {
                sum[i] = x1[t * hd + i] + ffn_o[t * hd + i];
            }
            layer_norm_f32_simd(&sum, Some(&b.ln2_w), Some(&b.ln2_b), 1e-6, &mut x_out[t * hd..(t + 1) * hd]);
        }
        // expansion_project + x2
        let mut ep = vec![0.0f32; fcd * ct];
        gemm_f32_f32_par(&b.exp_proj_w, &x_out, &mut ep, fcd, hd, ct, false, true, 1.0, Some(pool));
        pool.for_chunks_mut(&mut ep, ct * 32, |start, part| {
            for (i, row) in part.chunks_exact_mut(ct).enumerate() {
                let c = start / ct + i;
                let bias = b.exp_proj_b[c];
                for (v, &skip) in row.iter_mut().zip(&x2[c * ct..]) {
                    *v = *v + bias + skip;
                }
            }
        });

        // Interleave time samples without altering residual addition order.
        let out_c = b.cout;
        let out_f = f_in / b.scale_f;
        debug_assert_eq!(out_c * out_f, fcd);
        let mut out = vec![0.0f32; out_c * out_f * t_in];
        pool.for_chunks_mut(&mut out, t_in * 32, |start, part| {
            for (i, row) in part.chunks_exact_mut(t_in).enumerate() {
                let dst = start / t_in + i;
                let src = dst % out_f * out_c + dst / out_f;
                let skip = (src % b.cin * f_in + src / b.cin) * t_in;
                let current = &ep[src * ct..(src + 1) * ct];
                let original = &x[skip..skip + t_in];
                if b.scale_t == 1 && ct == t_in {
                    for ((v, &a), &s) in row.iter_mut().zip(current).zip(original) { *v = a + s; }
                } else {
                    for (t, (v, &s)) in row.iter_mut().zip(original).enumerate() {
                        *v = current[(t / b.scale_t).min(ct - 1)] + s;
                    }
                }
            }
        });
        (out, out_f, t_in)
    }

    fn embed(
        &self,
        wav: &[f32],
        sample_rate: u32,
        trim_cfg: ReferenceSilenceTrimConfig,
        cancel: &AtomicBool,
        pool: &ECoreThreadPool,
    ) -> Result<Vec<f32>> {
        ensure!(sample_rate > 0, "speaker audio sample_rate must be > 0");
        ensure!(self.sample_rate > 0, "speaker encoder sample_rate must be > 0");
        if let Some((i, v)) = wav.iter().copied().enumerate().find(|(_, s)| !s.is_finite()) {
            bail!("non-finite speaker audio sample {v} at index {i}");
        }
        let trimmed = if trim_cfg.enabled {
            Some(trim_leading_silence(wav, sample_rate, trim_cfg))
        } else {
            None
        };
        let src_wav = trimmed.as_ref().map_or(wav, |t| t.samples.as_slice());
        let mut w16 = sinc_resample_to_16k(src_wav, sample_rate, self.sample_rate)?;
        let max_len = (self.max_seconds * self.sample_rate as f32) as usize;
        if w16.len() > max_len {
            w16.truncate(max_len);
        }
        for v in &mut w16 {
            *v *= self.waveform_scale;
        }
        check_cancel(cancel)?;
        let (feats, n_frames) = kaldi_fbank_80(&w16, self.sample_rate as f32)?;
        // head: Conv2d(1, 32, 3, pad=1) + BN
        let input = FeatureMap { channels: 1, freq: self.feat_dim, time: n_frames, pool };
        let (mut h, mut cf, ct) = input.spatial(&feats, &self.head_w, 1, (1, 1));
        for c in 0..self.in_channels {
            let bias = self.head_b[c];
            let s = &mut h[c * cf * ct..(c + 1) * cf * ct];
            for v in s {
                *v += bias;
            }
        }
        self.head_bn.apply_cf(&mut h, self.in_channels, cf * ct);

        let dim = self.in_channels * self.feat_dim;
        let mut pooled_dense = vec![0.0f32; dim * ct];
        for (si, st_blocks) in self.stages.iter().enumerate() {
            for blk in st_blocks {
                check_cancel(cancel)?;
                let (nh, nf, _nt) = Self::run_mect_block(blk, &h, cf, ct, pool);
                h = nh;
                cf = nf;
            }
            let cc = st_blocks.last().unwrap().cout;
            let dw = &self.dense_weights[si * dim..(si + 1) * dim];
            for c in 0..cc {
                for f in 0..cf {
                    let di = f * cc + c;
                    let wt = dw[di];
                    for t in 0..ct {
                        pooled_dense[di * ct + t] += wt * h[(c * cf + f) * ct + t];
                    }
                }
            }
        }
        // ASTP pooling
        let bn_d = self.astp_bottleneck;
        let mut a1 = project_channels(&pooled_dense, &self.astp_w1, Some(&self.astp_b1), ct, pool);
        debug_assert_eq!(a1.len(), bn_d * ct);
        pool.for_chunks_mut(&mut a1, 4096, |_, part| part.iter_mut().for_each(|v| *v = v.tanh()));
        let mut alpha = project_channels(&a1, &self.astp_w2, Some(&self.astp_b2), ct, pool);
        pool.for_chunks_mut(&mut alpha, 16 * ct, |_, part| {
            for row in part.chunks_exact_mut(ct) { softmax_f32_simd(row); }
        });
        let mut stats = vec![0.0f32; 2 * dim];
        for d_i in 0..dim {
            let ar = &alpha[d_i * ct..(d_i + 1) * ct];
            let xr = &pooled_dense[d_i * ct..(d_i + 1) * ct];
            let mut mean = 0.0f32;
            let mut sq = 0.0f32;
            for t in 0..ct {
                mean += ar[t] * xr[t];
                sq += ar[t] * xr[t] * xr[t];
            }
            stats[d_i] = mean;
            stats[dim + d_i] = (sq - mean * mean).max(1e-7).sqrt();
        }
        self.bn.apply_cf(&mut stats, 2 * dim, 1);
        let mut emb = vec![0.0f32; self.embed_dim];
        for o in 0..self.embed_dim {
            emb[o] = dot_f32_simd(&stats, &self.linear_w[o * 2 * dim..(o + 1) * 2 * dim]);
        }
        Ok(emb)
    }
}

// -- Unified elastic runtime (`Zonos3Runtime`) -------------------------------

// A snapshot belongs to one immutable loaded engine. No text, generated
// history, sampler or mutable codec state is shared between requests.
struct PrefixSnapshot {
    revision: Arc<()>,
    codes: Option<(Vec<i32>, usize)>,
    embedding: Option<Vec<f32>>,
    conditions: Vec<usize>,
    controls: Vec<(String, f32)>,
    control_spans: Vec<Zonos3ControlSpan>,
    control_span_rate: Option<f32>,
    control_span_follow_reading: bool,
    control_span_lead: f32,
    control_span_lag: f32,
    extra: Vec<(usize, Vec<f32>)>,
    language: String,
    whisper: f32,
    hold: f32,
    speaker_cfg_scale: f32,
    controls_cfg_scale: f32,
    laci: Zonos3LaciOptions,
    decode_context: bool,
    decode_context_frames: Option<usize>,
    short_text: Zonos3ShortTextMode,
    start_immediately: bool,
    rows: Vec<i32>,
    cache: LmCache,
}

impl PrefixSnapshot {
    fn matches(
        &self,
        req: &Zonos3SynthRequest,
        codes: &Option<(Vec<i32>, usize)>,
        embedding: &Option<Vec<f32>>,
        conditions: &[usize],
    ) -> bool {
        req.voice_revision.as_ref().is_some_and(|id| Arc::ptr_eq(id, &self.revision))
            && self.speaker_cfg_scale == req.speaker_cfg_scale
            && self.controls_cfg_scale == req.controls_cfg_scale
            && self.language == req.language
            && self.whisper == req.whisper_ja_dose
            && self.hold == req.steer_hold
            && self.conditions == conditions
            && self.controls == req.controls
            && self.control_spans == req.control_spans
            && self.control_span_rate == req.control_span_rate
            && self.control_span_follow_reading == req.control_span_follow_reading
            && self.control_span_lead == req.control_span_lead
            && self.control_span_lag == req.control_span_lag
            && self.extra == req.extra_steering
            && self.laci == req.laci
            && self.decode_context == req.decode_context
            && self.decode_context_frames == req.decode_context_frames
            && self.short_text == req.short_text
            && self.start_immediately == req.start_immediately
            && &self.codes == codes
            && &self.embedding == embedding
    }
}

// The codec sees only the exact delayed reference tail. Its state does
// not depend on text, the LM prefix, steering, CFG, or language. Each
// synthesis resumes from a private copy of the immutable reference state.
struct ReferenceContext {
    codes: Vec<i32>,
    state: CodecStreamState,
}

/// Trailing acoustic codec frames retained from the previous clause of the same turn
/// (`bridge_session_id`) for seamless cross-clause `decode_context` latent bridging.
/// Dry audio overlap-add crossfading is owned downstream by `ContinuousStreamStitcher` so
/// no already-emitted PCM samples are ever replayed.
#[derive(Clone)]
struct ClauseBridgeTail {
    session_id: u64,
    revision: Option<Arc<()>>,
    voice_fingerprint: u64,
    codes: Vec<i32>,
    frames: usize,
}

/// Computes a deterministic 64-bit speaker/voice identity fingerprint so cross-clause codec
/// bridging can never bleed across distinct voices even when `voice_revision` is `None`.
pub fn voice_identity_fingerprint(voice: &Zonos3VoiceAssets) -> u64 {
    let mut has_identity = false;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    if let Some(ref mode) = voice.speaker_mode {
        mix(&mut h, b"mode:");
        mix(&mut h, mode.as_bytes());
    }
    if let Some(ref name) = voice.voice_name {
        if !name.is_empty() {
            has_identity = true;
            mix(&mut h, b"name:");
            mix(&mut h, name.as_bytes());
        }
    }
    if let Some((ref codes, frames)) = voice.reference_codes {
        if frames > 0 && !codes.is_empty() {
            has_identity = true;
            mix(&mut h, b"ref:");
            mix(&mut h, &(frames as u64).to_le_bytes());
            for &c in codes.iter().take(256) {
                mix(&mut h, &c.to_le_bytes());
            }
            if codes.len() > 256 {
                for &c in &codes[codes.len() - 64..] {
                    mix(&mut h, &c.to_le_bytes());
                }
            }
        }
    }
    if let Some(ref emb) = voice.speaker_embedding {
        if !emb.is_empty() {
            has_identity = true;
            mix(&mut h, b"emb:");
            mix(&mut h, &(emb.len() as u64).to_le_bytes());
            for &v in emb {
                mix(&mut h, &v.to_bits().to_le_bytes());
            }
        }
    }
    if has_identity {
        h.max(1)
    } else {
        0
    }
}

/// Typed input for extracting trailing undelayed codec frames for cross-clause bridging (<= 5 params).
pub struct BridgeTailExtract<'a> {
    pub delay_buf: &'a [i32],
    pub delay_rows: usize,
    pub start_row: usize,
    pub end_row: usize,
    pub n_codebooks: usize,
    pub pad_id: i32,
    pub codebook_size: usize,
    pub silence_frame: &'a [i32],
    pub target_frames: usize,
}

/// Extracts the last `12..=20` clean undelayed codec frames from a completed clause for
/// passing into the next clause's `decode_context`.
pub fn extract_bridge_tail_codes(input: &BridgeTailExtract<'_>) -> Option<(Vec<i32>, usize)> {
    let n = input.n_codebooks;
    if n == 0 || input.end_row <= input.start_row || input.silence_frame.len() < n {
        return None;
    }
    let want = input
        .target_frames
        .clamp(ZONOS3_BRIDGE_MIN_FRAMES, ZONOS3_BRIDGE_MAX_FRAMES);
    let available = input.end_row.saturating_sub(input.start_row);
    let take_start = input.end_row.saturating_sub(want).max(input.start_row);
    let (mut codes, frames) = undelay(
        input.delay_buf,
        input.delay_rows,
        take_start,
        input.end_row,
        n,
        input.pad_id,
    );
    if frames == 0 || available == 0 {
        return None;
    }
    for f in 0..frames {
        for j in 0..n {
            let v = codes[f * n + j];
            if v < 0 || v >= input.codebook_size as i32 {
                codes[f * n + j] = input.silence_frame[j];
            }
        }
    }
    Some((codes, frames))
}

fn bridge_entry_matches(entry: &ClauseBridgeTail, req: &Zonos3SynthRequest) -> bool {
    let Some(sid) = req.bridge_session_id else {
        return false;
    };
    if entry.session_id != sid || entry.frames == 0 {
        return false;
    }
    let cur_fp = voice_identity_fingerprint(&req.voice);
    if entry.voice_fingerprint == 0 || entry.voice_fingerprint != cur_fp {
        return false;
    }
    match (&entry.revision, &req.voice_revision) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    }
}

struct LoadedEngine {
    prefix: Mutex<Option<Arc<PrefixSnapshot>>>,
    context: Mutex<Option<Arc<ReferenceContext>>>,
    bridge_tail: Mutex<Option<ClauseBridgeTail>>,
    _model_mmap: Arc<SafetensorsMmap>,
    _codec_override_mmap: Option<Arc<SafetensorsMmap>>,
    lm: Zonos3Lm,
    codec: Zonos3Codec,
    codec_variant: String,
    speaker: Zonos3SpeakerEncoder,
    tokenizer: Zonos3Tokenizer,
    voices_info: HashMap<String, Zonos3VoiceInfo>,
    voices_codes: HashMap<String, (Vec<i32>, usize)>,
    voices_embeddings: HashMap<String, Vec<f32>>,
    steering: SteeringBank,
    silence_frame: Vec<i32>,
    silence_prefill_frames: usize,
    decode_context_frames: usize,
    default_temp: f32,
    default_topk: usize,
    default_top_p: f32,
    default_min_p: f32,
    default_rep_pen: f32,
    default_rep_win: usize,
    default_rep_cbs: usize,
    headroom_db: f32,
    output_limit_dbfs: f32,
}

impl LoadedEngine {
    fn reference_context(
        &self, codes: &[i32], pool: &ECoreThreadPool, cancel: &AtomicBool,
    ) -> Result<Arc<ReferenceContext>> {
        check_cancel(cancel)?;
        if let Some(hit) = self.context.lock().as_ref().filter(|ctx| ctx.codes == codes) {
            return Ok(Arc::clone(hit));
        }

        // Never hold the slot lock during inference. A character switch
        // or concurrent speaker can only evict an entry, never reuse it
        // without comparing every code in the active engine.
        let frames = codes.len() / self.lm.cfg.n_codebooks;
        let mut state = CodecStreamState::new(&self.codec);
        self.codec.decode_stream_chunk(codes, frames, false, &mut state, Some(pool), cancel)?;
        check_cancel(cancel)?;
        let ctx = Arc::new(ReferenceContext { codes: codes.to_vec(), state });
        *self.context.lock() = Some(Arc::clone(&ctx));
        Ok(ctx)
    }

    /// Primes a transient codec left-context from cross-clause bridged frames without evicting
    /// the static reference `self.context` cache used at clause 0 of each turn.
    fn transient_bridge_context(
        &self,
        codes: &[i32],
        pool: &ECoreThreadPool,
        cancel: &AtomicBool,
    ) -> Result<Arc<ReferenceContext>> {
        check_cancel(cancel)?;
        let frames = codes.len() / self.lm.cfg.n_codebooks;
        let mut state = CodecStreamState::new(&self.codec);
        self.codec
            .decode_stream_chunk(codes, frames, false, &mut state, Some(pool), cancel)?;
        check_cancel(cancel)?;
        Ok(Arc::new(ReferenceContext {
            codes: codes.to_vec(),
            state,
        }))
    }

    fn resolve_session_bridge(&self, req: &Zonos3SynthRequest) -> Option<(Vec<i32>, usize)> {
        let guard = self.bridge_tail.lock();
        let entry = guard.as_ref()?;
        if !bridge_entry_matches(entry, req) {
            return None;
        }
        Some((entry.codes.clone(), entry.frames))
    }
}

#[inline]
fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Acquire), "zonos3 cancelled");
    Ok(())
}

// Waiting callers share an attempt, including its error. A later call can
// retry after files are repaired. Cancellation belongs only to the requester.
struct SingleFlight<T> {
    value: OnceLock<T>,
    attempt: Mutex<std::sync::Weak<Mutex<Option<String>>>>,
}

impl<T> SingleFlight<T> {
    fn new() -> Self {
        Self { value: OnceLock::new(), attempt: Mutex::default() }
    }

    fn get(&self) -> Option<&T> {
        self.value.get()
    }

    fn initialize(&self, cancel: &AtomicBool, load: impl FnOnce() -> Result<T>) -> Result<()> {
        check_cancel(cancel)?;
        if self.get().is_some() { return Ok(()); }
        let attempt = {
            let mut current = self.attempt.lock();
            current.upgrade().unwrap_or_else(|| {
                let next = Arc::new(Mutex::new(None));
                *current = Arc::downgrade(&next);
                next
            })
        };
        let mut failure = loop {
            if let Some(guard) = attempt.try_lock_for(std::time::Duration::from_millis(5)) {
                break guard;
            }
            check_cancel(cancel)?;
        };
        check_cancel(cancel)?;
        if self.get().is_some() { return Ok(()); }
        if let Some(error) = failure.as_ref() { bail!("{error}"); }
        match load() {
            Ok(value) => {
                ensure!(self.value.set(value).is_ok(), "duplicate engine publication");
                Ok(())
            }
            Err(err) => {
                if !cancel.load(Ordering::Acquire) {
                    *failure = Some(format!("{err:#}"));
                }
                Err(err)
            }
        }
    }
}

pub struct Zonos3Runtime {
    config: Mutex<Zonos3Config>,
    pool: Arc<ECoreThreadPool>,
    loaded: SingleFlight<Arc<LoadedEngine>>,
    discovered: OnceLock<PathBuf>,
    stats: Mutex<Zonos3Stats>,
}

impl Zonos3Runtime {
    pub fn new(config: Zonos3Config) -> Self {
        let initial_game = config.game_mode;
        let threads = config.cpu_threads.filter(|&n| n > 0);
        Self {
            config: Mutex::new(config),
            pool: match threads {
                Some(n) => Arc::new(ECoreThreadPool::new(Some(n))),
                None => Arc::clone(ECoreThreadPool::global()),
            },
            loaded: SingleFlight::new(),
            discovered: OnceLock::new(),
            stats: Mutex::new(Zonos3Stats {
                game_mode: initial_game,
                ..Zonos3Stats::default()
            }),
        }
    }

    pub fn is_available(&self) -> bool {
        self.model_dir().is_some()
    }

    pub fn is_loaded(&self) -> bool {
        self.loaded.get().is_some()
    }

    pub fn set_game_mode(&self, enabled: bool) {
        let mut cfg = self.config.lock();
        cfg.game_mode = enabled;
        let backend = self.resolve_backend_label(&cfg).to_string();
        let mut st = self.stats.lock();
        st.game_mode = enabled;
        st.active_backend = backend;
        st.vram_bytes_used = 0;
    }

    pub fn is_game_mode(&self) -> bool {
        self.config.lock().game_mode
    }

    fn resolve_backend_label(&self, cfg: &Zonos3Config) -> &'static str {
        let _ = cfg;
        // Honest label: this engine runs purely on CPU (0 VRAM used); no CUDA path is compiled.
        if has_avx2_fma() {
            "cpu_avx2_0vram"
        } else {
            "cpu_scalar_0vram"
        }
    }

    pub fn stats(&self) -> Zonos3Stats {
        let cfg = self.config.lock().clone();
        let mut s = self.stats.lock().clone();
        s.game_mode = cfg.game_mode;
        s.active_backend = self.resolve_backend_label(&cfg).to_string();
        s.vram_bytes_used = 0;
        s
    }

    fn get_loaded_arc(&self) -> Result<Arc<LoadedEngine>> {
        self.ensure_loaded()?;
        self.loaded.get().cloned().context("zonos3 engine not loaded")
    }

    pub fn voices(&self) -> Result<HashMap<String, Zonos3VoiceInfo>> {
        let eng = self.get_loaded_arc()?;
        Ok(eng.voices_info.clone())
    }

    pub fn default_reference_voice(&self, japanese: bool) -> Result<Option<String>> {
        let eng = self.get_loaded_arc()?;
        Ok(eng.voices_codes.keys()
            .min_by_key(|name| (!(japanese && name.eq_ignore_ascii_case("Sakura")), *name))
            .cloned())
    }

    pub fn ensure_loaded(&self) -> Result<()> {
        self.ensure_loaded_cancellable(&AtomicBool::new(false))
    }

    pub fn ensure_loaded_cancellable(&self, cancel: &AtomicBool) -> Result<()> {
        self.loaded.initialize(cancel, || self.load_engine(cancel))
    }

    fn load_engine(&self, cancel: &AtomicBool) -> Result<Arc<LoadedEngine>> {
        let mut cfg = self.config.lock().clone();
        let model_dir = self.model_dir().context("zonos3-mini-hf model directory not found")?;
        let t0 = Instant::now();
        let cfg_val: Value = serde_json::from_str(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
        let st = Arc::new(SafetensorsMmap::open(&model_dir.join("model.safetensors"))?);
        st.populate(cancel)?;
        check_cancel(cancel)?;
        let extra_rows_path = cfg.text_extra_rows_path.clone().or_else(|| {
            [
                model_dir.join("pause_tokens_s5000.safetensors"),
                model_dir.join("text_extra_rows.safetensors"),
            ]
            .into_iter()
            .find(|p| p.is_file())
        });
        let lm = Zonos3Lm::load(&st, &cfg_val["lm"], extra_rows_path.as_deref())?;
        check_cancel(cancel)?;
        let codec_override_path = cfg.codec_override_path.clone().or_else(|| {
            [
                model_dir.join("codec_full_mr.safetensors"),
                model_dir.join("full_mr").join("codec.safetensors"),
            ]
            .into_iter()
            .find(|p| p.is_file())
        });
        let codec_override_cfg_path = cfg.codec_override_config_path.clone().or_else(|| {
            codec_override_path.as_ref().and_then(|p| {
                let sibling = p.with_extension("json");
                if sibling.is_file() {
                    Some(sibling)
                } else {
                    p.parent().map(|d| d.join("config.json")).filter(|c| c.is_file())
                }
            })
        });
        let (codec, codec_override_mmap, codec_variant) = Zonos3Codec::load_with_override(
            &st,
            &cfg_val["codec"],
            codec_override_path.as_deref(),
            codec_override_cfg_path.as_deref(),
        )?;
        check_cancel(cancel)?;
        if let Some(override_map) = &codec_override_mmap { override_map.populate(cancel)?; }
        let speaker = Zonos3SpeakerEncoder::load(&st, &cfg_val["speaker_encoder"])?;
        check_cancel(cancel)?;
        let tokenizer = Zonos3Tokenizer::from_file(&model_dir.join("tokenizer.json"))?;

        let mut voices_info = HashMap::new();
        let mut voices_codes = HashMap::new();
        let mut voices_embeddings = HashMap::new();
        let vjson_path = model_dir.join("voices.json");
        let vst_path = model_dir.join("voices.safetensors");
        if vjson_path.is_file() && vst_path.is_file() {
            let vjson: Value = serde_json::from_str(&std::fs::read_to_string(&vjson_path)?)?;
            let vst = SafetensorsMmap::open(&vst_path)?;
            if let Some(obj) = vjson.as_object() {
                for (name, info) in obj {
                    voices_info.insert(
                        name.clone(),
                        Zonos3VoiceInfo {
                            language: info["language"].as_str().unwrap_or("").to_string(),
                            style: info["style"].as_str().unwrap_or("").to_string(),
                            gender: info["gender"].as_str().unwrap_or("").to_string(),
                        },
                    );
                    let codes_key = format!("{name}.codes");
                    if vst.meta(&codes_key).is_ok() {
                        let (shape, codes) = vst.i32_vec(&codes_key)?;
                        ensure!(
                            shape.len() == 2 && shape[1] == lm.cfg.n_codebooks,
                            "voice {name:?} codes shape {:?} != [frames, {}]",
                            shape,
                            lm.cfg.n_codebooks
                        );
                        voices_codes.insert(name.clone(), (codes, shape[0]));
                    }
                    let emb_key = format!("{name}.embedding");
                    if vst.meta(&emb_key).is_ok() {
                        let (meta, emb) = vst.f32_cow(&emb_key)?;
                        ensure!(
                            meta.shape.len() == 1 && meta.shape[0] == lm.cfg.speaker_embedding_dim,
                            "voice {name:?} embedding shape {:?} != [{}]",
                            meta.shape,
                            lm.cfg.speaker_embedding_dim
                        );
                        voices_embeddings.insert(name.clone(), emb.to_vec());
                    }
                }
            }
        }
        check_cancel(cancel)?;
        if cfg.studio_bundle_path.is_none() {
            cfg.studio_bundle_path = discover_zonos3_studio_bundle(&model_dir);
        }
        let steering = SteeringBank::load(&cfg, lm.cfg.dim, lm.cfg.n_layers, lm.cfg.speaker_embedding_dim)?;
        let g = &cfg_val["generation"];
        let silence_frame: Vec<i32> = g["silence_frame"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_i64().map(|v| v as i32)).collect())
            .unwrap_or_else(|| vec![0; lm.cfg.n_codebooks]);
        ensure!(silence_frame.len() == lm.cfg.n_codebooks
            && silence_frame.iter().all(|&id| id >= 0 && (id as usize) < lm.cfg.codebook_size),
            "invalid silence frame");
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let voices_count = voices_info.len();
        let steering_controls_count = steering.controls.len() + steering.speaker_controls.len();
        let has_whisper_ja = steering.whisper_ja.is_some();
        let has_text_extra_rows = lm.text_extra_spec.is_some();
        let decode_context_frames = g["decode_context_frames"].as_u64().unwrap_or(30) as usize;

        let engine = Arc::new(LoadedEngine {
            prefix: Mutex::new(None),
            context: Mutex::new(None),
            bridge_tail: Mutex::new(None),
            _model_mmap: st,
            _codec_override_mmap: codec_override_mmap,
            lm,
            codec,
            codec_variant: codec_variant.clone(),
            speaker,
            tokenizer,
            voices_info,
            voices_codes,
            voices_embeddings,
            steering,
            silence_frame,
            silence_prefill_frames: g["silence_prefill_frames"].as_u64().unwrap_or(3) as usize,
            decode_context_frames,
            default_temp: g["temperature"].as_f64().unwrap_or(0.75) as f32,
            default_topk: g["topk"].as_u64().unwrap_or(80) as usize,
            default_top_p: g["top_p"].as_f64().unwrap_or(0.69) as f32,
            default_min_p: g["min_p"].as_f64().unwrap_or(0.0) as f32,
            default_rep_pen: g["repetition_penalty"].as_f64().unwrap_or(2.4) as f32,
            default_rep_win: g["repetition_window"].as_u64().unwrap_or(96) as usize,
            default_rep_cbs: g["repetition_codebooks"].as_u64().unwrap_or(6) as usize,
            headroom_db: g["headroom_db"].as_f64().unwrap_or(3.0) as f32,
            output_limit_dbfs: g["output_limit_dbfs"].as_f64().unwrap_or(-1.0) as f32,
        });
        let mut s = self.stats.lock();
        s.load_ms = load_ms;
        s.voices_count = voices_count;
        s.steering_controls_count = steering_controls_count;
        s.has_whisper_ja = has_whisper_ja;
        s.has_text_extra_rows = has_text_extra_rows;
        s.codec_variant = codec_variant;
        s.active_backend = self.resolve_backend_label(&cfg).to_string();
        s.vram_bytes_used = 0;
        Ok(engine)
    }

    /// Resolve the active speaker reference leading-silence trim config, honoring any per-call override.
    pub fn reference_trim_config(&self, override_enabled: Option<bool>) -> ReferenceSilenceTrimConfig {
        let cfg = self.config.lock();
        let mut trim = cfg.reference_trim_config;
        trim.enabled = override_enabled.unwrap_or(cfg.trim_reference_silence && trim.enabled);
        trim
    }

    /// Extract a 192-dim unnormalized speaker embedding directly in-process via MECT-B2
    /// (applying deterministic leading-silence trimming when configured).
    pub fn embed_speaker(&self, wav_mono: &[f32], sample_rate: u32) -> Result<Vec<f32>> {
        self.embed_speaker_cancellable(wav_mono, sample_rate, &AtomicBool::new(false))
    }

    pub fn embed_speaker_cancellable(&self, wav_mono: &[f32], sample_rate: u32, cancel: &AtomicBool) -> Result<Vec<f32>> {
        self.ensure_loaded_cancellable(cancel)?;
        let trim_cfg = self.reference_trim_config(None);
        self.get_loaded_arc()?
            .speaker
            .embed(wav_mono, sample_rate, trim_cfg, cancel, &self.pool)
    }

    /// Extract a 192-dim unnormalized speaker embedding directly without leading-silence trimming
    /// (opt-out path for exact raw-waveform parity tests or callers that already trimmed).
    pub fn embed_speaker_raw_cancellable(
        &self,
        wav_mono: &[f32],
        sample_rate: u32,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>> {
        self.ensure_loaded_cancellable(cancel)?;
        self.get_loaded_arc()?.speaker.embed(
            wav_mono,
            sample_rate,
            ReferenceSilenceTrimConfig::disabled(),
            cancel,
            &self.pool,
        )
    }

    /// Clear any cached cross-clause acoustic bridge tail (e.g. on barge-in or turn reset).
    pub fn clear_bridge_tail(&self) {
        if let Some(eng) = self.loaded.get() {
            *eng.bridge_tail.lock() = None;
        }
    }

    /// Inspect the currently cached cross-clause bridge tail `(session_id, frames)` if loaded.
    pub fn active_bridge_tail_info(&self) -> Option<(u64, usize)> {
        let eng = self.loaded.get()?;
        let g = eng.bridge_tail.lock();
        g.as_ref().map(|b| (b.session_id, b.frames))
    }

    pub fn model_dir(&self) -> Option<PathBuf> {
        if let Some(path) = self.discovered.get() {
            return Some(path.clone());
        }
        let start = Instant::now();
        let cfg = self.config.lock();
        let dir = discover_zonos3_model_dir(cfg.model_dir.as_deref());
        self.stats.lock().discovery_ms = start.elapsed().as_secs_f64() * 1000.0;
        dir.map(|path| self.discovered.get_or_init(|| path).clone())
    }

    fn resolve_condition_ids(eng: &LoadedEngine, req: &Zonos3SynthRequest) -> Vec<usize> {
        let names = &eng.lm.cfg.condition_names;
        let counts = &eng.lm.cfg.condition_bucket_counts;
        let mut out = Vec::with_capacity(names.len());
        for (i, name) in names.iter().enumerate() {
            let n = counts[i];
            if let Some(Some(b)) = req.condition_buckets.as_ref().and_then(|arr| arr.get(i)) {
                out.push((*b).min(n));
            } else if let Some(Some(val)) = req.condition_values.as_ref().and_then(|arr| arr.get(i)) {
                if let Some(edges) = eng.lm.cfg.condition_edges.get(name) {
                    let b = edges.partition_point(|&e| e <= *val);
                    out.push(b.min(n));
                } else {
                    out.push(n);
                }
            } else {
                out.push(n);
            }
        }
        out
    }

    fn output_stage(eng: &LoadedEngine, audio: &mut [f32], headroom_db: Option<f32>, fade_out_ms: f32) {
        let hr = headroom_db.unwrap_or(eng.headroom_db);
        let gain = 10.0f32.powf(-hr / 20.0);
        let knee = 10.0f32.powf(eng.output_limit_dbfs / 20.0);
        let width = (1.0 - knee).max(1e-6);
        for v in audio.iter_mut() {
            let x = *v * gain;
            if x.abs() > knee {
                *v = x.signum() * (knee + width * ((x.abs() - knee) / width).tanh());
            } else {
                *v = x;
            }
        }
        if fade_out_ms > 0.0 && !audio.is_empty() {
            let count = ((ZONOS3_SAMPLE_RATE as f32) * fade_out_ms / 1000.0) as usize;
            let count = count.min(audio.len());
            if count > 1 {
                let start = audio.len() - count;
                for i in 0..count {
                    let w = 0.5 * (1.0 + (PI_F32 * i as f32 / (count - 1) as f32).cos());
                    audio[start + i] *= w;
                }
            }
        }
    }

    fn validate_steering(c: &LmConfig, req: &Zonos3SynthRequest) -> Result<()> {
        ensure!(req.extra_steering.iter().all(|(i, v)| {
            *i <= 2 * c.n_layers && v.len() == c.dim && v.iter().all(|f| f.is_finite())
        }), "invalid steering delta");
        ensure!(req.controls.iter().all(|(_, scale)| scale.is_finite())
            && req.whisper_ja_dose.is_finite() && req.steer_hold.is_finite(), "invalid steering scale");
        Ok(())
    }

    fn validate_reference_codes(
        codes: &[i32],
        frames: usize,
        n_codebooks: usize,
        codebook_size: usize,
        ref_max_frames: usize,
        source: &str,
    ) -> Result<(Vec<i32>, usize)> {
        ensure!(frames > 0, "{source}: reference_codes frames must be > 0");
        let expected = frames
            .checked_mul(n_codebooks)
            .with_context(|| format!("{source}: reference_codes size overflow"))?;
        ensure!(
            codes.len() == expected,
            "{source}: reference_codes len mismatch: expected {expected} ({frames} * {n_codebooks}), got {}",
            codes.len()
        );
        for (idx, &cid) in codes.iter().enumerate() {
            ensure!(
                cid >= 0 && (cid as usize) < codebook_size,
                "{source}: reference_codes[{idx}]={cid} out of range [0, {codebook_size})"
            );
        }
        let take_f = frames.min(ref_max_frames);
        Ok((codes[..take_f * n_codebooks].to_vec(), take_f))
    }

    /// Deliver the first dry PCM as soon as the configured number of
    /// undelayed codec frames is ready for streaming.
    pub fn synthesize_stream(
        &self,
        req: &Zonos3SynthRequest,
        cancel: &AtomicBool,
        mut on_dry_chunk: impl FnMut(&[f32], bool) -> Result<()>,
    ) -> Result<()> {
        if cancel.load(Ordering::Acquire) { return Ok(()); }
        let result = self.stream_inner(req, cancel, &mut on_dry_chunk);
        if cancel.load(Ordering::Acquire) { Ok(()) } else { result }
    }

    #[inline]
    fn prefix_need(emitted: usize, prefill: usize, first_chunk: usize, max_chunk: usize) -> usize {
        max_chunk.min(first_chunk.saturating_add(emitted.saturating_sub(prefill)))
    }

    #[inline]
    fn resolve_chunk_ramp(
        req_ramp: Option<&[usize]>,
        req_first: Option<usize>,
        cfg_ramp: &[usize],
    ) -> Vec<usize> {
        match (req_ramp, req_first) {
            (Some(r), _) => r.to_vec(),
            // Explicit per-request `first_chunk_frames` overrides config ramp schedule.
            (None, Some(_)) => Vec::new(),
            (None, None) => cfg_ramp.to_vec(),
        }
    }

    #[inline]
    fn chunk_need(
        chunk_idx: usize,
        emitted: usize,
        prefill: usize,
        first_chunk: usize,
        max_chunk: usize,
        ramp: &[usize],
    ) -> usize {
        if let Some(&step) = ramp.get(chunk_idx) {
            return step.clamp(1, max_chunk.max(1));
        }
        Self::prefix_need(emitted, prefill, first_chunk, max_chunk)
    }

    fn stream_inner(
        &self,
        req: &Zonos3SynthRequest,
        cancel: &AtomicBool,
        on_dry_chunk: &mut impl FnMut(&[f32], bool) -> Result<()>,
    ) -> Result<()> {
        #[derive(Clone, Copy, PartialEq)]
        enum CfgKind {
            None,
            Speaker(f32),
            Controls(f32),
        }

        let t_start = Instant::now();
        ensure!(!req.text.trim().is_empty(), "empty TTS text");
        ensure!(
            req.speaker_cfg_scale.is_finite() && req.speaker_cfg_scale >= 0.0,
            "speaker_cfg_scale must be finite and nonnegative, got {}",
            req.speaker_cfg_scale
        );
        ensure!(
            req.controls_cfg_scale.is_finite() && req.controls_cfg_scale >= 0.0,
            "controls_cfg_scale must be finite and nonnegative, got {}",
            req.controls_cfg_scale
        );
        ensure!(
            !(req.speaker_cfg_scale != 1.0 && req.controls_cfg_scale != 1.0),
            "speaker_cfg_scale and controls_cfg_scale are mutually exclusive"
        );
        // Clone Arc under short lock and drop lock BEFORE running inference & user callbacks (H05).
        self.ensure_loaded_cancellable(cancel)?;
        let eng = self.get_loaded_arc()?;
        check_cancel(cancel)?;
        let (
            first_chunk_frames,
            stream_chunk_frames,
            initial_chunk_ramp,
            cfg_stream_codebooks,
            cfg_first_only,
            trim_cfg,
        ) = {
            let cfg = self.config.lock();
            let first = req.first_chunk_frames.unwrap_or(cfg.first_chunk_frames).max(1);
            let max_c = cfg.stream_chunk_frames.max(first);
            let ramp = Self::resolve_chunk_ramp(
                req.initial_chunk_ramp.as_deref(),
                req.first_chunk_frames,
                &cfg.initial_chunk_ramp,
            );
            let mut trim = cfg.reference_trim_config;
            trim.enabled = req
                .trim_reference_silence
                .unwrap_or(cfg.trim_reference_silence && trim.enabled);
            (
                first,
                max_c,
                ramp,
                cfg.stream_codebooks,
                cfg.stream_codebooks_first_only,
                trim,
            )
        };
        let c = &eng.lm.cfg;
        let n = c.n_codebooks;
        let width = n + 1;
        let pad = c.audio_pad_id;
        let eoa = c.eoa_id;
        let text_pad = c.text_vocab;

        // Resolve voice source strictly without silent downgrade (M24).
        let mode = match req.voice.speaker_mode.as_deref() {
            None => None,
            Some("reference") => Some("reference"),
            Some("embedding") => Some("embedding"),
            Some(other) => bail!("unsupported speaker_mode {other:?} (expected 'reference' or 'embedding')"),
        };
        let mut ref_codes: Option<(Vec<i32>, usize)> = None;
        let mut spk_emb: Option<Vec<f32>> = None;
        if let Some(ref vname) = req.voice.voice_name {
            let key = eng
                .voices_info
                .keys()
                .find(|k| k.eq_ignore_ascii_case(vname.trim()))
                .cloned()
                .with_context(|| format!("unknown zonos3 voice {vname}"))?;
            let effective_mode = mode.unwrap_or("reference");
            if effective_mode == "embedding" {
                let emb = eng
                    .voices_embeddings
                    .get(&key)
                    .with_context(|| format!("voice {key:?} missing embedding asset for speaker_mode='embedding'"))?;
                ensure!(
                    emb.len() == c.speaker_embedding_dim,
                    "voice {key:?} embedding len {} != {}",
                    emb.len(),
                    c.speaker_embedding_dim
                );
                ensure!(
                    emb.iter().all(|v| v.is_finite()),
                    "voice {key:?} embedding contains non-finite values"
                );
                spk_emb = Some(emb.clone());
            } else {
                let (codes, frames) = eng
                    .voices_codes
                    .get(&key)
                    .with_context(|| format!("voice {key:?} missing reference codes asset for speaker_mode='reference'"))?;
                ref_codes = Some(Self::validate_reference_codes(
                    codes,
                    *frames,
                    n,
                    c.codebook_size,
                    c.reference_max_frames,
                    &format!("voice {key:?}"),
                )?);
            }
        } else if let Some((ref codes, frames)) = req.voice.reference_codes {
            if mode == Some("embedding") {
                bail!("speaker_mode='embedding' cannot be used with reference_codes");
            }
            ref_codes = Some(Self::validate_reference_codes(
                codes,
                frames,
                n,
                c.codebook_size,
                c.reference_max_frames,
                "request",
            )?);
        } else if let Some(ref emb) = req.voice.speaker_embedding {
            if mode == Some("reference") {
                bail!("speaker_mode='reference' cannot be used with speaker_embedding");
            }
            ensure!(
                emb.len() == c.speaker_embedding_dim,
                "speaker embedding len {} != {}",
                emb.len(),
                c.speaker_embedding_dim
            );
            ensure!(
                emb.iter().all(|v| v.is_finite()),
                "speaker embedding contains non-finite values"
            );
            spk_emb = Some(emb.clone());
        } else if let Some((ref wav, sr)) = req.voice.speaker_audio {
            if mode == Some("reference") {
                bail!("speaker_mode='reference' cannot be used with speaker_audio");
            }
            spk_emb = Some(eng.speaker.embed(wav, sr, trim_cfg, cancel, &self.pool)?);
        }

        check_cancel(cancel)?;
        Self::validate_steering(c, req)?;
        if let Some(speaker) = spk_emb.as_mut() {
            eng.steering.move_speaker(speaker, &req.controls)?;
        }

        let base_steer0 = eng.steering.resolve_frame_deltas(req, 0);
        let has_hidden_steer = !base_steer0.is_empty() || !req.control_spans.is_empty();
        let cfg_kind = if req.speaker_cfg_scale != 1.0 {
            ensure!(
                ref_codes.is_some() || spk_emb.is_some(),
                "speaker_cfg_scale != 1.0 requires a speaker prompt (reference codes or speaker embedding)"
            );
            ensure!(
                !(ref_codes.is_some() && spk_emb.is_some()),
                "speaker CFG: speaker embedding and reference prefix are mutually exclusive"
            );
            CfgKind::Speaker(req.speaker_cfg_scale)
        } else if req.controls_cfg_scale != 1.0 && has_hidden_steer {
            CfgKind::Controls(req.controls_cfg_scale)
        } else {
            CfgKind::None
        };
        let use_cfg = !matches!(cfg_kind, CfgKind::None);
        let cfg_scale = match cfg_kind {
            CfgKind::None => 1.0,
            CfgKind::Speaker(s) | CfgKind::Controls(s) => s,
        };
        let steer_twin = !matches!(cfg_kind, CfgKind::Controls(_));

        // Collapse non-space whitespace / newlines
        let normalized_text = req.text.split_whitespace().collect::<Vec<_>>().join(" ");
        let heads_for_lang = laci_heads_key(&req.language).and_then(|k| laci_heads_bank().get(k));
        // Upstream mutual exclusion: LACI is strictly disabled whenever any CFG twin is active.
        let laci_allowed = !use_cfg && heads_for_lang.is_some();

        let mut prompt_text = normalized_text.clone();
        let mut short_filler_tok: Option<usize> = None;
        if req.text_normalization
            && req.short_text == Zonos3ShortTextMode::Auto
            && laci_allowed
            && req.control_spans.is_empty()
        {
            if let Some((wrapped, filler_tok)) = ShortTextRegistry::global().maybe_wrap_prompt(
                &normalized_text,
                &req.language,
                &eng.tokenizer,
                eng.lm.text_extra_spec.as_ref(),
            ) {
                prompt_text = wrapped;
                short_filler_tok = Some(filler_tok);
            }
        }
        let start_marker_active = req.start_immediately
            && eng
                .lm
                .text_extra_spec
                .as_ref()
                .and_then(|s| s.start_id)
                .is_some();
        if start_marker_active {
            if let Some(start_ch) = char::from_u32(START_MARKER_CP) {
                if !prompt_text.starts_with(start_ch) {
                    prompt_text.insert(0, start_ch);
                }
            }
        }

        let (text_ids, tok_char_ranges) = eng
            .tokenizer
            .encode_with_bos_eos_and_offsets(&prompt_text, eng.lm.text_extra_spec.as_ref());
        let text_len = text_ids.len();
        let laci_active = laci_allowed && (req.laci.enabled || short_filler_tok.is_some());
        let resolved_spans = eng
            .steering
            .resolve_control_spans(req, &prompt_text, &tok_char_ranges)?;
        let follow_reading = req.control_span_follow_reading
            && !resolved_spans.is_empty()
            && !use_cfg
            && heads_for_lang.is_some();
        let mut span_follower = if follow_reading {
            let ranges: Vec<(usize, usize)> = resolved_spans
                .iter()
                .map(|s| s.token_range.unwrap_or((0, 0)))
                .collect();
            Some(SpanFollower::new(ranges, req.control_span_lead, req.control_span_lag))
        } else {
            None
        };

        let silence_n = req.silence_prefill_frames.unwrap_or(if start_marker_active {
            0
        } else {
            eng.silence_prefill_frames
        });
        let t_prefill = Instant::now();
        let mut scratch = FfnScratch::default();
        let mut steer0 = base_steer0;
        if !resolved_spans.is_empty() {
            SteeringBank::add_span_deltas(&mut steer0, &resolved_spans, 0, span_follower.as_mut());
        }
        let steer_ref0 = (!steer0.is_empty()).then_some(&steer0);
        let VoiceStart {
            mut rows, lead_rows, spk_row, cond_rows, ctx_frames, ctx_codes_tail,
            primed_codec, mut cache, prefix_hit,
        } = self.start_voice(
            &eng, VoiceInput { req, ref_codes, spk_emb: &spk_emb, steer_ref0 },
            &mut scratch, cancel,
        )?;
        let text_start = rows.len() / width;
        for tid in text_ids {
            for _ in 0..n {
                rows.push(pad);
            }
            rows.push(tid as i32);
        }
        let mut silence_rows_only = Vec::new();
        if silence_n > 0 {
            let mut sil_rep = Vec::with_capacity(silence_n * n);
            for _ in 0..silence_n {
                sil_rep.extend_from_slice(&eng.silence_frame);
            }
            let sheared = shear_rows(&sil_rep, silence_n, n, pad, silence_n);
            for r in 0..silence_n {
                rows.extend_from_slice(&sheared[r * n..(r + 1) * n]);
                rows.push(text_pad);
                silence_rows_only.extend_from_slice(&sheared[r * n..(r + 1) * n]);
            }
        }
        let prompt_len = rows.len() / width;
        let has_audio_prefix = rows[(prompt_len - 1) * width..(prompt_len - 1) * width + n]
            .iter()
            .any(|&t| t != pad);

        // Build twin prompt for either speaker CFG or controls CFG.
        let (twin_rows, twin_spk_row, twin_cond_rows): (Vec<i32>, Option<usize>, Vec<(usize, usize)>) =
            match cfg_kind {
                CfgKind::None => (Vec::new(), None, Vec::new()),
                CfgKind::Speaker(_) => (
                    rows[lead_rows * width..].to_vec(),
                    None,
                    c.condition_bucket_counts
                        .iter()
                        .enumerate()
                        .map(|(i, &cnt)| (i, cnt))
                        .collect(),
                ),
                CfgKind::Controls(_) => (
                    rows.clone(),
                    spk_row,
                    cond_rows.clone(),
                ),
            };
        let twin_len = twin_rows.len() / width;

        let max_new = req
            .max_new_frames
            .unwrap_or(c.max_seqlen)
            .min(c.max_seqlen.saturating_sub(prompt_len));
        ensure!(max_new > 0, "prompt exceeds zonos3 context limit");
        let sampling = SamplingParams {
            temperature: req.temperature.unwrap_or(eng.default_temp),
            topk: req.topk.unwrap_or(eng.default_topk),
            top_p: req.top_p.unwrap_or(eng.default_top_p),
            min_p: req.min_p.unwrap_or(eng.default_min_p),
            repetition_window: req.repetition_window.unwrap_or(eng.default_rep_win),
            repetition_penalty: req.repetition_penalty.unwrap_or(eng.default_rep_pen),
            repetition_codebooks: req.repetition_codebooks.unwrap_or(eng.default_rep_cbs),
        };
        let seed = req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64
        });
        let mut rng = StdRng::seed_from_u64(seed);
        let pool = Some(self.pool.as_ref());

        let mut align_probe = if laci_active || follow_reading {
            heads_for_lang.map(|h| AlignProbeState::new(text_start, text_len, h.heads.clone()))
        } else {
            None
        };

        let mut twin_cache = if use_cfg { Some(LmCache::new(c)) } else { None };
        let offset = cache.position;
        if let Some(ref mut probe) = align_probe {
            probe.reset_step();
        }
        let mut cond_logits = eng.lm.forward(
            &rows[offset * width..],
            prompt_len - offset,
            &mut cache,
            spk_row.and_then(|r| spk_emb.as_deref().map(|v| (r, v))),
            &cond_rows,
            steer_ref0,
            1,
            pool,
            &mut scratch,
            cancel,
            None,
            true,
            align_probe.as_mut(),
        )?;
        let mut twin_logits = if let Some(ref mut tc) = twin_cache {
            let twin_steer_prefill = if steer_twin { steer_ref0 } else { None };
            Some(eng.lm.forward(
                &twin_rows,
                twin_len,
                tc,
                twin_spk_row.and_then(|r| spk_emb.as_deref().map(|v| (r, v))),
                &twin_cond_rows,
                twin_steer_prefill,
                1,
                pool,
                &mut scratch,
                cancel,
                None,
                steer_twin,
                None,
            )?)
        } else {
            None
        };
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let prompt_end_cache = if laci_active { Some(cache.clone()) } else { None };
        let prompt_end_logits = if laci_active { Some(cond_logits.clone()) } else { None };
        let prompt_end_probe = if laci_active { align_probe.clone() } else { None };

        let mut deltas = steer0;
        let mut last_release_time = 0.0f32;
        let release_start = eng.steering.release_onset_s;
        let release_end = release_start + eng.steering.release_ramp_s.max(1e-3);

        let mut history: Vec<i32> = Vec::with_capacity((prompt_len + max_new) * n);
        for r in 0..prompt_len {
            history.extend_from_slice(&rows[r * width..r * width + n]);
        }
        let mut hist_rows = prompt_len;
        let mut delay_buf: Vec<i32> = silence_rows_only;
        let prefill_sil = silence_n;
        let mut delay_rows = prefill_sil;
        let mut generated_rows: Vec<Vec<i32>> = if laci_active {
            Vec::with_capacity(max_new.min(1024))
        } else {
            Vec::new()
        };

        let effective_stream_cbs = req
            .stream_codebooks
            .or(cfg_stream_codebooks)
            .unwrap_or(n)
            .clamp(1, n);
        let first_only = req.stream_codebooks_first_only && cfg_first_only;

        let mut decoded_until = prefill_sil;
        let mut codec_stream_started = false;
        let (mut codec_state, codec_context_primed, mut skip_remaining) =
            if let Some(ctx) = primed_codec {
                let total_skip = (ctx_frames + prefill_sil) * eng.codec.hop_external;
                let rem = total_skip.saturating_sub(ctx.state.emitted_samples);
                (ctx.state.clone(), true, rem)
            } else {
                (
                    CodecStreamState::new(&eng.codec),
                    false,
                    (ctx_frames + prefill_sil) * eng.codec.hop_external,
                )
            };
        let mut eos_end_abs: Option<usize> = None;
        let mut countdown: i32 = -1;
        let mut generated = 0usize;
        let mut lm_ms = 0.0f64;
        let mut codec_ms = 0.0f64;
        let mut ttfa_ms = 0.0f64;
        let mut total_samples = 0usize;
        let mut chunk_count = 0usize;

        let mut laci_detector = if laci_active {
            heads_for_lang.map(|h| LaciDetector::new(text_len, h.frames_per_token, &req.laci, prefill_sil))
        } else {
            None
        };
        let mut aci_center: Option<AciCenter> = None;
        let mut aci_fail_frontier: Option<usize> = None;
        let mut laci_retries = 0usize;
        let mut short_cut = short_filler_tok.map(|ft| ShortCut::new(ft, n));
        let mut short_retries = 0usize;

        let mut emit_range = |buf: &[i32],
                          buf_rows: usize,
                          end: usize,
                          is_final: bool,
                          allow_partial: bool,
                          decoded_until: &mut usize,
                          codec_stream_started: &mut bool,
                          skip_remaining: &mut usize,
                          state: &mut CodecStreamState,
                          codec_ms: &mut f64,
                          ttfa_ms: &mut f64,
                          total_samples: &mut usize,
                          chunk_count: &mut usize|
         -> Result<()> {
            let start = if !*codec_stream_started { 0 } else { *decoded_until };
            let (mut take, take_f) = if end > start {
                undelay(buf, buf_rows, start, end, n, pad)
            } else {
                (Vec::new(), 0)
            };
            if take_f == 0 && !(is_final && state.has_pending()) {
                return Ok(());
            }
            if allow_partial {
                for f in 0..take_f {
                    let s0 = take[f * n];
                    if s0 < 0 || s0 >= c.codebook_size as i32 {
                        take[f * n] = eng.silence_frame[0];
                    }
                    for j in 1..n {
                        let v = take[f * n + j];
                        if v == pad || v < 0 || v >= c.codebook_size as i32 {
                            take[f * n + j] = -1;
                        }
                    }
                }
            } else {
                for f in 0..take_f {
                    for j in 0..n {
                        let v = take[f * n + j];
                        if v < 0 || v >= c.codebook_size as i32 {
                            take[f * n + j] = eng.silence_frame[j];
                        }
                    }
                }
            }
            let (codes_in, total_f) = if !*codec_stream_started && !codec_context_primed && take_f > 0 {
                if let Some(ref ctx) = ctx_codes_tail {
                    let mut combined = Vec::with_capacity(ctx.len() + take.len());
                    combined.extend_from_slice(ctx);
                    combined.extend_from_slice(&take);
                    (combined, ctx_frames + take_f)
                } else {
                    (take, take_f)
                }
            } else {
                (take, take_f)
            };
            let tc = Instant::now();
            let raw_wav = eng
                .codec
                .decode_stream_chunk(&codes_in, total_f, is_final, state, pool, cancel)?;
            *codec_ms += tc.elapsed().as_secs_f64() * 1000.0;
            if take_f > 0 {
                *codec_stream_started = true;
                *decoded_until = end;
            }
            check_cancel(cancel)?;
            let drop_n = raw_wav.len().min(*skip_remaining);
            *skip_remaining -= drop_n;
            let mut wav = raw_wav[drop_n..].to_vec();
            Self::output_stage(
                &eng,
                &mut wav,
                req.headroom_db,
                if is_final { req.fade_out_ms } else { 0.0 },
            );
            if !wav.is_empty() {
                if *chunk_count == 0 {
                    *ttfa_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                }
                *chunk_count += 1;
                *total_samples += wav.len();
                check_cancel(cancel)?;
                on_dry_chunk(&wav, is_final)?;
            }
            Ok(())
        };

        let mut combined_logits = vec![0.0f32; n * c.audio_vocab];
        while generated < max_new {
            if cancel.load(Ordering::Relaxed) {
                return Ok(());
            }
            if let Some(ref tl) = twin_logits {
                if cfg_scale == 0.0 {
                    combined_logits.copy_from_slice(tl);
                } else {
                    for i in 0..combined_logits.len() {
                        combined_logits[i] = tl[i] + cfg_scale * (cond_logits[i] - tl[i]);
                    }
                }
            } else {
                combined_logits.copy_from_slice(&cond_logits);
            }
            if generated < req.min_eoa_frames {
                for cb in 0..n {
                    combined_logits[cb * c.audio_vocab + eoa as usize] = f32::NEG_INFINITY;
                }
            } else if let Some(ref det) = laci_detector {
                if let Some(done_r) = det.done_row {
                    if prefill_sil + generated >= done_r + req.laci.stop_boost_delay
                        && req.laci.stop_boost != 0.0
                    {
                        for cb in 0..n {
                            combined_logits[cb * c.audio_vocab + eoa as usize] += req.laci.stop_boost;
                        }
                    }
                }
            }

            let abs_row = prefill_sil + generated;
            let mut row = sample_row(
                &mut combined_logits,
                n,
                c.audio_vocab,
                c.codebook_size,
                pad,
                eoa,
                text_pad,
                &sampling,
                &history,
                hist_rows,
                generated,
                &mut rng,
            );
            if !has_audio_prefix && generated < n - 1 {
                for j in (generated + 1)..n {
                    row[j] = pad;
                }
            }
            history.extend_from_slice(&row[..n]);
            hist_rows += 1;
            delay_buf.extend_from_slice(&row[..n]);
            delay_rows += 1;
            if laci_active {
                generated_rows.push(row.clone());
            }
            if let Some(ref mut sc) = short_cut {
                sc.observe_row(&row);
            }

            // Continuously take minimum absolute EOA end during countdown (H03).
            if let Some(max_col) = (0..n).filter(|&j| row[j] == eoa).max() {
                let cand_end = (prefill_sil + generated).saturating_sub(max_col);
                eos_end_abs = Some(eos_end_abs.map_or(cand_end, |cur| cur.min(cand_end)));
                if countdown < 0 {
                    countdown = (n + 1) as i32;
                }
            }
            generated += 1;
            let mut finished = generated >= max_new;
            if countdown > 0 {
                countdown -= 1;
                if countdown == 0 {
                    finished = true;
                }
            }

            // Observe alignment readout from the step that predicted `row`.
            let mut laci_fail: Option<LaciFailure> = None;
            if let Some(ref mut probe) = align_probe {
                let (pos, centroid) = probe.readout();
                if let Some(ref mut sf) = span_follower {
                    sf.observe(generated - 1, pos);
                }
                if let Some(ref mut sc) = short_cut {
                    sc.observe_reading(generated - 1, pos);
                }
                if let Some(ref mut det) = laci_detector {
                    laci_fail = det.observe(abs_row, pos);
                    if let Some(ref mut aci) = aci_center {
                        if aci_fail_frontier.is_some_and(|ff| det.frontier > ff) {
                            aci_center = None;
                            aci_fail_frontier = None;
                            probe.mask = None;
                        } else if let Some(heads) = heads_for_lang {
                            let ctr = aci.update(centroid);
                            probe.mask = Some(heads.window_for(ctr, text_len));
                        }
                    }
                }
            }
            if let Some(ref sc) = short_cut {
                match sc.decided {
                    Some(ShortCutDecision::Cut(cut_frame)) => {
                        eos_end_abs = Some(prefill_sil + cut_frame);
                        finished = true;
                        laci_fail = None;
                    }
                    Some(ShortCutDecision::RunOn(_))
                        if short_retries < ShortTextRegistry::global().max_retries =>
                    {
                        short_retries += 1;
                        laci_fail = Some(LaciFailure {
                            kind: LaciFailureKind::ShortRunOn,
                            detect_row: abs_row,
                            onset_row: prefill_sil,
                            rollback_row: prefill_sil,
                            bin: 0,
                            frontier: 0,
                        });
                    }
                    _ => {}
                }
            }
            if laci_fail.is_none() && finished && eos_end_abs.is_some() && short_cut.is_none() {
                if let Some(ref det) = laci_detector {
                    laci_fail = det.on_eos(abs_row);
                }
            }

            // Execute LACI rollback & ACI probation retry when a failure is detected.
            if let Some(fail) = laci_fail {
                if laci_retries < req.laci.max_retries {
                    let resume_abs = fail.rollback_row.max(decoded_until).max(prefill_sil);
                    let resume_gen = resume_abs.saturating_sub(prefill_sil);
                    if resume_gen < generated || fail.kind == LaciFailureKind::ShortRunOn {
                        laci_retries += 1;
                        generated_rows.truncate(resume_gen);
                        delay_buf.truncate(resume_abs * n);
                        delay_rows = resume_abs;
                        history.truncate((prompt_len + resume_gen) * n);
                        hist_rows = prompt_len + resume_gen;
                        generated = resume_gen;
                        eos_end_abs = None;
                        countdown = -1;
                        if let Some(ref mut det) = laci_detector {
                            det.truncate(resume_abs);
                        }
                        if let Some(ref mut sf) = span_follower {
                            sf.truncate(resume_gen);
                        }
                        if let Some(ref mut sc) = short_cut {
                            sc.truncate(resume_gen);
                        }
                        rng = StdRng::seed_from_u64(seed.wrapping_add(1000 * laci_retries as u64));
                        if let (Some(ref mut probe), Some(heads), Some(ref det)) =
                            (align_probe.as_mut(), heads_for_lang, laci_detector.as_ref())
                        {
                            if fail.kind != LaciFailureKind::ShortRunOn {
                                let c0 = det.last_pos_before(resume_abs);
                                let aci = AciCenter::new(c0, text_len);
                                probe.mask = Some(heads.window_for(aci.center, text_len));
                                aci_center = Some(aci);
                                aci_fail_frontier = Some(fail.frontier);
                            } else {
                                aci_center = None;
                                aci_fail_frontier = None;
                                probe.mask = None;
                            }
                        }
                        cache = prompt_end_cache.as_ref().unwrap().clone();
                        cond_logits = prompt_end_logits.as_ref().unwrap().clone();
                        if let (Some(ref mut probe), Some(ref p0)) =
                            (align_probe.as_mut(), prompt_end_probe.as_ref())
                        {
                            probe.acc.copy_from_slice(&p0.acc);
                        }
                        if resume_gen > 0 {
                            let t_rep = Instant::now();
                            for (gi, r_replay) in generated_rows.iter().enumerate() {
                                let mut rd = eng.steering.resolve_frame_deltas(req, gi + 1);
                                if !resolved_spans.is_empty() {
                                    SteeringBank::add_span_deltas(
                                        &mut rd,
                                        &resolved_spans,
                                        gi + 1,
                                        span_follower.as_mut(),
                                    );
                                }
                                let rd_ref = (!rd.is_empty()).then_some(&rd);
                                let want_logits = if gi + 1 == resume_gen { 1 } else { 0 };
                                let probe_arg = if gi + 1 == resume_gen {
                                    if let Some(ref mut pr) = align_probe {
                                        pr.reset_step();
                                    }
                                    align_probe.as_mut()
                                } else {
                                    None
                                };
                                let out = eng.lm.forward(
                                    r_replay,
                                    1,
                                    &mut cache,
                                    None,
                                    &[],
                                    rd_ref,
                                    want_logits,
                                    pool,
                                    &mut scratch,
                                    cancel,
                                    None,
                                    true,
                                    probe_arg,
                                )?;
                                if want_logits == 1 {
                                    cond_logits = out;
                                    deltas = rd;
                                }
                            }
                            lm_ms += t_rep.elapsed().as_secs_f64() * 1000.0;
                        }
                        continue;
                    }
                }
            }

            // Determine safe undelayed frontier capped by full/partial decodable frames, LACI commit, & EOA.
            let complete = {
                let base = delay_rows.saturating_sub(n - 1);
                eos_end_abs.map_or(base, |end_abs| base.min(end_abs))
            };
            let allow_partial =
                effective_stream_cbs < n && !(first_only && decoded_until > prefill_sil);
            let mut ready = if allow_partial {
                let mut r = delay_rows.saturating_sub(effective_stream_cbs - 1);
                if let Some(end_abs) = eos_end_abs {
                    r = r.min(end_abs);
                }
                let floor = complete.max(decoded_until);
                while r > floor && delay_buf[(r - 1) * n] >= pad - 1 {
                    r -= 1;
                }
                r
            } else {
                complete
            };
            if let Some(ref det) = laci_detector {
                ready = ready.min(det.commit_row(delay_rows));
            }

            if finished {
                let target = if let Some(end_abs) = eos_end_abs {
                    complete.min(end_abs)
                } else {
                    complete
                };
                if target > prefill_sil || codec_stream_started {
                    emit_range(
                        &delay_buf,
                        delay_rows,
                        target.max(decoded_until),
                        true,
                        false,
                        &mut decoded_until,
                        &mut codec_stream_started,
                        &mut skip_remaining,
                        &mut codec_state,
                        &mut codec_ms,
                        &mut ttfa_ms,
                        &mut total_samples,
                        &mut chunk_count,
                    )?;
                }
                if let Some(session_id) = req.bridge_session_id {
                    let voice_fp = voice_identity_fingerprint(&req.voice);
                    let bridge_frames = req
                        .decode_context_frames
                        .filter(|&v| v > 0)
                        .unwrap_or(ZONOS3_BRIDGE_DEFAULT_FRAMES);
                    if voice_fp != 0 {
                        if let Some((codes, frames)) = extract_bridge_tail_codes(&BridgeTailExtract {
                            delay_buf: &delay_buf,
                            delay_rows,
                            start_row: prefill_sil,
                            end_row: target,
                            n_codebooks: n,
                            pad_id: pad,
                            codebook_size: c.codebook_size,
                            silence_frame: &eng.silence_frame,
                            target_frames: bridge_frames,
                        }) {
                            *eng.bridge_tail.lock() = Some(ClauseBridgeTail {
                                session_id,
                                revision: req.voice_revision.clone(),
                                voice_fingerprint: voice_fp,
                                codes,
                                frames,
                            });
                        }
                    }
                }
                break;
            } else if short_cut.is_none() {
                let need = Self::chunk_need(
                    chunk_count,
                    decoded_until,
                    prefill_sil,
                    first_chunk_frames,
                    stream_chunk_frames,
                    &initial_chunk_ramp,
                );
                if ready > prefill_sil && ready >= decoded_until + need {
                    emit_range(
                        &delay_buf,
                        delay_rows,
                        ready,
                        false,
                        allow_partial,
                        &mut decoded_until,
                        &mut codec_stream_started,
                        &mut skip_remaining,
                        &mut codec_state,
                        &mut codec_ms,
                        &mut ttfa_ms,
                        &mut total_samples,
                        &mut chunk_count,
                    )?;
                }
            }

            check_cancel(cancel)?;
            let t_step = Instant::now();
            // Refresh steering deltas on release ramp or when control_spans are active.
            let release_time = generated as f32 / 15.0;
            if !resolved_spans.is_empty() {
                deltas = eng.steering.resolve_frame_deltas(req, generated);
                SteeringBank::add_span_deltas(
                    &mut deltas,
                    &resolved_spans,
                    generated,
                    span_follower.as_mut(),
                );
            } else if !req.controls.is_empty()
                && release_time >= release_start
                && last_release_time < release_end
            {
                deltas = eng.steering.resolve_frame_deltas(req, generated);
                last_release_time = release_time;
            }
            let steer_ref = (!deltas.is_empty()).then_some(&deltas);
            if let Some(ref mut probe) = align_probe {
                probe.reset_step();
            }
            cond_logits = eng.lm.forward(
                &row,
                1,
                &mut cache,
                None,
                &[],
                steer_ref,
                if use_cfg { 2 } else { 1 },
                pool,
                &mut scratch,
                cancel,
                twin_cache.as_mut(),
                steer_twin,
                align_probe.as_mut(),
            )?;
            if let Some(ref mut logits) = twin_logits {
                let split = n * c.audio_vocab;
                logits.copy_from_slice(&cond_logits[split..]);
                cond_logits.truncate(split);
            }
            lm_ms += t_step.elapsed().as_secs_f64() * 1000.0;
        }

        let mut s = self.stats.lock();
        s.last_prefix_hit = prefix_hit;
        s.last_prefill_ms = prefill_ms;
        s.last_lm_frames = generated;
        s.last_lm_ms = lm_ms;
        s.last_codec_ms = codec_ms;
        s.last_ttfa_ms = ttfa_ms;
        s.last_samples = total_samples;
        s.last_laci_active = laci_active;
        s.last_laci_retries = laci_retries;
        s.last_short_text_active = short_cut.is_some();
        s.has_text_extra_rows = eng.lm.text_extra_spec.is_some();
        s.codec_variant = eng.codec_variant.clone();
        Ok(())
    }

    pub fn synthesize(&self, req: &Zonos3SynthRequest, cancel: &AtomicBool) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.synthesize_stream(req, cancel, |chunk, _| {
            out.extend_from_slice(chunk);
            Ok(())
        })?;
        Ok(out)
    }

    pub fn decode_codes_direct(&self, codes: &[i32], frames: usize) -> Result<Vec<f32>> {
        let eng = self.get_loaded_arc()?;
        let mut wav = eng.codec.decode_full(codes, frames, Some(&self.pool))?;
        Self::output_stage(&eng, &mut wav, None, 0.0);
        Ok(wav)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tts_prefix_identity_excludes_text_and_rejects_stale_conditioning() {
        let revision = Arc::new(());
        let lm = test_lm();
        let snapshot = PrefixSnapshot {
            revision: Arc::clone(&revision), codes: Some((vec![2], 1)), embedding: None,
            conditions: vec![3], controls: vec![("emotions.happy".into(), 0.5)],
            control_spans: vec![], control_span_rate: None, control_span_follow_reading: false,
            control_span_lead: 1.0, control_span_lag: 0.0,
            extra: vec![], language: "ja".into(), whisper: 0.0, hold: 0.75,
            speaker_cfg_scale: 1.0, controls_cfg_scale: 1.0,
            laci: Zonos3LaciOptions::default(),
            decode_context: false, decode_context_frames: None,
            short_text: Zonos3ShortTextMode::Off, start_immediately: false,
            rows: vec![], cache: LmCache::new(&lm.cfg),
        };
        let mut req = Zonos3SynthRequest {
            language: "ja".into(),
            voice_revision: Some(revision), controls: snapshot.controls.clone(), ..Default::default()
        };
        let hit = |req: &Zonos3SynthRequest| snapshot.matches(req, &snapshot.codes, &None, &[3]);
        assert!(hit(&req));
        req.text = "second".into();
        assert!(hit(&req));
        assert!(!snapshot.matches(&req, &Some((vec![1], 1)), &None, &[3]));
        assert!(!snapshot.matches(&req, &snapshot.codes, &None, &[2]));
        req.speaker_cfg_scale = 1.25;
        assert!(!hit(&req));
        req.speaker_cfg_scale = 1.0;
        req.controls_cfg_scale = 1.5;
        assert!(!hit(&req));
        req.controls_cfg_scale = 1.0;
        req.laci.enabled = true;
        assert!(!hit(&req));
        req.laci.enabled = false;
        req.decode_context = true;
        assert!(!hit(&req));
        req.decode_context = false;
        req.short_text = Zonos3ShortTextMode::Auto;
        assert!(!hit(&req));
        req.short_text = Zonos3ShortTextMode::Off;
        req.control_spans.push(Zonos3ControlSpan {
            start_char: 0, end_char: 2, controls: vec![("delivery.whisper".into(), 0.5)], frame_range: None,
        });
        assert!(!hit(&req));
        req.control_spans.clear();
        req.controls[0].1 = 0.75;
        assert!(!hit(&req));
        req.controls[0].1 = 0.5;
        req.voice_revision = Some(Arc::new(()));
        assert!(!hit(&req));
    }

    #[test]
    fn tts_cold_callers_publish_once_and_failures_are_retryable() {
        let slot = SingleFlight::new();
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let ready = std::sync::Barrier::new(8);
        let cancel = AtomicBool::new(false);
        assert!(slot.initialize(&cancel, || bail!("incomplete")).is_err());
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    ready.wait();
                    slot.initialize(&cancel, || {
                        calls.fetch_add(1, Ordering::SeqCst);
                        Ok(17)
                    }).unwrap();
                    assert_eq!(slot.get(), Some(&17));
                });
            }
        });
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let rt = Zonos3Runtime::new(Zonos3Config { cpu_threads: Some(1), ..Default::default() });
        cancel.store(true, Ordering::Release);
        rt.synthesize_stream(&Default::default(), &cancel, |_, _| panic!("cancelled")).unwrap();
        assert!(rt.discovered.get().is_none());
        assert!(!rt.is_loaded());
    }

    #[test]
    fn tts_stable_routes_match_full_sort_with_ties_and_biases() {
        for n in [2, 3, 8, 64] {
            for k in 0..64 {
                let logits: Vec<_> = (0..n).map(|i| ((i * k + 7) % 11) as f32).collect();
                let biases: Vec<_> = (0..n).map(|i| ((i + k) % 3) as f32).collect();
                let mut ids: Vec<_> = (0..n).collect();
                let score = |i: usize| logits[i] - biases[i];
                ids.sort_by(|&a, &b| score(b).partial_cmp(&score(a)).unwrap());
                assert_eq!(stable_top_two(&logits, &biases), ids[..2]);
            }
        }
    }

    #[test]
    fn packaged_controls_separate_layer_and_speaker_spaces() {
        let bank = SteeringBank::load(&Zonos3Config::default(), 1024, 11, 192).unwrap();
        assert_eq!(bank.controls.len(), 18);
        assert_eq!(bank.speaker_controls.len(), 4);
        assert!(bank.controls.values().all(|(index, values)| *index == 19 && values.len() == 1024));
        for key in ["texture.husky", "texture.soft", "texture.deep", "texture.raspy"] {
            assert!(bank.speaker_controls.contains_key(key), "missing speaker control {key}");
        }
        for key in [
            "delivery.conversational",
            "delivery.loud",
            "emotions.calm",
            "emotions.serene",
            "disfluency.disfluent",
        ] {
            assert!(bank.controls.contains_key(key), "missing hidden control {key}");
        }
        let mut req = Zonos3SynthRequest {
            controls: vec![("emotions.happy".into(), 1.2)], steer_hold: 0.4, ..Default::default()
        };
        let primary = bank.resolve_frame_deltas(&req, 0);
        assert!(primary[&19].iter().any(|&v| v != 0.0));
        req.controls.push(("emotions.adoring".into(), 0.25));
        let blended = bank.resolve_frame_deltas(&req, 0);
        assert_ne!(primary[&19], blended[&19]);
        let ramp = bank.resolve_frame_deltas(&req, 65);
        for (start, next) in blended[&19].iter().zip(&ramp[&19]) {
            assert!((next - start * 0.8).abs() < 1e-7);
        }
        req.controls.push(("texture.husky".into(), 0.45));
        assert_eq!(bank.resolve_frame_deltas(&req, 0), blended);
        let mut speaker: Vec<_> = (0..192).map(|i| (i as f32 * 0.02).cos()).collect();
        let base = speaker.clone();
        bank.move_speaker(&mut speaker, &req.controls).unwrap();
        assert_ne!(base, speaker);
        let power = |v: &[f32]| dot_f32_simd(v, v);
        assert!((power(&speaker) / power(&base) - 1.).abs() < 1e-5);
    }

    #[test]
    #[ignore = "requires the public Zonos3 model and an explicit original studio bundle"]
    fn real_zonos3_named_directions_match_upstream_and_change_pcm() -> Result<()> {
        let original = PathBuf::from(std::env::var_os("WIFE_TEST_STUDIO_BUNDLE").context("studio bundle")?);
        let upstream = SteeringBank::load(&Zonos3Config {
            studio_bundle_path: Some(original), ..Default::default()
        }, 1024, 11, 192)?;
        let bank = SteeringBank::load(&Zonos3Config::default(), 1024, 11, 192)?;
        for (key, direction) in &bank.controls { assert_eq!(upstream.controls.get(key), Some(direction)); }
        for (key, direction) in &bank.speaker_controls { assert_eq!(upstream.speaker_controls.get(key), Some(direction)); }
        let runtime = Zonos3Runtime::new(Zonos3Config::default());
        runtime.ensure_loaded()?;
        let voice = runtime.default_reference_voice(true)?.context("speaker reference")?;
        let cancel = AtomicBool::new(false);
        let mut req = Zonos3SynthRequest {
            text: zonos3_fixture().greeting_long.clone(),
            language: "ja".into(),
            voice: Zonos3VoiceAssets {
                voice_name: Some(voice), speaker_mode: Some("reference".into()), ..Default::default()
            },
            voice_revision: Some(Arc::new(())),
            seed: Some(42), max_new_frames: Some(36), min_eoa_frames: 36, ..Default::default()
        };
        let baseline = runtime.synthesize(&req, &cancel)?;
        req.controls.push(("emotions.happy".into(), 1.2));
        let primary = runtime.synthesize(&req, &cancel)?;
        assert!(!runtime.stats().last_prefix_hit);
        req.controls.push(("emotions.adoring".into(), 0.25));
        let mixed = runtime.synthesize(&req, &cancel)?;
        assert!(!runtime.stats().last_prefix_hit);
        let replay = runtime.synthesize(&req, &cancel)?;
        assert!(runtime.stats().last_prefix_hit);
        assert_eq!(baseline.len(), primary.len());
        assert_eq!(primary.len(), mixed.len());
        assert!(baseline.iter().chain(&primary).chain(&mixed).all(|v| v.is_finite()));
        let rms = |a: &[f32], b: &[f32]| (a.iter().zip(b).map(|(a,b)| (a-b)*(a-b)).sum::<f32>() / a.len() as f32).sqrt();
        let a = rms(&baseline, &primary);
        let b = rms(&primary, &mixed);
        let c = rms(&mixed, &replay);
        println!("named controls: samples={} primary_delta={a} blend_delta={b} replay_delta={c}", baseline.len());
        assert!(a > 0.0 && b > 0.0 && c == 0.0);
        Ok(())
    }

    #[test]
    fn tts_bundle_uses_only_valid_named_source_vectors() {
        use std::fs;
        let root = std::env::temp_dir().join(format!("tts-bundle-{}", std::process::id()));
        let bundle = root.join("studio_bundle.json");
        fs::create_dir_all(&root).unwrap();
        fs::write(&bundle, r#"{"sets":{"emotions":"e","delivery":"d","bad":"b"}}"#).unwrap();
        for (dir, index, axis, values) in [
            ("e", 1, "happy", [1.0f32, 0.0]),
            ("d", 2, "tempo", [0.0, -2.0]),
            ("e", 1, "invalid", [f32::NAN, 0.0]),
            ("b", 9, "missing", [1.0, 1.0]),
        ] {
            let dir = root.join(dir);
            fs::create_dir_all(&dir).unwrap();
            let manifest = serde_json::json!({"space":"attnres_source", "source_index":index});
            fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
            let header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }\n";
            let mut data = b"\x93NUMPY\x01\x00".to_vec();
            data.extend((header.len() as u16).to_le_bytes());
            data.extend(header);
            data.extend(values.into_iter().flat_map(f32::to_le_bytes));
            fs::write(dir.join(format!("{axis}.npy")), data).unwrap();
        }
        let cfg = Zonos3Config { studio_bundle_path: Some(bundle), ..Default::default() };
        let bank = SteeringBank::load(&cfg, 2, 1, 192).unwrap();
        assert_eq!(bank.controls.len(), 2);
        let mut req = Zonos3SynthRequest {
            controls: vec![("emotions.happy".into(), 1.2)],
            ..Default::default()
        };
        let primary = bank.resolve_frame_deltas(&req, 0);
        assert_eq!(primary[&1], [1.2, 0.0]);
        req.controls.push(("delivery.tempo".into(), 0.25));
        req.controls.push(("missing.control".into(), 1.0));
        let mixed = bank.resolve_frame_deltas(&req, 0);
        assert_eq!(mixed[&1], primary[&1]);
        assert_eq!(mixed[&2], [0.0, -0.5]);
        assert_eq!(mixed.len(), 2);
        assert_eq!(bank.resolve_frame_deltas(&req, 90)[&2], mixed[&2]);
        fs::remove_dir_all(root).unwrap();
    }

    fn test_lm() -> Zonos3Lm {
        let weights = |len: usize| {
            let data: Arc<[u16]> = (0..len).map(|i| {
                let v = ((i * 37 + 13) % 107) as f32 * 0.003 - 0.16;
                (v.to_bits() >> 16) as u16
            }).collect();
            Bf16Ref { ptr: data.as_ptr(), len, _owned: Some(data), _keepalive: None }
        };
        let d = 32;
        let cfg = LmConfig {
            dim: d, n_layers: 2, n_codebooks: 1, codebook_size: 4, audio_pad_id: 5, eoa_id: 4,
            text_vocab: 8, audio_vocab: 6, max_seqlen: 64, norm_eps: 1e-5, rope_theta: 10000.0,
            loss_softcap: 15.0, gdn_heads: 1, gdn_head_dim: d, gdn_kernel: 4, gdn_period: 2,
            n_heads: 1, n_kv_heads: 1, head_dim: d, ffn_hidden: d, n_experts: 3,
            moe_topk: 2, moe_hidden: d, moe_routed_dim: d, speaker_embedding_dim: 2,
            reference_max_frames: 16, condition_names: vec![], condition_bucket_counts: vec![],
            condition_edges: HashMap::new(),
        };
        let gdn = LmAttn::Gdn(GdnWeights {
            in_proj: weights((4 * d + 2) * d), conv: vec![0.25; 3 * d * 4],
            out_weight: vec![1.0; d], a_log: vec![0.0], dt_bias: vec![0.0], wo: weights(d * d),
        });
        let global = LmAttn::Global(AttnWeights {
            wq: weights(d * d), wkv: weights(2 * d * d), wo: weights(d * d),
            temp_abs: vec![1.0], gater: weights(d),
        });
        let moe = LmFfn::Moe(MoeWeights {
            rmsnorm_eda: vec![1.0; d], router_linear: weights(3 * d), balancing_biases: vec![0.1, 0.0, -0.1],
            latent_down: weights(d * d), latent_up: weights(d * d),
            gate_up_proj: weights(6 * d * d), down_proj: weights(3 * d * d),
        });
        let dense = LmFfn::Dense(DenseWeights { w_in: weights(2 * d * d), w_out: weights(d * d) });
        let layer = |attn, ffn| LmLayer {
            attention_norm: vec![1.0; d], ffn_norm: vec![1.0; d], attn, ffn,
        };
        Zonos3Lm {
            cfg, embedders: vec![weights(6 * d), weights(9 * d)],
            extra_text_rows: vec![], text_extra_spec: None,
            layers: vec![layer(gdn, dense), layer(global, moe)],
            out_norm: vec![1.0; d], multi_output: weights(6 * d),
            block_attnres_queries: vec![0.03; 5 * d], speaker_proj_w: weights(2 * d),
            speaker_proj_b: vec![0.0; d], condition_embeddings: vec![],
        }
    }

    #[test]
    fn tts_aligned_prefix_grouped_experts_and_cfg_match_serial() {
        let lm = test_lm();
        let cancel = AtomicBool::new(false);
        let mut scratch = FfnScratch::default();
        let ids = [1, 8, 2, 8, 3, 8, 0, 8, 5, 1, 5, 3, 5, 7, 5, 8, 2, 8];
        let mut full = LmCache::new(&lm.cfg);
        let logits = lm.forward(&ids, 9, &mut full, None, &[], None, 1, None, &mut scratch, &cancel, None, true, None).unwrap();
        assert!(logits.iter().any(|x| x.abs() > 1e-5));
        let mut split = LmCache::new(&lm.cfg);
        lm.forward(&ids[..8], 4, &mut split, None, &[], None, 0, None, &mut scratch, &cancel, None, true, None).unwrap();
        let suffix = lm.forward(&ids[8..], 5, &mut split, None, &[], None, 1, None, &mut scratch, &cancel, None, true, None).unwrap();
        assert_eq!(suffix, logits);
        assert_eq!(split.gdn_state, full.gdn_state);
        assert_eq!(split.kv_k, full.kv_k);
        let mut twin = LmCache::new(&lm.cfg);
        lm.forward(&ids[8..], 5, &mut twin, None, &[], None, 1, None, &mut scratch, &cancel, None, true, None).unwrap();
        let mut serial = twin.clone();
        for token in [1, 0, 3] {
            let row = [token, 8];
            let pair = lm.forward(&row, 1, &mut split, None, &[], None, 2, None, &mut scratch, &cancel, Some(&mut twin), true, None).unwrap();
            let mut expected = Vec::new();
            for state in [&mut full, &mut serial] {
                expected.extend(lm.forward(&row, 1, state, None, &[], None, 1, None, &mut scratch, &cancel, None, true, None).unwrap());
            }
            assert_eq!(pair, expected);
            assert_eq!(twin.position, serial.position);
            assert_eq!(split.position, full.position);
        }
        cancel.store(true, Ordering::Release);
        assert!(lm.forward(&ids, 1, &mut split, None, &[], None, 1, None, &mut scratch, &cancel, None, true, None).is_err());
    }

    #[test]
    fn mixed_radix_fft_matches_exact_idft_for_736_and_2208() {
        for &n in &[736usize, 2208usize] {
            let bins = n / 2 + 1;
            let mut re = vec![0.0f32; bins];
            let mut im = vec![0.0f32; bins];
            re[1] = 1.0;
            re[5] = -0.5;
            im[5] = 0.25;
            re[23] = 0.75;
            im[23] = -0.4;
            let fft = MixedRadixFftF32::new(n);
            let (mut sr, mut si, mut tr, mut ti) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            let mut got = vec![0.0f32; n];
            fft.irfft_real_out(&re, &im, &mut got, &mut sr, &mut si, &mut tr, &mut ti);
            let mut max_err = 0.0f32;
            for t in (0..n).step_by(37) {
                let mut ref_v = re[0];
                for k in 1..(n / 2) {
                    let ang = 2.0 * PI_F64 * (k as f64) * (t as f64) / (n as f64);
                    ref_v += 2.0 * (re[k] * ang.cos() as f32 - im[k] * ang.sin() as f32);
                }
                ref_v += re[n / 2] * if t % 2 == 0 { 1.0 } else { -1.0 };
                ref_v /= n as f32;
                max_err = max_err.max((got[t] - ref_v).abs());
            }
            assert!(max_err < 1e-4, "n={n} max_err={max_err}");
        }
    }

    #[test]
    fn shear_and_undelay_roundtrip() {
        let frames = 10usize;
        let n = 10usize;
        let pad = 4097;
        let mut codes = vec![0i32; frames * n];
        for f in 0..frames {
            for j in 0..n {
                codes[f * n + j] = (f * 100 + j) as i32;
            }
        }
        let len = frames + n - 1;
        let sh = shear_rows(&codes, frames, n, pad, len);
        let (back, back_f) = undelay(&sh, len, 0, frames, n, pad);
        assert_eq!(back_f, frames);
        assert_eq!(back, codes);
    }

    #[derive(serde::Deserialize)]
    struct Zonos3TtsFixtures {
        greeting_long: String,
        reassure: String,
        test_word: String,
        hello: String,
        single_kana: String,
        good_morning: String,
    }

    fn zonos3_fixture() -> &'static Zonos3TtsFixtures {
        static FX: std::sync::OnceLock<Zonos3TtsFixtures> = std::sync::OnceLock::new();
        FX.get_or_init(|| {
            serde_json::from_str(include_str!("../tests/fixtures/zonos3_tts.json"))
                .expect("parse zonos3_tts fixture")
        })
    }

    #[test]
    #[ignore = "requires a complete Zonos3 installation with a reference voice"]
    fn real_zonos3_reference_preparation_preserves_every_chunk() -> Result<()> {
        let rt = Zonos3Runtime::new(Zonos3Config::default());
        rt.ensure_loaded()?;
        let voice = rt.default_reference_voice(true)?.context("missing reference voice")?;
        let eng = rt.get_loaded_arc()?;
        let (codes, frames) = &eng.voices_codes[&voice];
        let cancel = AtomicBool::new(false);
        let mut req = Zonos3SynthRequest {
            text: zonos3_fixture().greeting_long.clone(),
            language: "ja".into(),
            voice: Zonos3VoiceAssets {
                voice_name: Some(voice), speaker_mode: Some("reference".into()), ..Default::default()
            },
            voice_revision: Some(Arc::new(())),
            seed: Some(42),
            decode_context: true,
            stream_codebooks: Some(1),
            controls: vec![("emotions.happy".into(), 1.2), ("emotions.adoring".into(), 0.25)],
            laci: Zonos3LaciOptions { enabled: true, ..Default::default() },
            ..Default::default()
        };
        let render = |request: &Zonos3SynthRequest| -> Result<Vec<(bool, Vec<u32>)>> {
            let mut chunks = Vec::new();
            rt.synthesize_stream(request, &cancel, |chunk, last| {
                chunks.push((last, chunk.iter().map(|v| v.to_bits()).collect()));
                Ok(())
            })?;
            Ok(chunks)
        };
        let cold = render(&req)?;
        let cold_ms = rt.stats().last_ttfa_ms;
        assert!(cold.iter().any(|(_, pcm)| !pcm.is_empty()));
        let old = eng.context.lock().take().context("missing reference state")?;
        let mut changed = codes.clone();
        let last = (*frames).min(eng.lm.cfg.reference_max_frames) * eng.lm.cfg.n_codebooks - 1;
        changed[last] ^= 1;
        req.voice.voice_name = None;
        req.voice.reference_codes = Some((changed, *frames));
        rt.prepare_reference(&req, &cancel)?;
        assert_ne!(eng.context.lock().as_ref().unwrap().codes, old.codes);
        req.voice_revision = Some(Arc::new(()));
        req.voice.reference_codes = Some((codes.clone(), *frames));
        rt.prepare_reference(&req, &cancel)?;
        let primed = eng.context.lock().clone().unwrap();
        assert_eq!(primed.codes, old.codes);
        let warm = render(&req)?;
        assert!(rt.stats().last_prefix_hit);
        assert!(Arc::ptr_eq(&primed, eng.context.lock().as_ref().unwrap()));
        assert!(warm == cold, "PCM or stream boundary changed after codec priming");
        println!("[ZONOS3] cold_ms={cold_ms:.2} prepared_ms={:.2} identical_chunks={}",
            rt.stats().last_ttfa_ms, cold.len());
        Ok(())
    }

    // Opt-in dry waveform and streaming latency comparison with a built-in voice.
    #[test]
    #[ignore = "requires a complete Zonos3 installation"]
    fn real_zonos3_first_chunk_sweep() {
        let rt = Zonos3Runtime::new(Zonos3Config::default());
        rt.ensure_loaded().unwrap();
        let voice = rt.default_reference_voice(true).unwrap().expect("built-in reference");
        let mut req = Zonos3SynthRequest {
            text: zonos3_fixture().greeting_long.clone(),
            voice: Zonos3VoiceAssets {
                voice_name: Some(voice), speaker_mode: Some("reference".into()), ..Default::default()
            },
            seed: Some(42),
            ..Default::default()
        };
        let cancel = AtomicBool::new(false);
        rt.config.lock().first_chunk_frames = 18;
        let reference = rt.synthesize(&req, &cancel).unwrap();
        assert!(!reference.is_empty());
        req.voice_revision = Some(Arc::new(()));
        for frames in [18, 4, 8, 12] {
            rt.config.lock().first_chunk_frames = frames;
            let mut pcm = Vec::new();
            let start = Instant::now();
            let mut first = None;
            let mut gap = 0.0f64;
            rt.synthesize_stream(&req, &cancel, |chunk, _| {
                let elapsed = start.elapsed().as_secs_f64();
                let origin = *first.get_or_insert(elapsed);
                gap = gap.max(elapsed - origin - pcm.len() as f64 / f64::from(ZONOS3_SAMPLE_RATE));
                pcm.extend_from_slice(chunk);
                Ok(())
            }).unwrap();
            let elapsed = start.elapsed().as_secs_f64();
            let stats = rt.stats.lock().clone();
            let rtf = elapsed * f64::from(ZONOS3_SAMPLE_RATE) / pcm.len() as f64;
            assert_eq!(pcm.len(), reference.len());
            let error = pcm.iter().zip(&reference).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            eprintln!("frames={frames} prefix_hit={} dry_ms={} rtf={rtf} dry_deficit_s={gap} max_error={error}",
                stats.last_prefix_hit, stats.last_ttfa_ms);
            assert_eq!(stats.last_prefix_hit, frames != 18);
            assert!(pcm.iter().zip(&reference).all(|(x, y)| {
                x.is_finite() && x.to_bits() == y.to_bits()
            }), "codec frames={frames} changed the reference waveform");
        }
    }

    #[test]
    #[ignore = "requires local model weights (run with --release -- --ignored)"]
    fn real_zonos3_mini_e2e_stream_game_mode_and_speaker_encoder() {
        let Some(model_dir) = discover_zonos3_model_dir(None) else {
            eprintln!("SKIP real_zonos3_mini_e2e: model not found");
            return;
        };
        let rt = Zonos3Runtime::new(Zonos3Config {
            model_dir: Some(model_dir),
            first_chunk_frames: 16,
            stream_chunk_frames: 8,
            ..Default::default()
        });
        rt.ensure_loaded().expect("load zonos3-mini-hf");
        let voices = rt.voices().expect("load voices");
        assert!(!voices.is_empty());
        let first_voice = voices
            .keys()
            .find(|k| k.eq_ignore_ascii_case("Sakura"))
            .cloned()
            .unwrap_or_else(|| voices.keys().next().unwrap().clone());

        // 1. Real LM prefill + >=24 frames AR + streaming Codec decode with whisper_ja steering
        let req = Zonos3SynthRequest {
            text: zonos3_fixture().greeting_long.clone(),
            language: "ja".into(),
            voice: Zonos3VoiceAssets {
                voice_name: Some(first_voice.clone()),
                speaker_mode: Some("reference".into()),
                ..Default::default()
            },
            max_new_frames: Some(36),
            min_eoa_frames: 36,
            seed: Some(42),
            whisper_ja_dose: 1.0,
            ..Default::default()
        };
        let cancel = AtomicBool::new(false);
        let mut pcm = Vec::new();
        let mut chunks = 0usize;
        rt.synthesize_stream(&req, &cancel, |c, _fin| {
            assert!(c.iter().all(|v| v.is_finite()), "non-finite sample in chunk {chunks}");
            pcm.extend_from_slice(c);
            chunks += 1;
            Ok(())
        })
        .expect("synthesize_stream");
        let stats = rt.stats();
        assert!(pcm.len() > 20_000, "too few samples: {}", pcm.len());
        let peak = pcm.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let rms = (pcm.iter().map(|v| v * v).sum::<f32>() / pcm.len() as f32).sqrt();
        assert!(peak.is_finite() && rms.is_finite() && peak > 1e-4, "silent/invalid pcm: peak={peak} rms={rms}");
        eprintln!(
            "ZONOS3 REAL E2E: backend={} load={:.1}ms prefill={:.1}ms lm_frames={} lm_ms={:.1} ({:.1}ms/f) codec={:.1}ms ttfa={:.1}ms chunks={} samples={} peak={:.4} rms={:.4} vram={}B whisper_ja={} controls={}",
            stats.active_backend,
            stats.load_ms,
            stats.last_prefill_ms,
            stats.last_lm_frames,
            stats.last_lm_ms,
            stats.last_lm_ms / stats.last_lm_frames.max(1) as f64,
            stats.last_codec_ms,
            stats.last_ttfa_ms,
            chunks,
            pcm.len(),
            peak,
            rms,
            stats.vram_bytes_used,
            stats.has_whisper_ja,
            stats.steering_controls_count,
        );

        // 2. Game mode 0-VRAM pure CPU execution check
        rt.set_game_mode(true);
        assert!(rt.is_game_mode());
        let game_pcm = rt
            .synthesize(
                &Zonos3SynthRequest {
                    text: zonos3_fixture().reassure.clone(),
                    language: "ja".into(),
                    voice: Zonos3VoiceAssets {
                        voice_name: Some(first_voice),
                        speaker_mode: Some("reference".into()),
                        ..Default::default()
                    },
                    max_new_frames: Some(24),
                    min_eoa_frames: 24,
                    seed: Some(7),
                    ..Default::default()
                },
                &cancel,
            )
            .expect("game mode synthesize");
        let gs = rt.stats();
        assert_eq!(gs.vram_bytes_used, 0);
        assert!(gs.active_backend.contains("cpu_"));
        assert!(!game_pcm.is_empty() && game_pcm.iter().all(|v| v.is_finite()));
        eprintln!(
            "ZONOS3 GAME MODE: backend={} vram={}B samples={}",
            gs.active_backend,
            gs.vram_bytes_used,
            game_pcm.len()
        );

        // 3. Speaker encoder real 192-d embedding on 16kHz test waveform
        let wav_16k: Vec<f32> = (0..16_000)
            .map(|i| 0.25 * (2.0 * PI_F32 * 220.0 * i as f32 / 16_000.0).sin())
            .collect();
        let t_spk = Instant::now();
        let emb = rt.embed_speaker(&wav_16k, 16_000).expect("embed_speaker");
        let spk_ms = t_spk.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(emb.len(), 192);
        assert!(emb.iter().all(|v| v.is_finite()));
        let en = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(en > 1e-4, "speaker embedding norm too small: {en}");
        eprintln!("ZONOS3 SPEAKER ENC: dim={} norm={:.4} ms={:.1}", emb.len(), en, spk_ms);
    }

    fn write_test_safetensors(path: &Path, header_json: &str, payload: &[u8]) {
        let mut f = Vec::with_capacity(8 + header_json.len() + payload.len());
        f.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        f.extend_from_slice(header_json.as_bytes());
        f.extend_from_slice(payload);
        std::fs::write(path, f).unwrap();
    }

    #[test]
    fn codex_h23_m22_m23_m24_m18_m19_l04_unit() {
        let tmp = std::env::temp_dir().join(format!("wife_z3_unit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // H23: zero/odd/unsupported FFT lengths rejected immediately without hanging
        assert!(MixedRadixFftF32::try_new(0).is_err());
        assert!(MixedRadixFftF32::try_new(1).is_err());
        assert!(MixedRadixFftF32::try_new(7).is_err());
        assert!(MixedRadixFftF32::try_new(74).is_err()); // prime factor 37
        assert!(MixedRadixFftF32::try_new(736).is_ok());

        // M22: Safetensors malformed offsets / short payload / negative shape rejected
        let p_one_off = tmp.join("one_off.safetensors");
        write_test_safetensors(
            &p_one_off,
            r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0]}}"#,
            &[0u8; 4],
        );
        assert!(SafetensorsMmap::open(&p_one_off).is_err());

        let p_short = tmp.join("short.safetensors");
        write_test_safetensors(
            &p_short,
            r#"{"x":{"dtype":"F32","shape":[192],"data_offsets":[0,764]}}"#,
            &[0u8; 764],
        );
        assert!(SafetensorsMmap::open(&p_short).is_err());

        let p_neg = tmp.join("neg.safetensors");
        write_test_safetensors(
            &p_neg,
            r#"{"x":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}}"#,
            &[0u8; 4],
        );
        assert!(SafetensorsMmap::open(&p_neg).is_err());

        // M18 / M19: sample_rate == 0 and NaN PCM rejected with error
        assert!(sinc_resample_to_16k(&[0.0; 16], 0, 16_000).is_err());
        assert!(kaldi_fbank_80(&vec![f32::NAN; 400], 16_000.0).is_err());
        assert!(kaldi_fbank_80(&vec![0.0; 400], 0.0).is_err());

        // M24: ref-code short frame & out-of-range rejected
        assert!(Zonos3Runtime::validate_reference_codes(&[0i32; 9], 1, 10, 4096, 900, "test").is_err());
        assert!(Zonos3Runtime::validate_reference_codes(&[4096i32; 10], 1, 10, 4096, 900, "test").is_err());
        assert!(Zonos3Runtime::validate_reference_codes(&[1i32; 10], 1, 10, 4096, 900, "test").is_ok());

        // L04: GDN kernel=10 (hist_len=9 > 8) runs cleanly without panicking
        let cfg = LmConfig {
            dim: 4,
            n_layers: 1,
            n_codebooks: 1,
            codebook_size: 4,
            audio_pad_id: 5,
            eoa_id: 4,
            text_vocab: 8,
            audio_vocab: 6,
            max_seqlen: 32,
            norm_eps: 1e-5,
            rope_theta: 10000.0,
            loss_softcap: 15.0,
            gdn_heads: 1,
            gdn_head_dim: 2,
            gdn_kernel: 10,
            gdn_period: 4,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 2,
            ffn_hidden: 4,
            n_experts: 1,
            moe_topk: 1,
            moe_hidden: 2,
            moe_routed_dim: 2,
            speaker_embedding_dim: 2,
            reference_max_frames: 4,
            condition_names: vec![],
            condition_bucket_counts: vec![],
            condition_edges: HashMap::new(),
        };
        let one_bf16 = (0.1f32.to_bits() >> 16) as u16;
        let mk_bf16 = |n: usize| {
            let arc: Arc<[u16]> = Arc::from(vec![one_bf16; n]);
            Bf16Ref {
                ptr: arc.as_ptr(),
                len: arc.len(),
                _keepalive: None,
                _owned: Some(arc),
            }
        };
        let gdn_w = GdnWeights {
            in_proj: mk_bf16((4 * 2 + 2) * 4),
            conv: vec![0.1f32; 3 * 2 * 10],
            out_weight: vec![1.0f32; 2],
            a_log: vec![0.0f32; 1],
            dt_bias: vec![0.0f32; 1],
            wo: mk_bf16(4 * 2),
        };
        let lm = Zonos3Lm {
            cfg: cfg.clone(),
            embedders: vec![],
            extra_text_rows: vec![],
            text_extra_spec: None,
            layers: vec![],
            out_norm: vec![1.0; 4],
            multi_output: mk_bf16(6 * 4),
            block_attnres_queries: vec![0.0; 12],
            speaker_proj_w: mk_bf16(8),
            speaker_proj_b: vec![0.0; 4],
            condition_embeddings: vec![],
        };
        let mut cache = LmCache::new(&cfg);
        assert_eq!(cache.conv_state[0].len(), 3 * 2 * 9);
        let out = lm.forward_gdn(&vec![0.25f32; 3 * 4], 3, 0, &gdn_w, &mut cache, None, &AtomicBool::new(false)).unwrap();
        assert_eq!(out.len(), 3 * 4);
        assert!(out.iter().all(|v| v.is_finite()));

        // Also test codec load rejects n_ffts=[0]
        let p_bad_codec = tmp.join("bad_codec.safetensors");
        write_test_safetensors(&p_bad_codec, "{}", &[]);
        let st_bad = Arc::new(SafetensorsMmap::open(&p_bad_codec).unwrap());
        let bad_cfg = serde_json::json!({
            "codebook_dim": 8,
            "latent_dim": 16,
            "semantic_width": 8,
            "semantic_depth": 0,
            "semantic_hidden": 8,
            "residual_codebooks": 0,
            "stages": [{
                "input_dimension": 16, "d_model": 16, "num_heads": 2,
                "context_frames": 4, "dim_feedforward": 16, "num_layers": 0,
                "output_dimension": null
            }],
            "head_depth": 0, "head_hidden": 8, "head_hop": 184,
            "n_ffts": [0], "fir_kernel": 127
        });
        assert!(Zonos3Codec::load(&st_bad, &bad_cfg).is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    #[ignore = "requires local model weights (run with --release -- --ignored)"]
    fn codex_h01_h02_h04_h05_real_zonos3_streaming_and_cfg() {
        let Some(model_dir) = discover_zonos3_model_dir(None) else {
            eprintln!("SKIP codex_h01_h02_h04_h05: model not found");
            return;
        };
        let rt = Zonos3Runtime::new(Zonos3Config {
            model_dir: Some(model_dir),
            first_chunk_frames: 4,
            stream_chunk_frames: 4,
            ..Default::default()
        });
        rt.ensure_loaded().expect("load zonos3");
        let eng = rt.get_loaded_arc().unwrap();

        // H01 + H02: exact 90 codes (9 frames x 10 codebooks) from Codex report
        let codes: Vec<i32> = (0..90).map(|i| (59 * i + 7) % 4096).collect();
        let full = eng.codec.decode_full(&codes, 9, Some(&rt.pool)).expect("full decode");
        assert_eq!(full.len(), 26_460);

        let cancel = AtomicBool::new(false);
        // Stream 4 + 4 + 1 (final=true)
        let mut st1 = CodecStreamState::new(&eng.codec);
        let c1 = eng.codec.decode_stream_chunk(&codes[0..40], 4, false, &mut st1, Some(&rt.pool), &cancel).unwrap();
        let c2 = eng.codec.decode_stream_chunk(&codes[40..80], 4, false, &mut st1, Some(&rt.pool), &cancel).unwrap();
        let c3 = eng.codec.decode_stream_chunk(&codes[80..90], 1, true, &mut st1, Some(&rt.pool), &cancel).unwrap();
        let mut streamed1 = Vec::new();
        streamed1.extend_from_slice(&c1);
        streamed1.extend_from_slice(&c2);
        streamed1.extend_from_slice(&c3);
        assert_eq!(streamed1.len(), 26_460, "H01: chunk lengths ({}, {}, {})", c1.len(), c2.len(), c3.len());
        let max_diff1 = full.iter().zip(&streamed1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff1 < 1e-4, "H02: max_abs_diff={max_diff1} (c1={}, c2={}, c3={})", c1.len(), c2.len(), c3.len());

        // Stream 4 + 4 + 1 (all non-final) + empty final flush (0, final=true)
        let mut st2 = CodecStreamState::new(&eng.codec);
        let d1 = eng.codec.decode_stream_chunk(&codes[0..40], 4, false, &mut st2, Some(&rt.pool), &cancel).unwrap();
        let d2 = eng.codec.decode_stream_chunk(&codes[40..80], 4, false, &mut st2, Some(&rt.pool), &cancel).unwrap();
        let d3 = eng.codec.decode_stream_chunk(&codes[80..90], 1, false, &mut st2, Some(&rt.pool), &cancel).unwrap();
        let d4 = eng.codec.decode_stream_chunk(&[], 0, true, &mut st2, Some(&rt.pool), &cancel).unwrap();
        let mut streamed2 = Vec::new();
        streamed2.extend_from_slice(&d1);
        streamed2.extend_from_slice(&d2);
        streamed2.extend_from_slice(&d3);
        streamed2.extend_from_slice(&d4);
        assert_eq!(streamed2.len(), 26_460, "H01 empty flush: ({}, {}, {}, {})", d1.len(), d2.len(), d3.len(), d4.len());
        let max_diff2 = full.iter().zip(&streamed2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff2 < 1e-4, "H02 empty flush: max_abs_diff={max_diff2}");

        // H03: prefill 3 rows, max_new_frames=8, min_eoa_frames=8 => returns empty audio (0 samples)
        let voices = rt.voices().unwrap();
        let voice = voices
            .keys()
            .find(|k| k.eq_ignore_ascii_case("Sakura"))
            .cloned()
            .unwrap_or_else(|| voices.keys().next().unwrap().clone());
        let prefill_only = rt.synthesize(
            &Zonos3SynthRequest {
                text: zonos3_fixture().test_word.clone(),
                language: "ja".into(),
                voice: Zonos3VoiceAssets {
                    voice_name: Some(voice.clone()),
                    speaker_mode: Some("reference".into()),
                    ..Default::default()
                },
                silence_prefill_frames: Some(3),
                max_new_frames: Some(8),
                min_eoa_frames: 8,
                seed: Some(123),
                ..Default::default()
            },
            &cancel,
        ).unwrap();
        assert!(prefill_only.is_empty(), "H03: expected empty audio for prefill-only, got {}", prefill_only.len());

        // H05: callback calls rt.is_loaded() without deadlocking!
        let mut saw_loaded = false;
        rt.synthesize_stream(
            &Zonos3SynthRequest {
                text: zonos3_fixture().hello.clone(),
                language: "ja".into(),
                voice: Zonos3VoiceAssets {
                    voice_name: Some(voice.clone()),
                    speaker_mode: Some("reference".into()),
                    ..Default::default()
                },
                max_new_frames: Some(18),
                min_eoa_frames: 18,
                seed: Some(42),
                ..Default::default()
            },
            &cancel,
            |chunk, _| {
                if !chunk.is_empty() {
                    saw_loaded = rt.is_loaded();
                }
                Ok(())
            },
        ).unwrap();
        assert!(saw_loaded);

        // H04: speaker_cfg_scale invalid values rejected; 0.0 vs 1.0 vs 2.0 produce distinct audio
        for bad in [-1.0f32, f32::NAN, f32::INFINITY] {
            assert!(rt.synthesize(
                &Zonos3SynthRequest {
                    text: zonos3_fixture().single_kana.clone(),
                    speaker_cfg_scale: bad,
                    ..Default::default()
                },
                &cancel,
            ).is_err());
        }
        let synth_cfg = |scale: f32| {
            rt.synthesize(
                &Zonos3SynthRequest {
                    text: zonos3_fixture().good_morning.clone(),
                    language: "ja".into(),
                    voice: Zonos3VoiceAssets {
                        voice_name: Some(voice.clone()),
                        speaker_mode: Some("reference".into()),
                        ..Default::default()
                    },
                    speaker_cfg_scale: scale,
                    max_new_frames: Some(16),
                    min_eoa_frames: 16,
                    seed: Some(99),
                    ..Default::default()
                },
                &cancel,
            ).unwrap()
        };
        let a0 = synth_cfg(0.0);
        let a1 = synth_cfg(1.0);
        let a2 = synth_cfg(2.0);
        assert_ne!(a0, a1, "H04: cfg=0.0 must differ from cfg=1.0");
        assert_ne!(a1, a2, "H04: cfg=1.0 must differ from cfg=2.0");
        assert_ne!(a0, a2, "H04: cfg=0.0 must differ from cfg=2.0");
    }

    #[test]
    fn tier1_prefix_ramp_controls_cfg_twin_and_mutual_exclusion() {
        // Geometric chunk ramp: 1, 2, 4, 8, 15, 15...
        let prefill = 3usize;
        let mut emitted = prefill;
        let mut seq = Vec::new();
        for _ in 0..6 {
            let need = Zonos3Runtime::prefix_need(emitted, prefill, 1, 15);
            seq.push(need);
            emitted += need;
        }
        assert_eq!(seq, vec![1, 2, 4, 8, 15, 15]);

        // Controls CFG twin keeps identical cache input while omitting hidden steering (steer_twin=false).
        let lm = test_lm();
        let cancel = AtomicBool::new(false);
        let mut scratch = FfnScratch::default();
        let ids = [1, 8, 2, 8, 5, 1, 5, 3];
        let mut steer = HashMap::new();
        steer.insert(0usize, vec![0.4f32; lm.cfg.dim]);
        let mut primary = LmCache::new(&lm.cfg);
        let mut twin = LmCache::new(&lm.cfg);
        lm.forward(&ids, 4, &mut primary, None, &[], Some(&steer), 1, None, &mut scratch, &cancel, None, true, None).unwrap();
        lm.forward(&ids, 4, &mut twin, None, &[], None, 1, None, &mut scratch, &cancel, None, false, None).unwrap();
        let mut twin_serial = twin.clone();
        let mut primary_serial = primary.clone();
        let row = [2, 8];
        let pair = lm.forward(
            &row, 1, &mut primary, None, &[], Some(&steer), 2, None, &mut scratch, &cancel,
            Some(&mut twin), false, None,
        ).unwrap();
        let exp_p = lm.forward(&row, 1, &mut primary_serial, None, &[], Some(&steer), 1, None, &mut scratch, &cancel, None, true, None).unwrap();
        let exp_t = lm.forward(&row, 1, &mut twin_serial, None, &[], None, 1, None, &mut scratch, &cancel, None, false, None).unwrap();
        assert_eq!(&pair[..exp_p.len()], exp_p.as_slice());
        assert_eq!(&pair[exp_p.len()..], exp_t.as_slice());
        assert_ne!(exp_p, exp_t, "controls_cfg_scale twin must diverge from steered branch");

        // Speaker CFG and controls CFG are mutually exclusive.
        let rt = Zonos3Runtime::new(Zonos3Config { cpu_threads: Some(1), ..Default::default() });
        let bad_req = Zonos3SynthRequest {
            text: "hello".into(),
            speaker_cfg_scale: 1.3,
            controls_cfg_scale: 1.5,
            ..Default::default()
        };
        assert!(rt.synthesize(&bad_req, &cancel).is_err());
    }

    #[test]
    fn tier1_laci_heads_detector_aci_mask_and_control_spans() {
        // Bundled ja head table loads cleanly (non-Japanese companion TTS retired).
        let heads = laci_heads_bank();
        let h = heads.get("ja").expect("missing laci heads for ja");
        assert_eq!(h.heads.len(), 4);
        assert!(h.frames_per_token > 1.5);
        assert!(heads.get("zh").is_none());
        assert!(heads.get("en").is_none());

        // LaciDetector: skip detection, truncation detection, stop_boost done_row, and truncate rollback.
        let opts = Zonos3LaciOptions {
            enabled: true,
            bin_tokens: 4,
            min_stall_frames: 20,
            ..Default::default()
        };
        let mut det = LaciDetector::new(16, 2.0, &opts, 3);
        let mut skip_seen = false;
        // Feed bin 0, skip bin 1 completely, jump straight to bin 2 until bin 2 crosses cover_frac.
        for r in 3..11 {
            assert!(det.observe(r, 1).is_none());
        }
        for r in 11..25 {
            if let Some(fail) = det.observe(r, 9) {
                assert_eq!(fail.kind, LaciFailureKind::Skip);
                assert!(fail.rollback_row >= 3);
                det.truncate(fail.rollback_row);
                skip_seen = true;
                break;
            }
        }
        assert!(skip_seen, "expected LaciDetector to flag skipped bin");
        assert!(det.on_eos(12).is_some_and(|f| f.kind == LaciFailureKind::Truncation));

        // AciCenter monotonic tracking.
        let mut aci = AciCenter::new(2, 16);
        let c1 = aci.update(2.2);
        let c2 = aci.update(3.4);
        let c3 = aci.update(4.1);
        assert!(c1 <= c2 && c2 <= c3 && c3 >= 3);

        // Hard ACI window masking in global attention alters attention distribution strictly inside text keys.
        let lm = test_lm();
        let cancel = AtomicBool::new(false);
        let mut scratch = FfnScratch::default();
        let ids = [5, 1, 5, 2, 5, 3, 5, 4, 5, 5, 5, 6];
        let mut cache_unmasked = LmCache::new(&lm.cfg);
        let mut probe_unmasked = AlignProbeState::new(0, 6, vec![(1, 0)]);
        let l_unmasked = lm.forward(
            &ids, 6, &mut cache_unmasked, None, &[], None, 1, None, &mut scratch, &cancel,
            None, true, Some(&mut probe_unmasked),
        ).unwrap();
        let mut cache_masked = LmCache::new(&lm.cfg);
        let mut probe_masked = AlignProbeState::new(0, 6, vec![(1, 0)]);
        let mut mask_map = HashMap::new();
        mask_map.insert((1usize, 0usize), (0usize, 1usize));
        probe_masked.mask = Some(mask_map);
        let l_masked = lm.forward(
            &ids, 6, &mut cache_masked, None, &[], None, 1, None, &mut scratch, &cancel,
            None, true, Some(&mut probe_masked),
        ).unwrap();
        assert_ne!(l_unmasked, l_masked, "ACI hard window mask must constrain global attention");
        assert!(probe_masked.acc[2..].iter().all(|&p| p == 0.0), "masked-out text keys must get zero weight");
        assert!(probe_masked.acc[..2].iter().sum::<f32>() > 0.0);

        // Control spans: rate-based 3-frame linear ramp + SpanFollower alignment-driven tracking.
        let bank = SteeringBank::load(&Zonos3Config::default(), 1024, 11, 192).unwrap();
        let spans = vec![Zonos3ControlSpan {
            start_char: 0,
            end_char: 4,
            controls: vec![("delivery.whisper".into(), 1.0)],
            frame_range: Some((10, 20)),
        }];
        let span_req = Zonos3SynthRequest {
            text: "hello world".into(),
            language: "en".into(),
            control_spans: spans,
            ..Default::default()
        };
        let resolved = bank.resolve_control_spans(&span_req, "hello world", &[(0, 0), (0, 5), (5, 11), (11, 11)]).unwrap();
        assert_eq!(resolved.len(), 1);
        let mut d_before = HashMap::new();
        SteeringBank::add_span_deltas(&mut d_before, &resolved, 6, None);
        assert!(d_before.is_empty());
        let mut d_ramp = HashMap::new();
        SteeringBank::add_span_deltas(&mut d_ramp, &resolved, 8, None);
        let mut d_mid = HashMap::new();
        SteeringBank::add_span_deltas(&mut d_mid, &resolved, 15, None);
        let ramp_norm = dot_f32_simd(&d_ramp[&19], &d_ramp[&19]).sqrt();
        let mid_norm = dot_f32_simd(&d_mid[&19], &d_mid[&19]).sqrt();
        assert!(ramp_norm > 0.0 && ramp_norm < mid_norm);

        let mut foll = SpanFollower::new(vec![(2, 4)], 1.0, 0.0);
        foll.observe(0, 0);
        assert_eq!(foll.weights(0)[0], 0.0);
        foll.observe(1, 1);
        foll.observe(2, 2);
        assert!(foll.weights(2)[0] > 0.0);
        foll.truncate(1);
        assert_eq!(foll.frames.len(), 1);
    }

    #[test]
    fn tier1_text_extra_rows_pua_scan_and_short_cut() {
        let reg = ShortTextRegistry::global();
        assert_eq!(reg.pause_marker_cp, 0xE004);
        assert!(reg.filler_for("ja").is_some());
        assert!(reg.filler_for("zh").is_none());
        assert!(reg.filler_for("en").is_none());

        // Minimal tokenizer with pure ASCII vocab + BOS/EOS for PUA scanning test.
        let mut vocab = HashMap::new();
        vocab.insert("<|bos|>".to_string(), 0u32);
        vocab.insert("<|eos|>".to_string(), 1u32);
        let byte_to_unicode = build_gpt2_byte_to_unicode();
        for b in 0u8..=127u8 {
            let s: String = std::iter::once(byte_to_unicode[b as usize]).collect();
            vocab.insert(s, 2 + b as u32);
        }
        let tok = Zonos3Tokenizer {
            vocab,
            merges: HashMap::new(),
            special_by_str: Vec::new(),
            byte_to_unicode,
            bos_id: 0,
            eos_id: 1,
        };
        // Graceful degradation when extra rows absent.
        assert!(reg.maybe_wrap_prompt("hi", "ja", &tok, None).is_none());

        // Pure numeric u32 codepoint scanning maps U+E002 and U+E004 cleanly when extra rows exist.
        let extra = TextExtraSpec {
            start_id: Some(8197),
            pause_ids: (0..8).map(|i| 8198 + i).collect(),
        };
        let pua_text = format!("{}hi{}ok", char::from_u32(0xE002).unwrap(), char::from_u32(0xE004).unwrap());
        let (ids, _) = tok.encode_with_bos_eos_and_offsets(&pua_text, Some(&extra));
        assert!(ids.contains(&8197), "missing start marker id 8197 in {ids:?}");
        assert!(ids.contains(&8199), "missing pause marker U+E004 id 8199 in {ids:?}");

        // ShortCut detects silence frame using int8 codebook table after filler entry.
        let mut silent_codes = vec![0i32; 10];
        let mut voiced_codes = vec![0i32; 10];
        for k in 0..10 {
            let row = &reg.weights[k * reg.codebook_size..(k + 1) * reg.codebook_size];
            silent_codes[k] = row.iter().enumerate().max_by_key(|(_, &w)| w).unwrap().0 as i32;
            voiced_codes[k] = row.iter().enumerate().min_by_key(|(_, &w)| w).unwrap().0 as i32;
        }
        let mut sc = ShortCut::new(5, 10);
        for f in 0..24 {
            let codes = if f < 8 { &voiced_codes } else { &silent_codes };
            sc.observe_row(codes);
            if f == 4 {
                sc.observe_reading(f, 5);
            }
        }
        assert!(matches!(sc.decided, Some(ShortCutDecision::Cut(_))), "got {:?}", sc.decided);
    }

    #[test]
    #[ignore = "requires local model weights (run with --release -- --ignored)"]
    fn tier1_real_zonos3_ttfa_decode_context_controls_cfg_and_laci() {
        let Some(model_dir) = discover_zonos3_model_dir(None) else {
            eprintln!("SKIP tier1_real_zonos3: model not found");
            return;
        };
        let rt_before = Zonos3Runtime::new(Zonos3Config {
            model_dir: Some(model_dir.clone()),
            first_chunk_frames: 8,
            stream_chunk_frames: 8,
            stream_codebooks: None,
            ..Default::default()
        });
        rt_before.ensure_loaded().expect("load zonos3 before");
        let rt_after = Zonos3Runtime::new(Zonos3Config {
            model_dir: Some(model_dir),
            first_chunk_frames: 1,
            stream_chunk_frames: 15,
            stream_codebooks: Some(1),
            stream_codebooks_first_only: true,
            ..Default::default()
        });
        rt_after.ensure_loaded().expect("load zonos3 after");
        assert!(rt_after.stats().has_whisper_ja, "bundled whisper_ja.json must load");
        assert_eq!(rt_after.stats().codec_variant, "keep2_plain");

        let voice = rt_after.default_reference_voice(true).unwrap().expect("voice");
        let cancel = AtomicBool::new(false);
        let rev = Arc::new(());

        // Warm prefix cache on both runtimes so TTFA measures steady-state clause-to-audio latency cleanly.
        let mut req_before = Zonos3SynthRequest {
            text: zonos3_fixture().greeting_long.clone(),
            language: "ja".into(),
            voice: Zonos3VoiceAssets {
                voice_name: Some(voice.clone()),
                speaker_mode: Some("reference".into()),
                ..Default::default()
            },
            voice_revision: Some(Arc::clone(&rev)),
            max_new_frames: Some(30),
            min_eoa_frames: 30,
            seed: Some(77),
            ..Default::default()
        };
        let _ = rt_before.synthesize(&req_before, &cancel).unwrap();
        req_before.text = zonos3_fixture().reassure.clone();
        let pcm_before = rt_before.synthesize(&req_before, &cancel).unwrap();
        let st_before = rt_before.stats();

        let mut req_after = Zonos3SynthRequest {
            text: zonos3_fixture().greeting_long.clone(),
            language: "ja".into(),
            voice: Zonos3VoiceAssets {
                voice_name: Some(voice.clone()),
                speaker_mode: Some("reference".into()),
                ..Default::default()
            },
            voice_revision: Some(Arc::clone(&rev)),
            decode_context: true,
            stream_codebooks: Some(1),
            stream_codebooks_first_only: true,
            max_new_frames: Some(30),
            min_eoa_frames: 30,
            seed: Some(77),
            ..Default::default()
        };
        let _ = rt_after.synthesize(&req_after, &cancel).unwrap();
        req_after.text = zonos3_fixture().reassure.clone();
        let mut chunks_after = Vec::new();
        let mut pcm_after = Vec::new();
        rt_after
            .synthesize_stream(&req_after, &cancel, |chunk, _| {
                chunks_after.push(chunk.len());
                pcm_after.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        let st_after = rt_after.stats();
        assert!(st_before.last_prefix_hit && st_after.last_prefix_hit);
        assert!(!pcm_before.is_empty() && !pcm_after.is_empty());
        assert!(pcm_after.iter().all(|v| v.is_finite()));
        assert_eq!(
            chunks_after[0], 1470,
            "first chunk with stream_codebooks=1 + decode_context must emit 1470 samples immediately"
        );
        assert!(
            st_after.last_ttfa_ms < st_before.last_ttfa_ms,
            "expected Tier 1 TTFA ({:.1}ms) < baseline TTFA ({:.1}ms)",
            st_after.last_ttfa_ms,
            st_before.last_ttfa_ms
        );

        // Verify controls_cfg_scale = 1.50 with whisper_ja_dose = 1.8 changes audio vs controls_cfg_scale = 1.0
        // and enforces LACI mutual exclusion.
        let req_w1 = Zonos3SynthRequest {
            text: zonos3_fixture().hello.clone(),
            language: "ja".into(),
            voice: Zonos3VoiceAssets {
                voice_name: Some(voice.clone()),
                speaker_mode: Some("reference".into()),
                ..Default::default()
            },
            whisper_ja_dose: 1.8,
            controls_cfg_scale: 1.0,
            decode_context: true,
            max_new_frames: Some(20),
            min_eoa_frames: 20,
            seed: Some(101),
            ..Default::default()
        };
        let mut req_w15 = req_w1.clone();
        req_w15.controls_cfg_scale = 1.50;
        req_w15.laci.enabled = true; // Must be disabled automatically by CFG mutual exclusion.
        let pcm_w1 = rt_after.synthesize(&req_w1, &cancel).unwrap();
        let pcm_w15 = rt_after.synthesize(&req_w15, &cancel).unwrap();
        let st_w15 = rt_after.stats();
        assert!(!st_w15.last_laci_active, "LACI must stay disabled when controls_cfg_scale=1.50");
        assert!(pcm_w15.iter().all(|v| v.is_finite()) && !pcm_w15.is_empty());
        assert_ne!(pcm_w1, pcm_w15, "controls_cfg_scale=1.50 must produce distinct output from 1.0");

        // Verify native LACI active when CFG == 1.0.
        let req_laci = Zonos3SynthRequest {
            text: zonos3_fixture().good_morning.clone(),
            language: "ja".into(),
            voice: Zonos3VoiceAssets {
                voice_name: Some(voice),
                speaker_mode: Some("reference".into()),
                ..Default::default()
            },
            decode_context: true,
            laci: Zonos3LaciOptions {
                enabled: true,
                ..Default::default()
            },
            max_new_frames: Some(28),
            min_eoa_frames: 20,
            seed: Some(55),
            ..Default::default()
        };
        let pcm_laci = rt_after.synthesize(&req_laci, &cancel).unwrap();
        let st_laci = rt_after.stats();
        assert!(st_laci.last_laci_active, "LACI must activate when CFG == 1.0");
        assert!(pcm_laci.iter().all(|v| v.is_finite()) && !pcm_laci.is_empty());

        eprintln!(
            "TIER1 REAL VERIFY: ttfa_before={:.1}ms ttfa_after={:.1}ms speedup={:.2}x first_chunk_samples={} chunks={:?} laci_active={} laci_retries={} controls_cfg_diff_len={}",
            st_before.last_ttfa_ms,
            st_after.last_ttfa_ms,
            st_before.last_ttfa_ms / st_after.last_ttfa_ms.max(0.1),
            chunks_after[0],
            chunks_after,
            st_laci.last_laci_active,
            st_laci.last_laci_retries,
            pcm_w15.len(),
        );
    }

    #[test]
    fn zonos3_dynamic_safetensors_sizing_catalog_path_and_explicit_lang() {
        assert_eq!(zonos3_catalog_rel_dir(), "tts/zonos3-mini-hf");
        assert!(Zonos3SynthRequest::default().language.is_empty());

        let tmp = std::env::temp_dir().join(format!("zonos3_dyn_vram_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // Build a minimal valid model.safetensors (2 tensors: 1024 B + 4096 B = 5120 B)
        // and voices.safetensors (1 tensor: 768 B) -> exact total 5888 B.
        let write_st = |path: &Path, hdr: &str, payload_len: usize| {
            let hb = hdr.as_bytes();
            let mut buf = Vec::with_capacity(8 + hb.len() + payload_len);
            buf.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            buf.extend_from_slice(hb);
            buf.resize(8 + hb.len() + payload_len, 0u8);
            std::fs::write(path, buf).unwrap();
        };
        write_st(
            &tmp.join("model.safetensors"),
            r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"BF16","shape":[512],"data_offsets":[0,1024]},"b":{"dtype":"F32","shape":[1024],"data_offsets":[1024,5120]}}"#,
            5120,
        );
        write_st(
            &tmp.join("voices.safetensors"),
            r#"{"v":{"dtype":"F32","shape":[192],"data_offsets":[0,768]}}"#,
            768,
        );
        assert_eq!(estimate_zonos3_weight_bytes(&tmp).unwrap(), 5888);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn tight_initial_chunk_ramp_schedule_and_trim_opt_out_config() {
        // Tight 2-4 frame ramp schedules settle smoothly into stream_chunk_frames.
        for (first, expected) in [
            (2usize, vec![2, 2, 4, 8, 15, 15]),
            (3usize, vec![3, 3, 6, 12, 15, 15]),
            (4usize, vec![4, 4, 8, 15, 15, 15]),
        ] {
            let cfg = Zonos3Config::default().with_tight_chunk_ramp(first);
            assert_eq!(cfg.first_chunk_frames, first);
            let prefill = 3usize;
            let mut emitted = prefill;
            let mut seq = Vec::new();
            for chunk_idx in 0..6 {
                let need = Zonos3Runtime::chunk_need(
                    chunk_idx,
                    emitted,
                    prefill,
                    cfg.first_chunk_frames,
                    cfg.stream_chunk_frames,
                    &cfg.initial_chunk_ramp,
                );
                seq.push(need);
                emitted += need;
            }
            assert_eq!(seq, expected, "unexpected tight ramp for first={first}");
        }

        // Empty initial_chunk_ramp preserves legacy geometric prefix_need 100% identically.
        let mut emitted = 3usize;
        let mut legacy = Vec::new();
        for chunk_idx in 0..6 {
            let need = Zonos3Runtime::chunk_need(chunk_idx, emitted, 3, 1, 15, &[]);
            legacy.push(need);
            emitted += need;
        }
        assert_eq!(legacy, vec![1, 2, 4, 8, 15, 15]);

        // Per-request `first_chunk_frames = Some(4)` overrides a configured tight ramp `[2, 2, 4, 8]`.
        let tight2 = Zonos3Config::default().with_tight_chunk_ramp(2);
        let eff_ramp = Zonos3Runtime::resolve_chunk_ramp(None, Some(4), &tight2.initial_chunk_ramp);
        assert!(eff_ramp.is_empty());
        assert_eq!(Zonos3Runtime::chunk_need(0, 3, 3, 4, 15, &eff_ramp), 4);
        assert_eq!(Zonos3Runtime::chunk_need(1, 7, 3, 4, 15, &eff_ramp), 8);
        let inherited = Zonos3Runtime::resolve_chunk_ramp(None, None, &tight2.initial_chunk_ramp);
        assert_eq!(inherited, vec![2, 2, 4, 8]);

        // Reference silence trim defaults enabled and honors both config and per-request opt-out.
        let rt = Zonos3Runtime::new(Zonos3Config::default());
        assert!(rt.reference_trim_config(None).enabled);
        assert!(!rt.reference_trim_config(Some(false)).enabled);
        let rt_off = Zonos3Runtime::new(Zonos3Config {
            trim_reference_silence: false,
            ..Default::default()
        });
        assert!(!rt_off.reference_trim_config(None).enabled);
        assert!(rt_off.reference_trim_config(Some(true)).enabled);
    }

    #[test]
    fn cross_clause_bridge_tail_extract_clamps_to_12_20_frames_and_crossfades_cleanly() {
        let n = 10usize;
        let pad = 4096i32;
        let codebook_size = 4096usize;
        let silence = vec![0i32; n];
        // Build 28 synthetic frames, shear into delay buffer, and extract trailing bridge window.
        let total_frames = 28usize;
        let mut flat = Vec::with_capacity(total_frames * n);
        for f in 0..total_frames {
            for cb in 0..n {
                flat.push(((f * 31 + cb * 7 + 1) % codebook_size) as i32);
            }
        }
        let delay_rows = total_frames + n - 1;
        let delay_buf = shear_rows(&flat, total_frames, n, pad, delay_rows);

        // Requested 16 frames -> returns exact trailing 16 frames matching flat[12..28].
        let (codes16, frames16) = extract_bridge_tail_codes(&BridgeTailExtract {
            delay_buf: &delay_buf,
            delay_rows,
            start_row: 0,
            end_row: total_frames,
            n_codebooks: n,
            pad_id: pad,
            codebook_size,
            silence_frame: &silence,
            target_frames: 16,
        })
        .expect("bridge tail extracted");
        assert_eq!(frames16, 16);
        assert_eq!(codes16.len(), 16 * n);
        assert_eq!(&codes16[..], &flat[12 * n..28 * n]);

        // Clamp bounds: request 4 -> clamps up to 12; request 40 -> clamps down to 20.
        let (_, frames_min) = extract_bridge_tail_codes(&BridgeTailExtract {
            delay_buf: &delay_buf,
            delay_rows,
            start_row: 0,
            end_row: total_frames,
            n_codebooks: n,
            pad_id: pad,
            codebook_size,
            silence_frame: &silence,
            target_frames: 4,
        })
        .expect("clamped min bridge");
        assert_eq!(frames_min, ZONOS3_BRIDGE_MIN_FRAMES);

        let (_, frames_max) = extract_bridge_tail_codes(&BridgeTailExtract {
            delay_buf: &delay_buf,
            delay_rows,
            start_row: 0,
            end_row: total_frames,
            n_codebooks: n,
            pad_id: pad,
            codebook_size,
            silence_frame: &silence,
            target_frames: 40,
        })
        .expect("clamped max bridge");
        assert_eq!(frames_max, ZONOS3_BRIDGE_MAX_FRAMES);

        // Strict speaker identity guard: `(None, None)` revision never bridges across distinct
        // voices or empty voice assets, and different sessions/revisions are rejected cleanly.
        let voice_a = Zonos3VoiceAssets {
            speaker_mode: Some("reference".into()),
            reference_codes: Some((vec![1i32; 20 * n], 20)),
            ..Default::default()
        };
        let voice_b = Zonos3VoiceAssets {
            speaker_mode: Some("reference".into()),
            reference_codes: Some((vec![2i32; 20 * n], 20)),
            ..Default::default()
        };
        let empty_voice = Zonos3VoiceAssets::default();
        assert_eq!(voice_identity_fingerprint(&empty_voice), 0);
        assert_ne!(
            voice_identity_fingerprint(&voice_a),
            voice_identity_fingerprint(&voice_b)
        );
        let entry_no_rev = ClauseBridgeTail {
            session_id: 99,
            revision: None,
            voice_fingerprint: voice_identity_fingerprint(&voice_a),
            codes: codes16.clone(),
            frames: frames16,
        };
        let req_same_voice = Zonos3SynthRequest {
            bridge_session_id: Some(99),
            voice: voice_a.clone(),
            ..Default::default()
        };
        let req_other_voice = Zonos3SynthRequest {
            bridge_session_id: Some(99),
            voice: voice_b,
            ..Default::default()
        };
        let req_other_session = Zonos3SynthRequest {
            bridge_session_id: Some(100),
            voice: voice_a.clone(),
            ..Default::default()
        };
        let req_empty_voice = Zonos3SynthRequest {
            bridge_session_id: Some(99),
            voice: empty_voice,
            ..Default::default()
        };
        assert!(bridge_entry_matches(&entry_no_rev, &req_same_voice));
        assert!(!bridge_entry_matches(&entry_no_rev, &req_other_voice));
        assert!(!bridge_entry_matches(&entry_no_rev, &req_other_session));
        assert!(!bridge_entry_matches(&entry_no_rev, &req_empty_voice));
    }

    #[test]
    #[ignore = "requires local model weights (run with --release -- --ignored)"]
    fn tight_chunk_ramp_codec_overlap_add_seam_continuity_parity() {
        let Some(model_dir) = discover_zonos3_model_dir(None) else {
            eprintln!("SKIP tight_chunk_ramp_codec_overlap_add_seam_continuity_parity: model not found");
            return;
        };
        let rt = Zonos3Runtime::new(
            Zonos3Config {
                model_dir: Some(model_dir),
                ..Default::default()
            }
            .with_tight_chunk_ramp(2),
        );
        rt.ensure_loaded().expect("load zonos3");
        let eng = rt.get_loaded_arc().unwrap();

        let total_frames = 12usize;
        let codes: Vec<i32> = (0..total_frames * 10)
            .map(|i| ((73 * i + 11) % 4096) as i32)
            .collect();
        let full = eng
            .codec
            .decode_full(&codes, total_frames, Some(&rt.pool))
            .expect("full decode");
        let cancel = AtomicBool::new(false);

        for schedule in [&[2usize, 2, 4, 4][..], &[3, 3, 6][..], &[4, 4, 4][..]] {
            let mut st = CodecStreamState::new(&eng.codec);
            let mut streamed = Vec::with_capacity(full.len());
            let mut off = 0usize;
            for (idx, &f) in schedule.iter().enumerate() {
                let is_final = idx + 1 == schedule.len();
                let chunk = eng
                    .codec
                    .decode_stream_chunk(
                        &codes[off * 10..(off + f) * 10],
                        f,
                        is_final,
                        &mut st,
                        Some(&rt.pool),
                        &cancel,
                    )
                    .unwrap();
                streamed.extend_from_slice(&chunk);
                off += f;
            }
            assert_eq!(streamed.len(), full.len(), "schedule {schedule:?} length mismatch");
            let max_diff = full
                .iter()
                .zip(&streamed)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "schedule {schedule:?} seam parity drift max_diff={max_diff}"
            );
        }
    }
}
