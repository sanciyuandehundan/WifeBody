//! Single-organism deeply coupled native brain kernel (`WifeBrainKernel`).
//!
//! Directly owns `Qwen4GpuRunner`, `VramGuard`, `Qwen4Tokenizer`, `ContextStream`,
//! and lock-free `EmotionStateLink` in-process (direct GPU runner path, ZERO
//! 60 MiB CPU shadow GDN/KV buffers, ZERO HTTP/child processes).


mod arch7_controls;
mod assets;
mod aux_branch;
mod client;
mod history;
mod priming;
mod prompt_cache;
#[cfg(test)]
mod gpu_tests;
#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use parking_lot::{Condvar, Mutex, RwLock};
use wife_i18n::Lang;
use wife_infer::qwen4_runner::{GpuStateSnapshot, Qwen4GpuRunner};
use wife_infer::sampler::{LogitTelemetry, SamplingConfig};
use wife_infer::tokenizer::Qwen4Tokenizer;
use wife_infer::types::{ContextLayer, ContextStream, EmotionStateLink, VramMode, NUM_EMOTION_DIMS};
use wife_infer::vision::Qwen4VitWeightsF32;
pub use wife_infer::vram_guard::{VramPoolSizing, DAILY_SLOT_CTX, GAME_SLOT_CTX};
use wife_infer::vram_guard::VramGuard;
use wife_infer::w4m::{ActiveUnionPlan, W4mFile};
use wife_mind::brain::SamplingParams;
use wife_mind::steering::{self, ControlVectorEntry};

use crate::models::catalog::{brain_layout_error, BrainManifest};

use arch7_controls::PendingCvecV2State;
use assets::{
    hash_task_mask, load_union_plan, resolve_cvec_path, resolve_mask_dir,
    resolve_mask_key,
};
pub use prompt_cache::flatten_messages;
use prompt_cache::{AuxPromptCache, Part, PromptCache, ASSISTANT_START};

#[derive(Default)]
struct CallState {
    foreground: usize,
    background: Vec<Arc<AtomicBool>>,
}

struct ForegroundGuard {
    state: Arc<Mutex<CallState>>,
    idle: Arc<Condvar>,
}

impl Drop for ForegroundGuard {
    fn drop(&mut self) {
        let mut st = self.state.lock();
        st.foreground = st.foreground.saturating_sub(1);
        if st.foreground == 0 {
            self.idle.notify_all();
        }
    }
}

struct BackgroundGuard<'a> {
    state: &'a Mutex<CallState>,
    flag: Arc<AtomicBool>,
}

impl Drop for BackgroundGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.state.lock();
        st.background.retain(|f| !Arc::ptr_eq(f, &self.flag));
    }
}

struct Delivery {
    uniform: bool,
    task: String,
    lora: [f32; 4],
    cvec: [f32; 16],
    prompt_len: usize,
}

#[derive(Clone, Copy)]
struct PrefixKeyInput<'a> {
    task: &'a str,
    mask: &'a str,
    adapter: &'a str,
    lora: &'a [f32; 4],
    cv: &'a [f32; 16],
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PrefixCacheKey {
    logical_task: String,
    mask_key: String,
    tier: VramMode,
    mask_hash: u64,
    weight_digest: [u8; 32],
    adapter: String,
    lora_bits: [u32; 4],
    cvec_bits: [u32; 16],
}

impl PrefixCacheKey {
    fn change(&self, next: &Self) -> &'static str {
        if self.weight_digest != next.weight_digest { "weights" }
        else if self.tier != next.tier { "tier" }
        else if self.logical_task != next.logical_task || self.mask_key != next.mask_key { "task" }
        else if self.mask_hash != next.mask_hash { "mask" }
        else if self.adapter != next.adapter { "adapter" }
        else if self.lora_bits != next.lora_bits { "lora" }
        else if self.cvec_bits != next.cvec_bits { "steering" }
        else { "none" }
    }
}

#[derive(Default)]
struct Anchors {
    prepared: Option<priming::PreparedSystem>,
    system: Option<GpuStateSnapshot>,
    tiles: Option<GpuStateSnapshot>,
    history: Option<GpuStateSnapshot>,
    prompt: Option<GpuStateSnapshot>,
    epoch: Option<u64>,
    live_uniform: bool,
}

/// Lightweight in-process GPU runner state held under `WifeBrainKernel::brain`.
/// Owns ONLY token-ID stream tracking, active mask plan, tokenizer, `Qwen4GpuRunner`,
/// and `VramGuard` - zero CPU shadow copies of GPU GDN/KV state.
pub struct BrainCore {
    pub language: String,
    pub vram_mode: VramMode,
    pub stream: ContextStream,
    pub union_plan: ActiveUnionPlan,
    pub emotions: EmotionStateLink,
    pub gdn_surprise_drift_bits: Arc<AtomicU32>,
    asr_prefill_base_len: Option<usize>,
    pub tokenizer: Option<Arc<Qwen4Tokenizer>>,
    pub gpu_runner: Option<Qwen4GpuRunner>,
    pub vram_guard: Option<VramGuard>,
}

impl BrainCore {
    pub fn new(
        language: impl Into<String>,
        vram_mode: VramMode,
        union_plan: ActiveUnionPlan,
        emotions: EmotionStateLink,
    ) -> Self {
        Self {
            language: language.into(),
            vram_mode,
            stream: ContextStream::new(),
            union_plan,
            emotions,
            gdn_surprise_drift_bits: Arc::new(AtomicU32::new(0.0f32.to_bits())),
            asr_prefill_base_len: None,
            tokenizer: None,
            gpu_runner: None,
            vram_guard: None,
        }
    }

    pub fn attach_gpu_runner(&mut self, mut runner: Qwen4GpuRunner) {
        runner.bind_gdn_surprise_drift_handle(Arc::clone(&self.gdn_surprise_drift_bits));
        self.gpu_runner = Some(runner);
    }

    pub fn attach_vram_guard(&mut self, guard: VramGuard) {
        self.vram_guard = Some(guard);
    }

    pub fn set_tokenizer(&mut self, tokenizer: Qwen4Tokenizer) {
        self.tokenizer = Some(Arc::new(tokenizer));
    }

    pub fn gdn_surprise_drift_handle(&self) -> Arc<AtomicU32> {
        Arc::clone(&self.gdn_surprise_drift_bits)
    }

    pub fn append_context_segment(&mut self, layer: ContextLayer, tokens: &[u32]) {
        self.stream.append_segment(layer, tokens);
    }

    pub fn speculative_prefill_asr(&mut self, confirmed_tokens: &[u32]) {
        if self.asr_prefill_base_len.is_none() {
            self.asr_prefill_base_len = Some(self.stream.exact_token_count());
        }
        if let Some(base) = self.asr_prefill_base_len {
            self.stream.truncate_to(base);
        }
        self.stream.append_segment(ContextLayer::L5Sensory, confirmed_tokens);
    }

    pub fn finalize_asr_prefill(&mut self) {
        self.asr_prefill_base_len = None;
    }

    pub fn asr_prefill_base_len(&self) -> Option<usize> {
        self.asr_prefill_base_len
    }

    pub fn replace_plan(&mut self, new_plan: ActiveUnionPlan) {
        self.union_plan = new_plan;
        self.reset_character_state();
    }

    pub fn reset_character_state(&mut self) {
        self.stream = ContextStream::new();
        for i in 0..NUM_EMOTION_DIMS {
            self.emotions.set_emotion(i, 0.0);
        }
        self.gdn_surprise_drift_bits
            .store(0.0f32.to_bits(), Ordering::Release);
        self.asr_prefill_base_len = None;
    }

    pub fn set_vram_mode(&mut self, mode: VramMode) {
        self.vram_mode = mode;
    }
}

/// In-process single-organism native brain kernel implementing `wife_mind::brain::BrainClient`.
pub struct WifeBrainKernel {
    brain: Arc<Mutex<BrainCore>>,
    emotions: EmotionStateLink,
    gdn_surprise_drift_bits: Arc<AtomicU32>,
    cvec_v2_installed: AtomicBool,
    pending_cvec_v2: Mutex<PendingCvecV2State>,
    manifest: Option<BrainManifest>,
    manifest_dir: PathBuf,
    w4m_path: Option<PathBuf>,
    weight_digest: [u8; 32],

    cvec_table: Vec<ControlVectorEntry>,
    current_lang: RwLock<Lang>,
    his_lang: RwLock<Lang>,
    loaded_lang_pair: RwLock<(Lang, Lang)>,
    vram_mode: RwLock<VramMode>,
    daily_slot_ctx: usize,
    slot_ctx: AtomicUsize,
    has_vision: bool,
    vit_weights: RwLock<Option<Arc<Qwen4VitWeightsF32>>>,
    vision_cache: Mutex<wife_infer::vision::VisionCache>,
    calls: Arc<Mutex<CallState>>,
    foreground_idle: Arc<Condvar>,
    vram_sizing: RwLock<VramPoolSizing>,
    last_vram_transition_ms: RwLock<Option<f64>>,
    last_lang_switch_ms: RwLock<Option<f64>>,
    last_logit_telemetry: RwLock<Option<LogitTelemetry>>,
    last_turn_decode_tokens: AtomicUsize,
    speech: Mutex<()>,
    delivery:Mutex<Option<Delivery>>,
    last_prefix_key: Mutex<Option<PrefixCacheKey>>,
    #[cfg(test)]
    reused_prompt_tokens: std::sync::atomic::AtomicUsize,
    prompt_cache: Mutex<PromptCache>,
    aux_prompt_cache: Mutex<AuxPromptCache>,
    anchors: Mutex<Anchors>,
    owner: AtomicUsize,
    queued: AtomicUsize,
    qsa_pin_override: AtomicUsize,
    on_spill: Mutex<Option<wife_infer::vram_guard::EpisodicSpillCallback>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MaskLoadMode {
    ManifestMasks,
    UnmaskedCalibration,
}

impl WifeBrainKernel {
    /// Load native `.w4m` + optional `.w4ple` + `mask_dir` + `.w4cv` + `.w4lora` directly in-process.
    pub fn from_manifest(
        manifest_path: &Path,
        manifest: BrainManifest,
        initial_lang: Lang,
        game_coexist_mode: bool,
    ) -> Result<Self> {
        Self::from_manifest_with_mask_mode(
            manifest_path,
            manifest,
            initial_lang,
            game_coexist_mode,
            MaskLoadMode::ManifestMasks,
        )
    }

    /// Load native `.w4m` in explicit `--unmasked` calibration mode, activating every non-`PrunedDead`
    /// expert in the container (e.g. 256/256 on an unpruned base `.w4m`) while preserving Tier-0
    /// `PrunedDead` hard invariants.
    pub fn from_manifest_unmasked(
        manifest_path: &Path,
        manifest: BrainManifest,
        initial_lang: Lang,
        game_coexist_mode: bool,
    ) -> Result<Self> {
        Self::from_manifest_with_mask_mode(
            manifest_path,
            manifest,
            initial_lang,
            game_coexist_mode,
            MaskLoadMode::UnmaskedCalibration,
        )
    }

    fn from_manifest_with_mask_mode(
        manifest_path: &Path,
        manifest: BrainManifest,
        initial_lang: Lang,
        game_coexist_mode: bool,
        mask_mode: MaskLoadMode,
    ) -> Result<Self> {
        anyhow::ensure!(
            initial_lang == Lang::Ja,
            "non-Japanese companion her_lang is retired; expected ja, got {}",
            initial_lang.code()
        );
        if let Some(err) = brain_layout_error(&manifest, manifest_path) {
            bail!("{err}");
        }
        let manifest_dir = manifest_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let w4m_path = crate::models::catalog::resolve_shared_or_local_asset(
            &manifest_dir,
            &manifest.w4m_model.path,
            "w4m_model.path",
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ple_path = match manifest
            .ple_file
            .as_ref()
            .filter(|f| !f.path.trim().is_empty())
        {
            Some(f) => Some(
                crate::models::catalog::resolve_shared_or_local_asset(
                    &manifest_dir,
                    &f.path,
                    "ple_file.path",
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            ),
            None => None,
        };
        let lang_code = initial_lang.code();
        let his_lang_val = wife_i18n::his().lang();
        let his_code = his_lang_val.code();
        let cvec_path = resolve_cvec_path(&manifest_dir, Some(&manifest), lang_code);
        let mut lora_owned: Vec<PathBuf> = Vec::new();
        for a in manifest.adapters_for_pair(lang_code, his_code) {
            lora_owned.push(
                crate::models::catalog::resolve_relative_asset(&manifest_dir, &a.path, "adapter.path")
                    .map_err(|e| anyhow::anyhow!("{e}"))?,
            );
        }
        let lora_refs: Vec<&Path> = lora_owned.iter().map(PathBuf::as_path).collect();

        let w4m=W4mFile::open(&w4m_path)?;
        let weight_digest = w4m.header.header_blake3;
        let tokenizer=wife_infer::Qwen4Tokenizer::load(&w4m.config_json)?;
        // Pre-warm static vocab bytes + first-byte FSM inverted index once at load time.
        let _ = tokenizer.vocab_byte_index(w4m.header.vocab_size as usize);
        let union_plan = match mask_mode {
            MaskLoadMode::UnmaskedCalibration => {
                wife_infer::w4m::ActiveUnionPlan::unmasked_for_w4m(&w4m, lang_code, his_code)?
            }
            MaskLoadMode::ManifestMasks => {
                let mask_dir = resolve_mask_dir(&manifest_dir, Some(&manifest), lang_code);
                load_union_plan(mask_dir.as_deref(), lang_code, his_code, Some(&w4m.header))?
            }
        };
        let l1_cap = manifest
            .total_l1_cap
            .unwrap_or(steering::DEFAULT_TOTAL_L1_CAP) as f32;
        let emotions = EmotionStateLink::new(l1_cap);
        let mode = if game_coexist_mode {
            VramMode::Game
        } else {
            VramMode::Daily
        };
        let daily_slot_ctx = manifest
            .context_per_slot
            .filter(|&c| c > 0)
            .unwrap_or(DAILY_SLOT_CTX);
        let max_seq_len = daily_slot_ctx;

        let mut core = BrainCore::new(lang_code, mode, union_plan, emotions.clone());
        let load_opts = wife_infer::qwen4_runner::Qwen4LoadOptions {
            ple_companion_path: ple_path.as_deref(),
            cvec_path: cvec_path.as_deref(),
            lora_paths: &lora_refs,
            max_seq_len,
            initial_game: game_coexist_mode,
            with_vision: manifest.has_vision.unwrap_or(true),
        };
        let mut runner = Qwen4GpuRunner::load_opened_w4m(w4m, &core.union_plan, &load_opts)?;
        if !core.union_plan.router_calibration.is_empty() && !runner.has_router_calibration() {
            runner.set_router_calibration(&core.union_plan.router_calibration)?;
        }
        if let Some(ref seka_asset) = manifest.seka_file {
            if !seka_asset.path.trim().is_empty() {
                let seka_path = crate::models::catalog::resolve_relative_asset(
                    &manifest_dir,
                    &seka_asset.path,
                    "seka_file.path",
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?;
                let bundle = wife_infer::load_seka_binary(seka_path)?;
                runner.set_seka_bundle(Some(&bundle))?;
            }
        }
        if let Some(ref mem_asset) = manifest.memory_inception_file {
            if !mem_asset.path.trim().is_empty() {
                let mem_path = crate::models::catalog::resolve_relative_asset(
                    &manifest_dir,
                    &mem_asset.path,
                    "memory_inception_file.path",
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?;
                let bank = wife_infer::load_memory_inception_binary(mem_path)?;
                runner.set_memory_inception_bank(Some(&bank))?;
            }
        }
        if let Some(ref gdn_cfg) = manifest.gdn_deltas {
            if gdn_cfg.enabled {
                runner.set_gdn_deltas_config(Some(gdn_cfg.clone()))?;
            }
        }
        let vit_weights = runner.vit_weights.take();
        let vision_cache = std::mem::take(&mut runner.vision_cache);
        let has_vision = manifest.has_vision.unwrap_or(true) && vit_weights.is_some();
        let derived_vram_sizing = runner.current_vram_sizing();
        core.set_tokenizer(tokenizer);
        core.attach_gpu_runner(runner);
        let active_ctx = if mode == VramMode::Game {
            GAME_SLOT_CTX.min(daily_slot_ctx)
        } else {
            daily_slot_ctx
        };
        let cvec_table = manifest.control_vectors.clone();
        let gdn_surprise_drift_bits = core.gdn_surprise_drift_handle();
        let has_cvec_v2 = core.gpu_runner.as_ref().is_some_and(Qwen4GpuRunner::has_cvec_v2);

        Ok(Self {
            brain: Arc::new(Mutex::new(core)),
            emotions,
            gdn_surprise_drift_bits,
            cvec_v2_installed: AtomicBool::new(has_cvec_v2),
            pending_cvec_v2: Mutex::new(PendingCvecV2State {
                epoch: 0,
                installed: has_cvec_v2,
                weights: None,
            }),
            manifest: Some(manifest),
            manifest_dir,
            w4m_path: Some(w4m_path),
            weight_digest,

            cvec_table,
            current_lang: RwLock::new(initial_lang),
            his_lang: RwLock::new(his_lang_val),
            loaded_lang_pair: RwLock::new((initial_lang, his_lang_val)),
            vram_mode: RwLock::new(mode),
            daily_slot_ctx,
            slot_ctx: AtomicUsize::new(active_ctx),
            has_vision,
            vit_weights: RwLock::new(vit_weights),
            vision_cache: Mutex::new(vision_cache),
            calls: Arc::new(Mutex::new(CallState::default())),
            foreground_idle: Arc::new(Condvar::new()),
            vram_sizing: RwLock::new(derived_vram_sizing),
            last_vram_transition_ms: RwLock::new(None),
            last_lang_switch_ms: RwLock::new(None),
            last_logit_telemetry: RwLock::new(None),
            last_turn_decode_tokens: AtomicUsize::new(0),
            speech:Mutex::new(()),delivery:Mutex::new(None),last_prefix_key:Mutex::new(None),prompt_cache: Mutex::default(), aux_prompt_cache: Mutex::default(), anchors: Mutex::default(),
            owner: AtomicUsize::new(0), queued: AtomicUsize::new(0),
            qsa_pin_override: AtomicUsize::new(arch7_controls::QSA_PIN_AUTO_SENTINEL),
            on_spill: Mutex::new(None),
            #[cfg(test)]
            reused_prompt_tokens: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Construct directly from an initialized `BrainCore` (ideal for tests and custom wiring).
    pub fn from_core(
        core: BrainCore,
        daily_slot_ctx: usize,
        vit_weights: Option<Arc<Qwen4VitWeightsF32>>,
        cvec_table: Vec<ControlVectorEntry>,
    ) -> Self {
        let emotions = core.emotions.clone();
        let mode = core.vram_mode;
        let lang = Lang::try_from_code(&core.language).unwrap_or(Lang::Ja);
        let his_lang_val = wife_i18n::his().lang();
        let active_ctx = if mode == VramMode::Game {
            GAME_SLOT_CTX.min(daily_slot_ctx)
        } else {
            daily_slot_ctx
        };
        let has_vision = vit_weights.is_some();
        let derived_vram_sizing = core
            .gpu_runner
            .as_ref()
            .map(Qwen4GpuRunner::current_vram_sizing)
            .unwrap_or_else(|| {
                VramPoolSizing::from_geometry(
                    10,
                    2,
                    256,
                    daily_slot_ctx,
                    GAME_SLOT_CTX.min(daily_slot_ctx),
                    0,
                    0,
                )
            });
        let gdn_surprise_drift_bits = core.gdn_surprise_drift_handle();
        let has_cvec_v2 = core.gpu_runner.as_ref().is_some_and(Qwen4GpuRunner::has_cvec_v2);
        Self {
            brain: Arc::new(Mutex::new(core)),
            emotions,
            gdn_surprise_drift_bits,
            cvec_v2_installed: AtomicBool::new(has_cvec_v2),
            pending_cvec_v2: Mutex::new(PendingCvecV2State {
                epoch: 0,
                installed: has_cvec_v2,
                weights: None,
            }),
            manifest: None,
            manifest_dir: PathBuf::new(),
            w4m_path: None,
            weight_digest: [0u8; 32],

            cvec_table,
            current_lang: RwLock::new(lang),
            his_lang: RwLock::new(his_lang_val),
            loaded_lang_pair: RwLock::new((lang, his_lang_val)),
            vram_mode: RwLock::new(mode),
            daily_slot_ctx,
            slot_ctx: AtomicUsize::new(active_ctx),
            has_vision,
            vit_weights: RwLock::new(vit_weights),
            vision_cache: Mutex::default(),
            calls: Arc::new(Mutex::new(CallState::default())),
            foreground_idle: Arc::new(Condvar::new()),
            vram_sizing: RwLock::new(derived_vram_sizing),
            last_vram_transition_ms: RwLock::new(None),
            last_lang_switch_ms: RwLock::new(None),
            last_logit_telemetry: RwLock::new(None),
            last_turn_decode_tokens: AtomicUsize::new(0),
            speech:Mutex::new(()),delivery:Mutex::new(None),last_prefix_key:Mutex::new(None),prompt_cache: Mutex::default(), aux_prompt_cache: Mutex::default(), anchors: Mutex::default(),
            owner: AtomicUsize::new(0), queued: AtomicUsize::new(0),
            qsa_pin_override: AtomicUsize::new(arch7_controls::QSA_PIN_AUTO_SENTINEL),
            on_spill: Mutex::new(None),
            #[cfg(test)]
            reused_prompt_tokens: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub fn manifest(&self) -> Option<&BrainManifest> {
        self.manifest.as_ref()
    }

    pub fn emotion_link(&self) -> EmotionStateLink {
        self.emotions.clone()
    }

    /// Lock-free atomic emotion update taking effect on the VERY NEXT GPU token.
    pub fn set_live_emotion(&self, dim: usize, value: f32) {
        self.emotions.set_emotion(dim, value);
    }

    pub fn core(&self) -> Arc<Mutex<BrainCore>> {
        Arc::clone(&self.brain)
    }

    pub fn current_language(&self) -> Lang {
        *self.current_lang.read()
    }

    pub fn his_language(&self) -> Lang {
        *self.his_lang.read()
    }

    pub fn current_vram_mode(&self) -> VramMode {
        *self.vram_mode.read()
    }

    pub fn last_vram_transition_ms(&self) -> Option<f64> {
        *self.last_vram_transition_ms.read()
    }

    pub fn last_lang_switch_ms(&self) -> Option<f64> {
        *self.last_lang_switch_ms.read()
    }

    pub fn set_vram_pool_sizing(&self, sizing: VramPoolSizing) {
        *self.vram_sizing.write() = sizing;
    }

    pub fn vram_telemetry(
        &self,
    ) -> Result<Option<wife_infer::qwen4_runner::RunnerVramTelemetry>, String> {
        let living = self.brain.lock();
        match living.gpu_runner.as_ref() {
            Some(runner) => runner.vram_telemetry().map(Some).map_err(|e| e.to_string()),
            None => Ok(None),
        }
    }

    /// Enable or disable per-layer quantized router-stats accumulation on the live GPU runner.
    pub fn set_router_stats_enabled(&self, enabled: bool) {
        let mut living = self.brain.lock();
        if let Some(runner) = living.gpu_runner.as_mut() {
            runner.set_router_stats_enabled(enabled);
        }
    }

    /// Reset accumulated router stats (keeping recording enabled if already active).
    pub fn reset_router_stats(&self) {
        let mut living = self.brain.lock();
        if let Some(runner) = living.gpu_runner.as_mut() {
            runner.reset_router_stats();
        }
    }

    /// Take the current accumulated router stats and leave a fresh zeroed accumulator when enabled.
    pub fn take_router_stats(&self) -> Option<wife_infer::w4m::RouterStatsAccumulator> {
        let mut living = self.brain.lock();
        living
            .gpu_runner
            .as_mut()
            .and_then(Qwen4GpuRunner::take_router_stats)
    }

    /// Live `.w4m` model identity `(base_model_blake3_hex, hidden_size, moe_intermediate)`.
    pub fn model_metadata(&self) -> Option<(String, usize, usize)> {
        let living = self.brain.lock();
        living
            .gpu_runner
            .as_ref()
            .map(Qwen4GpuRunner::model_metadata)
    }

    /// Arm or disarm opt-in white-box internal-state telemetry (zero overhead when `None`).
    pub fn set_whitebox_trace(
        &self,
        config: Option<wife_infer::qwen4_runner::WhiteboxTraceConfig>,
    ) -> Result<(), String> {
        let mut living = self.brain.lock();
        match living.gpu_runner.as_mut() {
            Some(runner) => runner.set_whitebox_trace(config).map_err(|e| e.to_string()),
            None => Ok(()),
        }
    }

    /// Update per-turn span boundaries (`l1_token_end`, `prompt_token_end`, `step_id`, `task_id`).
    pub fn set_whitebox_span_context(&self, ctx: wife_infer::qwen4_runner::WhiteboxSpanContext) {
        let mut living = self.brain.lock();
        if let Some(runner) = living.gpu_runner.as_mut() {
            runner.set_whitebox_span_context(ctx);
        }
    }

    /// Flush buffered white-box NDJSON telemetry records to disk.
    pub fn flush_whitebox_trace(&self) -> Result<usize, String> {
        let mut living = self.brain.lock();
        match living.gpu_runner.as_mut() {
            Some(runner) => runner.flush_whitebox_trace().map_err(|e| e.to_string()),
            None => Ok(0),
        }
    }

    pub fn set_episodic_spill_callback(&self, cb: wife_infer::vram_guard::EpisodicSpillCallback) {
        *self.on_spill.lock() = Some(cb);
    }

    /// Capture when scheduling archive work. Only a successful durable archive
    /// for this owner may acknowledge this ticket.
    pub fn pending_episodic_spill(&self) -> Option<u64> {
        let living = self.brain.lock();
        match living.gpu_runner.as_ref() {
            Some(runner) => runner.pending_archive(),
            None => living.vram_guard.as_ref()?.pending_archive(),
        }
    }

    pub fn acknowledge_episodic_spill(&self, ticket: u64) -> bool {
        let mut living = self.brain.lock();
        match living.gpu_runner.as_mut() {
            Some(runner) => runner.complete_archive(ticket),
            None => living.vram_guard.as_mut().is_some_and(|guard| guard.complete_archive(ticket)),
        }
    }

    pub fn set_vit_weights(&self, vit: Option<Arc<Qwen4VitWeightsF32>>) {
        *self.vit_weights.write() = vit;
        self.vision_cache.lock().release();
    }

    pub fn count_text_tokens(&self, text: &str) -> usize {
        self.brain
            .lock()
            .tokenizer
            .as_ref()
            .map(|t| t.encode(text).len())
            .unwrap_or(0)
    }

    pub fn count_messages_tokens(&self, messages: &[(String, String)]) -> usize {
        let living = self.brain.lock();
        self.prompt_cache.lock().encode(&living, messages).ids.len()
    }

    pub fn cvec_table(&self) -> &[ControlVectorEntry] {
        &self.cvec_table
    }

    fn prefix_key(&self, core: &BrainCore, input: PrefixKeyInput<'_>) -> PrefixCacheKey {
        PrefixCacheKey {
            logical_task: input.task.to_owned(),
            mask_key: input.mask.to_owned(),
            tier: core.vram_mode,
            mask_hash: hash_task_mask(&core.union_plan, input.mask),
            weight_digest: self.weight_digest,
            adapter: input.adapter.to_owned(),
            lora_bits: input.lora.map(f32::to_bits),
            cvec_bits: input.cv.map(f32::to_bits),
        }
    }

    fn begin_foreground(&self) -> ForegroundGuard {
        let mut st = self.calls.lock();
        st.foreground += 1;
        for flag in &st.background {
            flag.store(true, Ordering::Release);
        }
        ForegroundGuard {
            state: Arc::clone(&self.calls),
            idle: Arc::clone(&self.foreground_idle),
        }
    }

    fn begin_background_preemptible(&self) -> Result<BackgroundGuard<'_>, String> {
        let mut st = self.calls.lock();
        if st.foreground > 0 {
            return Err("preempted by foreground turn".into());
        }
        let flag = Arc::new(AtomicBool::new(false));
        st.background.push(Arc::clone(&flag));
        Ok(BackgroundGuard {
            state: &self.calls,
            flag,
        })
    }

    fn sampling_cfg(s: &SamplingParams, seed: u64) -> SamplingConfig {
        SamplingConfig {
            temperature: s.temperature.max(0.0),
            top_p: s.top_p.clamp(0.01, 1.0),
            min_p: s.min_p.clamp(0.0, 1.0),
            top_k: s.top_k.max(0) as usize,
            dry_multiplier: s.dry_multiplier.max(0.0),
            dry_base: s.dry_base.max(1.0),
            dry_allowed_length: s.dry_allowed_length.max(1),
            presence_penalty: s.presence_penalty,
            repeat_penalty: 1.0,
            seed: s.seed.unwrap_or(seed),
        }
    }

    fn lock_foreground(&self) -> parking_lot::MutexGuard<'_, BrainCore> {
        self.queued.fetch_add(1, Ordering::AcqRel);
        let core = self.brain.lock();
        self.queued.fetch_sub(1, Ordering::AcqRel);
        core
    }

    fn decode_scales(&self) -> [f32; 16] {
        let cv = self.emotions.snapshot_capped_scales();
        if let Some(turn) = self.delivery.lock().as_mut() {
            turn.uniform &= cv.map(f32::to_bits) == turn.cvec.map(f32::to_bits);
        }
        cv
    }
}

fn now_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64
}
