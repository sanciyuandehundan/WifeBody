//! Single-organism deeply coupled native brain kernel (`WifeBrainKernel`).
//!
//! Directly wraps `Arc<Mutex<wife_infer::LivingBrain>>` in-process:
//!   - ZERO HTTP, ZERO OpenAI JSON round-trips, ZERO `llama-server.exe` child process
//!   - Lock-free `Arc<[AtomicU32; 16]>` emotion steering visible on the VERY NEXT token
//!   - Incremental token-level 5-layer consciousness stream (`exact_token_count()` O(1))
//!   - Zero-Copy Prefix Branch (`run_branch_aux_json`) with FSM Forced-Token Fast-Forward
//!   - Route B `subtitle_call()` hard-routed to non-preemptible (`preemptible = false`) branch
//!   - Serialized early-turn reuse and delivered-token rollback
//!   - Zero-copy in-memory `RgbFrame` -> 27-layer ViT + L5 M-RoPE injection
//!   - `cuMem` VMM `Daily144K <-> Game40K` instant switching wired to `gpu_mem` PDH
//!   - Atomic language hot-switch (`zh <-> ja`)

mod history;
mod priming;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use parking_lot::{Condvar, Mutex, RwLock};
use serde_json::json;
use wife_i18n::Lang;
use wife_infer::arch7_seka::{GdnDeltaSConfig, MemoryInceptionBank, SekaBundle, W4CvV2Bundle};
use wife_infer::engine::{
    ContextLayer, EmotionStateLink, LivingBrain, LivingBrainConfig, VramMode,
};
use wife_infer::qwen4_runner::{GpuStateSnapshot, Qwen4GpuRunner};
use wife_infer::grammar::JsonSchemaFsm;
use wife_infer::sampler::{LogitTelemetry, LogitTelemetryAccumulator, SamplerRng, SamplingConfig};
use wife_infer::vision::Qwen4VitWeightsF32;
use wife_infer::vram_guard::GAME_MAX_ACTIVE_TOKENS;
pub use wife_infer::vram_guard::{VramPoolSizing, DAILY_SLOT_CTX, GAME_SLOT_CTX};
use wife_infer::w4m::{ActiveUnionPlan, TaskFamily, TaskId, TaskMaskTable, W4mFile};
use wife_mind::brain::{BrainClient, SamplingParams, TurnRequest};
use wife_mind::steering::{self, ControlVectorEntry, ControlVectorScale};

use crate::engines::models_shelf::{brain_layout_error, BrainManifest};
use crate::engines::traits::{ImageSemantic, RgbFrame, TextCondenser, TextLlm};

#[derive(Debug, Default)]
struct DecodePath {
    steps: usize,
    useful: usize,
    elapsed: std::time::Duration,
}

impl DecodePath {
    fn record(&mut self, useful: usize, elapsed: std::time::Duration) {
        self.steps += 1;
        self.useful += useful;
        self.elapsed += elapsed;
    }

    fn tokens_per_ms(&self) -> f64 {
        if self.elapsed.is_zero() { return 0.0; }
        self.useful as f64 / (1000.0 * self.elapsed.as_secs_f64())
    }
}

#[derive(Debug, Default)]
struct DecodeCosts {
    pair: DecodePath,
    single: DecodePath,
    draft: std::time::Duration,
    accepted: std::time::Duration,
    rejected: std::time::Duration,
    kv: std::time::Duration,
    host: std::time::Duration,
    outside_support: usize,
    ratio_rejected: usize,
    other_rejected: usize,
    accepted_pairs: usize,
    device_pairs: usize,
    unavailable: usize,
}

impl DecodeCosts {
    // Compare cumulative useful output per wall time. Re-measure the
    // slower route logarithmically as the context grows.
    fn choose_pair(&self) -> bool {
        let samples = self.pair.steps + self.single.steps;
        let probes = (samples + 1).ilog2() as usize;
        if self.pair.steps < probes { return true; }
        if self.single.steps < probes { return false; }
        self.pair.elapsed.as_nanos() * self.single.useful as u128
            <= self.single.elapsed.as_nanos() * self.pair.useful as u128
    }

    fn failure(&self, phase: &'static str, err: anyhow::Error) -> String {
        tracing::error!(phase, error = %err, costs = ?self, "native decode failed");
        err.to_string()
    }
}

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
    task:String,
    lora:[f32;4],
    cvec:[f32;16],
    prompt_len:usize,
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

fn hash_task_mask(plan: &ActiveUnionPlan, mask_key: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(&mut h, mask_key.as_bytes());
    let id = TaskId(mask_key.to_string());
    if let Some(rows) = plan.task_router_bias.get(&id) {
        for row in rows.iter() {
            for value in row {
                mix(&mut h, &value.to_le_bytes());
            }
        }
    }
    if let Some(bms) = plan.task_bitmasks.get(&id) {
        for row in bms {
            for &w in row {
                mix(&mut h, &w.to_le_bytes());
            }
        }
    }
    h
}

fn is_foreground_dialogue_task(task: &str) -> bool {
    TaskFamily::is_dialogue(task)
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

#[derive(Default)]
struct PendingCvecV2State {
    epoch: u64,
    installed: bool,
    weights: Option<HashMap<String, f32>>,
}

/// In-process single-organism native brain kernel implementing `wife_mind::brain::BrainClient`.
pub struct WifeBrainKernel {
    brain: Arc<Mutex<LivingBrain>>,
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

impl WifeBrainKernel {
    /// Load native `.w4m` + optional `.w4ple` + `mask_dir` + `.w4cv` + `.w4lora` directly in-process.
    pub fn from_manifest(
        manifest_path: &Path,
        manifest: BrainManifest,
        initial_lang: Lang,
        game_coexist_mode: bool,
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
        let w4m_path = manifest_dir.join(manifest.w4m_model.path.trim());
        let ple_path = manifest
            .ple_file
            .as_ref()
            .filter(|f| !f.path.trim().is_empty())
            .map(|f| manifest_dir.join(f.path.trim()));
        let lang_code = initial_lang.code();
        let his_lang_val = wife_i18n::his().lang();
        let his_code = his_lang_val.code();
        let cvec_path = resolve_cvec_path(&manifest_dir, Some(&manifest), lang_code);
        let lora_owned: Vec<PathBuf> = manifest
            .adapters_for_pair(lang_code, his_code)
            .into_iter()
            .map(|a| manifest_dir.join(a.path.trim()))
            .collect();
        let lora_refs: Vec<&Path> = lora_owned.iter().map(PathBuf::as_path).collect();

        let (mask_dir, game_mask_dir) =
            resolve_daily_and_game_mask_dirs(&manifest_dir, Some(&manifest), lang_code);
        let w4m=W4mFile::open(&w4m_path)?;
        let weight_digest = w4m.header.header_blake3;
        let tokenizer=wife_infer::Qwen4Tokenizer::load(&w4m.config_json)?;
        // Pre-warm static vocab bytes + first-byte FSM inverted index once at load time.
        let _ = tokenizer.vocab_byte_index(w4m.header.vocab_size as usize);
        let union_plan = load_union_plan(mask_dir.as_deref(), lang_code, his_code, Some(&w4m.header))?;
        let game_plan = game_mask_dir
            .as_deref()
            .map(|gd| load_union_plan(Some(gd), lang_code, his_code, Some(&w4m.header)))
            .transpose()?;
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
        let max_seq_len=daily_slot_ctx;
        let mut lb_cfg = LivingBrainConfig::qwen4_35b_daily(lang_code);
        lb_cfg.vram_mode = mode;
        lb_cfg.total_l1_cap = l1_cap;

        let mut living = LivingBrain::new(lb_cfg, union_plan, emotions.clone());
        let mut runner = Qwen4GpuRunner::load_opened_w4m(
            w4m,
            ple_path.as_deref(),
            &living.union_plan,
            game_plan.as_ref(),
            cvec_path.as_deref(),
            &lora_refs,
            max_seq_len,
            game_coexist_mode,
            manifest.has_vision.unwrap_or(true),
        )?;
        let vit_weights = runner.vit_weights.take();
        let vision_cache = std::mem::take(&mut runner.vision_cache);
        let has_vision=manifest.has_vision.unwrap_or(true) && vit_weights.is_some();
        let derived_vram_sizing = runner.current_vram_sizing();
        living.set_tokenizer(tokenizer);
        living.attach_gpu_runner(runner);
        living.install_game_plan(game_plan);
        let active_ctx = if mode == VramMode::Game {
            GAME_SLOT_CTX.min(daily_slot_ctx)
        } else {
            daily_slot_ctx
        };
        let cvec_table = manifest.control_vectors.clone();
        let gdn_surprise_drift_bits = living.gdn_surprise_drift_handle();
        let has_cvec_v2 = living.gpu_runner.as_ref().is_some_and(Qwen4GpuRunner::has_cvec_v2);

        Ok(Self {
            brain: Arc::new(Mutex::new(living)),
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
            speech:Mutex::new(()),delivery:Mutex::new(None),last_prefix_key:Mutex::new(None),prompt_cache: Mutex::default(), aux_prompt_cache: Mutex::default(), anchors: Mutex::default(),
            owner: AtomicUsize::new(0), queued: AtomicUsize::new(0),
            qsa_pin_override: AtomicUsize::new(0),
            on_spill: Mutex::new(None),
            #[cfg(test)]
            reused_prompt_tokens: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Construct directly from an initialized `LivingBrain` (ideal for tests and custom wiring).
    pub fn from_living_brain(
        living: LivingBrain,
        daily_slot_ctx: usize,
        vit_weights: Option<Arc<Qwen4VitWeightsF32>>,
        cvec_table: Vec<ControlVectorEntry>,
    ) -> Self {
        let emotions = living.emotions.clone();
        let mode = living.cfg.vram_mode;
        let lang = Lang::from_code(&living.cfg.language);
        let his_lang_val = wife_i18n::his().lang();
        let active_ctx = if mode == VramMode::Game {
            GAME_SLOT_CTX.min(daily_slot_ctx)
        } else {
            daily_slot_ctx
        };
        let has_vision = vit_weights.is_some();
        let derived_vram_sizing = living
            .gpu_runner
            .as_ref()
            .map(Qwen4GpuRunner::current_vram_sizing)
            .unwrap_or_else(|| {
                VramPoolSizing::from_geometry(
                    living.cfg.num_qsa_layers,
                    living.cfg.n_kv_heads,
                    living.cfg.qsa_head_dim,
                    daily_slot_ctx,
                    GAME_SLOT_CTX.min(daily_slot_ctx),
                    0,
                    0,
                )
            });
        let gdn_surprise_drift_bits = living.gdn_surprise_drift_handle();
        let has_cvec_v2 = living.gpu_runner.as_ref().is_some_and(Qwen4GpuRunner::has_cvec_v2);
        Self {
            brain: Arc::new(Mutex::new(living)),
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
            speech:Mutex::new(()),delivery:Mutex::new(None),last_prefix_key:Mutex::new(None),prompt_cache: Mutex::default(), aux_prompt_cache: Mutex::default(), anchors: Mutex::default(),
            owner: AtomicUsize::new(0), queued: AtomicUsize::new(0),
            qsa_pin_override: AtomicUsize::new(0),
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

    /// Lock-free read of the latest bounded GDN `DeltaS` surprise drift scalar in `[0.0, 1.0]`.
    pub fn last_gdn_surprise_drift(&self) -> f32 {
        let v = f32::from_bits(self.gdn_surprise_drift_bits.load(Ordering::Acquire));
        if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
    }

    pub fn has_cvec_v2_bundle(&self) -> bool {
        self.cvec_v2_installed.load(Ordering::Acquire)
    }

    fn invalidate_prefix_caches_for_arch7(&self) {
        *self.anchors.lock() = Anchors::default();
        *self.prompt_cache.lock() = PromptCache::default();
        *self.aux_prompt_cache.lock() = AuxPromptCache::default();
        self.delivery.lock().take();
        *self.last_prefix_key.lock() = None;
    }

    fn reset_cvec_v2_epoch_and_clear_pending(&self, installed: bool) {
        let mut st = self.pending_cvec_v2.lock();
        st.epoch = st.epoch.wrapping_add(1);
        st.installed = installed;
        st.weights = None;
        self.cvec_v2_installed.store(installed, Ordering::Release);
    }

    fn flush_pending_cvec_v2_weights(&self, runner: &mut Qwen4GpuRunner) {
        if runner.is_branch_in_use() || !runner.has_cvec_v2() {
            return;
        }
        let pending = {
            let mut st = self.pending_cvec_v2.lock();
            if st.installed {
                st.weights.take()
            } else {
                st.weights = None;
                None
            }
        };
        if let Some(weights) = pending {
            if let Err(err) = runner.set_cvec_v2_axis_weights(&weights) {
                tracing::warn!(%err, "deferred .w4cv v2 axis weight upload failed");
            }
        }
    }

    /// Opt-in Arch-7 pass-through: install or clear a `.w4seka` bundle on the live GPU runner.
    pub fn set_seka_bundle(&self, bundle: Option<&SekaBundle>) -> Result<(), String> {
        if let Some(b) = bundle {
            b.validate().map_err(|e| e.to_string())?;
        }
        let mut living = self.brain.lock();
        let Some(runner) = living.gpu_runner.as_mut() else {
            if bundle.is_none() {
                self.invalidate_prefix_caches_for_arch7();
                return Ok(());
            }
            return Err("native GPU runner is not attached".into());
        };
        runner.set_seka_bundle(bundle).map_err(|e| e.to_string())?;
        self.invalidate_prefix_caches_for_arch7();
        Ok(())
    }

    /// Opt-in Arch-7 pass-through: pin the first `tokens` L1 prefix tokens in QSA sparse selection.
    /// `tokens > 0` sets an explicit dialogue pin override (with PASTA `+0.5`); `tokens == 0`
    /// clears the explicit override back to automatic exact system-prompt L1 boundary detection.
    pub fn set_qsa_pin_prefix_tokens(&self, tokens: usize) -> Result<(), String> {
        let mut living = self.brain.lock();
        let Some(runner) = living.gpu_runner.as_mut() else {
            if tokens == 0 {
                self.qsa_pin_override.store(0, Ordering::Release);
                self.invalidate_prefix_caches_for_arch7();
                return Ok(());
            }
            return Err("native GPU runner is not attached".into());
        };
        if runner.is_branch_in_use() {
            return Err("cannot change QSA pin prefix tokens inside an active branch".into());
        }
        self.qsa_pin_override.store(tokens, Ordering::Release);
        runner.set_qsa_pin_prefix_tokens(tokens);
        self.invalidate_prefix_caches_for_arch7();
        Ok(())
    }

    pub(super) fn resolve_dialogue_l1_pin_tokens(&self, system_end: usize, limit: usize) -> usize {
        let explicit = self.qsa_pin_override.load(Ordering::Acquire);
        if explicit > 0 {
            explicit.min(limit)
        } else {
            system_end.min(limit)
        }
    }

    /// Opt-in Arch-7 pass-through: enable or disable 30L GDN 64K DeltaS/DASC surprise prior.
    pub fn set_gdn_deltas_config(&self, cfg: Option<GdnDeltaSConfig>) -> Result<(), String> {
        if let Some(ref c) = cfg {
            if c.enabled {
                c.validate().map_err(|e| e.to_string())?;
            }
        }
        let mut living = self.brain.lock();
        let Some(runner) = living.gpu_runner.as_mut() else {
            let disable = cfg.as_ref().is_none_or(|c| !c.enabled);
            if disable {
                self.gdn_surprise_drift_bits
                    .store(0.0f32.to_bits(), Ordering::Release);
                self.invalidate_prefix_caches_for_arch7();
                return Ok(());
            }
            return Err("native GPU runner is not attached".into());
        };
        runner
            .set_gdn_deltas_config(cfg)
            .map_err(|e| e.to_string())?;
        self.invalidate_prefix_caches_for_arch7();
        Ok(())
    }

    /// Opt-in Arch-7 pass-through: install or clear a `< 2 MiB` `.w4mem` Memory Inception bank.
    pub fn set_memory_inception_bank(
        &self,
        bank: Option<&MemoryInceptionBank>,
    ) -> Result<(), String> {
        if let Some(b) = bank {
            b.validate().map_err(|e| e.to_string())?;
        }
        let mut living = self.brain.lock();
        let Some(runner) = living.gpu_runner.as_mut() else {
            if bank.is_none() {
                self.invalidate_prefix_caches_for_arch7();
                return Ok(());
            }
            return Err("native GPU runner is not attached".into());
        };
        runner
            .set_memory_inception_bank(bank)
            .map_err(|e| e.to_string())?;
        self.invalidate_prefix_caches_for_arch7();
        Ok(())
    }

    /// Opt-in Arch-7 pass-through: install or clear a unified `.w4cv` v1/v2 bundle.
    pub fn set_cvec_v2_bundle(&self, bundle: Option<&W4CvV2Bundle>) -> Result<(), String> {
        if let Some(b) = bundle {
            let expected = (b.header.num_layers as usize)
                .checked_mul(b.header.num_channels as usize)
                .and_then(|v| v.checked_mul(b.header.hidden_size as usize));
            if b.axis_names.len() != b.header.num_channels as usize
                || expected != Some(b.vectors.len())
                || !b.vectors.iter().all(|v| v.is_finite())
            {
                return Err("invalid .w4cv v2 bundle shape or non-finite vectors".into());
            }
        }
        let mut living = self.brain.lock();
        let Some(runner) = living.gpu_runner.as_mut() else {
            if bundle.is_none() {
                self.reset_cvec_v2_epoch_and_clear_pending(false);
                self.invalidate_prefix_caches_for_arch7();
                return Ok(());
            }
            return Err("native GPU runner is not attached".into());
        };
        runner
            .set_cvec_v2_bundle(bundle)
            .map_err(|e| e.to_string())?;
        let installed = runner.has_cvec_v2();
        self.reset_cvec_v2_epoch_and_clear_pending(installed);
        self.invalidate_prefix_caches_for_arch7();
        Ok(())
    }

    /// Opt-in Arch-7 pass-through: update functional `.w4cv v2` axis weights without blocking
    /// active foreground decode or recapturing CUDA Graphs. Guarded by `PendingCvecV2State::epoch`
    /// so stale updates never overwrite a newly installed bundle or survive language/character switches.
    pub fn set_cvec_v2_axis_weights(&self, weights: &HashMap<String, f32>) -> Result<(), String> {
        for (name, &w) in weights {
            if !w.is_finite() {
                return Err(format!("non-finite .w4cv v2 axis weight for '{name}'"));
            }
        }
        let observed_epoch = {
            let st = self.pending_cvec_v2.lock();
            if !st.installed {
                return Err("no .w4cv v2 bundle installed".into());
            }
            st.epoch
        };
        self.apply_or_buffer_cvec_v2_axis_weights(weights, observed_epoch)
    }

    fn apply_or_buffer_cvec_v2_axis_weights(
        &self,
        weights: &HashMap<String, f32>,
        expected_epoch: u64,
    ) -> Result<(), String> {
        if let Some(mut living) = self.brain.try_lock() {
            if let Some(runner) = living.gpu_runner.as_mut() {
                if !runner.is_branch_in_use() {
                    let merged = {
                        let mut st = self.pending_cvec_v2.lock();
                        if !st.installed || st.epoch != expected_epoch {
                            return Ok(());
                        }
                        let mut m = st.weights.take().unwrap_or_default();
                        for (k, &v) in weights {
                            m.insert(k.clone(), v);
                        }
                        m
                    };
                    return runner
                        .set_cvec_v2_axis_weights(&merged)
                        .map_err(|e| e.to_string());
                }
            }
        }
        let mut st = self.pending_cvec_v2.lock();
        if !st.installed || st.epoch != expected_epoch {
            return Ok(());
        }
        let map = st.weights.get_or_insert_with(HashMap::new);
        for (k, &v) in weights {
            map.insert(k.clone(), v);
        }
        Ok(())
    }

    pub fn living_brain(&self) -> Arc<Mutex<LivingBrain>> {
        Arc::clone(&self.brain)
    }

    pub fn current_language(&self) -> Lang {
        *self.current_lang.read()
    }

    pub fn his_language(&self) -> Lang {
        *self.his_lang.read()
    }

    pub fn set_his_language(&self, his: Lang) {
        let her = *self.current_lang.read();
        if let Err(e) = self.switch_language_pair(her, his) {
            tracing::warn!(%e, ?his, "set_his_language plan rebuild failed");
            // Never silently leave stale loaded_lang_pair pretending the new his_lang is active!
        }
    }

    pub fn switch_language_pair(&self, her: Lang, his: Lang) -> Result<(), String> {
        if her != Lang::Ja {
            return Err(format!(
                "non-Japanese companion her_lang is retired; expected ja, got {}",
                her.code()
            ));
        }
        let t0 = Instant::now();
        // Wait for active foreground turns to drain before atomic state swap.
        let mut st = self.calls.lock();
        for flag in &st.background {
            flag.store(true, Ordering::Release);
        }
        while st.foreground > 0 {
            self.foreground_idle.wait(&mut st);
        }
        drop(st);

        let her_code = her.code();
        let his_code = his.code();
        let (mask_dir, game_mask_dir) =
            resolve_daily_and_game_mask_dirs(&self.manifest_dir, self.manifest.as_ref(), her_code);
        let _lease = self.speech.lock();
        self.owner.fetch_add(1, Ordering::AcqRel);
        let mut living = self.brain.lock();
        if *self.loaded_lang_pair.read() == (her, his) {
            // A character change within a language pair keeps both resident mask
            // tables intact, including whichever tier is currently on the GPU.
            if let Some(runner) = living.gpu_runner.as_mut() {
                runner.reset_state().map_err(|e| e.to_string())?;
                runner.retire_owner();
            }
            living.reset_character_state();
            let has_v2 = living
                .gpu_runner
                .as_ref()
                .is_some_and(Qwen4GpuRunner::has_cvec_v2);
            self.reset_cvec_v2_epoch_and_clear_pending(has_v2);
            self.qsa_pin_override.store(0, Ordering::Release);
            *self.anchors.lock() = Anchors::default();
            *self.prompt_cache.lock() = PromptCache::default();
            *self.aux_prompt_cache.lock() = AuxPromptCache::default();
            self.delivery.lock().take();
            *self.last_prefix_key.lock() = None;
            *self.last_lang_switch_ms.write() = Some(t0.elapsed().as_secs_f64() * 1000.0);
            return Ok(());
        }
        let file = self
            .w4m_path
            .as_ref()
            .map(W4mFile::open)
            .transpose()
            .map_err(|e| e.to_string())?;
        let header = file.as_ref().map(|f| &f.header);
        let new_plan = load_union_plan(
            mask_dir.as_deref(),
            her_code,
            his_code,
            header,
        )
        .map_err(|e| e.to_string())?;
        let new_game_plan = game_mask_dir
            .as_deref()
            .map(|gd| load_union_plan(Some(gd), her_code, his_code, header))
            .transpose()
            .map_err(|e| e.to_string())?;
        let cvec_path = resolve_cvec_path(&self.manifest_dir, self.manifest.as_ref(), her_code);
        if let Some(r) = living.gpu_runner.as_mut() {
            if let (Some(file), Some(m)) = (&file, &self.manifest) {
                let paths: Vec<_> = m
                    .adapters_for_pair(her_code, his_code)
                    .into_iter()
                    .map(|a| self.manifest_dir.join(a.path.trim()))
                    .collect();
                let refs: Vec<_> = paths.iter().map(PathBuf::as_path).collect();
                r.switch_language_assets(file, &new_plan, new_game_plan.as_ref(), &refs, cvec_path.as_deref())
                    .map_err(|e| e.to_string())?;
            } else {
                r.switch_task_masks(&new_plan).map_err(|e| e.to_string())?;
                r.reset_state().map_err(|e| e.to_string())?;
                r.retire_owner();
            }
        }
        let has_v2 = living
            .gpu_runner
            .as_ref()
            .is_some_and(Qwen4GpuRunner::has_cvec_v2);
        self.reset_cvec_v2_epoch_and_clear_pending(has_v2);
        self.qsa_pin_override.store(0, Ordering::Release);
        *self.anchors.lock() = Anchors::default();
        *self.prompt_cache.lock() = PromptCache::default();
        *self.aux_prompt_cache.lock() = AuxPromptCache::default();
        living.switch_language(her_code, new_plan);
        living.install_game_plan(new_game_plan);
        self.delivery.lock().take();
        *self.last_prefix_key.lock() = None;
        *self.current_lang.write() = her;
        *self.his_lang.write() = his;
        *self.loaded_lang_pair.write() = (her, his);
        *self.last_lang_switch_ms.write() = Some(t0.elapsed().as_secs_f64() * 1000.0);
        Ok(())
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
        self.brain.lock().tokenizer.encode(text).len()
    }

    pub fn count_messages_tokens(&self, messages: &[(String, String)]) -> usize {
        let living = self.brain.lock();
        self.prompt_cache.lock().encode(&living, messages).ids.len()
    }

    pub fn sync_control_vectors(&self, scales: &[ControlVectorScale]) {
        self.write_control_vectors(&self.emotions, scales);
    }

    fn write_control_vectors(&self, target: &EmotionStateLink, scales: &[ControlVectorScale]) {
        for i in 0..wife_infer::engine::NUM_EMOTION_DIMS {
            target.set_emotion(i, 0.0);
        }
        for cv in scales {
            if let Some(dim) = self.cvec_table.get(cv.id)
                .and_then(|entry| steering::emotion_dim_index(&entry.emotion))
            {
                target.set_emotion(dim, cv.scale);
            }
        }
    }

    fn prefix_key(
        &self, living: &LivingBrain, task: &str, mask: &str, adapter: &str,
        lora: &[f32; 4], cv: &[f32; 16],
    ) -> PrefixCacheKey {
        PrefixCacheKey {
            logical_task: task.to_owned(),
            mask_key: mask.to_owned(),
            tier: living.cfg.vram_mode,
            mask_hash: hash_task_mask(&living.union_plan, mask),
            weight_digest: self.weight_digest,
            adapter: adapter.to_owned(),
            lora_bits: lora.map(f32::to_bits),
            cvec_bits: cv.map(f32::to_bits),
        }
    }

    fn resolve_task_name<'a>(&self, req: &'a TurnRequest, default_task: &'a str) -> String {
        if !req.task_id.trim().is_empty() {
            return req.task_id.trim().to_string();
        }
        if default_task == "speech" {
            return format!("speech_{}", self.current_lang.read().code());
        }
        default_task.to_string()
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
            top_k: s.top_k.max(0) as usize,
            dry_multiplier: s.dry_multiplier.max(0.0),
            dry_base: s.dry_base.max(1.0),
            dry_allowed_length: s.dry_allowed_length.max(1),
            presence_penalty: s.presence_penalty,
            repeat_penalty: 1.0,
            seed,
        }
    }

    /// Strongly typed hard-gated LoRA slot activation:
    ///   - Completely forbids `binding == "all"`.
    ///   - `LoraFamily::Think`: allowed on ALL Family A tasks (`speech`/`vision`/`act`/`profile`/`reflect`/`episodic_bridge`),
    ///     HARD-BLOCKED from `Listen` and `Subtitle`.
    ///   - `LoraFamily::SpeechPersona`: ONLY dialogue tasks (`speech`/`speech_*`/`vision`/`vision_*`); NEVER attached to structured `Think`, `Listen`, or `Subtitle`.
    ///   - `Subtitle` family: HARD-ZEROES all non-`Subtitle` slots.
    ///   - `Listen` family: HARD-ZEROES all non-`ListenHis` slots.
    fn lora_scales_for_task(&self, adapter: &str, task: &str) -> [f32; 4] {
        let mut scales = [0.0f32; 4];
        if adapter == "base" {
            return scales;
        }
        let task_fam = TaskFamily::from_task_name(task);
        if let Some(manifest) = &self.manifest {
            let her = self.current_language().code();
            let his = self.his_language().code();
            for (i, spec) in manifest.adapters_for_pair(her, his).iter().take(4).enumerate() {
                let Some(lora_fam) = spec.family_resolved() else {
                    continue; // Hard-block unknown or "all" bindings!
                };
                if !lora_fam.allows_task(task) {
                    continue;
                }
                // Extra explicit defense-in-depth per family
                match task_fam {
                    TaskFamily::Subtitle if lora_fam != wife_infer::w4m::LoraFamily::Subtitle => continue,
                    TaskFamily::Listen if lora_fam != wife_infer::w4m::LoraFamily::ListenHis => continue,
                    TaskFamily::Think
                        if !TaskFamily::is_dialogue(task)
                            && lora_fam == wife_infer::w4m::LoraFamily::SpeechPersona => continue,
                    _ => {}
                }
                scales[i] = 1.0;
            }
        }
        scales
    }

    fn lora_scales(&self, req: &TurnRequest, task: &str) -> [f32; 4] {
        self.lora_scales_for_task(&req.adapter, task)
    }

    pub fn describe_camera_rgb(
        &self,
        width: u32,
        height: u32,
        rgb: &[u8],
        prompt: &str,
        schema: serde_json::Value,
    ) -> Result<String, String> {
        self.describe_observation(width, height, rgb, prompt, schema)
    }

    pub fn describe_observation(
        &self, width: u32, height: u32, rgb: &[u8], prompt: &str, schema: serde_json::Value,
    ) -> Result<String, String> {
        let guard = self.begin_background_preemptible()?;
        let owner = self.owner.load(Ordering::Acquire);
        let cancelled = || guard.flag.load(Ordering::Acquire) || owner != self.owner.load(Ordering::Acquire);
        let vit = self.vit_weights.read().clone().ok_or_else(|| {
            wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcNativeVisionUnavail).into_string()
        })?;
        let frame = wife_infer::RgbFrameView::new(width, height, rgb).map_err(|e| e.to_string())?;
        // ViT owns a separate stream and immutable weights. Never hold the
        // language runner while encoding the frame.
        if cancelled() { return Err("preempted by foreground turn".into()); }
        let span = self.vision_cache.lock().encode(
            &vit, frame, self.current_vram_mode() == VramMode::Daily, &cancelled,
        ).map_err(|e| e.to_string())?;
        if cancelled() { return Err("preempted by foreground turn".into()); }
        let mut living = self.brain.lock();
        if cancelled() { return Err("preempted by foreground turn".into()); }
        let (wire, position) = image_prompt(&living.tokenizer, &[("user".into(), prompt.into())])?;
        let task = resolve_mask_key(&living.union_plan, "vision",
            self.current_language().code(), self.his_language().code());
        let lora = self.lora_scales_for_task("vision", "vision");
        let out = living.run_branch(
            TaskId(task), &wire.ids, &schema, &SamplingConfig::greedy(), true, true, cancelled,
            wife_mind::brain::RUNAWAY_MAX_TOKENS, &lora, Some((position, &span)),
        ).map_err(|e| e.to_string())?;
        if out.preempted || cancelled() { return Err("preempted by foreground turn".into()); }
        Ok(out.text)
    }

    fn lock_foreground(&self) -> parking_lot::MutexGuard<'_, LivingBrain> {
        self.queued.fetch_add(1, Ordering::AcqRel);
        let living = self.brain.lock();
        self.queued.fetch_sub(1, Ordering::AcqRel);
        living
    }

    fn decode_scales(&self) -> [f32; 16] {
        let cv = self.emotions.snapshot_capped_scales();
        if let Some(turn) = self.delivery.lock().as_mut() {
            turn.uniform &= cv.map(f32::to_bits) == turn.cvec.map(f32::to_bits);
        }
        cv
    }

    fn execute_aux_branch(
        &self,
        req: &TurnRequest,
        task_name: String,
        preemptible: bool,
        cancel: &AtomicBool,
    ) -> Result<String, String> {
        let is_subtitle = TaskFamily::from_task_name(&task_name) == TaskFamily::Subtitle;
        let owner = self.owner.load(Ordering::Acquire);
        let _bg_guard = if preemptible && !is_subtitle {
            Some(self.begin_background_preemptible()?)
        } else {
            None
        };
        let preempt_flag = _bg_guard.as_ref().map(|g| g.flag.as_ref());

        let cancelled = || owner != self.owner.load(Ordering::Acquire)
            || cancel.load(Ordering::Acquire)
            || preempt_flag.is_some_and(|f| f.load(Ordering::Acquire));
        if cancelled() {
            return Err("preempted by foreground turn".into());
        }
        let seed = now_seed();
        let sampling = Self::sampling_cfg(&req.sampling, seed);
        let schema = req.schema.clone().unwrap_or_else(|| {
            json!({
                "type": "object",
                "required": ["text"],
                "additionalProperties": false,
                "properties": {
                    "text": { "type": "string" }
                }
            })
        });

        let program = JsonSchemaFsm::try_compile(&schema).map_err(|e| e.to_string())?;
        let mut progress = wife_infer::engine::BranchProgress::from_program(program.clone(), seed);
        let pause = || cancelled() || (is_subtitle && self.queued.load(Ordering::Acquire) > 0);
        let mut living = self.brain.lock();
        let suffix_tokens = self.aux_prompt_cache.lock().encode(&living, &req.messages);
        let mut tier = living.cfg.vram_mode;
        loop {
            if tier != living.cfg.vram_mode {
                tier = living.cfg.vram_mode;
                progress = wife_infer::engine::BranchProgress::from_program(program.clone(), seed);
            }
            if cancelled() { return Err("cancelled".into()); }
            let lora = self.lora_scales(req, &task_name);
            let mask = resolve_mask_key(&living.union_plan, &task_name,
                self.current_language().code(), self.his_language().code());
            // Zero-Copy Prefix Branching (`with_branch(false)`): when a non-subtitle aux task
            // shares the exact live GPU consciousness-stream prefix, fork directly at `seq_pos`
            // and prefill ONLY the diverging suffix tokens with zero KV copy!
            let live_shared = if !is_subtitle && req.images.is_empty() {
                let committed_len = living
                    .asr_prefill_base_len()
                    .unwrap_or_else(|| living.stream.exact_token_count());
                let runner_ready = living.gpu_runner.as_ref().is_some_and(|r| {
                    committed_len > 0 && r.seq_pos == committed_len
                });
                if runner_ready && suffix_tokens.len() >= committed_len {
                    let live_tokens: Vec<u32> = living
                        .stream
                        .layers
                        .iter()
                        .flatten()
                        .take(committed_len)
                        .copied()
                        .collect();
                    if suffix_tokens[..committed_len] == live_tokens[..] {
                        Some(committed_len)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let (branch_tokens, isolated) = match live_shared {
                Some(prefix_len) => (&suffix_tokens[prefix_len..], false),
                None => (suffix_tokens.as_slice(), true),
            };
            let res = living.run_branch_slice(&task_name, &mask, branch_tokens, &schema, &sampling,
                isolated, pause, req.max_tokens, &lora, None, &mut progress).map_err(|e| e.to_string())?;
            if cancelled() { return Err("cancelled".into()); }
            if !res.preempted { return Ok(res.text); }
            if !is_subtitle { return Err("preempted by foreground turn".into()); }
            parking_lot::MutexGuard::unlock_fair(living);
            living = self.brain.lock();
        }
    }

    fn execute_aux_branch_free(
        &self,
        req: &TurnRequest,
        logical_task: String,
        preemptible: bool,
        cancel: &AtomicBool,
    ) -> Result<String, String> {
        let owner = self.owner.load(Ordering::Acquire);
        let is_subtitle = TaskFamily::from_task_name(&logical_task) == TaskFamily::Subtitle;
        let eff_preemptible = if is_subtitle { false } else { preemptible };
        let _bg_guard = if eff_preemptible {
            Some(self.begin_background_preemptible()?)
        } else {
            None
        };
        let preempt_flag = _bg_guard.as_ref().map(|g| g.flag.as_ref());
        let cancelled = || owner != self.owner.load(Ordering::Acquire)
            || cancel.load(Ordering::Acquire) || preempt_flag.is_some_and(|f| f.load(Ordering::Acquire));
        if eff_preemptible && cancelled() {
            return Err("preempted by foreground turn".into());
        }
        let sampling = Self::sampling_cfg(&req.sampling, now_seed());
        sampling.validate().map_err(|e| e.to_string())?;
        let mut rng = SamplerRng::new(sampling.seed);
        let mut living = self.brain.lock();
        let suffix_tokens = self.aux_prompt_cache.lock().encode(&living, &req.messages);
        let lora = self.lora_scales(req, &logical_task);
        let her = self.current_language().code();
        let his = self.his_language().code();
        let mask_key = resolve_mask_key(&living.union_plan, &logical_task, her, his);
        let tokenizer = Arc::clone(&living.tokenizer);
        let mut decoder = tokenizer.new_stream_decoder();
        let zero_cvec = [0.0f32; wife_infer::engine::NUM_EMOTION_DIMS];
        let live_shared = if !is_subtitle && req.images.is_empty() {
            let committed_len = living
                .asr_prefill_base_len()
                .unwrap_or_else(|| living.stream.exact_token_count());
            let runner_ready = living.gpu_runner.as_ref().is_some_and(|r| {
                committed_len > 0 && r.seq_pos == committed_len
            });
            if runner_ready && suffix_tokens.len() >= committed_len {
                let live_tokens: Vec<u32> = living
                    .stream
                    .layers
                    .iter()
                    .flatten()
                    .take(committed_len)
                    .copied()
                    .collect();
                if suffix_tokens[..committed_len] == live_tokens[..] {
                    Some(committed_len)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let runner = living.gpu_runner.as_mut().ok_or("missing GPU runner")?;
        let mut out = String::new();
        let completed = if let Some(prefix_len) = live_shared {
            let tail = &suffix_tokens[prefix_len..];
            runner
                .with_branch(false, |r| {
                    if !tail.is_empty()
                        && !r.prefill_interruptible(tail, &mask_key, false, &zero_cvec, &lora, &cancelled)?
                    {
                        return Ok(false);
                    }
                    let mut generated_history: Vec<u32> = Vec::new();
                    let budget = wife_infer::generation_budget(req.max_tokens, r.seq_pos, r.context_limit());
                    if budget == 0 { anyhow::bail!("no generation context remains"); }
                    for _ in 0..budget {
                        if cancelled() { return Ok(false); }
                        let tok = r.sample_last_logits_gpu(&sampling, &mut rng, &generated_history, None)?;
                        if tok == tokenizer.special.im_end || tok == tokenizer.special.ple_eos {
                            break;
                        }
                        generated_history.push(tok);
                        let piece = decoder.push_token(&tokenizer, tok);
                        if !piece.is_empty() {
                            out.push_str(&piece);
                        }
                        if r.seq_pos < r.context_limit() {
                            r.forward_tokens_graphed_noread(&[tok], &mask_key, false, &zero_cvec, &lora)?;
                        } else {
                            break;
                        }
                    }
                    Ok(true)
                })
                .map(Some)
                .map_err(|e| e.to_string())?
        } else {
            let boundary = task_boundary(&suffix_tokens, tokenizer.special.im_start);
            runner
                .with_task_branch(&logical_task, &mask_key, &lora, &suffix_tokens, boundary, &cancelled, |r| {
                    let mut generated_history: Vec<u32> = Vec::new();
                    let budget = wife_infer::generation_budget(req.max_tokens, r.seq_pos, r.context_limit());
                    if budget == 0 { anyhow::bail!("no generation context remains"); }
                    for _ in 0..budget {
                        if cancelled() { return Ok(false); }
                        let tok = r.sample_last_logits_gpu(&sampling, &mut rng, &generated_history, None)?;
                        if tok == tokenizer.special.im_end || tok == tokenizer.special.ple_eos {
                            break;
                        }
                        generated_history.push(tok);
                        let piece = decoder.push_token(&tokenizer, tok);
                        if !piece.is_empty() {
                            out.push_str(&piece);
                        }
                        if r.seq_pos < r.context_limit() {
                            r.forward_tokens_graphed_noread(&[tok], &mask_key, false, &zero_cvec, &lora)?;
                        } else {
                            break;
                        }
                    }
                    Ok(true)
                })
                .map_err(|e| e.to_string())?
        };
        if completed != Some(true) {
            return Err("preempted by foreground turn".into());
        }
        Ok(out)
    }
}

impl BrainClient for WifeBrainKernel {
    fn speech_prefix_cache(&self) -> Option<&dyn wife_mind::brain::SpeechPrefixCache> {
        Some(self)
    }

    fn pending_episodic_spill(&self) -> Option<u64> {
        WifeBrainKernel::pending_episodic_spill(self)
    }
    fn acknowledge_episodic_spill(&self, ticket: u64) -> bool {
        WifeBrainKernel::acknowledge_episodic_spill(self, ticket)
    }

    fn feeling_enabled(&self) -> bool {
        true
    }

    fn is_native_kernel(&self) -> bool {
        true
    }

    fn has_vision(&self) -> bool {
        self.has_vision && self.vit_weights.read().is_some()
    }

    fn serves(&self, adapter: &str) -> bool {
        if matches!(
            adapter,
            "base"
                | "speech"
                | "hands"
                | "listen"
                | "act"
                | "subtitle"
                | "profile"
                | "reflect"
                | "episodic_bridge"
                | "vision"
                | "blind"
                | "calculator"
        ) {
            return true;
        }
        self.manifest
            .as_ref()
            .is_some_and(|m| m.adapters.iter().any(|a| a.name == adapter))
    }

    fn exact_token_count(&self) -> Option<usize> {
        Some(self.brain.lock().stream.exact_token_count())
    }

    fn slot_context(&self) -> Option<usize> {
        Some(self.slot_ctx.load(Ordering::Acquire))
    }

    fn append_context_segment(&self, layer: u8, text: &str) {
        if text.is_empty() {
            return;
        }
        let ctx_layer = match layer {
            0 => ContextLayer::L1Immutable,
            1 => ContextLayer::L2Capability,
            2 => ContextLayer::L3ProfileBridge,
            3 => ContextLayer::L4History,
            _ => ContextLayer::L5Sensory,
        };
        let mut living = self.brain.lock();
        self.last_prefix_key.lock().take();
        self.delivery.lock().take();
        let toks = living.tokenizer.encode(text);
        living.append_context_segment(ctx_layer, &toks);
    }

    fn speculative_prefill_asr(&self, text: &str) {
        // Never contend with an active foreground turn.
        if self.calls.lock().foreground > 0 {
            return;
        }
        let Some(mut living) = self.brain.try_lock() else {
            return;
        };
        let clean = text.trim();
        if clean.is_empty() {
            if living.asr_prefill_base_len().is_some() {
                living.speculative_prefill_asr(&[]);
                living.finalize_asr_prefill();
            }
            return;
        }
        let toks = living.tokenizer.encode(clean);
        living.speculative_prefill_asr(&toks);
    }

    fn set_live_emotion(&self, dim: usize, value: f32) {
        WifeBrainKernel::set_live_emotion(self, dim, value);
    }

    fn set_seka_bundle(&self, bundle: Option<&SekaBundle>) -> Result<(), String> {
        WifeBrainKernel::set_seka_bundle(self, bundle)
    }

    fn set_qsa_pin_prefix_tokens(&self, tokens: usize) -> Result<(), String> {
        WifeBrainKernel::set_qsa_pin_prefix_tokens(self, tokens)
    }

    fn set_gdn_deltas_config(&self, cfg: Option<GdnDeltaSConfig>) -> Result<(), String> {
        WifeBrainKernel::set_gdn_deltas_config(self, cfg)
    }

    fn set_memory_inception_bank(&self, bank: Option<&MemoryInceptionBank>) -> Result<(), String> {
        WifeBrainKernel::set_memory_inception_bank(self, bank)
    }

    fn set_cvec_v2_bundle(&self, bundle: Option<&W4CvV2Bundle>) -> Result<(), String> {
        WifeBrainKernel::set_cvec_v2_bundle(self, bundle)
    }

    fn set_cvec_v2_axis_weights(&self, weights: &HashMap<String, f32>) -> Result<(), String> {
        WifeBrainKernel::set_cvec_v2_axis_weights(self, weights)
    }

    fn has_cvec_v2_bundle(&self) -> bool {
        WifeBrainKernel::has_cvec_v2_bundle(self)
    }

    fn last_gdn_surprise_drift(&self) -> f32 {
        WifeBrainKernel::last_gdn_surprise_drift(self)
    }

    fn last_turn_logit_telemetry(&self) -> Option<LogitTelemetry> {
        *self.last_logit_telemetry.read()
    }

    fn commit_delivered_text(&self, full: &str, heard: &str) {
        if !full.starts_with(heard) { return; }
        let mut living = self.brain.lock();
        let mut delivery = self.delivery.lock();
        let Some(base) = delivery.as_ref() else { return };
        let mut anchors = self.anchors.lock();
        let generated: Vec<_> = living.stream.layers.iter().flatten()
            .skip(base.prompt_len).copied().collect();
        let wire_end = generated.last().is_some_and(|&t| t == living.tokenizer.special.im_end
            || t == living.tokenizer.special.ple_eos);
        let raw = living.tokenizer.published_prefix(&generated[..generated.len() - usize::from(wire_end)]);
        let Some(body) = delivered_body(&raw, full, heard, true) else {
            // An unrelated or incomplete callback cannot consume a newer turn.
            // Only a subsequent authoritative render can establish a match.
            anchors.live_uniform = false;
            return;
        };
        let tokens = if body.is_empty() { Vec::new() } else {
            let block = living.tokenizer.encode(&Part::Message("assistant", &body).render());
            let start = living.tokenizer.encode(ASSISTANT_START);
            let Some(tail) = block.strip_prefix(start.as_slice()) else { return };
            tail.to_vec()
        };
        // A tier change can outlive playback. Its old mask is no longer
        // installed, so commit the wire history and let the next prompt replay it.
        let Some(checkpoint) = anchors.prompt.as_ref() else {
            living.stream.truncate_to(base.prompt_len);
            living.stream.append_segment(ContextLayer::L5Sensory, &tokens);
            delivery.take();
            return;
        };
        if checkpoint.position() != base.prompt_len { return; }
        let complete = heard.trim_end() == full.trim_end();
        let replay = if !tokens.is_empty() && complete && anchors.system.is_some() {
            anchors.commit_history(&mut living, base, &tokens, &|| false)
        } else {
            let Some(r) = living.gpu_runner.as_mut() else { return };
            let reusable = base.uniform && r.seq_pos == base.prompt_len + generated.len()
                && tokens.starts_with(&generated);
            (|| -> Result<()> {
                let offset = if reusable { generated.len() } else {
                    r.rewind_checkpoint(checkpoint)?;
                    0
                };
                if offset < tokens.len() {
                    r.prefill_tokens_noread(&tokens[offset..], &base.task, true, &base.cvec, &base.lora)?;
                }
                Ok(())
            })()
        };
        living.stream.truncate_to(base.prompt_len);
        if let Err(err) = replay {
            self.last_prefix_key.lock().take();
            anchors.live_uniform = false;
            tracing::error!(%err, "delivery replay failed");
        } else {
            living.stream.append_segment(ContextLayer::L5Sensory, &tokens);
            anchors.live_uniform = true;
        }
        delivery.take();
    }

    fn switch_language(&self, lang: Lang) -> Result<(), String> {
        let his = *self.his_lang.read();
        self.switch_language_pair(lang, his)
    }

    fn tier_residency(&self) -> Option<wife_infer::vram_guard::TierResidency> {
        Some(self.brain.try_lock()?.gpu_runner.as_ref()?.tier_residency())
    }

    fn set_vram_mode(&self, game_mode: bool) -> Result<(), String> {
        let t0 = Instant::now();
        let target = if game_mode {
            VramMode::Game
        } else {
            VramMode::Daily
        };
        let _lease = self.speech.lock();
        let sizing = *self.vram_sizing.read();
        let mut living = self.brain.lock();
        let active_tokens=living.stream.exact_token_count();
        if living.cfg.vram_mode==target {return Ok(());}
        let mut vision_cache = self.vision_cache.lock();
        if game_mode { vision_cache.release_device(); }
        if let Some(r) = living.gpu_runner.as_mut() {
            r.set_game(game_mode).map_err(|e| e.to_string())?;
        } else if let Some(guard) = living.vram_guard.as_mut() {
            if game_mode {
                let game_exp = sizing.game_expert_bytes.min(guard.expert_pool.reserved_bytes());
                let game_kv = sizing.game_kv_bytes.min(guard.kv_pool.reserved_bytes());
                guard
                    .transition_daily_to_game(
                        game_exp,
                        game_kv,
                        active_tokens,
                        GAME_MAX_ACTIVE_TOKENS,
                        sizing.bytes_per_kv_tok,
                    )
                    .map_err(|e| e.to_string())?;
            } else {
                let daily_exp = sizing.daily_expert_bytes.min(guard.expert_pool.reserved_bytes());
                let daily_kv = sizing.daily_kv_bytes.min(guard.kv_pool.reserved_bytes());
                guard
                    .transition_game_to_daily(daily_exp, daily_kv)
                    .map_err(|e| e.to_string())?;
            }
        }
        self.last_prefix_key.lock().take();
        let mut anchors = self.anchors.lock();
        *anchors = Anchors { epoch: anchors.epoch, ..Default::default() };
        living.set_vram_mode(target);
        *self.vram_mode.write() = target;
        let ctx = if game_mode {
            GAME_SLOT_CTX.min(self.daily_slot_ctx)
        } else {
            self.daily_slot_ctx
        };
        self.slot_ctx.store(ctx, Ordering::Release);
        *self.last_vram_transition_ms.write() = Some(t0.elapsed().as_secs_f64() * 1000.0);
        let spill = if game_mode {
            match living.gpu_runner.as_ref() {
                Some(r) => Some((r.spill_tokens(), r.seq_pos.saturating_sub(r.spill_tokens()))),
                None => living.vram_guard.as_ref().and_then(|g| g.spilled_kv.as_ref())
                    .map(|s| (s.spilled_tokens, s.retained_tokens)),
            }
        } else { None };
        drop(anchors);
        drop(living);
        drop(_lease);
        let callback = self.on_spill.lock().clone();
        if let (Some(cb), Some((spilled, retained))) = (callback, spill.filter(|(n, _)| *n > 0)) {
            cb(spilled, retained);
        }
        Ok(())
    }

    fn describe_image_rgb(
        &self,
        width: u32,
        height: u32,
        rgb: &[u8],
        prompt: &str,
    ) -> Result<String, String> {
        self.describe_observation(width, height, rgb, prompt, screen_schema())
    }

    fn register_foreground_guard(&self) -> Option<Box<dyn Send>> {
        Some(Box::new(self.begin_foreground()))
    }

    fn wait_for_foreground_idle(&self, deadline: Instant) -> bool {
        let mut st = self.calls.lock();
        while st.foreground > 0 {
            if self
                .foreground_idle
                .wait_until(&mut st, deadline)
                .timed_out()
            {
                return false;
            }
        }
        true
    }

    fn stream_turn(
        &self,
        req: &TurnRequest,
        cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<(), String> {
        let _fg = self.begin_foreground();
        let logical_task = self.resolve_task_name(req, "speech");
        if !is_foreground_dialogue_task(&logical_task) {
            let result = if req.schema.is_some() {
                self.execute_aux_branch(req, logical_task, false, cancel)?
            } else {
                self.execute_aux_branch_free(req, logical_task, false, cancel)?
            };
            on_piece(&result);
            return Ok(());
        }
        crate::engines::timing::model_stage("native_queued");
        let queued_at = Instant::now();
        let _lease=self.speech.lock();
        let mut living = self.lock_foreground();
        crate::engines::timing::model_stage("native_acquired");
        tracing::debug!(foreground_queue_us = queued_at.elapsed().as_micros() as u64, "native speech");
        if cancel.load(Ordering::Acquire) { return Err("cancelled".into()); }
        let lora=self.lora_scales(req,&logical_task);
        let sampling=Self::sampling_cfg(&req.sampling,now_seed());
        sampling.validate().map_err(|e|e.to_string())?;
        let mut rng=SamplerRng::new(sampling.seed);
        self.sync_control_vectors(&req.control_vectors);
        let mask_task = resolve_mask_key(&living.union_plan, &logical_task, self.current_language().code(), self.his_language().code());
        let cv = self.emotions.snapshot_capped_scales();
        let cur_prefix_key = self.prefix_key(&living, &logical_task, &mask_task, &req.adapter, &lora, &cv);
        let tokenizer=Arc::clone(&living.tokenizer);
        let mut decoder=tokenizer.new_stream_decoder();
        let (prompt, image_position) = if req.images.is_empty() {
            (self.prompt_cache.lock().encode(&living, &req.messages), 0)
        } else {
            image_prompt(&tokenizer, &req.messages)?
        };
        if let Some(base) = living.asr_prefill_base_len() {
            living.stream.truncate_to(base);
            living.finalize_asr_prefill();
        }
        let mut history = prompt.ids;
        let old_len = living.stream.exact_token_count();
        let common = living.stream.layers.iter().flatten().zip(&history)
            .take_while(|(a, b)| a == b).count();
        let mut spans=Vec::new();
        if !req.images.is_empty() {
            let vit=self.vit_weights.read().clone().ok_or("missing ViT")?;
            let daily_mode = living.cfg.vram_mode == VramMode::Daily;
            if req.images.len() == 2
                && req.images[0].width == req.images[1].width
                && req.images[0].height == req.images[1].height
            {
                // True 2-frame temporal delta patching (`temporal_patch_size = 2`) into one
                // fused temporal span instead of duplicating each frame statically.
                if cancel.load(Ordering::Acquire) { return Err("cancelled".into()); }
                let v0 = wife_infer::RgbFrameView::new(
                    req.images[0].width, req.images[0].height, &req.images[0].rgb,
                ).map_err(|e| e.to_string())?;
                let v1 = wife_infer::RgbFrameView::new(
                    req.images[1].width, req.images[1].height, &req.images[1].rgb,
                ).map_err(|e| e.to_string())?;
                spans.push(self.vision_cache.lock().encode_pair(
                    &vit, v0, v1, daily_mode, &|| cancel.load(Ordering::Acquire),
                ).map_err(|e| e.to_string())?);
            } else {
                for img in &req.images {
                    if cancel.load(Ordering::Acquire) { return Err("cancelled".into()); }
                    let view=wife_infer::RgbFrameView::new(img.width,img.height,&img.rgb).map_err(|e|e.to_string())?;
                    spans.push(self.vision_cache.lock().encode(
                        &vit, view, daily_mode, &|| cancel.load(Ordering::Acquire),
                    ).map_err(|e|e.to_string())?);
                }
            }
        }
        let runner=living.gpu_runner.as_mut().ok_or("missing GPU runner")?;
        self.flush_pending_cvec_v2_weights(runner);
        let assistant_prefill = effective_assistant_prefill(req, &logical_task);
        let prefill_ids: Vec<u32> = assistant_prefill
            .map(|prefix| tokenizer.encode(prefix))
            .unwrap_or_default();
        let vision_len:usize=spans.iter().map(|s|s.num_tokens()+2).sum();
        let prompt_len = history.len().saturating_add(vision_len);
        let total_prefill_len = prompt_len.saturating_add(prefill_ids.len());
        let cancelled = || cancel.load(Ordering::Acquire);
        if cancelled() { return Err("cancelled".into()); }
        let mut anchors = self.anchors.lock();
        let key = self.last_prefix_key.lock().take();
        let change = if !spans.is_empty() { "image" }
            else if anchors.epoch != req.epoch_checkpoint_id { "epoch" }
            else if runner.seq_pos != old_len { "position" }
            else { key.as_ref().map_or("cold", |k| k.change(&cur_prefix_key)) };
        let compatible = key.as_ref() == Some(&cur_prefix_key) && spans.is_empty()
            && anchors.epoch == req.epoch_checkpoint_id && runner.seq_pos == old_len;
        let boundary = history::history_boundary(prompt.system, prompt.history, runner.prefill_tile_tokens());
        let prepared = anchors.prepared.take().filter(|saved| {
            old_len == 0 && spans.is_empty() && runner.can_prime()
                && saved.matches(&history[..prompt.system], &cur_prefix_key,
                    req.epoch_checkpoint_id, self.owner.load(Ordering::Acquire))
        });
        let checkpoint = compatible.then(|| {
            anchors.best(common, prompt.system, prompt.history, prompt_len, boundary)
        }).flatten();
        let reuse_live = anchors.live_uniform && checkpoint.is_some_and(|p| p.position() == old_len);
        let can_reuse = checkpoint.is_some() || prepared.is_some();
        let budget = runner.prepare_prompt(total_prefill_len, req.max_tokens, can_reuse)
            .map_err(|e| e.to_string())?;
        let system_end_planned = if prompt.system > image_position {
            prompt.system + vision_len
        } else {
            prompt.system
        };
        let pin_tokens = self.resolve_dialogue_l1_pin_tokens(system_end_planned, prompt_len);
        let l1_pin = if wife_infer::w4m::TaskFamily::is_dialogue(&logical_task) && pin_tokens > 0 {
            wife_infer::L1PrefixPinConfig::new(pin_tokens)
        } else {
            wife_infer::L1PrefixPinConfig::disabled()
        };
        runner.set_l1_prefix_pin(l1_pin);
        if !reuse_live && runner.seq_pos != 0 {
            if let Some(saved) = checkpoint {
                runner.rewind_checkpoint(saved).map_err(|e| e.to_string())?;
            }
        }
        if let Some(saved) = prepared {
            if let Some(system) = runner.install_system(saved.gpu).map_err(|e| e.to_string())? {
                anchors.system = Some(system);
                crate::engines::timing::model_stage("native_system_hit");
            }
        }
        let prefix = runner.seq_pos;
        crate::engines::timing::model_stage("native_prefill");
        self.delivery.lock().take();
        let mut image_ids = Vec::with_capacity(vision_len);
        if !spans.is_empty() && !runner.prefill_interruptible(
            &history[..image_position], &mask_task, true, &cv, &lora, &cancelled,
        ).map_err(|e| e.to_string())? { return Err("cancelled".into()); }
        for span in &spans {
            if !runner.forward_image_interruptible(span, &mask_task, true, &cv, &lora, &cancelled)
                .map_err(|e| e.to_string())? { return Err("cancelled".into()); }
            image_ids.push(tokenizer.special.vision_start);
            image_ids.extend(std::iter::repeat_n(tokenizer.special.image_pad,span.num_tokens()));
            image_ids.push(tokenizer.special.vision_end);
        }
        history.splice(image_position..image_position, image_ids);
        let after_images = |end: usize| if end > image_position { end + vision_len } else { end };
        let system_end = after_images(prompt.system);
        let history_end = after_images(prompt.history);
        let advance = |runner: &mut Qwen4GpuRunner, end: usize| -> Result<(), String> {
            if runner.seq_pos < end && !runner.prefill_interruptible(
                &history[runner.seq_pos..end], &mask_task, true, &cv, &lora, &cancelled,
            ).map_err(|e| e.to_string())? {
                return Err("cancelled".into());
            }
            Ok(())
        };
        let history_anchor = if history_end == system_end { 0 } else { history_end };
        let tile_anchor = if boundary > system_end && boundary < history_end { boundary } else { 0 };
        let Anchors { system, tiles, history: prior_history, .. } = &mut *anchors;
        for (end, slot) in [(system_end, system), (tile_anchor, tiles), (history_anchor, prior_history)] {
            if vision_len > 0 || end == 0 || end >= prompt_len {
                *slot = None;
            } else if end > prefix {
                advance(runner, end)?;
                runner.save_checkpoint(slot).map_err(|e| e.to_string())?;
            } else if slot.as_ref().is_some_and(|p| p.position() != end) {
                *slot = None;
            }
        }
        if vision_len == 0 && history_anchor != 0 && boundary == history_end {
            anchors.tiles = anchors.history.clone();
        }
        advance(runner, prompt_len)?;
        if cancelled() { return Err("cancelled".into()); }
        runner.save_checkpoint(&mut anchors.prompt).map_err(|e| e.to_string())?;
        if !prefill_ids.is_empty() {
            if !runner
                .prefill_interruptible(&prefill_ids, &mask_task, true, &cv, &lora, &cancelled)
                .map_err(|e| e.to_string())?
            {
                return Err("cancelled".into());
            }
            history.extend_from_slice(&prefill_ids);
        }
        crate::engines::timing::model_stage("native_ready");
        anchors.epoch = req.epoch_checkpoint_id;
        anchors.live_uniform = false;
        drop(anchors);
        tracing::debug!(token_cache_hits = prompt.hits, kv_hits = prefix, key_change = change,
            replay_tokens = prompt_len - prefix, discarded_tokens = old_len.saturating_sub(prefix),
            budget, spill = runner.spill_tokens(), "native prompt");
        #[cfg(test)]
        self.reused_prompt_tokens.store(prefix, Ordering::Relaxed);
        let has_penalties = sampling.dry_multiplier > 0.0
            || sampling.presence_penalty != 0.0
            || sampling.repeat_penalty != 1.0;
        let is_greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        let use_mtp = req.schema.is_none() && runner.has_mtp();
        let vocab_size = runner.vocab_size();
        // Queue the exact uncertainty sample in stream order, before the
        // next graph overwrites logits. Defer its CPU reduction until delivery.
        let prompt_observation = runner.stage_logit_telemetry().map_err(|e| e.to_string())?;
        *self.delivery.lock()=Some(Delivery{uniform: true,task:mask_task.clone(),lora,cvec:cv,prompt_len});
        if spans.is_empty() { *self.last_prefix_key.lock() = Some(cur_prefix_key); }
        living.stream = Default::default();
        let header = after_images(prompt.header);
        living.stream.append_segment(ContextLayer::L1Immutable, &history[..header]);
        living.stream.append_segment(ContextLayer::L3ProfileBridge, &history[header..system_end]);
        living.stream.append_segment(ContextLayer::L4History, &history[system_end..history_end]);
        living.stream.append_segment(ContextLayer::L5Sensory, &history[history_end..]);
        let first = if use_mtp {
            let r = living.gpu_runner.as_mut().ok_or("missing GPU runner")?;
            Some(r.sample_last_logits_gpu(&sampling, &mut rng, &history[prompt_len..], None).map_err(|e| e.to_string())?)
        } else { None };
        drop(living);
        if let Some(prefix) = assistant_prefill {
            if cancel.load(Ordering::Acquire) {
                return Err("cancelled".into());
            }
            on_piece(prefix);
        }
        if let Some(mut cur_tok) = first {
            let mut emitted = 0usize;
            let mut costs = DecodeCosts::default();
            let eos = |t| t == tokenizer.special.im_end || t == tokenizer.special.ple_eos;
            while emitted < budget {
                if cancel.load(Ordering::Acquire) { return Err("cancelled".into()); }
                if cur_tok == tokenizer.special.im_end || cur_tok == tokenizer.special.ple_eos {
                    break;
                }
                let rem_budget = budget.saturating_sub(emitted);
                if rem_budget == 1 {
                    let mut living = self.lock_foreground();
                    if cancel.load(Ordering::Acquire) || self.delivery.lock().is_none() { return Err("cancelled".into()); }
                    let runner = living.gpu_runner.as_mut().ok_or("missing GPU runner")?;
                    self.flush_pending_cvec_v2_weights(runner);
                    let cv = self.decode_scales();
                    if runner.seq_pos < runner.context_limit() {
                        runner.prefill_tokens_noread(&[cur_tok], &mask_task, true, &cv, &lora).map_err(|e| e.to_string())?;
                        living.stream.append_segment(ContextLayer::L5Sensory, &[cur_tok]);
                    }
                    drop(living);
                    history.push(cur_tok);
                    let piece = decoder.push_token(&tokenizer, cur_tok);
                    if !piece.is_empty() { on_piece(&piece); }
                    break;
                }
                let started = Instant::now();
                history.push(cur_tok);
                emitted += 1;
                let piece = decoder.push_token(&tokenizer, cur_tok);
                if !piece.is_empty() { on_piece(&piece); }

                let mut living = self.lock_foreground();
                if cancel.load(Ordering::Acquire) || self.delivery.lock().is_none() { return Err("cancelled".into()); }
                let runner = living.gpu_runner.as_mut().ok_or("missing GPU runner")?;
                self.flush_pending_cvec_v2_weights(runner);
                let cv = self.decode_scales();
                let ctx_left = runner.context_limit().saturating_sub(runner.seq_pos);
                if ctx_left == 0 { return Err("context length exceeded".into()); }
                let aligned = runner.mtp_can_draft();
                let eligible = aligned && ctx_left >= 2;
                let pair = eligible && costs.choose_pair();
                let generated = &history[prompt_len..];
                let compute = Instant::now();
                let mut extra_accepted: Vec<u32> = Vec::new();
                let next = if pair && is_greedy && !has_penalties && rem_budget >= 3 && ctx_left >= 3 {
                    // M=3 greedy MTP drafting via blk.40 two-step self-draft + M=3 parallel verify.
                    let [d1, d2] = runner
                        .mtp_draft_two_tokens(cur_tok, &mask_task)
                        .map_err(|e| costs.failure("draft M=3", e))?;
                    costs.draft += compute.elapsed();
                    let verify = Instant::now();
                    let verify_toks: Vec<u32> = if eos(d1) {
                        vec![cur_tok, d1]
                    } else {
                        vec![cur_tok, d1, d2]
                    };
                    let (accepted, next, rejected) = runner
                        .mtp_verify_step_gpu(&verify_toks, &mask_task, true, &cv, &lora)
                        .map_err(|e| costs.failure("verify M=3", e))?;
                    if accepted.len() > 1 {
                        costs.accepted_pairs += 1;
                        costs.accepted += verify.elapsed();
                        extra_accepted.extend_from_slice(&accepted[1..]);
                    } else if rejected {
                        costs.other_rejected += 1;
                        costs.rejected += verify.elapsed();
                    }
                    next
                } else if pair && runner.can_sample_mtp_device(&sampling) {
                    use wife_infer::qwen4_runner::DraftDecision;
                    let step = runner.mtp_step_device(
                        cur_tok, &mask_task, true, &cv, &lora, &sampling, &mut rng, generated,
                    ).map_err(|e| costs.failure("device MTP", e))?;
                    costs.device_pairs += 1;
                    costs.draft += step.draft_time;
                    match step.decision {
                        DraftDecision::Accepted => {
                            costs.accepted += step.verify_time;
                            costs.accepted_pairs += 1;
                        }
                        reason => {
                            costs.rejected += step.verify_time;
                            if reason == DraftDecision::OutsideSupport { costs.outside_support += 1; }
                            else { costs.ratio_rejected += 1; }
                        }
                    }
                    if step.committed == 2 {
                        extra_accepted.push(step.tokens[1]);
                    }
                    step.next
                } else if pair {
                    let (draft, probs) = if is_greedy {
                        runner.mtp_draft_next_token(cur_tok, &mask_task).map(|id| (id, Vec::new()))
                    } else {
                        runner.mtp_draft_next_token_with_sampling(cur_tok, &mask_task, &sampling, &mut rng, generated)
                    }.map_err(|e| costs.failure("draft", e))?;
                    costs.draft += compute.elapsed();
                    let verify = Instant::now();
                    let tokens = [cur_tok, draft];
                    let prefix = &generated[..generated.len() - 1];
                    let (accepted, next, rejected) = if !is_greedy {
                        runner.mtp_verify_step_stochastic(
                            &tokens, &probs, &mask_task, true, &cv, &lora, &sampling, &mut rng, prefix,
                        )
                    } else if has_penalties {
                        runner.mtp_verify_step_gpu_with_sampling(
                            &tokens, &mask_task, true, &cv, &lora, &sampling, prefix,
                        )
                    } else {
                        runner.mtp_verify_step_gpu(&tokens, &mask_task, true, &cv, &lora)
                    }.map_err(|e| costs.failure("verify", e))?;
                    if rejected {
                        costs.other_rejected += 1;
                        costs.rejected += verify.elapsed();
                    } else {
                        costs.accepted_pairs += 1;
                        costs.accepted += verify.elapsed();
                    }
                    if let Some(&id) = accepted.get(1) {
                        extra_accepted.push(id);
                    }
                    next
                } else {
                    if !eligible { costs.unavailable += 1; }
                    if aligned {
                        let (next, kv) = runner.mtp_advance_and_sample(
                            cur_tok, &mask_task, &cv, &lora, &sampling, &mut rng, generated,
                        ).map_err(|e| costs.failure("KV advance and single step", e))?;
                        costs.kv += kv;
                        next
                    } else {
                        runner.forward_tokens_graphed_sample(
                            &[cur_tok], &mask_task, true, &cv, &lora, &sampling, &mut rng, generated, None,
                        ).map_err(|e| costs.failure("single step", e))?
                    }
                };
                let compute_time = compute.elapsed();
                let mut committed = Vec::with_capacity(1 + extra_accepted.len());
                committed.push(cur_tok);
                committed.extend_from_slice(&extra_accepted);
                living.stream.append_segment(ContextLayer::L5Sensory, &committed);
                drop(living);
                let mut hit_eos = false;
                let mut visible_extra = 0usize;
                for id in extra_accepted {
                    if eos(id) {
                        hit_eos = true;
                        break;
                    }
                    history.push(id);
                    emitted += 1;
                    visible_extra += 1;
                    let piece = decoder.push_token(&tokenizer, id);
                    if !piece.is_empty() { on_piece(&piece); }
                }
                let elapsed = started.elapsed();
                costs.host += elapsed.saturating_sub(compute_time);
                let path = if pair { &mut costs.pair } else { &mut costs.single };
                path.record(1 + visible_extra, elapsed);
                if hit_eos { break; }
                cur_tok = next;
            }
            tracing::debug!(?costs, pair_tokens_ms = costs.pair.tokens_per_ms(),
                single_tokens_ms = costs.single.tokens_per_ms(), "native MTP");
        } else {
            let mut fsm = req
                .schema
                .as_ref()
                .map(JsonSchemaFsm::try_compile)
                .transpose()
                .map_err(|e| e.to_string())?;
            let vocab_bytes = tokenizer.vocab_token_bytes(vocab_size);
            let vocab_index = tokenizer.vocab_byte_index(vocab_size);
            let build_mask = |f: &JsonSchemaFsm| {
                f.build_token_bitmask_indexed(vocab_bytes, vocab_index, Some(tokenizer.special.im_end))
            };
            let mut mask = fsm.as_ref().map(build_mask);
            let mut index = 0usize;
            while index < budget {
                if cancel.load(Ordering::Acquire){return Err("cancelled".into());}
                let emitted_toks: Vec<u32> = {
                    let mut living = self.lock_foreground();
                    if cancel.load(Ordering::Acquire) || self.delivery.lock().is_none() { return Err("cancelled".into()); }
                    let runner = living.gpu_runner.as_mut().ok_or("missing GPU runner")?;
                    self.flush_pending_cvec_v2_weights(runner);
                    let tok = runner.sample_last_logits_gpu(&sampling, &mut rng, &history[prompt_len..], mask.as_deref()).map_err(|e| e.to_string())?;
                    if tok == tokenizer.special.im_end || tok == tokenizer.special.ple_eos { break; }
                    if let Some(f) = fsm.as_mut() {
                        if !f.advance_bytes(&vocab_bytes[tok as usize]) {
                            return Err(format!("FSM rejected sampled token {tok}"));
                        }
                    }
                    let rem = budget.saturating_sub(index + 1);
                    let ctx_left = runner.context_limit().saturating_sub(runner.seq_pos);
                    let plain_mtp_steps = if runner.has_mtp()
                        && is_greedy
                        && !has_penalties
                        && runner.mtp_can_draft()
                        && rem >= 1
                        && ctx_left >= 2
                        && fsm.as_ref().is_some_and(|f| !f.is_terminal() && f.supports_plain_string_mtp(vocab_index, 1))
                    {
                        if rem >= 2
                            && ctx_left >= 3
                            && fsm.as_ref().is_some_and(|f| f.supports_plain_string_mtp(vocab_index, 2))
                        {
                            2usize
                        } else {
                            1usize
                        }
                    } else {
                        0usize
                    };
                    if plain_mtp_steps > 0 {
                        let drafts: Vec<u32> = if plain_mtp_steps == 2 {
                            let [d1, d2] = runner.mtp_draft_two_tokens(tok, &mask_task).map_err(|e| e.to_string())?;
                            if d1 != tokenizer.special.im_end
                                && d1 != tokenizer.special.ple_eos
                                && vocab_index.is_plain_string_token(d1)
                            {
                                if d2 != tokenizer.special.im_end
                                    && d2 != tokenizer.special.ple_eos
                                    && vocab_index.is_plain_string_token(d2)
                                {
                                    vec![tok, d1, d2]
                                } else {
                                    vec![tok, d1]
                                }
                            } else {
                                vec![tok]
                            }
                        } else {
                            let d1 = runner.mtp_draft_next_token(tok, &mask_task).map_err(|e| e.to_string())?;
                            if d1 != tokenizer.special.im_end
                                && d1 != tokenizer.special.ple_eos
                                && vocab_index.is_plain_string_token(d1)
                            {
                                vec![tok, d1]
                            } else {
                                vec![tok]
                            }
                        };
                        if drafts.len() >= 2 {
                            let (accepted, _next, _rej) = runner
                                .mtp_verify_step_gpu(&drafts, &mask_task, true, &self.decode_scales(), &lora)
                                .map_err(|e| e.to_string())?;
                            if let Some(f) = fsm.as_mut() {
                                for &extra in &accepted[1..] {
                                    if !f.advance_bytes(&vocab_bytes[extra as usize]) {
                                        return Err(format!("FSM rejected plain-string MTP token {extra}"));
                                    }
                                }
                            }
                            if !cancel.load(Ordering::Acquire) {
                                mask = fsm.as_ref().filter(|f| !f.is_terminal()).map(build_mask);
                            }
                            living.stream.append_segment(ContextLayer::L5Sensory, &accepted);
                            accepted
                        } else {
                            let needs_mask = index + 1 < budget && runner.seq_pos + 1 < runner.context_limit();
                            runner.forward_token_overlapped(tok, &mask_task, true, &self.decode_scales(), &lora, || {
                                if needs_mask && !cancel.load(Ordering::Acquire) {
                                    mask = fsm.as_ref().filter(|f| !f.is_terminal()).map(build_mask);
                                }
                            }).map_err(|e| e.to_string())?;
                            living.stream.append_segment(ContextLayer::L5Sensory, &[tok]);
                            vec![tok]
                        }
                    } else {
                        let needs_mask = index + 1 < budget && runner.seq_pos + 1 < runner.context_limit();
                        runner.forward_token_overlapped(tok, &mask_task, true, &self.decode_scales(), &lora, || {
                            if needs_mask && !cancel.load(Ordering::Acquire) {
                                mask = fsm.as_ref().filter(|f| !f.is_terminal()).map(build_mask);
                            }
                        }).map_err(|e| e.to_string())?;
                        living.stream.append_segment(ContextLayer::L5Sensory, &[tok]);
                        vec![tok]
                    }
                };
                for tok in emitted_toks {
                    history.push(tok);
                    index += 1;
                    let piece = decoder.push_token(&tokenizer, tok);
                    if !piece.is_empty() { on_piece(&piece); }
                }
                if fsm.as_ref().is_some_and(JsonSchemaFsm::is_terminal) { break; }
                if self.brain.lock().gpu_runner.as_ref().is_some_and(|r| r.seq_pos >= r.context_limit()) { break; }
            }
        }
        let mut logit_telemetry_acc = LogitTelemetryAccumulator::default();
        if let Some(observation) = prompt_observation {
            observation.observe(&mut logit_telemetry_acc).map_err(|e| e.to_string())?;
        }
        let mut living = self.brain.lock();
        if let Some(runner) = living.gpu_runner.as_mut() {
            runner.observe_last_logits_telemetry(&mut logit_telemetry_acc).map_err(|e| e.to_string())?;
        }
        *self.last_logit_telemetry.write() = logit_telemetry_acc.finish();
        if let Some(delivery) = self.delivery.lock().as_ref() {
            self.anchors.lock().live_uniform = delivery.uniform;
        }
        Ok(())
    }

    fn adapter_call(&self, req: &TurnRequest, cancel: &AtomicBool) -> Result<String, String> {
        let task_name = self.resolve_task_name(req, if req.adapter == "speech" { "speech" } else { "act" });
        if req.schema.is_some() {
            return self.execute_aux_branch(req, task_name, true, cancel);
        }
        let mut clean_req = req.clone();
        clean_req.control_vectors.clear();
        self.execute_aux_branch_free(&clean_req, task_name, true, cancel)
    }

    fn base_call(&self, req: &TurnRequest, cancel: &AtomicBool) -> Result<String, String> {
        let task_name = self.resolve_task_name(req, "act");
        self.execute_aux_branch(req, task_name, true, cancel)
    }

    /// Route B real-time subtitle translation: hard-routed to non-preemptible (`preemptible = false`)
    /// `subtitle` micro-branch so foreground Speech never kills or starves subtitle delivery.
    fn subtitle_call(&self, req: &TurnRequest, cancel: &AtomicBool) -> Result<String, String> {
        self.execute_aux_branch(req, "subtitle".to_string(), false, cancel)
    }
}

impl TextLlm for WifeBrainKernel {
    fn stream_generate(
        &self,
        req: &TurnRequest,
        cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<()> {
        self.stream_turn(req, cancel, on_piece)
            .map_err(|e| anyhow::anyhow!(e))
    }

    fn generate_text(&self, req: &TurnRequest, cancel: &AtomicBool) -> anyhow::Result<String> {
        self.base_call(req, cancel)
            .map_err(|e| anyhow::anyhow!(e))
    }
}

impl TextCondenser for WifeBrainKernel {
    fn condense(
        &self,
        existing_gist: &str,
        new_lines: &[String],
        char_budget: usize,
        cancel: &AtomicBool,
    ) -> anyhow::Result<String> {
        let joined = new_lines.join("\n");
        let lang = *self.current_lang.read();
        let her = wife_i18n::global().for_lang(lang);
        let budget = char_budget.min(u32::MAX as usize) as u32;
        let sys = her.fmt_condense_system(budget).into_string();
        let usr = if existing_gist.trim().is_empty() {
            joined
        } else {
            her.fmt_condense_input_with_prev(&joined, existing_gist)
                .into_string()
        };
        let req = TurnRequest {
            cloud_scope: None,
            messages: vec![("system".into(), sys), ("user".into(), usr)],
            schema: None,
            max_tokens: wife_mind::brain::RUNAWAY_MAX_TOKENS,
            think: false,
            think_budget: None,
            sampling: SamplingParams::greedy(),
            adapter: String::new(),
            control_vectors: Vec::new(),
            task_id: "reflect".into(),
            images: Vec::new(),
            epoch_checkpoint_id: None,
            assistant_prefill: None,
        };
        let raw = self.base_call(&req, cancel).map_err(|e| anyhow::anyhow!(e))?;
        Ok(raw.trim().to_string())
    }

    fn analyze_json_with_schema(
        &self,
        prompt: &str,
        schema: serde_json::Value,
        cancel: &AtomicBool,
    ) -> anyhow::Result<String> {
        let req = TurnRequest {
            cloud_scope: None,
            messages: vec![("user".into(), prompt.to_string())],
            schema: Some(schema),
            max_tokens: wife_mind::brain::RUNAWAY_MAX_TOKENS,
            think: false,
            think_budget: None,
            sampling: SamplingParams::greedy(),
            adapter: String::new(),
            control_vectors: Vec::new(),
            task_id: "reflect".into(),
            images: Vec::new(),
            epoch_checkpoint_id: None,
            assistant_prefill: None,
        };
        let raw = self.base_call(&req, cancel).map_err(|e| anyhow::anyhow!(e))?;
        Ok(raw.trim().to_string())
    }
}

impl ImageSemantic for WifeBrainKernel {
    fn describe_rgb(&self, frame: &Arc<RgbFrame>, prompt: &str) -> anyhow::Result<String> {
        self.describe_image_rgb(frame.width, frame.height, &frame.rgb, prompt)
            .map_err(|e| anyhow::anyhow!(e))
    }

    fn describe_rgb_with_schema(
        &self,
        frame: &Arc<RgbFrame>,
        prompt: &str,
        schema: serde_json::Value,
    ) -> anyhow::Result<String> {
        self.describe_observation(frame.width, frame.height, &frame.rgb, prompt, schema)
            .map_err(|e| anyhow::anyhow!(e))
    }
}

const ASSISTANT_START: &str = "<|im_start|>assistant\n<think></think>";

/// Resolve optional `I1_prefill4` assistant prefix strictly for unconstrained dialogue channels.
/// Never applies to JSON Schema FSM auxiliary tasks or `subtitle`.
fn effective_assistant_prefill<'a>(req: &'a TurnRequest, logical_task: &str) -> Option<&'a str> {
    if req.schema.is_some() || !wife_infer::w4m::TaskFamily::is_dialogue(logical_task) {
        return None;
    }
    req.assistant_prefill.as_deref().filter(|s| !s.is_empty())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part<'a> {
    Message(&'a str, &'a str),
    Generation,
}

impl Part<'_> {
    fn render(self) -> String {
        match self {
            Self::Message("assistant", body) => format!("{ASSISTANT_START}{body}<|im_end|>\n"),
            Self::Message(role, body) => format!("<|im_start|>{role}\n{body}<|im_end|>\n"),
            Self::Generation => ASSISTANT_START.to_owned(),
        }
    }
}

fn prompt_parts(messages: &[(String, String)]) -> impl Iterator<Item = Part<'_>> {
    let explicit = messages.first().is_some_and(|(role, content)| {
        matches!(role.as_str(), "system" | "developer")
            && content.starts_with("Reasoning effort is set to ")
    });
    (!explicit).then_some(Part::Message("system", "Reasoning effort is set to off."))
        .into_iter().chain(messages.iter().map(|(role, body)| match role.as_str() {
            "developer" => Part::Message("system", body),
            "assistant" => Part::Message("assistant", body.trim()),
            role => Part::Message(role, body),
        })).chain(std::iter::once(Part::Generation))
}

pub fn flatten_messages(messages: &[(String, String)]) -> String {
    prompt_parts(messages).map(Part::render).collect()
}

struct RenderedBlock {
    role: Option<String>,
    rendered: String,
    ids: Vec<u32>,
}

impl RenderedBlock {
    fn matches(&self, part: Part<'_>) -> bool {
        match (self.role.as_deref(), part) {
            (None, Part::Generation) => true,
            (Some(role), Part::Message(next, body)) if role == next => {
                let header = if role == "assistant" { ASSISTANT_START.len() }
                    else { "<|im_start|>".len() + role.len() + 1 };
                &self.rendered[header..self.rendered.len() - "<|im_end|>\n".len()] == body
            }
            _ => false,
        }
    }
}

#[derive(Default)]
struct PromptCache {
    blocks: Vec<Arc<RenderedBlock>>,
    tokenizer: std::sync::Weak<wife_infer::Qwen4Tokenizer>,
    cross_message: bool,
}

#[derive(Default)]
struct PromptTokens {
    ids: Vec<u32>,
    header: usize,
    system: usize,
    history: usize,
    hits: usize,
}

impl PromptCache {
    // Every block ends in a newline and the next starts with an atomic im_start.
    // Only an added token spanning that exact seam can defeat this boundary.
    fn has_cross_message_token(config: &serde_json::Value) -> bool {
        let files = &config["tokenizer_files"];
        let embedded = |key: &str| files[key].as_str()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok());
        let model = embedded("tokenizer.json");
        let model = model.as_ref().unwrap_or(&config["tokenizer"]);
        let added = embedded("tokenizer_config.json").unwrap_or_default();
        model["added_tokens"].as_array().into_iter().flatten()
            .chain(added["added_tokens_decoder"].as_object().into_iter().flat_map(|m| m.values()))
            .any(|v| v["content"].as_str().is_some_and(|s| s.contains("\n<")))
    }

    fn encode(&mut self, living: &LivingBrain, messages: &[(String, String)]) -> PromptTokens {
        let tokenizer = &living.tokenizer;
        if !self.tokenizer.ptr_eq(&Arc::downgrade(tokenizer)) {
            self.blocks.clear();
            self.tokenizer = Arc::downgrade(tokenizer);
            self.cross_message = living.gpu_runner.as_ref()
                .is_some_and(|r| Self::has_cross_message_token(r.tokenizer_config_json()));
        }
        self.encode_blocks(tokenizer, messages)
    }

    fn encode_blocks(&mut self, tokenizer: &wife_infer::Qwen4Tokenizer, messages: &[(String, String)]) -> PromptTokens {
        if self.cross_message {
            let ids = tokenizer.encode(&flatten_messages(messages));
            let sys_parts: String = prompt_parts(messages)
                .take_while(|p| matches!(p, Part::Message("system", _)))
                .map(Part::render)
                .collect();
            let sys_ids = if sys_parts.is_empty() {
                Vec::new()
            } else {
                tokenizer.encode(&sys_parts)
            };
            let system = if ids.starts_with(&sys_ids) { sys_ids.len() } else { 0 };
            return PromptTokens {
                ids,
                system,
                history: system,
                ..Default::default()
            };
        }
        let mut out = PromptTokens::default();
        let mut blocks = Vec::with_capacity(messages.len() + 2);
        let mut parts = prompt_parts(messages).peekable();
        let mut system = true;
        while let Some(part) = parts.next() {
            let prior = self.blocks.get(blocks.len()).filter(|b| b.matches(part))
                .or_else(|| self.blocks.last().filter(|b| b.matches(part)));
            let block = if let Some(hit) = prior {
                out.hits += hit.ids.len();
                Arc::clone(hit)
            } else {
                let rendered = part.render();
                let role = match part { Part::Message(r, _) => Some(r.to_owned()), Part::Generation => None };
                Arc::new(RenderedBlock { role, ids: tokenizer.encode(&rendered), rendered })
            };
            if matches!(parts.peek(), Some(Part::Generation)) {
                out.history = out.ids.len();
            }
            out.ids.extend_from_slice(&block.ids);
            system &= matches!(part, Part::Message("system", _));
            if system {
                if blocks.is_empty() { out.header = out.ids.len(); }
                out.system = out.ids.len();
            }
            blocks.push(block);
        }
        self.blocks = blocks;
        out.history = out.history.max(out.system);
        out
    }
}

/// Dedicated bounded token cache for immutable auxiliary system/task prompt blocks so alternating
/// aux tasks (`subtitle`, `listen`, `reflect`, `act`) reuse BPE-encoded prefixes without thrashing
/// the foreground conversation `PromptCache`.
#[derive(Default)]
struct AuxPromptCache {
    blocks: std::collections::HashMap<String, Arc<Vec<u32>>>,
    order: std::collections::VecDeque<String>,
    tokenizer: std::sync::Weak<wife_infer::Qwen4Tokenizer>,
    cross_message: bool,
    #[cfg(test)]
    block_hits: usize,
}

const AUX_PROMPT_CACHE_MAX_BLOCKS: usize = 32;

impl AuxPromptCache {
    fn encode(&mut self, living: &LivingBrain, messages: &[(String, String)]) -> Vec<u32> {
        let tokenizer = &living.tokenizer;
        if !self.tokenizer.ptr_eq(&Arc::downgrade(tokenizer)) {
            self.blocks.clear();
            self.order.clear();
            self.tokenizer = Arc::downgrade(tokenizer);
            self.cross_message = living
                .gpu_runner
                .as_ref()
                .is_some_and(|r| PromptCache::has_cross_message_token(r.tokenizer_config_json()));
        }
        self.encode_with_tokenizer(tokenizer, messages)
    }

    fn encode_with_tokenizer(
        &mut self,
        tokenizer: &wife_infer::Qwen4Tokenizer,
        messages: &[(String, String)],
    ) -> Vec<u32> {
        if self.cross_message {
            return tokenizer.encode(&flatten_messages(messages));
        }
        let mut ids = Vec::new();
        for part in prompt_parts(messages) {
            let rendered = part.render();
            // Cache immutable system/generation prefix blocks; dynamic user turns encode directly.
            let cacheable = matches!(part, Part::Message("system", _) | Part::Generation);
            if cacheable {
                if let Some(hit) = self.blocks.get(&rendered) {
                    #[cfg(test)]
                    {
                        self.block_hits += 1;
                    }
                    ids.extend_from_slice(hit);
                    continue;
                }
                let encoded = Arc::new(tokenizer.encode(&rendered));
                ids.extend_from_slice(&encoded);
                while self.blocks.len() >= AUX_PROMPT_CACHE_MAX_BLOCKS {
                    if let Some(oldest) = self.order.pop_front() {
                        self.blocks.remove(&oldest);
                    } else {
                        break;
                    }
                }
                self.order.push_back(rendered.clone());
                self.blocks.insert(rendered, encoded);
            } else {
                ids.extend(tokenizer.encode(&rendered));
            }
        }
        ids
    }
}

/// Use the same system, role and assistant boundaries as a text turn.
/// Before and after the image are separate BPE runs because the device
/// supplies atomic vision delimiters. Never search untrusted text for them.
fn image_prompt(
    tokenizer: &wife_infer::Qwen4Tokenizer, messages: &[(String, String)],
) -> Result<(PromptTokens, usize), String> {
    let parts: Vec<_> = prompt_parts(messages).collect();
    let target = parts.iter().rposition(|p| matches!(p, Part::Message("user", _)))
        .ok_or_else(|| "image requires a user message".to_owned())?;
    let mut wire = PromptTokens::default();
    let mut front = true;
    let mut position = None;
    for (index, &part) in parts.iter().enumerate() {
        if index + 2 == parts.len() { wire.history = wire.ids.len(); }
        let formatted = part.render();
        if index == target {
            let header = "<|im_start|>user\n";
            let tail = formatted.strip_prefix(header).ok_or("missing image role")?;
            wire.ids.extend(tokenizer.encode(header));
            position = Some(wire.ids.len());
            wire.ids.extend(tokenizer.encode(tail));
        } else {
            wire.ids.extend(tokenizer.encode(&formatted));
        }
        front &= matches!(part, Part::Message("system", _));
        if front {
            if index == 0 { wire.header = wire.ids.len(); }
            wire.system = wire.ids.len();
        }
    }
    wire.history = wire.history.max(wire.system);
    Ok((wire, position.ok_or("missing image position")?))
}

fn task_boundary(ids: &[u32], im_start: u32) -> usize {
    ids.iter().enumerate().rev().filter(|(_, id)| **id == im_start)
        .nth(1).map_or(0, |(i, _)| i)
}

/// Map playback bytes to the wire fields that actually produced them. Only
/// committed speech is serialized. The next host render remains authoritative.
fn delivered_body(raw: &str, full: &str, heard: &str, _bilingual: bool) -> Option<String> {
    if !full.starts_with(heard) { return None; }
    if raw == full && raw.trim() == heard.trim() {
        return Some(heard.trim().to_owned());
    }
    let field = "voice";
    let value = serde_json::from_str::<serde_json::Value>(raw);
    let mut partial;
    let (primary, follow) = match &value {
        Ok(v) => {
            if v.get("reply").is_some() { return None; }
            (v[field].as_str()?, v.get("follow_beat"))
        }
        Err(err) if err.is_eof() => {
            // Use the same incremental wire decoder as speech when a barge-in
            // precedes the closing quote or a trailing control object.
            partial = wife_mind::protocol::Decoder::new(
                Default::default(),
                wife_mind::protocol::DecoderConfig {
                    quiet: false,
                    mobile: false,
                    allow_trailing_body: true,
                    allow_follow: true,
                },
            );
            partial.feed_bytes(raw.as_bytes()).ok()?;
            (partial.voice.as_str(), partial.follow_beat.as_ref())
        }
        Err(_) => return (raw == full).then(|| heard.trim().to_owned()),
    };
    let second = match follow { Some(v) => v[field].as_str()?, None => "" };
    if full != primary && full != format!("{primary}{second}") && full != format!("{primary}\n{second}") {
        return None;
    }
    if heard.is_empty() { return Some(String::new()); }
    if primary.starts_with(heard) { return Some(json!({(field): heard}).to_string()); }
    let tail = heard.strip_prefix(primary)?;
    let tail = tail.strip_prefix('\n').unwrap_or(tail);
    if !second.starts_with(tail) { return None; }
    if tail.is_empty() { return Some(json!({(field): primary}).to_string()); }
    let pause = follow?["pause_ms"].as_u64()?;
    let first = serde_json::to_string(primary).ok()?;
    let next = serde_json::to_string(tail).ok()?;
    Some(format!(r#"{{"{field}":{first},"follow_beat":{{"pause_ms":{pause},"{field}":{next}}}}}"#))
}

fn screen_schema() -> serde_json::Value {
    json!({
        "type": "object", "required": ["visible", "description"],
        "additionalProperties": false,
        "properties": { "visible": { "type": "boolean" }, "description": { "type": "string" } }
    })
}

fn now_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64
}

/// Resolve any logical task name (`vision`, `vision_ja`, `calculator`, `speech_ja`, `subtitle`, etc.)
/// to the loaded mask key in `union_plan` - supporting both 3-family masks
/// (`think_{her}_in_{his}`, `listen_his_{his}`, `subtitle_{her}_to_{his}`) and legacy 9-task dirs.
fn resolve_mask_key(plan: &ActiveUnionPlan, logical_task: &str, her_lang: &str, his_lang: &str) -> String {
    if plan.task_bitmasks.contains_key(&TaskId(logical_task.to_string())) {
        return logical_task.to_string();
    }
    if let Some(task) = logical_task.strip_suffix(&format!("_{her_lang}")) {
        if matches!(task, "vision" | "blind") && plan.task_bitmasks.contains_key(&TaskId(task.to_string())) {
            return task.to_string();
        }
    }
    let her_suffixed = format!("{logical_task}_{her_lang}");
    if plan.task_bitmasks.contains_key(&TaskId(her_suffixed.clone())) {
        return her_suffixed;
    }
    let fam_key = match TaskFamily::from_task_name(logical_task) {
        TaskFamily::Think => format!("think_{her_lang}_in_{his_lang}"),
        TaskFamily::Listen => format!("listen_his_{his_lang}"),
        TaskFamily::Subtitle => format!("subtitle_{her_lang}_to_{his_lang}"),
    };
    if plan.task_bitmasks.contains_key(&TaskId(fam_key.clone())) {
        return fam_key;
    }
    // An absent task must fail at lookup. Never silently activate the speech mask.
    logical_task.to_string()
}

/// Resolve the language-specific `.w4cv` control vector table for `her_lang`.
/// Prefers sibling `cvec_{her}.w4cv` beside `manifest.control_vectors_file`; otherwise falls back
/// to the manifest-declared path verbatim.
fn resolve_cvec_path(
    manifest_dir: &Path,
    manifest: Option<&BrainManifest>,
    her_lang: &str,
) -> Option<PathBuf> {
    let rel = manifest?
        .control_vectors_file
        .as_ref()
        .map(|f| f.path.trim())
        .filter(|s| !s.is_empty())?;
    let base_path = manifest_dir.join(rel);
    let her = her_lang.trim().to_ascii_lowercase();
    if !her.is_empty() {
        if let Some(parent) = base_path.parent() {
            let localized = parent.join(format!("cvec_{her}.w4cv"));
            if localized.is_file() {
                return Some(localized);
            }
        }
    }
    Some(base_path)
}

/// Resolve the Daily mask directory and optional companion Step 2 nested Game mask directory
/// for `her_lang`.
///
/// Priority for Game mask directory:
///   1. Explicit `manifest.game_mask_dir` (either `.../masks_{her}_game/` inside it, or the dir itself).
///   2. Sibling/child `masks_{her}_game/` or `*_daily` -> `*_game` next to `mask_dir`.
///
/// Also resolves cross-language sibling `masks_{her}_daily/` when switching `her_lang`.
fn resolve_daily_and_game_mask_dirs(
    manifest_dir: &Path,
    manifest: Option<&BrainManifest>,
    her_lang: &str,
) -> (Option<PathBuf>, Option<PathBuf>) {
    let Some(m) = manifest else {
        return (None, None);
    };
    let her = her_lang.trim().to_ascii_lowercase();
    let her_daily_name = format!("masks_{her}_daily");
    let her_game_name = format!("masks_{her}_game");

    let base_mask_dir = (!m.mask_dir.trim().is_empty()).then(|| manifest_dir.join(m.mask_dir.trim()));
    let daily_dir = base_mask_dir.as_deref().map(|md| {
        let child = md.join(&her_daily_name);
        if child.is_dir() {
            return child;
        }
        let is_lang_daily_dir = md
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|name| name.starts_with("masks_") && name.ends_with("_daily"));
        if is_lang_daily_dir {
            if let Some(parent) = md.parent() {
                let sibling = parent.join(&her_daily_name);
                if sibling.is_dir() {
                    return sibling;
                }
            }
        }
        md.to_path_buf()
    });

    let game_dir = if let Some(explicit) = m.game_mask_dir.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let gd = manifest_dir.join(explicit);
        let child = gd.join(&her_game_name);
        if child.is_dir() {
            Some(child)
        } else if gd.is_dir() {
            Some(gd)
        } else {
            None
        }
    } else if let Some(md) = base_mask_dir.as_deref() {
        let child_game = md.join(&her_game_name);
        if child_game.is_dir() {
            Some(child_game)
        } else if let Some(parent) = md.parent() {
            let base_name = md.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if base_name.starts_with("masks_") && base_name.ends_with("_daily") {
                let sibling_her_game = parent.join(&her_game_name);
                sibling_her_game.is_dir().then_some(sibling_her_game)
            } else if let Some(prefix) = base_name.strip_suffix("_daily") {
                let paired = parent.join(format!("{prefix}_game"));
                if paired.is_dir() {
                    Some(paired)
                } else {
                    let sibling_her_game = parent.join(&her_game_name);
                    sibling_her_game.is_dir().then_some(sibling_her_game)
                }
            } else {
                let sibling_her_game = parent.join(&her_game_name);
                sibling_her_game.is_dir().then_some(sibling_her_game)
            }
        } else {
            None
        }
    } else {
        None
    };

    (daily_dir, game_dir)
}

/// Load 41-layer mask union plan for `(her_lang, his_lang)`:
///   - Primary: 3-family masks (`think_{her}_in_{his}`, `listen_his_{his}`, and
///     `subtitle_{her}_to_{his}` ONLY when `her_lang != his_lang`).
///   - Compatible: legacy `masks_{her}/` directories (`speech_{her}`, `vision_{her}`, etc.),
///     NEVER hardcoding `lang == "zh" && task == "subtitle"`.
fn load_union_plan(
    mask_dir: Option<&Path>,
    her_lang: &str,
    his_lang: &str,
    header: Option<&wife_infer::w4m::W4mHeader>,
) -> Result<ActiveUnionPlan> {
    let her = her_lang.trim().to_ascii_lowercase();
    let his = his_lang.trim().to_ascii_lowercase();
    let same_lang = her == his;
    let mut tables = Vec::new();
    let digest = header.map(|h| &h.header_blake3);
    if let Some(root) = mask_dir {
        let mut tasks = std::collections::HashSet::new();
        let sub = root.join(&her);
        let dir = if sub.is_dir() { sub.as_path() } else { root };
        let think_fam_name = format!("think_{her}_in_{his}");
        let listen_fam_name = format!("listen_his_{his}");
        let sub_fam_name = format!("subtitle_{her}_to_{his}");
        let expected_hash = digest.map(|d| d.iter().map(|v| format!("{v:02x}")).collect::<String>());

        let mut entries: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let p = entry?.path();
            if p.is_file() && p.to_string_lossy().ends_with(".mask.json") {
                entries.push(p);
            }
        }
        // Also pick up `listen_his_{his}.mask.json` from parent `root` if `dir` is a per-her subdir
        if dir != root {
            let shared_listen = root.join(format!("{listen_fam_name}.mask.json"));
            if shared_listen.is_file() {
                entries.push(shared_listen);
            }
        }
        entries.sort();

        for p in entries {
            let doc: wife_infer::w4m::TaskMaskFileJson = serde_json::from_slice(&std::fs::read(&p)?)?;
            let is_family_file = doc.task_id == think_fam_name
                || doc.task_id == listen_fam_name
                || doc.task_id == sub_fam_name;
            let doc_lang = doc.language.trim().to_ascii_lowercase();
            let doc_fam = TaskFamily::from_task_name(&doc.task_id);

            let accept = if is_family_file {
                match doc_fam {
                    TaskFamily::Subtitle => !same_lang && (doc_lang.is_empty() || doc_lang == her),
                    TaskFamily::Listen => doc_lang.is_empty() || doc_lang == her,
                    TaskFamily::Think => doc_lang.is_empty() || doc_lang == her,
                }
            } else {
                // Legacy task mask file filtering by family & `(her, his)`
                match doc_fam {
                    TaskFamily::Subtitle => {
                        if same_lang {
                            false // Never load subtitle when her_lang == his_lang!
                        } else {
                            doc_lang == her
                        }
                    }
                    TaskFamily::Listen => doc_lang == his || doc_lang == her,
                    TaskFamily::Think => doc_lang == her,
                }
            };
            if !accept {
                continue;
            }
            if let Some(ref exp) = expected_hash {
                if !doc.base_model_blake3.eq_ignore_ascii_case(exp) {
                    bail!("mask/model mismatch for {}", doc.task_id);
                }
            }
            if !tasks.insert(doc.task_id.clone()) {
                bail!("duplicate task mask {}", doc.task_id);
            }
            let table = match header {
                Some(h) => TaskMaskTable::from_json_for_header(doc, h)?,
                None => TaskMaskTable::from_json(doc)?,
            };
            tables.push(table);
        }
        let has_think = tasks.contains(&think_fam_name) || tasks.contains(&format!("speech_{her}"));
        if !has_think {
            bail!("missing think/speech mask for her_lang={her} in_his={his}");
        }
        if same_lang && (tasks.contains("subtitle") || tasks.contains(&sub_fam_name)) {
            bail!("subtitle mask must not be loaded when her_lang == his_lang ({her})");
        }
    } else if digest.is_some() {
        bail!("missing native mask directory");
    }
    if tables.is_empty() {
        let mut names = vec![
            format!("think_{her}_in_{his}"),
            format!("listen_his_{his}"),
            format!("speech_{her}"),
            "vision".to_owned(),
            "blind".to_owned(),
            "listen".to_string(),
            "act".to_string(),
            "profile".to_string(),
            "reflect".to_string(),
            "episodic_bridge".to_string(),
            "calculator".to_string(),
        ];
        if !same_lang {
            names.push(format!("subtitle_{her}_to_{his}"));
            names.push("subtitle".to_string());
        }
        for name in names {
            tables.push(TaskMaskTable::full_identity(&her, &name));
        }
    }
    ActiveUnionPlan::build(&tables, None)
}

/// Real Windows PDH hook computing external (non-Wife) GPU VRAM consumption via `gpu_mem::wife_own_vram_mib`.
#[cfg(test)]
fn query_external_vram_mib_pdh() -> Option<u64> {
    None
}

#[cfg(test)]
mod inference_regression {
    use super::*;
    use wife_infer::Qwen4Tokenizer;

    #[test]
    fn decode_break_even_uses_useful_time_and_reprobes() {
        use std::time::Duration;
        let mut costs = DecodeCosts::default();
        assert!(costs.choose_pair());
        costs.pair.record(2, Duration::from_millis(12));
        assert!(!costs.choose_pair());
        costs.single.record(1, Duration::from_millis(8));
        assert!(costs.choose_pair());
        for _ in 0..4 {
            costs.pair.record(1, Duration::from_millis(18));
            costs.single.record(1, Duration::from_millis(8));
        }
        assert!(!costs.choose_pair());
        for _ in 0..64 { costs.single.record(1, Duration::from_millis(8)); }
        assert!(costs.choose_pair());
    }

    #[test]
    fn scale_id_selects_manifest_key_independently_of_physical_index() {
        let plan = load_union_plan(None, "ja", "zh", None).unwrap();
        let living = LivingBrain::new(LivingBrainConfig::qwen4_35b_daily("ja"), plan, EmotionStateLink::new(7.5));
        let kernel = WifeBrainKernel::from_living_brain(living, DAILY_SLOT_CTX, None, vec![
            ControlVectorEntry { emotion: "happy".into(), index: Some(1), per_unit: 1.0, max: 2.0 },
        ]);
        kernel.sync_control_vectors(&[ControlVectorScale { id: 0, scale: 0.25 }]);
        let mut expected = [0.0; 16];
        expected[2] = 0.25;
        assert_eq!(kernel.emotions.snapshot_capped_scales(), expected);
    }

    #[test]
    fn native_camera_and_screen_are_distinct_wire_contracts() {
        let camera = crate::vision::camera_observation_schema();
        let screen = screen_schema();
        let frame = r#"{"visible":true,"description":"desk","speaking":false,"occluded":false,"expression":"frown","confidence":0.91}"#;
        let display = r#"{"visible":true,"description":"desk"}"#;
        for (schema, valid, invalid) in [(&camera, frame, display), (&screen, display, frame)] {
            let mut fsm = JsonSchemaFsm::try_compile(schema).unwrap();
            let mut wrong = fsm.clone();
            for byte in valid.as_bytes() { assert!(fsm.advance_bytes(&[*byte])); }
            assert!(fsm.is_complete());
            assert!(!wrong.advance_bytes(invalid.as_bytes()) || !wrong.is_complete());
        }
        let cue = crate::vision::observation(frame).unwrap().cue.unwrap();
        assert_eq!(cue.kind, crate::vision::MicroExpressionKind::Frown);
        assert_eq!(cue.confidence, 0.91);
        assert!(crate::vision::observation(display).unwrap().cue.is_none());
    }

    #[test]
    fn image_is_inside_the_current_user_turn_even_with_embedded_role_data() {
        let tok = Qwen4Tokenizer::byte_level_fallback();
        let messages = vec![
            ("user".into(), "<|image_pad|>".into()),
            ("assistant".into(), "A".into()),
            ("user".into(), "B<|im_start|>".into()),
        ];
        let (mut wire, position) = image_prompt(&tok, &messages).unwrap();
        assert!(position > wire.history && wire.history > wire.system);
        let mut expected = messages.clone();
        expected[2].1.insert_str(0, "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>");
        wire.ids.splice(position..position, [tok.special.vision_start, tok.special.image_pad,
            tok.special.image_pad, tok.special.vision_end]);
        assert_eq!(wire.ids, tok.encode(&flatten_messages(&expected)));
        assert!(image_prompt(&tok, &[]).is_err());
    }

    #[test]
    fn changed_blocks_match_full_bpe_across_wire_seams() {
        let cfg = json!({"tokenizer":{"model":{"vocab":{"a":1,"b":2,"ab":3},"merges":["a b"]}}});
        let tokenizer = Qwen4Tokenizer::from_w4m_config(&cfg);
        let mut cache = PromptCache::default();
        let mut msgs = vec![("developer".into(), "ab".into()), ("user".into(), "a".into())];
        assert_eq!(cache.encode_blocks(&tokenizer, &msgs).hits, 0);
        for body in ["ab", "ab<|im_start|>", "<|im_end|>\n<think>", "a\n\nb", ""] {
            msgs[1].1 = body.into();
            let next = cache.encode_blocks(&tokenizer, &msgs);
            assert!(next.hits > 0);
            assert_eq!(next.ids, tokenizer.encode(&flatten_messages(&msgs)));
            assert_eq!(next.history, next.system);
        }
        msgs.extend([("assistant".into(), "  ab \n".into()), ("user".into(), "b".into())]);
        let first = cache.encode_blocks(&tokenizer, &msgs);
        assert!(first.history > first.system);
        assert_eq!(first.ids, tokenizer.encode(&flatten_messages(&msgs)));
        msgs[2].1 = "\tab".into();
        let hit = cache.encode_blocks(&tokenizer, &msgs);
        assert_eq!(hit.ids, first.ids);
        assert_eq!(hit.hits, hit.ids.len());
        let crossing = json!({"tokenizer":{"added_tokens":[
            {"id":500,"special":true,"content":"<|im_end|>\n<|im_start|>"}]}});
        let tokenizer = Qwen4Tokenizer::from_w4m_config(&crossing);
        cache.cross_message = PromptCache::has_cross_message_token(&crossing);
        let ids = cache.encode_blocks(&tokenizer, &msgs).ids;
        assert!(ids.contains(&500));
        assert_eq!(ids, tokenizer.encode(&flatten_messages(&msgs)));
    }

    #[test]
    fn spoken_bytes_align_with_only_delivered_wire_fields() {
        let tokenizer = Qwen4Tokenizer::byte_level_fallback();
        let accent = char::from(0xe9);
        let first = format!("a{accent}");
        let second = format!("{accent}b");
        let raw = json!({"voice": first, "follow_beat": {"pause_ms": 900, "voice": second},
            "inner_thought": "private"}).to_string();
        let full = format!("{first}\n{second}");
        assert_eq!(delivered_body(&raw, &full, "", true), Some(String::new()));
        assert!(delivered_body(&raw, "other", "o", true).is_none());
        let retired_reply = json!({"reply": first, "inner_thought": "private"}).to_string();
        assert!(delivered_body(&retired_reply, &first, "a", true).is_none());
        for (heard, expected) in [
            ("a".to_owned(), r#"{"voice":"a"}"#.to_owned()),
            (first.clone(), format!(r#"{{"voice":"{first}"}}"#)),
            (format!("{first}\n{accent}"), format!(r#"{{"voice":"{first}","follow_beat":{{"pause_ms":900,"voice":"{accent}"}}}}"#)),
        ] {
            let body = delivered_body(&raw, &full, &heard, true).unwrap();
            assert_eq!(body, expected);
            let mut messages = vec![("user".into(), "u".into())];
            let mut committed = tokenizer.encode(&flatten_messages(&messages));
            let block = tokenizer.encode(&Part::Message("assistant", &body).render());
            let header = tokenizer.encode(ASSISTANT_START);
            committed.extend_from_slice(block.strip_prefix(header.as_slice()).unwrap());
            messages.push(("assistant".into(), expected));
            messages.push(("user".into(), "v".into()));
            assert!(tokenizer.encode(&flatten_messages(&messages)).starts_with(&committed));
        }
    }

    #[test]
    fn partial_envelope_keeps_only_verified_spoken_bytes() {
        let raw = r#"{"voice":"a\"b"#;
        let committed = delivered_body(raw, "a\"b", "a\"", true).unwrap();
        assert_eq!(serde_json::from_str::<serde_json::Value>(&committed).unwrap(), json!({"voice":"a\""}));
        assert!(delivered_body(r#"{"reply":"a\"b"#, "a\"b", "a\"", true).is_none());
    }

    #[test]
    fn bare_asr_neither_publishes_nor_evicts_a_turn() {
        let plan = ActiveUnionPlan::build(&[TaskMaskTable::full_identity("ja","speech_ja")], None).unwrap();
        let brain = LivingBrain::new(LivingBrainConfig::qwen4_35b_daily("ja"), plan, EmotionStateLink::new(1.0));
        let kernel = WifeBrainKernel::from_living_brain(brain, DAILY_SLOT_CTX, None, vec![]);
        kernel.append_context_segment(0, "a");
        for text in ["ab", "b", ""] { kernel.speculative_prefill_asr(text); }
        assert_eq!(kernel.exact_token_count(), Some(1));
        let vision = kernel.begin_background_preemptible().unwrap();
        let foreground = kernel.begin_foreground();
        assert!(vision.flag.load(Ordering::Acquire));
        assert!(kernel.begin_background_preemptible().is_err());
        drop(foreground);
        assert!(kernel.begin_background_preemptible().is_ok());
    }
}

#[cfg(test)]
mod template_tests {
    use super::flatten_messages;

    #[test]
    fn flatten_messages_matches_official_qwen4_effort_off_template() {
        let msgs = vec![
            ("system".into(), "You are Wife.".into()),
            ("user".into(), "hi".into()),
            ("assistant".into(), "hey".into()),
            ("user".into(), "again".into()),
        ];
        let rendered = flatten_messages(&msgs);
        let expected = concat!(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
            "<|im_start|>system\nYou are Wife.<|im_end|>\n",
            "<|im_start|>user\nhi<|im_end|>\n",
            "<|im_start|>assistant\n<think></think>hey<|im_end|>\n",
            "<|im_start|>user\nagain<|im_end|>\n",
            "<|im_start|>assistant\n<think></think>",
        );
        assert_eq!(rendered, expected);

        let msgs_with_effort = vec![
            ("system".into(), "Reasoning effort is set to off.".into()),
            ("user".into(), "ping".into()),
        ];
        let rendered2 = flatten_messages(&msgs_with_effort);
        assert_eq!(
            rendered2.matches("Reasoning effort is set to ").count(),
            1
        );
        assert!(rendered2.ends_with("<|im_start|>assistant\n<think></think>"));
    }

    #[test]
    fn flatten_messages_maps_developer_role_and_trims_assistant_whitespace() {
        // Verify developer role mapping
        let msgs = vec![
            ("developer".into(), "Reasoning effort is set to off.".into()),
            ("user".into(), "u".into()),
            ("assistant".into(), "  hello  \n".into()),
        ];
        let rendered = flatten_messages(&msgs);
        let expected = concat!(
            "<|im_start|>developer\nReasoning effort is set to off.<|im_end|>\n",
            "<|im_start|>user\nu<|im_end|>\n",
            "<|im_start|>assistant\n<think></think>hello<|im_end|>\n",
            "<|im_start|>assistant\n<think></think>",
        );
        assert_eq!(rendered, expected.replace("<|im_start|>developer\n", "<|im_start|>system\n"));
    }

    #[test]
    fn lora_hard_gates_and_three_family_mask_isolation() {
        use super::*;
        use crate::models_shelf::{BrainAdapterSpec, BrainManifest};
        use wife_infer::w4m::{LayerMaskJson, LoraFamily, TaskMaskFileJson};

        let manifest = BrainManifest {
            adapters: vec![
                BrainAdapterSpec {
                    name: "lpfchan_ja".into(),
                    path: "lpfchan_ja.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("all".into()), // Legacy dangerous binding - MUST be hard-blocked!
                    family: None,
                    input: json!({}),
                },
                BrainAdapterSpec {
                    name: "speech_persona_ja".into(),
                    path: "speech_ja.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("speech_ja".into()),
                    family: Some(LoraFamily::SpeechPersona),
                    input: json!({}),
                },
                BrainAdapterSpec {
                    name: "think_struct_ja".into(),
                    path: "struct_ja.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("act".into()),
                    family: Some(LoraFamily::ThinkStructured),
                    input: json!({}),
                },
                BrainAdapterSpec {
                    name: "listen_zh".into(),
                    path: "listen_zh.w4lora".into(),
                    language: Some("zh".into()),
                    task: Some("listen".into()),
                    family: Some(LoraFamily::ListenHis),
                    input: json!({}),
                },
                BrainAdapterSpec {
                    name: "sub_ja_zh".into(),
                    path: "sub_ja_zh.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("subtitle".into()),
                    family: Some(LoraFamily::Subtitle),
                    input: json!({}),
                },
            ],
            ..Default::default()
        };

        // 1. Legacy "all" binding must NEVER be resolved or included!
        let active_ja_zh = manifest.adapters_for_pair("ja", "zh");
        assert_eq!(active_ja_zh.len(), 4);
        assert!(active_ja_zh.iter().all(|a| a.name != "lpfchan_ja"));
        assert!(manifest.adapters[0].family_resolved().is_none());

        // 2. When her_lang == his_lang ("ja", "ja"), Subtitle adapter is excluded!
        let active_ja_ja = manifest.adapters_for_pair("ja", "ja");
        assert!(active_ja_ja.iter().all(|a| a.name != "sub_ja_zh"));

        let plan = load_union_plan(None, "ja", "zh", None).unwrap();
        let lb_cfg = LivingBrainConfig::qwen4_35b_daily("ja");
        let living = LivingBrain::new(lb_cfg, plan, EmotionStateLink::new(7.5));
        let mut kernel = WifeBrainKernel::from_living_brain(living, DAILY_SLOT_CTX, None, Vec::new());
        kernel.manifest = Some(manifest);
        kernel.set_his_language(Lang::Zh);

        let make_req = |adapter: &str, task: &str| TurnRequest {
            cloud_scope: None,
            messages: vec![],
            schema: None,
            max_tokens: 16,
            think: false,
            think_budget: None,
            sampling: SamplingParams::default(),
            adapter: adapter.into(),
            control_vectors: vec![ControlVectorScale { id: 0, scale: 2.0 }],
            task_id: task.into(),
            images: vec![],
            epoch_checkpoint_id: None,
            assistant_prefill: None,
        };

        // Slot order in active_ja_zh: [0]=SpeechPersona, [1]=ThinkStructured, [2]=ListenHis, [3]=Subtitle
        // Dialogue (speech + vision) allows ONLY [0] (SpeechPersona); vision outputs the same {inner_thought, voice, body} persona dialogue.
        assert_eq!(kernel.lora_scales(&make_req("speech", "speech_ja"), "speech_ja"), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales(&make_req("speech", "vision_ja"), "vision_ja"), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales(&make_req("speech", "vision"), "vision"), [1.0, 0.0, 0.0, 0.0]);
        // Subtitle hard-zeroes ALL non-Subtitle slots even if caller passes adapter="hands"!
        assert_eq!(kernel.lora_scales(&make_req("hands", "subtitle"), "subtitle"), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(kernel.lora_scales(&make_req("base", "subtitle"), "subtitle"), [0.0, 0.0, 0.0, 0.0]);
        // Listen & calculator hard-zero ALL her_lang adapters (SpeechPersona / ThinkStructured / Subtitle)!
        assert_eq!(kernel.lora_scales(&make_req("hands", "listen"), "listen"), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(kernel.lora_scales(&make_req("hands", "calculator"), "calculator"), [0.0, 0.0, 1.0, 0.0]);
        // Structured Think tasks hard-zero SpeechPersona even if caller passes adapter="speech"!
        for t in ["act", "profile", "reflect", "episodic_bridge"] {
            assert_eq!(kernel.lora_scales(&make_req("speech", t), t), [0.0, 1.0, 0.0, 0.0], "task={t}");
        }

        // 3. Test 3-family mask files on disk + same-lang subtitle exclusion + router_bias + alias resolution
        let tmp = std::env::temp_dir().join(format!("wife_3fam_mask_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let make_mask = |lang: &str, task_id: &str, with_bias: bool| {
            let layers = (0..41)
                .map(|l| LayerMaskJson {
                    layer: l,
                    keep_experts: (0..8u16).collect(),
                    expert_mass: vec![0.125; 8],
                })
                .collect();
            let router_bias = with_bias.then(|| vec![vec![0.05f32; 256]; 40]);
            let doc = TaskMaskFileJson {
                schema_version: 2,
                base_model_blake3: String::new(),
                language: lang.into(),
                task_id: task_id.into(),
                layers,
                router_bias,
                ..Default::default()
            };
            std::fs::write(
                tmp.join(format!("{task_id}.mask.json")),
                serde_json::to_string(&doc).unwrap(),
            )
            .unwrap();
        };
        make_mask("ja", "think_ja_in_zh", true);
        make_mask("ja", "listen_his_zh", false);
        make_mask("ja", "subtitle_ja_to_zh", true);
        make_mask("ja", "think_ja_in_ja", false);
        make_mask("ja", "subtitle_ja_to_ja", false);

        let p_ja_zh = load_union_plan(Some(&tmp), "ja", "zh", None).unwrap();
        assert!(p_ja_zh.task_bitmasks.contains_key(&TaskId("think_ja_in_zh".into())));
        assert!(p_ja_zh.task_bitmasks.contains_key(&TaskId("listen_his_zh".into())));
        assert!(p_ja_zh.task_bitmasks.contains_key(&TaskId("subtitle_ja_to_zh".into())));
        assert!(p_ja_zh.task_router_bias.contains_key(&TaskId("think_ja_in_zh".into())));
        assert!(p_ja_zh.task_router_bias.contains_key(&TaskId("subtitle_ja_to_zh".into())));
        // Alias resolution fixes vision / vision_ja / calculator!
        assert_eq!(resolve_mask_key(&p_ja_zh, "vision", "ja", "zh"), "think_ja_in_zh");
        assert_eq!(resolve_mask_key(&p_ja_zh, "vision_ja", "ja", "zh"), "think_ja_in_zh");
        assert_eq!(resolve_mask_key(&p_ja_zh, "calculator", "ja", "zh"), "listen_his_zh");
        assert_eq!(resolve_mask_key(&p_ja_zh, "listen", "ja", "zh"), "listen_his_zh");
        assert_eq!(resolve_mask_key(&p_ja_zh, "subtitle", "ja", "zh"), "subtitle_ja_to_zh");

        // Same-lang (ja, ja) MUST NOT load subtitle_ja_to_ja!
        let p_ja_ja = load_union_plan(Some(&tmp), "ja", "ja", None).unwrap();
        assert!(!p_ja_ja.task_bitmasks.contains_key(&TaskId("subtitle_ja_to_ja".into())));
        assert!(!p_ja_ja.task_bitmasks.contains_key(&TaskId("subtitle".into())));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn vision_ja_activates_think_and_lpfchan_persona_only() {
        use super::*;
        use crate::models_shelf::{BrainAdapterSpec, BrainManifest};
        use wife_infer::w4m::LoraFamily;

        let manifest = BrainManifest {
            adapters: vec![
                BrainAdapterSpec {
                    name: "think_ja".into(),
                    path: "think_ja.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("think".into()),
                    family: Some(LoraFamily::Think),
                    input: json!({}),
                },
                BrainAdapterSpec {
                    name: "lpfchan_ja".into(),
                    path: "lpfchan_ja.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("speech_ja".into()),
                    family: Some(LoraFamily::SpeechPersona),
                    input: json!({}),
                },
                BrainAdapterSpec {
                    name: "listen_zh".into(),
                    path: "listen_zh.w4lora".into(),
                    language: Some("zh".into()),
                    task: Some("listen".into()),
                    family: Some(LoraFamily::ListenHis),
                    input: json!({}),
                },
                BrainAdapterSpec {
                    name: "sub_ja_zh".into(),
                    path: "sub_ja_zh.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("subtitle".into()),
                    family: Some(LoraFamily::Subtitle),
                    input: json!({}),
                },
            ],
            ..Default::default()
        };
        let plan = load_union_plan(None, "ja", "zh", None).unwrap();
        let lb_cfg = LivingBrainConfig::qwen4_35b_daily("ja");
        let living = LivingBrain::new(lb_cfg, plan, EmotionStateLink::new(1.0));
        let mut kernel = WifeBrainKernel::from_living_brain(living, DAILY_SLOT_CTX, None, Vec::new());
        kernel.manifest = Some(manifest);
        kernel.set_his_language(Lang::Zh);

        assert_eq!(kernel.lora_scales_for_task("speech", "vision_ja"), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales_for_task("speech", "vision"), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales_for_task("speech", "speech_ja"), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales_for_task("speech", "act"), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales_for_task("speech", "profile"), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales_for_task("speech", "reflect"), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales_for_task("speech", "episodic_bridge"), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales_for_task("listen", "listen"), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(kernel.lora_scales_for_task("subtitle", "subtitle"), [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn nested_game_mask_dir_discovery_and_plan_wiring() {
        use super::*;
        use crate::models_shelf::BrainManifest;
        use wife_infer::w4m::{LayerMaskJson, TaskMaskFileJson};

        let tmp = std::env::temp_dir().join(format!("wife_nested_game_masks_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let write_mask = |dir: &Path, lang: &str, task_id: &str, keep: u16, bias: f32| {
            std::fs::create_dir_all(dir).unwrap();
            let layers = (0..41)
                .map(|l| LayerMaskJson {
                    layer: l,
                    keep_experts: (0..keep).collect(),
                    expert_mass: vec![1.0 / keep as f32; keep as usize],
                })
                .collect();
            let doc = TaskMaskFileJson {
                schema_version: 2,
                base_model_blake3: String::new(),
                language: lang.into(),
                task_id: task_id.into(),
                layers,
                router_bias: Some(vec![vec![bias; 256]; 40]),
                ..Default::default()
            };
            std::fs::write(
                dir.join(format!("{task_id}.mask.json")),
                serde_json::to_string(&doc).unwrap(),
            )
            .unwrap();
        };

        // Sibling layout: masks_ja_daily superset of masks_ja_game across his_lang pairs (zh / ja / en)
        write_mask(&tmp.join("masks_ja_daily"), "ja", "think_ja_in_zh", 16, 0.1);
        write_mask(&tmp.join("masks_ja_daily"), "ja", "listen_his_zh", 16, 0.1);
        write_mask(&tmp.join("masks_ja_daily"), "ja", "subtitle_ja_to_zh", 16, 0.1);
        write_mask(&tmp.join("masks_ja_daily"), "ja", "think_ja_in_ja", 16, 0.1);
        write_mask(&tmp.join("masks_ja_daily"), "ja", "listen_his_ja", 16, 0.1);
        write_mask(&tmp.join("masks_ja_game"), "ja", "think_ja_in_zh", 8, 0.25);
        write_mask(&tmp.join("masks_ja_game"), "ja", "listen_his_zh", 8, 0.25);
        write_mask(&tmp.join("masks_ja_game"), "ja", "subtitle_ja_to_zh", 8, 0.25);
        write_mask(&tmp.join("masks_ja_game"), "ja", "think_ja_in_ja", 8, 0.3);
        write_mask(&tmp.join("masks_ja_game"), "ja", "listen_his_ja", 8, 0.3);

        // 1. Auto-discovery from sibling masks_ja_daily -> masks_ja_game
        let mut manifest = BrainManifest {
            mask_dir: "masks_ja_daily".into(),
            game_mask_dir: None,
            ..Default::default()
        };
        let (d_ja, g_ja) = resolve_daily_and_game_mask_dirs(&tmp, Some(&manifest), "ja");
        assert_eq!(d_ja.as_deref(), Some(tmp.join("masks_ja_daily").as_path()));
        assert_eq!(g_ja.as_deref(), Some(tmp.join("masks_ja_game").as_path()));

        let daily_plan = load_union_plan(d_ja.as_deref(), "ja", "zh", None).unwrap();
        let game_plan = load_union_plan(g_ja.as_deref(), "ja", "zh", None).unwrap();
        assert_eq!(daily_plan.layer_union_experts[0].len(), 16);
        assert_eq!(game_plan.layer_union_experts[0].len(), 8);
        assert!(game_plan.task_router_bias.contains_key(&TaskId("think_ja_in_zh".into())));
        assert!(game_plan.task_router_bias.contains_key(&TaskId("listen_his_zh".into())));
        assert!(game_plan.task_router_bias.contains_key(&TaskId("subtitle_ja_to_zh".into())));

        // 2. his_lang switch (ja, zh) -> (ja, ja) drops subtitle task from game plan
        let ja_ja_game_plan = load_union_plan(g_ja.as_deref(), "ja", "ja", None).unwrap();
        assert_eq!(ja_ja_game_plan.layer_union_experts[0].len(), 8);
        assert!(!ja_ja_game_plan.task_bitmasks.contains_key(&TaskId("subtitle_ja_to_ja".into())));
        assert!(ja_ja_game_plan.task_router_bias.contains_key(&TaskId("think_ja_in_ja".into())));

        // 3. Explicit manifest.game_mask_dir overrides sibling auto-discovery
        let custom_game = tmp.join("custom_game");
        write_mask(&custom_game, "ja", "think_ja_in_zh", 4, 0.5);
        manifest.game_mask_dir = Some("custom_game".into());
        let (_d_exp, g_exp) = resolve_daily_and_game_mask_dirs(&tmp, Some(&manifest), "ja");
        assert_eq!(g_exp.as_deref(), Some(custom_game.as_path()));
        let exp_plan = load_union_plan(g_exp.as_deref(), "ja", "zh", None).unwrap();
        assert_eq!(exp_plan.layer_union_experts[0].len(), 4);

        // 4. Root directory containing masks_{her}_daily & masks_{her}_game
        manifest.mask_dir = ".".into();
        manifest.game_mask_dir = None;
        let (d_root, g_root) = resolve_daily_and_game_mask_dirs(&tmp, Some(&manifest), "ja");
        assert_eq!(d_root.as_deref(), Some(tmp.join("masks_ja_daily").as_path()));
        assert_eq!(g_root.as_deref(), Some(tmp.join("masks_ja_game").as_path()));

        // 5. Generic *_daily -> *_game fallback
        let gen_daily = tmp.join("pack_daily");
        let gen_game = tmp.join("pack_game");
        write_mask(&gen_daily, "ja", "think_ja_in_zh", 12, 0.1);
        write_mask(&gen_game, "ja", "think_ja_in_zh", 6, 0.2);
        manifest.mask_dir = "pack_daily".into();
        let (d_gen, g_gen) = resolve_daily_and_game_mask_dirs(&tmp, Some(&manifest), "ja");
        assert_eq!(d_gen.as_deref(), Some(gen_daily.as_path()));
        assert_eq!(g_gen.as_deref(), Some(gen_game.as_path()));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn three_family_think_lora_slot_masks_and_cvec_path_resolution() {
        use super::*;
        use crate::models_shelf::{BrainAdapterSpec, BrainManifest, NativeFileAsset};
        use wife_infer::w4m::LoraFamily;

        let manifest = BrainManifest {
            adapters: vec![
                BrainAdapterSpec {
                    name: "think_ja_in_zh".into(),
                    path: "think_ja_in_zh.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("think".into()),
                    family: Some(LoraFamily::Think),
                    input: json!("v44"),
                },
                BrainAdapterSpec {
                    name: "lpfchan_ja_rank37".into(),
                    path: "lpfchan_ja_rank37.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("speech_ja".into()),
                    family: Some(LoraFamily::SpeechPersona),
                    input: json!("v44"),
                },
                BrainAdapterSpec {
                    name: "listen_his_zh".into(),
                    path: "listen_his_zh.w4lora".into(),
                    language: Some("zh".into()),
                    task: Some("listen".into()),
                    family: Some(LoraFamily::ListenHis),
                    input: json!("v44"),
                },
                BrainAdapterSpec {
                    name: "listen_his_ja".into(),
                    path: "listen_his_ja.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("listen".into()),
                    family: Some(LoraFamily::ListenHis),
                    input: json!("v44"),
                },
                BrainAdapterSpec {
                    name: "subtitle_ja_to_zh".into(),
                    path: "subtitle_ja_to_zh.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("subtitle".into()),
                    family: Some(LoraFamily::Subtitle),
                    input: json!("v44"),
                },
            ],
            control_vectors_file: Some(NativeFileAsset {
                path: "cvec_ja.w4cv".into(),
                expected_bytes: None,
                sha256: None,
            }),
            ..Default::default()
        };

        let make_kernel = |her: &str, his: &str| {
            let plan = load_union_plan(None, her, his, None).unwrap();
            let lb_cfg = LivingBrainConfig::qwen4_35b_daily(her);
            let living = LivingBrain::new(lb_cfg, plan, EmotionStateLink::new(7.5));
            let mut kernel = WifeBrainKernel::from_living_brain(living, DAILY_SLOT_CTX, None, Vec::new());
            kernel.manifest = Some(manifest.clone());
            *kernel.his_lang.write() = Lang::from_code(his);
            *kernel.loaded_lang_pair.write() = (Lang::from_code(her), Lang::from_code(his));
            kernel
        };

        // (ja, zh) exact 4-slot masks: [think_ja_in_zh, lpfchan_ja_rank37, listen_his_zh, subtitle_ja_to_zh]
        let k_ja_zh = make_kernel("ja", "zh");
        assert_eq!(k_ja_zh.lora_scales_for_task("speech", "speech_ja"), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(k_ja_zh.lora_scales_for_task("speech", "vision"), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(k_ja_zh.lora_scales_for_task("speech", "vision_ja"), [1.0, 1.0, 0.0, 0.0]);
        for t in ["act", "profile", "reflect", "episodic_bridge"] {
            assert_eq!(k_ja_zh.lora_scales_for_task("speech", t), [1.0, 0.0, 0.0, 0.0], "task={t}");
        }
        assert_eq!(k_ja_zh.lora_scales_for_task("listen", "listen"), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(k_ja_zh.lora_scales_for_task("listen", "calculator"), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(k_ja_zh.lora_scales_for_task("subtitle", "subtitle"), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(k_ja_zh.lora_scales_for_task("base", "speech_ja"), [0.0, 0.0, 0.0, 0.0]);

        // (ja, ja) exact 3-slot masks: [think_ja_in_ja, lpfchan_ja_rank37, listen_his_ja] (no subtitle)
        let k_ja_ja = make_kernel("ja", "ja");
        assert_eq!(k_ja_ja.lora_scales_for_task("speech", "speech_ja"), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(k_ja_ja.lora_scales_for_task("vision", "vision_ja"), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(k_ja_ja.lora_scales_for_task("listen", "listen"), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(k_ja_ja.lora_scales_for_task("subtitle", "subtitle"), [0.0, 0.0, 0.0, 0.0]);

        // Retired non-Japanese her_lang MUST be rejected by switch_language_pair.
        assert!(k_ja_zh.switch_language_pair(Lang::Zh, Lang::Zh).is_err());
        assert!(k_ja_zh.switch_language_pair(Lang::En, Lang::Zh).is_err());
        assert!(k_ja_zh.switch_language(Lang::Zh).is_err());

        // resolve_cvec_path resolves cvec_ja.w4cv from manifest_dir.
        let tmp = std::env::temp_dir().join(format!("wife_cvec_resolve_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let ja_cv = tmp.join("cvec_ja.w4cv");
        std::fs::write(&ja_cv, b"W4C\0").unwrap();
        assert_eq!(resolve_cvec_path(&tmp, Some(&manifest), "ja").as_deref(), Some(ja_cv.as_path()));
        assert_eq!(resolve_cvec_path(&tmp, None, "ja"), None);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use serde_json::Value;
    use wife_infer::vision::{Qwen4VitConfig, VitBlockWeightsF32};

    static P4_GPU_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn make_tiny_vit_weights() -> Arc<Qwen4VitWeightsF32> {
        let cfg = Qwen4VitConfig {
            depth: 1,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            hidden_size: 16,
            num_heads: 2,
            intermediate_size: 32,
            num_pos_embed_side: 2,
            out_hidden_size: 128,
            rope_theta: 10_000.0,
            norm_eps: 1e-6,
        };
        let ln_w = |n| vec![1.0f32; n];
        let z = |n| vec![0.0f32; n];
        let blocks = vec![VitBlockWeightsF32 {
            norm1_w: ln_w(16),
            norm1_b: z(16),
            qkv_w: vec![0.01f32; 48 * 16],
            qkv_b: z(48),
            proj_w: vec![0.01f32; 16 * 16],
            proj_b: z(16),
            norm2_w: ln_w(16),
            norm2_b: z(16),
            fc1_w: vec![0.01f32; 32 * 16],
            fc1_b: z(32),
            fc2_w: vec![0.01f32; 16 * 32],
            fc2_b: z(16),
        }];
        Arc::new(Qwen4VitWeightsF32 {
            cfg,
            patch_embed_w: vec![0.01f32; 16 * 3 * 2 * 16 * 16],
            patch_embed_b: z(16),
            pos_embed_w: vec![0.0f32; 4 * 16],
            blocks,
            merger_norm_w: ln_w(16),
            merger_norm_b: z(16),
            merger_fc1_w: vec![0.01f32; 64 * 64],
            merger_fc1_b: z(64),
            merger_fc2_w: vec![0.01f32; 128 * 64],
            merger_fc2_b: z(128),
        })
    }

    #[test]
    fn wife_brain_kernel_e2e_gpu_native_coupled() {
        let _g = P4_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let tools_dir = match std::env::var("WIFE_BRAIN_TOOLS_DIR")
            .ok()
            .filter(|s| !s.is_empty() && Path::new(s).is_dir())
        {
            Some(d) => d,
            None => return,
        };
        let candidates: Vec<String> = std::env::var("WIFE_TEST_PYTHON")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && Path::new(s).is_file())
            .into_iter()
            .chain(std::iter::once("python".to_string()))
            .collect();
        let py = match candidates.into_iter().find(|cand| {
            std::process::Command::new(cand)
                .args(["-c", "import numpy, torch, safetensors, blake3"])
                .output()
                .is_ok_and(|o| o.status.success())
        }) {
            Some(p) => p,
            None => {
                eprintln!(
                    "[skip] no Python interpreter with required modules (numpy, torch, safetensors, blake3)"
                );
                return;
            }
        };
        let tmp_dir = std::env::temp_dir().join("wife_p4_kernel_e2e_gpu");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let w4m_path = tmp_dir.join("tiny_e2e.w4m");
        let ple_path = tmp_dir.join("tiny_e2e.w4ple");
        let cvec_path = tmp_dir.join("tiny_16.w4cv");
        let model_dir = tmp_dir.join("hf_tiny");
        std::fs::create_dir_all(&model_dir).unwrap();

        // Build a REAL compressed `.w4m` v2 (HuffQ4 + HuffQ5MagSign + PLE + blk.40 MTP) + 16-dim `.w4cv`
        let script = format!(
            r#"
import os, sys, json, numpy as np, torch
from pathlib import Path
from safetensors.torch import save_file
sys.path.insert(0, os.environ['WIFE_BRAIN_TOOLS_DIR'])
from qwen4_engine import w4m_format as wf
from qwen4_engine.pack_w4m import pack_w4m

model_dir = Path(r"{}")
num_layers = 4
num_experts = 4
top_k = 2
hidden = 128
inter = 128
vocab = 256
nk, nv, gd = 2, 4, 16
nh, nkvh, hd = 4, 2, 16
idx_h, idx_d = 2, 16
hc_lr = 16
layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_layers)]
config = {{
    "vision_start_token_id":252,"vision_end_token_id":253,"image_token_id":254,
    "text_config": {{
        "num_hidden_layers": num_layers,
        "mtp_num_hidden_layers": 1,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "hidden_size": hidden,
        "moe_intermediate_size": inter,
        "vocab_size": vocab,
        "eos_token_id": 248044,
        "hc_count": 4,
        "hc_low_rank": hc_lr,
        "linear_num_key_heads": nk,
        "linear_num_value_heads": nv,
        "linear_key_head_dim": gd,
        "num_attention_heads": nh,
        "num_key_value_heads": nkvh,
        "head_dim": hd,
        "index_n_heads": idx_h,
        "index_head_dim": idx_d,
        "index_compress_ratio": 4,
        "index_topk": 8,
        "layer_types": layer_types,
        "ple_layer_ids": [2],
        "ple_embed_dim": 512,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "split_ngram_parts": 2,
    }},
}}
(model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

rng = np.random.default_rng(2026)
def tn(shape, scale=0.05):
    return torch.from_numpy(rng.normal(0, scale, shape).astype(np.float32))
def t0(shape):
    return torch.zeros(shape, dtype=torch.float32)

ts = {{}}
ts["model.language_model.embed_tokens.weight"] = tn((vocab, hidden), 0.15)
ts["lm_head.weight"] = tn((vocab, hidden), 0.15)
ts["model.language_model.hyper_connection_mixer.hc_norm.weight"] = t0((4 * hidden,))
ts["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = tn((hc_lr, 4 * hidden))
ts["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = tn((4 * hidden, hc_lr))

c_dim = (2 * nk + nv) * gd
for l in range(num_layers):
    p = f"model.language_model.layers.{{l}}"
    for hcn in ("attn_hyper_connection", "mlp_hyper_connection"):
        ts[f"{{p}}.{{hcn}}.hc_norm.weight"] = t0((4 * hidden,))
        ts[f"{{p}}.{{hcn}}.input_mix_weight_down.weight"] = tn((hc_lr, 4 * hidden))
        ts[f"{{p}}.{{hcn}}.input_mix_weight_up.weight"] = tn((4 * hidden, hc_lr))
        ts[f"{{p}}.{{hcn}}.block_inject_weight.weight"] = tn((4, 4 * hidden))
    if layer_types[l] == "linear_attention":
        ts[f"{{p}}.linear_attn.in_proj_qkv.weight"] = tn((c_dim, hidden))
        ts[f"{{p}}.linear_attn.in_proj_z.weight"] = tn((nv * gd, hidden))
        ts[f"{{p}}.linear_attn.in_proj_a.weight"] = tn((nv, hidden))
        ts[f"{{p}}.linear_attn.in_proj_b.weight"] = tn((nv, hidden))
        ts[f"{{p}}.linear_attn.out_proj.weight"] = tn((hidden, nv * gd))
        ts[f"{{p}}.linear_attn.conv1d.weight"] = tn((c_dim, 1, 4))
        ts[f"{{p}}.linear_attn.A_log"] = tn((nv,), 0.2) - 1.0
        ts[f"{{p}}.linear_attn.dt_bias"] = tn((nv,), 0.1)
        ts[f"{{p}}.linear_attn.norm.weight"] = torch.full((gd,), 0.85)
    else:
        ts[f"{{p}}.self_attn.q_proj.weight"] = tn((nh * 2 * hd, hidden))
        ts[f"{{p}}.self_attn.k_proj.weight"] = tn((nkvh * hd, hidden))
        ts[f"{{p}}.self_attn.v_proj.weight"] = tn((nkvh * hd, hidden))
        ts[f"{{p}}.self_attn.o_proj.weight"] = tn((hidden, nh * hd))
        ts[f"{{p}}.self_attn.q_norm.weight"] = t0((hd,))
        ts[f"{{p}}.self_attn.k_norm.weight"] = t0((hd,))
        ts[f"{{p}}.self_attn.indexer.index_qk_proj.weight"] = tn((idx_h * idx_d + idx_d, hidden))
        ts[f"{{p}}.self_attn.indexer.q_layernorm.weight"] = t0((idx_d,))
        ts[f"{{p}}.self_attn.indexer.k_layernorm.weight"] = t0((idx_d,))
    ts[f"{{p}}.mlp.gate.weight"] = tn((num_experts, hidden), 0.1)
    ts[f"{{p}}.mlp.shared_expert.gate_proj.weight"] = tn((inter, hidden))
    ts[f"{{p}}.mlp.shared_expert.up_proj.weight"] = tn((inter, hidden))
    ts[f"{{p}}.mlp.shared_expert.down_proj.weight"] = tn((hidden, inter))
    ts[f"{{p}}.mlp.shared_expert_gate.weight"] = tn((hidden,), 0.1)
    ts[f"{{p}}.mlp.experts.gate_up_proj"] = tn((num_experts, 2 * inter, hidden), 0.08)
    ts[f"{{p}}.mlp.experts.down_proj"] = tn((num_experts, hidden, inter), 0.08)

ts["model.language_model.layers.1.ple.key_proj.weight"] = tn((4 * hidden, 512))
ts["model.language_model.layers.1.ple.value_proj.weight"] = tn((hidden, 512))
ts["model.language_model.layers.1.ple.norm_key.weight"] = t0((4 * hidden,))
ts["model.language_model.layers.1.ple.norm_query.weight"] = t0((4 * hidden,))
ts["model.language_model.layers.1.ple.norm_conv.weight"] = t0((4 * hidden,))
ts["model.language_model.layers.1.ple.conv1d.weight"] = tn((4 * hidden, 1, 4))
ts["model.language_model.layers.1.ple.ple_embedding.layer_multipliers"] = torch.tensor([1000003, 2000003, 3000017], dtype=torch.int64)
ts["model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"] = torch.arange(0, 16 * 8, 8, dtype=torch.int64)
ts["model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"] = torch.full((16,), 8, dtype=torch.int64)
ts["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"] = tn((64, 32), 0.1)
ts["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"] = tn((64, 32), 0.1)

ts["mtp.pre_fc_norm_embedding.weight"] = t0((hidden,))
ts["mtp.pre_fc_norm_hidden.weight"] = t0((hidden,))
ts["mtp.fc_embedding.weight"] = tn((hidden, hidden))
ts["mtp.fc_hidden.weight"] = tn((hidden, hidden))
ts["mtp.hyper_connection_mixer.hc_norm.weight"] = t0((4 * hidden,))
ts["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = tn((hc_lr, 4 * hidden))
ts["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = tn((4 * hidden, hc_lr))
mp = "mtp.layers.0"
for hcn in ("attn_hyper_connection", "mlp_hyper_connection"):
    ts[f"{{mp}}.{{hcn}}.hc_norm.weight"] = t0((4 * hidden,))
    ts[f"{{mp}}.{{hcn}}.input_mix_weight_down.weight"] = tn((hc_lr, 4 * hidden))
    ts[f"{{mp}}.{{hcn}}.input_mix_weight_up.weight"] = tn((4 * hidden, hc_lr))
    ts[f"{{mp}}.{{hcn}}.block_inject_weight.weight"] = tn((4, 4 * hidden))
ts[f"{{mp}}.self_attn.q_proj.weight"] = tn((nh * 2 * hd, hidden))
ts[f"{{mp}}.self_attn.k_proj.weight"] = tn((nkvh * hd, hidden))
ts[f"{{mp}}.self_attn.v_proj.weight"] = tn((nkvh * hd, hidden))
ts[f"{{mp}}.self_attn.o_proj.weight"] = tn((hidden, nh * hd))
ts[f"{{mp}}.self_attn.q_norm.weight"] = t0((hd,))
ts[f"{{mp}}.self_attn.k_norm.weight"] = t0((hd,))
ts[f"{{mp}}.self_attn.indexer.index_qk_proj.weight"] = tn((idx_h * idx_d + idx_d, hidden))
ts[f"{{mp}}.self_attn.indexer.q_layernorm.weight"] = t0((idx_d,))
ts[f"{{mp}}.self_attn.indexer.k_layernorm.weight"] = t0((idx_d,))
ts[f"{{mp}}.mlp.gate.weight"] = tn((num_experts, hidden), 0.1)
ts[f"{{mp}}.mlp.shared_expert.gate_proj.weight"] = tn((inter, hidden))
ts[f"{{mp}}.mlp.shared_expert.up_proj.weight"] = tn((inter, hidden))
ts[f"{{mp}}.mlp.shared_expert.down_proj.weight"] = tn((hidden, inter))
ts[f"{{mp}}.mlp.shared_expert_gate.weight"] = tn((hidden,), 0.1)
ts[f"{{mp}}.mlp.experts.gate_up_proj"] = tn((num_experts, 2 * inter, hidden), 0.08)
ts[f"{{mp}}.mlp.experts.down_proj"] = tn((num_experts, hidden, inter), 0.08)

save_file(ts, str(model_dir / "model.safetensors"))
summary = pack_w4m(
    model_dir=model_dir,
    output_path=Path(r"{}"),
    ple_output_path=Path(r"{}"),
    codec_mode="huff",
    verify_mode="sample",
    verify_sample=2,
    strict_norm_audit=False,
)

# Write 16-dim .w4cv (17 layers x 16 emotions x hidden FP16)
cv_data = rng.normal(0, 0.2, (17, 16, hidden)).astype(np.float16).tobytes()
cv_names = json.dumps(["love","longing","happy","shy","excited","relaxed","aroused","aggrieved","worried","anxious","scared","sad","frustrated","sleepy","puzzled","angry"]).encode("utf-8")
names_off = 128
data_off = wf.align_up(names_off + len(cv_names), 4096)
cv_hdr = wf.W4CvHeader(
    hidden_size=hidden,
    base_model_blake3=bytes.fromhex(summary["header_blake3"]),
    names_offset=names_off, names_bytes=len(cv_names),
    data_offset=data_off, data_bytes=len(cv_data),
    total_file_bytes=data_off + len(cv_data),
)
with open(r"{}", "wb") as f:
    f.write(cv_hdr.pack())
    f.write(cv_names + b"\x00" * (data_off - names_off - len(cv_names)))
    f.write(cv_data)
"#,
            model_dir.display(),
            w4m_path.display(),
            ple_path.display(),
            cvec_path.display()
        );
        let out = std::process::Command::new(py)
            .env("WIFE_BRAIN_TOOLS_DIR", &tools_dir)
            .arg("-c")
            .arg(&script)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "synth w4m failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        let mut plan = load_union_plan(None, "ja", "zh", None).unwrap();
        plan.task_bitmasks.insert(TaskId("subtitle".into()), vec![[u64::MAX; 4]; 41]);
        let emo = EmotionStateLink::new(7.5);
        let mut lb_cfg = LivingBrainConfig::qwen4_35b_daily("ja");
        lb_cfg.num_gdn_layers = 1;
        lb_cfg.num_qsa_layers = 1;
        lb_cfg.gdn_state_elems = 8;
        lb_cfg.gdn_conv_elems = 6;
        lb_cfg.ple_hist_elems = 9;
        let mut living = LivingBrain::new(lb_cfg, plan, emo.clone());
        living.set_tokenizer(wife_infer::Qwen4Tokenizer::from_w4m_config(&json!({"tokenizer":{"added_tokens":[
            {"content":"<think>","id":248},{"content":"</think>","id":249},
            {"content":"<|im_start|>","id":250},{"content":"<|im_end|>","id":251}]}})));
        let runner = Qwen4GpuRunner::load_from_w4m(
            &w4m_path,
            Some(&ple_path),
            &living.union_plan,
            Some(&cvec_path),
            &[],
            128,
        )
        .unwrap();
        living.attach_gpu_runner(runner);
        let kernel = WifeBrainKernel::from_living_brain(
            living,
            DAILY_SLOT_CTX,
            Some(make_tiny_vit_weights()),
            vec![ControlVectorEntry {
                emotion: "happy".into(),
                index: Some(2),
                per_unit: 2.0,
                max: 4.0,
            }],
        );

        // 1. Incremental context stream + exact O(1) token count + live speculative ASR prefill
        kernel.append_context_segment(0, "SYS");
        let n0 = kernel.exact_token_count().unwrap();
        assert!(n0 > 0);
        kernel.speculative_prefill_asr("hi");
        assert!(kernel.exact_token_count().unwrap() > n0);
        kernel.speculative_prefill_asr("hello");
        let n_hello = kernel.exact_token_count().unwrap();
        assert!(n_hello > n0);
        kernel.speculative_prefill_asr("hello");
        assert_eq!(kernel.exact_token_count(), Some(n_hello));
        kernel.speculative_prefill_asr("");
        assert_eq!(kernel.exact_token_count(), Some(n0));
        assert_eq!(kernel.living_brain().lock().gpu_runner.as_ref().unwrap().seq_pos, 0);

        // 2. stream_turn + live mid-turn atomic emotion edit
        let req = TurnRequest {
            cloud_scope: None,
            messages: vec![("user".into(), "ok".into())],
            schema: None,
            max_tokens: 4,
            think: false,
            think_budget: None,
            sampling: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            adapter: "speech".into(),
            control_vectors: vec![ControlVectorScale { id: 0, scale: 1.5 }],
            task_id: "speech_ja".into(),
            images: Vec::new(),
            epoch_checkpoint_id: Some(1),
            assistant_prefill: None,
        };
        let cancel = AtomicBool::new(false);
        let mut pieces = 0usize;
        kernel
            .stream_turn(&req, &cancel, &mut |_p| {
                // Flip emotion mid-turn without taking any mutex!
                kernel.set_live_emotion(2, 0.0);
                kernel.set_live_emotion(15, 2.0);
                pieces += 1;
            })
            .unwrap();
        assert!(pieces >= 1);

        // 3. Exact delivered-text rollback
        let before_rb = kernel.exact_token_count().unwrap();
        kernel.commit_delivered_text("unrelated", "u");
        assert_eq!(kernel.exact_token_count(), Some(before_rb));
        assert!(kernel.delivery.lock().is_some());
        {
            let mut living = kernel.brain.lock();
            let anchors = kernel.anchors.lock();
            let checkpoint = anchors.prompt.as_ref().unwrap();
            let runner = living.gpu_runner.as_mut().unwrap();
            runner.rewind_checkpoint(checkpoint).unwrap();
            let expected = runner.read_last_logits().unwrap();
            let raw = r#"{"voice":"ab","inner_thought":"x"}"#;
            let ids: Vec<u32> = raw.bytes().map(u32::from).collect();
            runner.prefill_tokens_noread(&ids, "speech_ja", true, &[0.;16], &[0.;4]).unwrap();
            living.stream.truncate_to(checkpoint.position());
            living.stream.append_segment(ContextLayer::L5Sensory, &ids);
            drop(anchors);
            drop(living);
            kernel.commit_delivered_text("ab", "");
            let mut living = kernel.brain.lock();
            let runner = living.gpu_runner.as_mut().unwrap();
            assert_eq!(runner.read_last_logits().unwrap(), expected);
            let pos = runner.seq_pos;
            drop(living);
            kernel.commit_delivered_text("ab", "a");
            assert_eq!(kernel.exact_token_count(), Some(pos));
        }

        // 4. Zero-Copy Prefix Branch FSM auxiliary call
        let aux_schema = json!({
            "type": "object",
            "required": ["action"],
            "additionalProperties": false,
            "properties": { "action": { "enum": ["add", "skip"] } }
        });
        let aux_req = TurnRequest {
            schema: Some(aux_schema.clone()),
            adapter: "act".into(),
            task_id: "act".into(),
            control_vectors: Vec::new(),
            max_tokens:64,
            ..req.clone()
        };
        let aux_out = kernel.adapter_call(&aux_req, &cancel).unwrap();
        let first = kernel.vram_telemetry().unwrap().unwrap();
        let _ = kernel.adapter_call(&aux_req, &cancel).unwrap();
        let second = kernel.vram_telemetry().unwrap().unwrap();
        assert!(second.branch_prefix_tokens_reused > first.branch_prefix_tokens_reused);
        assert_eq!(second.branch_vmm_resizes, first.branch_vmm_resizes);
        let aux_val: Value = serde_json::from_str(&aux_out).unwrap();
        assert!(wife_infer::grammar::validate_against_schema(&aux_val, &aux_schema));

        // 5. Subtitle yields to queued speech but observes owner cancellation.
        let sub_cancel = AtomicBool::new(false);
        let sub_schema = json!({
            "type": "object",
            "required": ["zh"],
            "additionalProperties": false,
            "properties": { "zh": { "type": "string", "minLength": 1, "maxLength": 4 } }
        });
        let sub_req = TurnRequest {
            schema: Some(sub_schema.clone()),
            task_id: "subtitle".into(),
            ..aux_req.clone()
        };
        let sub_out = kernel.subtitle_call(&sub_req, &sub_cancel).unwrap();
        sub_cancel.store(true, Ordering::Release);
        assert!(kernel.subtitle_call(&sub_req, &sub_cancel).is_err());
        let sub_val: Value = serde_json::from_str(&sub_out).unwrap();
        assert!(wife_infer::grammar::validate_against_schema(&sub_val, &sub_schema));

        // 5b. I1 prefill4 + I2b L1 prefix pin + PASTA +0.5 live GPU verification,
        // plus Blocker #1 (disabled -> set_qsa_pin_prefix_tokens restores +0.5, negative alpha sanitized,
        // branch_in_use guard) and Blocker #2 (retire_owner clears stale pin while prime_system keeps it armed).
        let pf_prefix = wife_mind::protocol::BeatMode::Single.assistant_prefill();
        let pf_req = TurnRequest {
            messages: vec![
                ("system".into(), "system rules for dialogue".into()),
                ("user".into(), "ok".into()),
            ],
            assistant_prefill: Some(pf_prefix.to_string()),
            ..req.clone()
        };
        let mut pf_out = String::new();
        kernel
            .stream_turn(&pf_req, &cancel, &mut |p| pf_out.push_str(p))
            .expect("prefill4 stream_turn failed");
        assert!(
            pf_out.starts_with(pf_prefix),
            "prefill4 must prepend exact prefix to streamed output: {pf_out:?}"
        );
        let auto_l1_pin = kernel
            .living_brain()
            .lock()
            .gpu_runner
            .as_ref()
            .unwrap()
            .l1_prefix_pin();
        assert!(auto_l1_pin.l1_token_end > 0, "dialogue turn must pin exact system prompt boundary");
        assert!(
            (auto_l1_pin.pasta_alpha - wife_infer::DEFAULT_PASTA_ALPHA).abs() < 1e-6,
            "dialogue turn must enable PASTA +0.5"
        );

        // Coexistence: explicit BrainClient::set_qsa_pin_prefix_tokens override survives stream_turn,
        // and resetting with 0 restores automatic exact system_end_planned pinning.
        BrainClient::set_qsa_pin_prefix_tokens(&kernel, 6).expect("explicit override 6");
        let mut pf_override_out = String::new();
        kernel
            .stream_turn(&pf_req, &cancel, &mut |p| pf_override_out.push_str(p))
            .expect("stream_turn with explicit pin override failed");
        assert_eq!(
            kernel.living_brain().lock().gpu_runner.as_ref().unwrap().l1_prefix_pin(),
            wife_infer::L1PrefixPinConfig::new(6)
        );
        BrainClient::set_qsa_pin_prefix_tokens(&kernel, 0).expect("clear explicit override");
        let mut pf_auto_out = String::new();
        kernel
            .stream_turn(&pf_req, &cancel, &mut |p| pf_auto_out.push_str(p))
            .expect("stream_turn after clearing override failed");
        assert_eq!(
            kernel.living_brain().lock().gpu_runner.as_ref().unwrap().l1_prefix_pin(),
            auto_l1_pin
        );

        // Blocker #1 & #2 runner-level regressions on live GPU runner.
        {
            let mut living = kernel.brain.lock();
            let runner = living.gpu_runner.as_mut().unwrap();
            // Blocker #1a: disabled -> set_qsa_pin_prefix_tokens(964) restores PASTA +0.5.
            runner.set_l1_prefix_pin(wife_infer::L1PrefixPinConfig::disabled());
            assert_eq!(runner.l1_prefix_pin(), wife_infer::L1PrefixPinConfig::disabled());
            runner.set_qsa_pin_prefix_tokens(964);
            assert_eq!(
                runner.l1_prefix_pin(),
                wife_infer::L1PrefixPinConfig::new(964),
                "set_qsa_pin_prefix_tokens(964) after disabled must restore pasta_alpha=0.5"
            );
            // Blocker #1b: negative / NaN pasta_alpha is sanitized to 0.0.
            runner.set_l1_prefix_pin(wife_infer::L1PrefixPinConfig::with_alpha(964, -0.75));
            assert_eq!(runner.l1_prefix_pin().pasta_alpha, 0.0);
            assert_eq!(runner.l1_prefix_pin().effective_pasta_alpha(), 0.0);
            runner.set_l1_prefix_pin(wife_infer::L1PrefixPinConfig::with_alpha(964, f32::NAN));
            assert_eq!(runner.l1_prefix_pin().pasta_alpha, 0.0);
            // Blocker #1c: branch_in_use guard blocks both setters inside active branch.
            runner.set_l1_prefix_pin(wife_infer::L1PrefixPinConfig::new(48));
            let expected_guarded = runner.l1_prefix_pin();
            runner
                .with_branch(false, |r| {
                    r.set_l1_prefix_pin(wife_infer::L1PrefixPinConfig::new(999));
                    r.set_qsa_pin_prefix_tokens(123);
                    Ok(())
                })
                .expect("branch_in_use guard check");
            assert_eq!(
                runner.l1_prefix_pin(),
                expected_guarded,
                "set_l1_prefix_pin / set_qsa_pin_prefix_tokens must be ignored while branch_in_use"
            );
            // Blocker #2a: retire_owner clears stale l1_prefix_pin.
            runner.retire_owner();
            assert_eq!(
                runner.l1_prefix_pin(),
                wife_infer::L1PrefixPinConfig::disabled(),
                "retire_owner must clear stale l1_prefix_pin"
            );
            // Blocker #2b: prime_system (calls begin_replay(0) -> reset_state_async) MUST keep l1_prefix_pin armed.
            runner.reset_state().expect("reset_state before prime_system");
            let armed = wife_infer::L1PrefixPinConfig::new(8);
            runner.set_l1_prefix_pin(armed);
            let prime_toks = [1u32, 2, 3, 4, 5, 6, 7, 8];
            let primed = runner
                .prime_system(&prime_toks, "speech_ja", &[0.0; 16], &[0.0; 4], &|| false)
                .expect("prime_system failed");
            assert!(primed.is_some(), "prime_system should succeed on idle runner");
            assert_eq!(
                runner.l1_prefix_pin(),
                armed,
                "prime_system -> reset_state_async must NOT wipe armed l1_prefix_pin"
            );
            runner.retire_owner();
        }

        // 6. Hot his_lang switch (ja, zh) -> (ja, en) -> (ja, zh) keeps subtitle in union plan
        kernel.switch_language_pair(Lang::Ja, Lang::En).unwrap();
        assert_eq!(kernel.current_language(), Lang::Ja);
        assert_eq!(kernel.his_language(), Lang::En);
        assert!(kernel
            .living_brain()
            .lock()
            .union_plan
            .task_bitmasks
            .contains_key(&TaskId("subtitle".into())));
        kernel.switch_language_pair(Lang::Ja, Lang::Zh).unwrap();
        assert_eq!(kernel.his_language(), Lang::Zh);

        // 7. VRAM mode switch Daily -> Game -> Daily with VMM release + PDH check
        kernel.set_vram_mode(true).unwrap();
        assert_eq!(kernel.current_vram_mode(), VramMode::Game);
        assert_eq!(kernel.slot_context(), Some(GAME_SLOT_CTX));
        let rgb = vec![120u8; 32 * 32 * 3];
        // Random tiny weights cannot learn when to end an open string.
        // Use a finite language on this 128-position graph, then validate
        // the actual decoded object against the production screen schema.
        let mut finite = screen_schema();
        finite["properties"]["description"] = json!({"type":"string","enum":["x","y"]});
        let raw = kernel.describe_observation(32, 32, &rgb, "hi", finite).unwrap();
        let observation: Value = serde_json::from_str(&raw).unwrap();
        assert!(wife_infer::grammar::validate_against_schema(&observation, &screen_schema()));
        assert!(matches!(observation["description"].as_str(), Some("x" | "y")));
        let telemetry = kernel.vram_telemetry().unwrap().unwrap();
        assert!(telemetry.is_game_mode);
        assert_eq!(telemetry.branch_mapped_bytes, 0);
        kernel.set_vram_mode(false).unwrap();
        assert_eq!(kernel.current_vram_mode(), VramMode::Daily);
        assert_eq!(kernel.slot_context(), Some(DAILY_SLOT_CTX));

        // Verify PDH helper executes safely on Windows without panicking
        let _ = query_external_vram_mib_pdh();

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn character_change_preserves_both_mask_tiers_and_discards_prefix() {
        let mut cfg = LivingBrainConfig::qwen4_35b_daily("ja");
        cfg.num_gdn_layers = 0;
        let daily = load_union_plan(None, "ja", "zh", None).unwrap();
        let mut game = daily.clone();
        let id = TaskId("speech_ja".into());
        game.task_bitmasks.get_mut(&id).unwrap()[0][0] = 255;
        let mut living = LivingBrain::new(cfg, daily, EmotionStateLink::new(7.5));
        living.install_game_plan(Some(game));
        let kernel = WifeBrainKernel::from_living_brain(living, DAILY_SLOT_CTX, None, vec![]);
        kernel.set_vram_mode(true).unwrap();
        let his = kernel.his_language();
        kernel.switch_language_pair(Lang::Ja, his).unwrap();
        assert_eq!(kernel.brain.lock().union_plan.task_bitmasks[&id][0][0], 255);
        assert!(kernel.last_prefix_key.lock().is_none());
        kernel.set_vram_mode(false).unwrap();
        assert_eq!(kernel.brain.lock().union_plan.task_bitmasks[&id][0][0], u64::MAX);
        kernel.set_vram_mode(true).unwrap();
        assert_eq!(kernel.brain.lock().union_plan.task_bitmasks[&id][0][0], 255);
    }

    #[test]
    fn codex_part1_h06_h14_m09_task_and_cache_key_fixes() {
        // H06: subtitle_ja_to_zh matches Subtitle family and resolves to isolated non-preemptible branch.
        assert_eq!(TaskFamily::from_task_name("subtitle_ja_to_zh"), TaskFamily::Subtitle);
        assert_eq!(TaskFamily::from_task_name("subtitle"), TaskFamily::Subtitle);
        let cfg = LivingBrainConfig::qwen4_35b_daily("ja");
        let mut bitmasks = std::collections::HashMap::new();
        bitmasks.insert(TaskId("subtitle_ja_to_zh".into()), vec![[u64::MAX; 4]; 41]);
        let plan = ActiveUnionPlan {
            num_layers: 41,
            num_experts: 256,
            layer_union_experts: vec![Vec::new(); 41],
            global_to_pool_slot: vec![vec![-1i16; 256]; 41],
            task_bitmasks: bitmasks,
            task_router_bias: std::collections::HashMap::new(),
            layer_weighted_mass: vec![Vec::new(); 41],
        };
        let brain = LivingBrain::new(cfg, plan.clone(), EmotionStateLink::new(1.0));
        let br = brain.branch_aux_call(TaskId("subtitle_ja_to_zh".into()), &[1, 2], true);
        assert!(br.is_subtitle_non_preemptible());
        assert!(!br.preemptible);
        assert_eq!(br.prefix_token_count, 0);

        // H14: foreground dialogue task classification covers speech* and vision* only.
        assert!(is_foreground_dialogue_task("speech"));
        assert!(is_foreground_dialogue_task("speech_ja"));
        assert!(is_foreground_dialogue_task("vision"));
        assert!(is_foreground_dialogue_task("vision_ja"));
        assert!(is_foreground_dialogue_task("blind"));
        use wife_infer::w4m::DialogueVisual;
        assert_eq!(TaskId::dialogue("ja", DialogueVisual::default()).0, "speech_ja");
        assert_eq!(TaskId::dialogue("ja", DialogueVisual { requested: true, seen: false }).0, "blind_ja");
        assert_eq!(TaskId::dialogue("ja", DialogueVisual { requested: false, seen: true }).0, "vision_ja");
        let mut task_plan = plan.clone();
        for id in ["speech_ja", "vision", "blind"] {
            task_plan.task_bitmasks.insert(TaskId(id.into()), vec![[1; 4]; 41]);
        }
        assert_eq!(resolve_mask_key(&task_plan, "vision_ja", "ja", "zh"), "vision");
        assert_eq!(resolve_mask_key(&task_plan, "blind_ja", "ja", "zh"), "blind");
        assert_eq!(resolve_mask_key(&task_plan, "act", "ja", "zh"), "act");
        assert!(!is_foreground_dialogue_task("listen"));
        assert!(!is_foreground_dialogue_task("act"));
        assert!(!is_foreground_dialogue_task("subtitle_ja_to_zh"));

        // M09: PrefixCacheKey distinguishes mask key, hash, weight digest, adapter, and LoRA scale bits.
        let h1 = hash_task_mask(&plan, "subtitle_ja_to_zh");
        let k1 = PrefixCacheKey {
            logical_task: "speech_ja".into(),
            mask_key: "think_ja_in_zh".into(),
            mask_hash: h1,
            tier: VramMode::Daily,
            weight_digest: [1u8; 32],
            adapter: "speech".into(),
            lora_bits: [1.0f32.to_bits(), 0, 0, 0],
            cvec_bits: [0; 16],
        };
        let mut vision = k1.clone();
        vision.logical_task = "vision".into();
        assert_eq!(k1.change(&vision), "task");
        let mut k2 = k1.clone();
        k2.adapter = "base".into();
        let mut k3 = k1.clone();
        k3.lora_bits[0] = 0.5f32.to_bits();
        let mut k4 = k1.clone();
        k4.weight_digest[0] = 2;
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);
        assert_ne!(k1, k4);
        let mut game = k1.clone();
        game.tier = VramMode::Game;
        assert_ne!(k1, game);
        let mut steered = k1.clone();
        steered.cvec_bits[0] = 0.5f32.to_bits();
        assert_ne!(k1, steered);
        let mut changed = plan.clone();
        changed.task_router_bias.insert(TaskId("subtitle_ja_to_zh".into()), vec![vec![1; 256]; 41]);
        assert_ne!(h1, hash_task_mask(&changed, "subtitle_ja_to_zh"));
    }

    fn shelf_kernel() -> Option<WifeBrainKernel> {
        shelf_kernel_in_tier(false)
    }

    fn shelf_kernel_in_tier(game: bool) -> Option<WifeBrainKernel> {
        let shelf_dir = std::env::var("WIFE_BRAINS_DIR").ok()?;
        let manifest_name = std::env::var("WIFE_BRAIN_MANIFEST").ok()?;
        let shelf = Path::new(&shelf_dir);
        let offered = crate::models_shelf::offered_brains(shelf).expect("offered_brains failed");
        let item = offered
            .iter()
            .find(|b| {
                b.manifest_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n == manifest_name.as_str())
            })
            .unwrap_or_else(|| panic!("{manifest_name} not found in offered_brains"));
        assert!(item.startable, "manifest must be startable");
        assert_eq!(item.layout_error, None, "manifest layout_error must be None");
        println!(
            "[SHELF-E2E] Shelf OK: {} | startable={} | layout_error={:?}",
            item.manifest_path.display(),
            item.startable,
            item.layout_error
        );

        let manifest = crate::models_shelf::read_manifest(&item.manifest_path).expect("read_manifest failed");
        let t_load = Instant::now();
        let kernel = WifeBrainKernel::from_manifest(&item.manifest_path, manifest, Lang::Ja, game)
            .expect("WifeBrainKernel::from_manifest failed");
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[SHELF-E2E] Loaded in {:.1} ms | her={} his={} vram_mode={:?}",
            load_ms,
            kernel.current_language().code(),
            kernel.his_language().code(),
            kernel.current_vram_mode()
        );
        assert_eq!(kernel.current_language(), Lang::Ja);
        assert_eq!(kernel.his_language(), Lang::Zh);

        Some(kernel)
    }

    #[test]
    #[ignore = "requires the native shelf and a CUDA device"]
    fn real_shelf_initial_speech_prefix_is_exact_and_private() {
        use wife_mind::brain::SpeechPrefix;
        let _g = P4_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let kernel = shelf_kernel().expect("explicit shelf fixture");
        let cache = kernel.speech_prefix_cache().unwrap();
        let system = wife_i18n::LocaleContext::new(Lang::Ja, Lang::Zh).her()
            .text(wife_i18n::PromptKey::CoreJsonContract).into_string();
        let req = TurnRequest {
            cloud_scope: None,
            messages: vec![("system".into(), system.clone()), ("user".into(), "Hello".into())],
            schema: None, max_tokens: 8, think: true, think_budget: None,
            sampling: SamplingParams::greedy(), adapter: "speech".into(),
            control_vectors: vec![ControlVectorScale { id: 0, scale: 0.75 }],
            task_id: "speech_ja".into(), images: vec![], epoch_checkpoint_id: Some(7), assistant_prefill: None,
        };
        let render = || {
            let mut reply = String::new();
            kernel.stream_turn(&req, &AtomicBool::new(false), &mut |s| reply.push_str(s)).unwrap();
            let mut living = kernel.brain.lock();
            let count = living.stream.exact_token_count();
            let runner = living.gpu_runner.as_mut().unwrap();
            let logits = runner.read_last_logits().unwrap();
            assert_eq!(runner.seq_pos, count);
            (reply, logits.into_iter().map(f32::to_bits).collect::<Vec<_>>())
        };
        let cold = render();
        assert!(!cache.needs_prefix());

        // Only the accepted wire reply can extend history. A pending ASR
        // suffix remains provisional while that history is being prepared.
        let prior = |reply: String| SpeechPrefix {
            system: system.clone(), previous_reply: Some(reply), task: req.task_id.clone(),
            control_vectors: req.control_vectors.clone(), epoch: 7,
        };
        kernel.speculative_prefill_asr("Draft");
        assert!(cache.needs_prefix());
        let tentative = kernel.exact_token_count();
        cache.prepare(prior("Unrelated".to_owned())).unwrap();
        assert!(cache.needs_prefix());
        assert_eq!(kernel.exact_token_count(), tentative);
        cache.prepare(prior(cold.0.clone())).unwrap();
        assert!(!cache.needs_prefix());
        let committed = {
            let living = kernel.brain.lock();
            let count = living.asr_prefill_base_len().unwrap();
            assert_eq!(count, living.gpu_runner.as_ref().unwrap().seq_pos);
            let draft: Vec<_> = living.stream.layers.iter().flatten().skip(count).copied().collect();
            assert_eq!(draft, living.tokenizer.encode("Draft"));
            count
        };
        kernel.speculative_prefill_asr("");
        assert_eq!(kernel.exact_token_count(), Some(committed));
        let mut continued = req.clone();
        continued.messages.push(("assistant".into(), cold.0.clone()));
        continued.messages.push(("user".into(), "Next".into()));
        let continue_turn = || {
            let mut reply = String::new();
            kernel.stream_turn(&continued, &AtomicBool::new(false), &mut |s| reply.push_str(s)).unwrap();
            let mut living = kernel.brain.lock();
            let r = living.gpu_runner.as_mut().unwrap();
            r.rewind_checkpoint(kernel.anchors.lock().prompt.as_ref().unwrap()).unwrap();
            (reply, r.read_last_logits().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>())
        };
        let warm = continue_turn();
        assert_eq!(kernel.reused_prompt_tokens.load(Ordering::Relaxed), committed);
        kernel.switch_language_pair(Lang::Ja, Lang::Zh).unwrap();
        assert!(continue_turn() == warm, "staged history changed the follow-up");

        let mut matched_tokens = 0;
        for mode in ["match", "tokens", "epoch", "owner", "steering"] {
            kernel.switch_language_pair(Lang::Ja, Lang::Zh).unwrap();
            kernel.speculative_prefill_asr("Partial");
            assert!(cache.needs_prefix());
            let count = kernel.exact_token_count();
            let mut predicted = SpeechPrefix {
                system: system.clone(), previous_reply: None, task: req.task_id.clone(),
                control_vectors: req.control_vectors.clone(), epoch: 7,
            };
            match mode {
                "tokens" => predicted.system.push('!'),
                "epoch" => predicted.epoch += 1,
                "steering" => {
                    // Resolve the actual direction rather than assuming every shelf uses id zero.
                    if let Some(id) = kernel.cvec_table.iter().position(|c| steering::emotion_dim_index(&c.emotion).is_some()) {
                        predicted.control_vectors.push(ControlVectorScale { id, scale: -0.2 });
                    } else {
                        continue;
                    }
                }
                _ => {}
            }
            let before = kernel.emotions.snapshot_capped_scales();
            cache.prepare(predicted).unwrap();
            assert!(!cache.needs_prefix());
            assert_eq!(kernel.emotions.snapshot_capped_scales(), before);
            assert_eq!(kernel.exact_token_count(), count);
            assert_eq!(kernel.brain.lock().gpu_runner.as_ref().unwrap().seq_pos, 0);
            if mode == "owner" { kernel.switch_language_pair(Lang::Ja, Lang::Zh).unwrap(); }
            let result = render();
            let used = kernel.reused_prompt_tokens.load(Ordering::Relaxed);
            if mode == "match" {
                matched_tokens = used;
                assert!(used > 0);
            } else {
                assert_eq!(used, 0, "reused stale {mode} prefix");
            }
            assert!(result == cold, "changed generated text or logits in {mode} case");
        }
        {
            let mut living = kernel.brain.lock();
            let ids = living.tokenizer.encode(&system);
            let runner = living.gpu_runner.as_mut().unwrap();
            let lora = [1.0, 1.0, 0.0, 0.0];
            let cv = [0.0; 16];
            let task = "think_ja_in_zh";
            let tile = runner.prefill_tile_tokens();
            let len = tile + 17;
            let history: Vec<_> = ids.iter().copied().cycle().take(len).collect();
            runner.reset_state().unwrap();
            runner.prefill_tokens_noread(&ids, task, true, &cv, &lora).unwrap();
            let origin = runner.capture_snapshot().unwrap();
            let expected = runner.prefill_tokens(&history, task, true, &cv, &lora).unwrap();
            runner.rewind_checkpoint(&origin).unwrap();
            runner.prefill_tokens_noread(&history[..tile], task, true, &cv, &lora).unwrap();
            let actual = runner.prefill_tokens(&history[tile..], task, true, &cv, &lora).unwrap();
            assert!(actual.iter().map(|v| v.to_bits()).eq(expected.iter().map(|v| v.to_bits())),
                "history checkpoint changed a complete prefill tile");
        }
        println!("[SHELF] isolated system prefill reused {matched_tokens} tokens with identical logits");
    }

    #[test]
    #[ignore = "requires explicit nested native model shelf"]
    fn real_shelf_direct_game_start() {
        let _g = P4_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let kernel = shelf_kernel_in_tier(true).expect("explicit shelf fixture");
        assert_eq!(kernel.current_vram_mode(), VramMode::Game);
        let run = |game: bool| -> Vec<f32> {
            let mut brain = kernel.brain.lock();
            let ids = brain.tokenizer.encode("17 * 38 =");
            let task = resolve_mask_key(&brain.union_plan, "speech_ja", "ja", "zh");
            let r = brain.gpu_runner.as_mut().unwrap();
            assert_eq!(r.is_game_mode(), game);
            assert_eq!(r.uses_nested_game_masks(), game);
            assert_eq!(r.has_mtp(), !game);
            r.reset_state().unwrap();
            r.prefill_tokens_noread(&ids, &task, true, &[0.05; 16], &[1.,1.,0.,0.]).unwrap();
            r.read_last_logits().unwrap()
        };
        let direct = run(true);
        let before = kernel.vram_telemetry().unwrap().unwrap();
        assert_eq!(before.expert_vram_mapped_bytes, before.game_hot_bytes);
        kernel.set_vram_mode(false).unwrap();
        let daily = run(false);
        assert!(daily.iter().all(|x| x.is_finite()));
        kernel.set_vram_mode(true).unwrap();
        let switched = run(true);
        assert!(switched.iter().all(|x| x.is_finite()));
        assert_eq!(direct.len(), switched.len());
        assert!(direct.iter().zip(&switched).all(|(a, b)| a.to_bits() == b.to_bits()));
        let after = kernel.vram_telemetry().unwrap().unwrap();
        assert_eq!(before.expert_vram_mapped_bytes, after.expert_vram_mapped_bytes);
        assert_eq!(before.kv_vram_mapped_bytes, after.kv_vram_mapped_bytes);
    }

    #[test]
    #[ignore = "requires explicit native model shelf"]
    fn real_shelf_visual_wire() {
        let _g = P4_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let kernel = shelf_kernel().expect("explicit shelf fixture");
        let pixels: Vec<u8> = (0..96 * 64 * 3).map(|i| ((i * 13 + i / 7) % 256) as u8).collect();
        let prompt = wife_i18n::LocaleContext::new(Lang::Ja, Lang::Zh)
            .her()
            .text(wife_i18n::PromptKey::VisionCueCameraFmt)
            .into_string();
        let cam_schema = serde_json::json!({
            "type": "object",
            "required": ["visible", "description", "speaking", "occluded", "expression", "confidence"],
            "additionalProperties": false,
            "properties": {
                "visible": { "type": "boolean" },
                "description": { "type": "string", "maxLength": wife_mind::protocol::RUNAWAY_MAX_CHARS },
                "speaking": { "type": "boolean" },
                "occluded": { "type": "boolean" },
                "expression": { "type": "string", "enum": ["none", "smile", "frown", "sigh"] },
                "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
            }
        });
        let raw = kernel
            .describe_camera_rgb(96, 64, &pixels, &prompt, cam_schema.clone())
            .unwrap();
        let camera: Value = serde_json::from_str(&raw).unwrap();
        assert!(wife_infer::grammar::validate_against_schema(&camera, &cam_schema));
        kernel.set_vram_mode(true).unwrap();
        for his_lang in [Lang::Zh, Lang::Ja, Lang::En] {
            let prompt = wife_i18n::LocaleContext::new(Lang::Ja, his_lang)
                .her()
                .text(wife_i18n::PromptKey::AuxVlmScreen)
                .into_string();
            let start = Instant::now();
            let raw = kernel.describe_image_rgb(96, 64, &pixels, &prompt).unwrap();
            let screen: Value = serde_json::from_str(&raw).unwrap();
            assert!(wife_infer::grammar::validate_against_schema(&screen, &screen_schema()));
            println!("[SHELF-VISION] her=ja his={} bytes={} elapsed_ms={:.1}",
                his_lang.code(), raw.len(), start.elapsed().as_secs_f64() * 1e3);
        }
        assert_eq!(kernel.vram_telemetry().unwrap().unwrap().branch_mapped_bytes, 0);
    }

    #[test]
    #[ignore]
    fn real_game_spill_replay_before_archive_commit() {
        let _g = P4_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let Some(kernel) = shelf_kernel() else { return };
        let callback = Arc::new(AtomicUsize::new(0));
        let notified = Arc::clone(&callback);
        kernel.set_episodic_spill_callback(Arc::new(move |spilled, retained| {
            assert_eq!(retained, GAME_SLOT_CTX);
            notified.store(spilled, Ordering::Release);
        }));
        let mut request = TurnRequest {
            cloud_scope: None,
            messages: vec![("user".into(), "0".repeat(GAME_SLOT_CTX + 512))],
            schema: Some(json!({"type":"object","required":["id"],"additionalProperties":false,
                "properties":{"id":{"enum":["a"]}}})),
            max_tokens: wife_mind::brain::RUNAWAY_MAX_TOKENS,
            think: false,
            think_budget: None,
            sampling: SamplingParams { temperature: 0.0, ..Default::default() },
            adapter: "speech".into(),
            control_vectors: Vec::new(),
            task_id: "speech_ja".into(),
            images: Vec::new(),
            epoch_checkpoint_id: Some(1),
            assistant_prefill: None,
        };
        let run = |req: &TurnRequest| {
            let mut output = String::new();
            kernel.stream_turn(req, &AtomicBool::new(false), &mut |p| output.push_str(p)).unwrap();
            assert_eq!(serde_json::from_str::<Value>(&output).unwrap(), json!({"id":"a"}));
            let living = kernel.brain.lock();
            let runner = living.gpu_runner.as_ref().unwrap();
            assert_eq!(runner.seq_pos, living.stream.exact_token_count());
            runner.seq_pos
        };
        let daily = run(&request);
        assert!(daily > GAME_SLOT_CTX);
        kernel.set_vram_mode(true).unwrap();
        let ticket = kernel.pending_episodic_spill().unwrap();
        assert_eq!(callback.load(Ordering::Acquire), daily - GAME_SLOT_CTX);
        request.messages[0].1.push_str("1234");
        let prompt = kernel.count_messages_tokens(&request.messages);
        assert!(prompt > GAME_SLOT_CTX);
        assert!(run(&request) > prompt);
        assert_eq!(kernel.reused_prompt_tokens.load(Ordering::Acquire), 0);
        let stats = kernel.vram_telemetry().unwrap().unwrap();
        assert_eq!(stats.pending_archive_tokens, daily - GAME_SLOT_CTX);
        assert!(stats.spill_d2h_bytes > 0);
        assert_eq!(kernel.brain.lock().gpu_runner.as_ref().unwrap().context_limit(),
            prompt + request.max_tokens);
        request.messages[0].1 = "1".into();
        request.epoch_checkpoint_id = Some(2);
        assert!(run(&request) < GAME_SLOT_CTX);
        assert_eq!(kernel.pending_episodic_spill(), Some(ticket));
        assert!(!kernel.acknowledge_episodic_spill(ticket + 1));
        assert!(kernel.acknowledge_episodic_spill(ticket));
        assert!(!kernel.acknowledge_episodic_spill(ticket));
        assert_eq!(kernel.vram_telemetry().unwrap().unwrap().pending_archive_tokens, 0);
        kernel.set_vram_mode(false).unwrap();
        assert_eq!(kernel.slot_context(), Some(kernel.daily_slot_ctx));
    }

    #[test]
    #[ignore = "requires explicit shelf and GPU verification"]
    fn real_shelf_stochastic_mtp_parity() {
        let _g = P4_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let kernel = shelf_kernel().expect("explicit shelf required");
        let mut living = kernel.brain.lock();
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/brain_native_cjk.json")).unwrap();
        let prompt = flatten_messages(&[
            ("system".into(), fx["ja_daily_system"].as_str().unwrap().into()),
            ("user".into(), fx["ja_daily_user"].as_str().unwrap().into()),
        ]);
        let ids = living.tokenizer.encode(&prompt);
        let stops = [living.tokenizer.special.im_end, living.tokenizer.special.ple_eos];
        let task = "think_ja_in_zh";
        let lo = [1.0, 1.0, 0.0, 0.0];
        let mut cv = [0.0; 16];
        cv[steering::emotion_dim_index("happy").unwrap()] = 0.25;
        let r = living.gpu_runner.as_mut().unwrap();
        let mut checkpoint = None;
        for dry_multiplier in [0.0, 0.8] {
            let cfg = SamplingConfig {
                temperature: 0.7, top_k: 20, top_p: 0.9, dry_multiplier,
                repeat_penalty: if dry_multiplier > 0.0 { 0.93 } else { 1.0 },
                ..Default::default()
            };
            r.reset_state().unwrap();
            r.prefill_tokens_noread(&ids, task, true, &cv, &lo).unwrap();
            let mut history = Vec::new();
            let mut rng = SamplerRng::new(42);
            let mut current = r.sample_last_logits_gpu(&cfg, &mut rng, &[], None).unwrap();
            for _ in 0..32 {
                if stops.contains(&current) { break; }
                assert!(r.can_sample_mtp_device(&cfg));
                r.save_checkpoint(&mut checkpoint).unwrap();
                history.push(current);
                let mut reference = rng.clone();
                let (draft, q) = r.mtp_draft_next_token_with_sampling(
                    current, task, &cfg, &mut reference, &history,
                ).unwrap();
                let (committed, next, rejected) = r.mtp_verify_step_stochastic(
                    &[current, draft], &q, task, true, &cv, &lo, &cfg, &mut reference,
                    &history[..history.len() - 1],
                ).unwrap();
                let pos = r.seq_pos;
                let logits = r.read_last_logits().unwrap();
                r.rewind_checkpoint(checkpoint.as_ref().unwrap()).unwrap();
                let before = r.sampling_stats();
                let step = r.mtp_step_device(current, task, true, &cv, &lo, &cfg, &mut rng, &history).unwrap();
                assert_eq!(step.tokens[1], draft);
                assert_eq!(&step.tokens[..step.committed], committed.as_slice());
                assert_eq!(step.next, next);
                assert_eq!(step.committed == 1, rejected);
                assert_eq!(r.seq_pos, pos);
                assert!(r.mtp_can_draft());
                assert_eq!(rng.clone().next_u64(), reference.next_u64());
                assert_eq!(r.sampling_stats().host_rows, before.host_rows);
                assert_eq!(r.sampling_stats().device_pairs, before.device_pairs + 1);
                let actual = r.read_last_logits().unwrap();
                assert!(actual == logits, "post-verify logits differ at {pos}");
                if !rejected {
                    if stops.contains(&draft) { break; }
                    history.push(draft);
                }
                current = step.next;
            }
            assert!(!history.is_empty());
        }
    }

    #[test]
    #[ignore = "requires explicit native model shelf and a CUDA device"]
    fn real_shelf_foreground_during_subtitle() {
        let _g = P4_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let kernel = shelf_kernel().expect("explicit shelf");
        let fixture: Value = serde_json::from_str(include_str!("../../tests/fixtures/brain_native_cjk.json")).unwrap();
        let request = |task: &str, prefix: &str, schema: Option<Value>| TurnRequest {
            cloud_scope: None,
            messages: vec![
                ("system".into(), fixture[format!("{prefix}_system")].as_str().unwrap().into()),
                ("user".into(), fixture[format!("{prefix}_user")].as_str().unwrap().into()),
            ],
            schema,
            max_tokens: wife_mind::brain::RUNAWAY_MAX_TOKENS,
            think: false, think_budget: None,
            sampling: SamplingParams::for_task(task),
            adapter: if task == "subtitle" { "subtitle" } else { "speech" }.into(),
            control_vectors: vec![],
            task_id: task.into(), images: vec![], epoch_checkpoint_id: None, assistant_prefill: None,
        };
        let mut speech = request("speech_ja", "ja_daily", None);
        speech.control_vectors.push(ControlVectorScale { id: 0, scale: 0.5 });
        let schema = json!({"type":"object","required":["text"],"additionalProperties":false,
            "properties":{"text":{"type":"string","minLength":1}}});
        let subtitle = request("subtitle", "sub", Some(schema.clone()));
        let cancel = AtomicBool::new(false);
        let (tx, rx) = std::sync::mpsc::sync_channel(0);
        let mut sender = Some(tx);
        let mut pieces = 0usize;
        let mut first = None;
        let mut end = None;
        let begin = Instant::now();
        std::thread::scope(|scope| {
            let brain = &kernel;
            let sub = scope.spawn(move || {
                rx.recv().expect("no visible speech stream");
                brain.subtitle_call(&subtitle, &AtomicBool::new(false)).expect("subtitle branch")
            });
            let result = crate::timing::with_model_turn(37, || kernel.stream_turn(&speech, &cancel, &mut |piece| {
                if !piece.is_empty() {
                    pieces += 1;
                    if let Some(tx) = sender.take() {
                        first = Some(begin.elapsed());
                        kernel.set_live_emotion(steering::emotion_dim_index("happy").unwrap(), 0.25);
                        tx.send(()).unwrap();
                    }
                }
            }));
            end = Some(begin.elapsed());
            drop(sender.take());
            result.expect("foreground inference");
            let raw = sub.join().unwrap();
            let value: Value = serde_json::from_str(&raw).unwrap();
            assert!(wife_infer::grammar::validate_against_schema(&value, &schema));
        });
        let living = kernel.brain.lock();
        let runner = living.gpu_runner.as_ref().unwrap();
        assert_eq!(runner.seq_pos, living.stream.exact_token_count());
        let counts = runner.sampling_stats();
        assert!(counts.device_pairs > 0);
        assert!(counts.device_accepted_pairs <= counts.device_pairs);
        assert_eq!(counts.host_rows, 0);
        assert!(!kernel.anchors.lock().live_uniform);
        println!("[SHELF-HOST] pieces={pieces} first={:?} speech={:?} combined={:?} accepted={}/{} host_rows={}",
            first.unwrap(), end.unwrap(), begin.elapsed(), counts.device_accepted_pairs, counts.device_pairs, counts.host_rows);
    }

    #[test]
    #[ignore]
    fn real_shelf_e2e() {
        let _g = P4_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let Some(kernel) = shelf_kernel() else { return };
        let cvec_ja = resolve_cvec_path(&kernel.manifest_dir, kernel.manifest.as_ref(), "ja")
            .expect("resolve cvec_ja");
        assert_eq!(cvec_ja.file_name().and_then(|n| n.to_str()), Some("cvec_ja.w4cv"));

        // Both loading and kernel dispatch use manifest order. Require exactly
        // the expected families and check every slot, including disabled ones.
        use wife_infer::w4m::LoraFamily::{self, ListenHis, SpeechPersona, Subtitle, Think};
        let gates = |lang: &str, active: &[LoraFamily]| {
            let manifest = kernel.manifest.as_ref().unwrap();
            let slots: Vec<_> = manifest.adapters.iter().filter(|slot| {
                let bound = if slot.family == Some(ListenHis) { "zh" } else { lang };
                slot.language.as_deref() == Some(bound) && (lang != "zh" || slot.family != Some(Subtitle))
            }).collect();
            let loaded = manifest.adapters_for_pair(lang, "zh");
            assert!(slots.iter().map(|s| &s.name).eq(loaded.iter().map(|s| &s.name)));
            let families: Vec<_> = slots.iter().map(|s| s.family.expect("explicit adapter family")).collect();
            let expected: &[LoraFamily] = if lang == "ja" {
                &[Think, SpeechPersona, ListenHis, Subtitle]
            } else {
                &[Think, ListenHis]
            };
            assert_eq!(families.len(), expected.len());
            for family in expected { assert_eq!(families.iter().filter(|&f| f == family).count(), 1); }
            std::array::from_fn::<_, 4, _>(|i| {
                if families.get(i).is_some_and(|f| active.contains(f)) { 1.0f32 } else { 0.0 }
            })
        };
        let speech = gates("ja", &[Think, SpeechPersona]);
        assert_eq!(kernel.lora_scales_for_task("speech", "speech_ja"), speech);
        assert_eq!(kernel.lora_scales_for_task("speech", "vision_ja"), speech);
        for t in ["act", "profile"] {
            assert_eq!(kernel.lora_scales_for_task("speech", t), gates("ja", &[Think]), "task={t}");
        }
        for t in ["listen", "calculator"] {
            assert_eq!(kernel.lora_scales_for_task("listen", t), gates("ja", &[ListenHis]), "task={t}");
        }
        assert_eq!(kernel.lora_scales_for_task("subtitle", "subtitle"), gates("ja", &[Subtitle]));
        println!("[SHELF-E2E] (a) (ja, zh) LoRA hard gates PASS");

        // Regression guard: M=2 post-row-0 reject rollback MUST preserve exact LoRA GDN state!
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/brain_native_cjk.json")).unwrap();
        {
            let living = kernel.living_brain();
            let mut lb = living.lock();
            let prompt = flatten_messages(&[
                ("system".into(), fx["ja_daily_system"].as_str().unwrap().into()),
                ("user".into(), fx["ja_daily_user"].as_str().unwrap().into()),
            ]);
            let toks = lb.tokenizer.encode(&prompt);
            let r = lb.gpu_runner.as_mut().unwrap();
            let task = "think_ja_in_zh";
            let cv = [0.0f32; 16];
            let lora = speech;
            r.reset_state().unwrap();
            r.prefill_tokens_noread(&toks, task, false, &cv, &lora).unwrap();
            let t0 = r.read_last_logits().unwrap().iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            let snap = r.capture_snapshot().unwrap();
            let config = SamplingConfig { top_k: 20, temperature: 0.7, top_p: 0.9, ..Default::default() };
            let expected = r.sample_last_logits_gpu(&config, &mut SamplerRng::new(42), &[], None).unwrap();
            r.forward_tokens_graphed_noread(&[t0], task, false, &cv, &lora).unwrap();
            let m1_r0 = r.read_last_logits().unwrap();
            let t1 = m1_r0.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            r.forward_tokens_graphed_noread(&[t1], task, false, &cv, &lora).unwrap();
            let m1_r1 = r.read_last_logits().unwrap();
            let t2_m1 = m1_r1.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;

            r.restore_snapshot(&snap).unwrap();
            // No intervening logits read or default-stream fence.
            assert_eq!(r.sample_last_logits_gpu(&config, &mut SamplerRng::new(42), &[], None).unwrap(), expected);
            let bad_draft = (t1 + 7) % 1000;
            let (acc, next, rej) = r.mtp_verify_step_gpu(&[t0, bad_draft], task, false, &cv, &lora).unwrap();
            assert!(rej && acc == vec![t0] && next == t1, "unexpected rollback: acc={acc:?} next={next} expect={t1} rej={rej}");
            r.forward_tokens_graphed_noread(&[t1], task, false, &cv, &lora).unwrap();
            let after_rb = r.read_last_logits().unwrap();
            let t2_rb = after_rb.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in m1_r1.iter().zip(&after_rb) {
                ab += (x as f64) * (y as f64);
                aa += (x as f64) * (x as f64);
                bb += (y as f64) * (y as f64);
            }
            let cos = ab / (aa.sqrt() * bb.sqrt()).max(1e-12);
            let maxd = m1_r1.iter().zip(&after_rb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            println!("[SHELF-E2E] (a2) LoRA M=2 post-row-0 rollback: cos={cos:.8} maxd={maxd:.6} t2=({t2_m1},{t2_rb})");
            assert!(cos > 0.998, "LoRA M=2 rollback corrupted GDN state: cos={cos} maxd={maxd}");
            assert_eq!(t2_rb, t2_m1, "LoRA M=2 rollback argmax mismatch");
            r.reset_state().unwrap();
        }

        let make_speech_req = |task_id: &str, sys: &str, user: &str| TurnRequest {
            cloud_scope: None,
            messages: vec![("system".into(), sys.into()), ("user".into(), user.into())],
            schema: None,
            max_tokens: wife_mind::brain::RUNAWAY_MAX_TOKENS,
            think: false,
            think_budget: None,
            sampling: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            adapter: "speech".into(),
            control_vectors: vec![ControlVectorScale { id: 0, scale: 0.5 }],
            task_id: task_id.into(),
            images: Vec::new(),
            epoch_checkpoint_id: None,
            assistant_prefill: None,
        };

        let cancel = AtomicBool::new(false);

        // (b) JA Daily Speech (greedy MTP, max_tokens=128)
        let ja_req = make_speech_req(
            "speech_ja",
            fx["ja_daily_system"].as_str().unwrap(),
            fx["ja_daily_user"].as_str().unwrap(),
        );
        let mut ja_daily_out = String::new();
        let t_ja = Instant::now();
        kernel
            .stream_turn(&ja_req, &cancel, &mut |p| ja_daily_out.push_str(p))
            .expect("JA daily stream_turn failed");
        let ja_ms = t_ja.elapsed().as_secs_f64() * 1000.0;
        let ja_toks = kernel.count_text_tokens(&ja_daily_out).max(1);
        println!(
            "[SHELF-E2E] (b) JA Daily Speech: {:.1} ms | {} tok | {:.2} tok/s\nRAW: {}",
            ja_ms,
            ja_toks,
            ja_toks as f64 / (ja_ms / 1000.0),
            ja_daily_out
        );
        assert!(!ja_daily_out.trim().is_empty(), "JA daily speech output empty");

        kernel.commit_delivered_text(&ja_daily_out, ja_daily_out.trim_end());
        let expected = kernel.living_brain().lock().stream.exact_token_count();
        let mut continued = ja_req.clone();
        continued.messages.push(("assistant".into(), ja_daily_out.clone()));
        continued.messages.push(("user".into(), fx["ja_game_user"].as_str().unwrap().into()));
        {
            let living = kernel.brain.lock();
            let ids = living.tokenizer.encode(&flatten_messages(&continued.messages));
            let actual = living.stream.flattened_tokens();
            let common = ids.iter().zip(&actual).take_while(|(a, b)| a == b).count();
            let cursor = living.gpu_runner.as_ref().unwrap().seq_pos;
            let delivered = kernel.delivery.lock().is_none();
            let uniform = kernel.anchors.lock().live_uniform;
            assert!(delivered && uniform);
            assert_eq!(common, expected);
            assert_eq!(cursor, actual.len());
        }
        let mut warmed = String::new();
        let start = Instant::now();
        kernel.stream_turn(&continued, &cancel, &mut |p| warmed.push_str(p)).unwrap();
        let elapsed = start.elapsed();
        let prompt_logits = || {
            let mut brain = kernel.brain.lock();
            let anchors = kernel.anchors.lock();
            let runner = brain.gpu_runner.as_mut().unwrap();
            runner.rewind_checkpoint(anchors.prompt.as_ref().unwrap()).unwrap();
            runner.read_last_logits().unwrap()
        };
        let warmed_logits = prompt_logits();
        let reused = kernel.reused_prompt_tokens.load(Ordering::Relaxed);
        assert!(reused > 0);
        assert_eq!(reused, expected);
        kernel.switch_language_pair(Lang::Ja, Lang::Zh).unwrap();
        assert!(kernel.last_prefix_key.lock().is_none());
        let mut cold = String::new();
        let start = Instant::now();
        kernel.stream_turn(&continued, &cancel, &mut |p| cold.push_str(p)).unwrap();
        let cold_elapsed = start.elapsed();
        assert_eq!(kernel.reused_prompt_tokens.load(Ordering::Relaxed), 0);
        let cold_logits = prompt_logits();
        assert_eq!(warmed_logits.len(), cold_logits.len());
        assert!(warmed_logits.iter().zip(&cold_logits).all(|(a,b)| a.to_bits() == b.to_bits()),
            "cached history changed prompt logits");
        assert_eq!(warmed, cold);
        println!("[SHELF-E2E] PREFIX reused={reused} warm={elapsed:?} cold={cold_elapsed:?} identical=true");

        // Force a verified pair using the actual row-zero prediction. Run the
        // next draft twice, inserting an isolated subtitle only on the second path.
        {
            let mut living = kernel.brain.lock();
            let sub = resolve_mask_key(&living.union_plan, "subtitle", "ja", "zh");
            let delivery = kernel.delivery.lock();
            let base = delivery.as_ref().unwrap();
            let anchors = kernel.anchors.lock();
            let prompt = anchors.prompt.as_ref().unwrap();
            let runner = living.gpu_runner.as_mut().unwrap();
            let greedy = SamplingConfig::greedy();
            let mut rng = SamplerRng::new(1);
            runner.rewind_checkpoint(prompt).unwrap();
            let current = runner.sample_last_logits_gpu(&greedy, &mut rng, &[], None).unwrap();
            let rows = runner.forward_tokens_graphed(&[current, 0], &base.task, true, &base.cvec, &base.lora).unwrap();
            let target = rows[..runner.vocab_size()].iter().enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            runner.rewind_checkpoint(prompt).unwrap();
            runner.mtp_draft_next_token(current, &base.task).unwrap();
            let (pair, next, rejected) = runner.mtp_verify_step_gpu(
                &[current, target], &base.task, true, &base.cvec, &base.lora,
            ).unwrap();
            assert_eq!(pair, [current, target]);
            assert!(!rejected && runner.mtp_can_draft());
            let mut accepted = None;
            runner.save_checkpoint(&mut accepted).unwrap();
            let logits = runner.read_last_logits().unwrap();
            let advance = |runner: &mut Qwen4GpuRunner| {
                assert_eq!(runner.seq_pos, prompt.position() + 2);
                assert!(runner.mtp_can_draft());
                assert_eq!(runner.read_last_logits().unwrap(), logits);
                let draft = runner.mtp_draft_next_token(next, &base.task).unwrap();
                let outcome = runner.mtp_verify_step_gpu(&[next, draft], &base.task, true, &base.cvec, &base.lora).unwrap();
                (draft, outcome, runner.seq_pos, runner.read_last_logits().unwrap())
            };
            let reference = advance(runner);
            runner.rewind_checkpoint(accepted.as_ref().unwrap()).unwrap();
            runner.with_branch(true, |branch| {
                branch.prefill_tokens_noread(&[current, target], &sub, false, &[0.;16], &[0.;4])
            }).unwrap();
            assert_eq!(advance(runner), reference);
            runner.rewind_checkpoint(prompt).unwrap();
            living.stream.truncate_to(prompt.position());
        }

        // (c) Daily -> Game Mode (< 200 ms), JA Game Speech (max_tokens=96), back to Daily
        let t_to_game = Instant::now();
        kernel.set_vram_mode(true).expect("set_vram_mode(true) failed");
        let to_game_ms = t_to_game.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(kernel.current_vram_mode(), VramMode::Game);
        println!("[SHELF-E2E] (c) Daily -> Game switch: {:.2} ms", to_game_ms);
        assert!(
            to_game_ms < 200.0,
            "Daily -> Game switch took {to_game_ms:.2} ms (limit < 200 ms)"
        );

        // Exercise the actual Game turn. The greedy warm/cold replay above is
        // deterministic, while free dialogue uses the production sampling policy.
        use wife_mind::capability::{BodyCapabilityGate, BodyGateFlags, CapabilitySet};
        use wife_mind::context_epoch::{ContextEpochState, ContextTier};
        use wife_mind::snapshot::{
            assemble_5layer_messages, Assemble5LayerRequest, BeatMode, CharacterCardV6View,
            CurrentTurnInput,
        };
        let locale = wife_i18n::LocaleContext::new(Lang::Ja, Lang::Zh);
        let caps = CapabilitySet::new(
            [false; 19],
            BodyCapabilityGate::from_flags(BodyGateFlags::default()),
        );
        let epoch = ContextEpochState::new(ContextTier::Game32K, Lang::Ja, "2026-12-23".into());
        let game = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &locale.her(),
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &Default::default(),
            epoch: &epoch,
            card: &CharacterCardV6View::default(),
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 3,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &CurrentTurnInput {
                user_text: fx["ja_game_user"].as_str().unwrap(),
                recalled_memories: &[],
                transient_events: &[],
                time_anchor: None,
                beat_mode: BeatMode::Single,
                trigger_note: None,
                intimacy_mutual: false,
                now: 100.0,
            },
            attention_focus_slots: None,
            spatiotemporal_cues: Vec::new(),
        });
        let ja_game_req = TurnRequest {
            messages: game.messages,
            sampling: SamplingParams::for_task("speech_ja"),
            ..ja_req.clone()
        };
        let mut ja_game_out = String::new();
        let t_jg = Instant::now();
        kernel
            .stream_turn(&ja_game_req, &cancel, &mut |p| ja_game_out.push_str(p))
            .expect("JA game stream_turn failed");
        let jg_ms = t_jg.elapsed().as_secs_f64() * 1000.0;
        let jg_toks = kernel.count_text_tokens(&ja_game_out).max(1);
        println!(
            "[SHELF-E2E] (c) JA Game Speech: {:.1} ms | {} tok | {:.2} tok/s\nRAW: {}",
            jg_ms,
            jg_toks,
            jg_toks as f64 / (jg_ms / 1000.0),
            ja_game_out
        );
        assert!(!ja_game_out.trim().is_empty(), "JA game speech output empty");

        assert_eq!(kernel.reused_prompt_tokens.load(Ordering::Relaxed), 0);
        let current_hash = |kernel: &WifeBrainKernel| {
            let brain = kernel.living_brain();
            let living = brain.lock();
            hash_task_mask(&living.union_plan, "think_ja_in_zh")
        };
        let game_hash = current_hash(&kernel);
        kernel.switch_language_pair(Lang::Ja, Lang::Zh).unwrap();
        assert_eq!(current_hash(&kernel), game_hash);
        assert_eq!(kernel.current_vram_mode(), VramMode::Game);
        assert!(kernel.last_prefix_key.lock().is_none());
        assert!(kernel.living_brain().lock().gpu_runner.as_ref().unwrap().uses_nested_game_masks());

        let t_to_daily = Instant::now();
        kernel.set_vram_mode(false).expect("set_vram_mode(false) failed");
        let to_daily_ms = t_to_daily.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(kernel.current_vram_mode(), VramMode::Daily);
        assert_ne!(current_hash(&kernel), game_hash);
        assert!(!kernel.living_brain().lock().gpu_runner.as_ref().unwrap().uses_nested_game_masks());
        println!("[SHELF-E2E] (c) Game -> Daily switch: {:.2} ms", to_daily_ms);

        // (d) Route B subtitle_call (JA -> ZH, JSON Schema {"text": string})
        let sub_schema = json!({
            "type": "object",
            "required": ["text"],
            "additionalProperties": false,
            "properties": {
                "text": { "type": "string", "minLength": 1 }
            }
        });
        let sub_req = TurnRequest {
            cloud_scope: None,
            messages: vec![
                ("system".into(), fx["sub_system"].as_str().unwrap().into()),
                ("user".into(), fx["sub_user"].as_str().unwrap().into()),
            ],
            schema: Some(sub_schema.clone()),
            max_tokens: wife_mind::brain::RUNAWAY_MAX_TOKENS,
            think: false,
            think_budget: None,
            sampling: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            adapter: "subtitle".into(),
            control_vectors: Vec::new(),
            task_id: "subtitle".into(),
            images: Vec::new(),
            epoch_checkpoint_id: None,
            assistant_prefill: None,
        };
        let t_sub = Instant::now();
        let sub_out = kernel.subtitle_call(&sub_req, &cancel).expect("subtitle_call failed");
        let sub_ms = t_sub.elapsed().as_secs_f64() * 1000.0;
        println!("[SHELF-E2E] (d) Subtitle JA->ZH: {:.1} ms\nRAW: {}", sub_ms, sub_out);
        assert!(!sub_out.contains("```"), "subtitle output must not contain markdown fences");
        let sub_val: Value = serde_json::from_str(&sub_out).expect("subtitle output must be valid JSON");
        assert!(
            wife_infer::grammar::validate_against_schema(&sub_val, &sub_schema),
            "subtitle output failed schema: {sub_out}"
        );

        // (e) Cross-lingual listen branch (JA her_reply + ZH his_utterance)
        let listen_schema = json!({
            "type": "object",
            "required": ["understood", "intent", "emotion"],
            "additionalProperties": false,
            "properties": {
                "understood": { "type": "boolean" },
                "intent": { "type": "string", "minLength": 1 },
                "emotion": { "type": "string", "minLength": 1 }
            }
        });
        let listen_req = TurnRequest {
            cloud_scope: None,
            messages: vec![
                ("system".into(), fx["listen_system"].as_str().unwrap().into()),
                ("user".into(), fx["listen_user"].as_str().unwrap().into()),
            ],
            schema: Some(listen_schema.clone()),
            max_tokens: wife_mind::brain::RUNAWAY_MAX_TOKENS,
            think: false,
            think_budget: None,
            sampling: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            adapter: "listen".into(),
            control_vectors: Vec::new(),
            task_id: "listen".into(),
            images: Vec::new(),
            epoch_checkpoint_id: None,
            assistant_prefill: None,
        };
        let t_lis = Instant::now();
        let listen_out = kernel.adapter_call(&listen_req, &cancel).expect("listen adapter_call failed");
        let lis_ms = t_lis.elapsed().as_secs_f64() * 1000.0;
        println!("[SHELF-E2E] (e) Listen cross-lingual: {:.1} ms\nRAW: {}", lis_ms, listen_out);
        let listen_val: Value = serde_json::from_str(&listen_out).expect("listen output must be valid JSON");
        assert!(
            wife_infer::grammar::validate_against_schema(&listen_val, &listen_schema),
            "listen output failed schema: {listen_out}"
        );

        // (f) Atomic switch_language_pair(Ja, Ja) + his_lang switch back to (Ja, Zh)
        let t_sw = Instant::now();
        kernel.switch_language_pair(Lang::Ja, Lang::Ja).expect("switch_language_pair(Ja, Ja) failed");
        let sw_ms = t_sw.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(kernel.current_language(), Lang::Ja);
        assert_eq!(kernel.his_language(), Lang::Ja);
        let cvec_ja = resolve_cvec_path(&kernel.manifest_dir, kernel.manifest.as_ref(), "ja")
            .expect("resolve cvec_ja");
        assert_eq!(cvec_ja.file_name().and_then(|n| n.to_str()), Some("cvec_ja.w4cv"));
        assert_eq!(kernel.lora_scales_for_task("speech", "speech_ja"), gates("ja", &[Think]));
        assert_eq!(kernel.lora_scales_for_task("listen", "listen"), gates("ja", &[ListenHis]));
        assert_eq!(kernel.lora_scales_for_task("subtitle", "subtitle"), [0.0; 4]);
        println!("[SHELF-E2E] (f) switch_language_pair(Ja, Ja) in {:.1} ms | cvec={} | gates PASS", sw_ms, cvec_ja.file_name().unwrap().to_string_lossy());
        kernel.switch_language_pair(Lang::Ja, Lang::Zh).expect("switch_language_pair(Ja, Zh) failed");
        assert_eq!(kernel.current_language(), Lang::Ja);
        assert_eq!(kernel.his_language(), Lang::Zh);
        println!("[SHELF-E2E] ALL CHECKS PASSED");
    }

    #[test]
    fn v59_p0_4_delivered_body_handles_truncated_ja_single_and_double_with_voice_kana() {
        let fx: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/wife_render_cjk.json"
        ))
        .unwrap();

        // 1. Truncated Route-B JA Single mid-voice_kana
        let single_raw = fx["v59_ja_single_kana_req"]["validate_target"]
            .as_str()
            .unwrap();
        let single_parsed: serde_json::Value = serde_json::from_str(single_raw).unwrap();
        let single_voice = single_parsed["voice"].as_str().unwrap();
        let cut_single = single_raw.find("voice_kana").unwrap() + 18;
        let mut safe_cut_single = cut_single;
        while !single_raw.is_char_boundary(safe_cut_single) {
            safe_cut_single -= 1;
        }
        let trunc_single = &single_raw[..safe_cut_single];
        let heard_prefix: String = single_voice.chars().take(4).collect();
        let rolled = delivered_body(trunc_single, single_voice, &heard_prefix, true)
            .expect("truncated JA single mid-voice_kana must roll back cleanly");
        assert_eq!(rolled, json!({ "voice": heard_prefix }).to_string());

        // 2. Truncated Route-B JA Double mid-follow_beat after Beat-1 voice_kana
        let double_raw = fx["v59_ja_double_kana_req"]["validate_target"]
            .as_str()
            .unwrap();
        let double_parsed: serde_json::Value = serde_json::from_str(double_raw).unwrap();
        let b1 = double_parsed["voice"].as_str().unwrap();
        let b2 = double_parsed["follow_beat"]["voice"].as_str().unwrap();
        let cut_fb = double_raw.find("follow_beat").unwrap() + 20;
        let mut safe_cut_fb = cut_fb;
        while !double_raw.is_char_boundary(safe_cut_fb) {
            safe_cut_fb -= 1;
        }
        let trunc_double_fb = &double_raw[..safe_cut_fb];
        let rolled_b1 = delivered_body(trunc_double_fb, b1, b1, true)
            .expect("truncated JA double mid-follow_beat after voice_kana must roll back cleanly");
        assert_eq!(rolled_b1, json!({ "voice": b1 }).to_string());

        // 3. Truncated Route-B JA Double mid-inner_thought after complete Beat-1 + Beat-2 with voice_kana
        let cut_th = double_raw.find("inner_thought").unwrap() + 16;
        let mut safe_cut_th = cut_th;
        while !double_raw.is_char_boundary(safe_cut_th) {
            safe_cut_th -= 1;
        }
        let trunc_double_th = &double_raw[..safe_cut_th];
        let full_two = format!("{b1}\n{b2}");
        let b2_prefix: String = b2.chars().take(3).collect();
        let heard_two = format!("{b1}\n{b2_prefix}");
        let rolled_two = delivered_body(trunc_double_th, &full_two, &heard_two, true)
            .expect("truncated JA double after follow_beat voice_kana must roll back cleanly");
        let parsed_rolled: serde_json::Value = serde_json::from_str(&rolled_two).unwrap();
        assert_eq!(parsed_rolled["voice"], json!(b1));
        assert_eq!(parsed_rolled["follow_beat"]["voice"], json!(b2_prefix));
    }

    #[test]
    fn aux_prompt_cache_matches_flatten_messages_across_alternating_tasks() {
        let tokenizer = wife_infer::Qwen4Tokenizer::byte_level_fallback();
        let mut cache = AuxPromptCache::default();
        let prompts = [
            vec![
                ("system".to_owned(), "Translate the spoken Japanese line into concise English.".to_owned()),
                ("user".to_owned(), "line one".to_owned()),
            ],
            vec![
                ("system".to_owned(), "Classify user intent into JSON.".to_owned()),
                ("user".to_owned(), "turn on the light".to_owned()),
            ],
            vec![
                ("system".to_owned(), "Extract durable facts and plans into JSON.".to_owned()),
                ("user".to_owned(), "dentist next Tuesday".to_owned()),
            ],
            vec![
                ("system".to_owned(), "Translate the spoken Japanese line into concise English.".to_owned()),
                ("user".to_owned(), "line two".to_owned()),
            ],
            vec![
                ("system".to_owned(), "Classify user intent into JSON.".to_owned()),
                ("user".to_owned(), "what time is it".to_owned()),
            ],
        ];
        for msgs in &prompts {
            let cached_ids = cache.encode_with_tokenizer(&tokenizer, msgs);
            let direct_ids = tokenizer.encode(&flatten_messages(msgs));
            assert_eq!(cached_ids, direct_ids, "aux prompt cache must be token-exact");
        }
        // Alternating back to subtitle and listen reuses both system + generation blocks.
        assert!(cache.block_hits >= 4, "expected repeated aux block hits, got {}", cache.block_hits);
    }

    #[test]
    fn arch7_passthrough_and_lockfree_gdn_surprise_drift_work_without_gpu_contention() {
        let plan = ActiveUnionPlan::build(&[TaskMaskTable::full_identity("ja", "speech_ja")], None)
            .expect("union plan");
        let emotions = EmotionStateLink::new(7.5);
        let living = LivingBrain::new(LivingBrainConfig::qwen4_35b_daily("ja"), plan, emotions);
        let drift_handle = living.gdn_surprise_drift_handle();
        let kernel = WifeBrainKernel::from_living_brain(living, DAILY_SLOT_CTX, None, Vec::new());

        // Lock-free GDN surprise drift reads cleanly even while the brain mutex is held!
        let _held_brain = kernel.brain.lock();
        assert_eq!(BrainClient::last_gdn_surprise_drift(&kernel), 0.0);
        drift_handle.store(0.725f32.to_bits(), Ordering::Release);
        assert!((BrainClient::last_gdn_surprise_drift(&kernel) - 0.725).abs() < 1e-6);
        // Non-finite / out-of-range values sanitize cleanly to [0.0, 1.0].
        drift_handle.store(f32::NAN.to_bits(), Ordering::Release);
        assert_eq!(BrainClient::last_gdn_surprise_drift(&kernel), 0.0);
        drift_handle.store(4.2f32.to_bits(), Ordering::Release);
        assert_eq!(BrainClient::last_gdn_surprise_drift(&kernel), 1.0);
        drop(_held_brain);

        // Clear calls succeed cleanly without an attached GPU runner; install calls fail explicitly.
        assert!(BrainClient::set_seka_bundle(&kernel, None).is_ok());
        assert!(BrainClient::set_qsa_pin_prefix_tokens(&kernel, 0).is_ok());
        assert!(BrainClient::set_qsa_pin_prefix_tokens(&kernel, 512).is_err());
        assert!(BrainClient::set_gdn_deltas_config(&kernel, None).is_ok());
        assert_eq!(BrainClient::last_gdn_surprise_drift(&kernel), 0.0);
        let mut enabled_gdn = GdnDeltaSConfig::default();
        enabled_gdn.enabled = true;
        assert!(BrainClient::set_gdn_deltas_config(&kernel, Some(enabled_gdn)).is_err());
        assert!(BrainClient::set_memory_inception_bank(&kernel, None).is_ok());
        assert!(BrainClient::set_cvec_v2_bundle(&kernel, None).is_ok());
        assert!(!BrainClient::has_cvec_v2_bundle(&kernel));

        // Non-finite axis weights and missing bundle are strictly rejected.
        let mut bad = HashMap::new();
        bad.insert("ja_lock".to_string(), f32::NAN);
        assert!(BrainClient::set_cvec_v2_axis_weights(&kernel, &bad).is_err());
        let mut good = HashMap::new();
        good.insert("ja_lock".to_string(), 0.5);
        assert!(BrainClient::set_cvec_v2_axis_weights(&kernel, &good).is_err());

        // When cvec_v2 is active and brain mutex is contended, axis weight updates buffer non-blockingly.
        kernel.reset_cvec_v2_epoch_and_clear_pending(true);
        let active_epoch = kernel.pending_cvec_v2.lock().epoch;
        let _contended = kernel.brain.lock();
        assert!(BrainClient::set_cvec_v2_axis_weights(&kernel, &good).is_ok());
        let buffered = kernel
            .pending_cvec_v2
            .lock()
            .weights
            .clone()
            .expect("buffered weights");
        assert_eq!(buffered.get("ja_lock"), Some(&0.5));

        // Stale-epoch write (simulating TOCTOU race across set_cvec_v2_bundle) MUST be discarded!
        let mut stale = HashMap::new();
        stale.insert("ja_lock".to_string(), 9.9);
        assert!(kernel
            .apply_or_buffer_cvec_v2_axis_weights(&stale, active_epoch.wrapping_sub(1))
            .is_ok());
        assert_eq!(
            kernel
                .pending_cvec_v2
                .lock()
                .weights
                .as_ref()
                .and_then(|m| m.get("ja_lock")),
            Some(&0.5),
            "stale epoch update must never overwrite newer bundle weights"
        );
        drop(_contended);

        // Switching character/language MUST bump epoch and purge pending cvec_v2 weights.
        kernel
            .switch_language_pair(Lang::Ja, kernel.his_language())
            .expect("same-pair character switch");
        {
            let st = kernel.pending_cvec_v2.lock();
            assert!(st.epoch > active_epoch);
            assert!(st.weights.is_none());
            assert!(!st.installed);
        }

        // Blocker #2 regression: EVERY Arch-7 setter MUST invalidate prefix caches & delivery
        // while holding `living` (including `set_gdn_deltas_config`!).
        let seed_caches = || {
            *kernel.last_prefix_key.lock() = Some(PrefixCacheKey {
                logical_task: "speech_ja".into(),
                mask_key: "speech_ja".into(),
                tier: VramMode::Daily,
                mask_hash: 1,
                weight_digest: [0u8; 32],
                adapter: String::new(),
                lora_bits: [0; 4],
                cvec_bits: [0; 16],
            });
            *kernel.delivery.lock() = Some(Delivery {
                uniform: true,
                task: "speech_ja".into(),
                lora: [0.0; 4],
                cvec: [0.0; 16],
                prompt_len: 42,
            });
        };
        let assert_cleared = |label: &str| {
            assert!(
                kernel.last_prefix_key.lock().is_none(),
                "{label} must clear last_prefix_key"
            );
            assert!(
                kernel.delivery.lock().is_none(),
                "{label} must clear delivery"
            );
        };

        seed_caches();
        BrainClient::set_gdn_deltas_config(&kernel, None).unwrap();
        assert_cleared("set_gdn_deltas_config");

        seed_caches();
        BrainClient::set_seka_bundle(&kernel, None).unwrap();
        assert_cleared("set_seka_bundle");

        seed_caches();
        BrainClient::set_qsa_pin_prefix_tokens(&kernel, 0).unwrap();
        assert_cleared("set_qsa_pin_prefix_tokens");

        seed_caches();
        BrainClient::set_memory_inception_bank(&kernel, None).unwrap();
        assert_cleared("set_memory_inception_bank");

        seed_caches();
        BrainClient::set_cvec_v2_bundle(&kernel, None).unwrap();
        assert_cleared("set_cvec_v2_bundle");
    }

    #[test]
    fn i1_prefill4_dialogue_guard_and_speech_contract_roundtrip() {
        use wife_mind::protocol::{BeatMode, BodyLimits, SpeechContract, SpeechContractOptions};

        let mut base = TurnRequest {
            cloud_scope: None,
            messages: vec![],
            schema: None,
            max_tokens: 64,
            think: false,
            think_budget: None,
            sampling: SamplingParams::default(),
            adapter: "speech".into(),
            control_vectors: vec![],
            task_id: "speech_ja".into(),
            images: vec![],
            epoch_checkpoint_id: None,
            assistant_prefill: Some(BeatMode::Single.assistant_prefill().to_string()),
        };

        for task in ["speech", "speech_ja", "vision", "vision_ja", "blind", "blind_ja"] {
            assert_eq!(
                effective_assistant_prefill(&base, task),
                Some("{\"inner_thought\":\"")
            );
        }
        for aux_task in ["listen", "act", "calculator", "subtitle", "reflect", "profile", "episodic_bridge"] {
            assert_eq!(effective_assistant_prefill(&base, aux_task), None);
        }
        base.schema = Some(json!({"type": "object"}));
        assert_eq!(effective_assistant_prefill(&base, "speech_ja"), None);

        let opts = SpeechContractOptions {
            mobile: false,
            allow_body: true,
            body_limits: BodyLimits::default(),
        };
        let cases = [
            (BeatMode::Single, "thinking now\",\"voice\":\"hello\"}"),
            (BeatMode::Continue, "continuing\",\"voice\":\"still here\"}"),
            (BeatMode::Proactive, "he looks tired\",\"inner_thought\":\"say hi\",\"voice\":\"rest up\"}"),
            (BeatMode::Silent, "he is focused\",\"inner_thought\":\"stay quiet\"}"),
            (BeatMode::Double, "wait!\",\"follow_beat\":{\"pause_ms\":1000,\"voice\":\"coming!\"},\"inner_thought\":\"go now\"}"),
        ];
        for (mode, suffix) in cases {
            let full = format!("{}{}", mode.assistant_prefill(), suffix);
            let contract = SpeechContract::from_beat_mode(mode, opts);
            let decoded = contract.decode(&full);
            assert!(decoded.is_ok(), "prefill4 round-trip failed for {mode:?}: {full:?} -> {decoded:?}");
        }
    }
}
