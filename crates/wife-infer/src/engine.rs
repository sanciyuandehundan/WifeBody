//! Single-organism deeply coupled inference engine (`LivingBrain`).
//!
//! ZERO HTTP, ZERO OpenAI JSON round-trips, ZERO multi-tenant batch scheduler!
//! Exposes strongly typed primitives directly to `WifeBody`:
//!   - Incremental 5-layer token stream (`LivingStream`, O(1) `exact_token_count()`)
//!   - Zero-Copy Prefix Branch (`BranchHandle`) sharing immutable KV prefix pages
//!   - Speculative ASR prefill & exact delivered-token truncation rollback
//!   - Lock-free `Arc<[AtomicU32; 16]>` live mid-turn emotion steering link
//!   - Zero-copy `RgbFrameView` injection into L5
//!   - Unified `ActiveLoraSlots[4]` (FP16 storage + FP32 accumulation, `rank <= 64`)
//!   - Daily vs Game VRAM mode (Game disables `blk.40` MTP!)

#[cfg(not(cpu_only))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use anyhow::{bail, Result};
use serde_json::Value;

#[cfg(not(cpu_only))]
use crate::grammar::JsonSchemaFsm;
use crate::kv_cache::PagedKvPool;
#[cfg(not(cpu_only))]
use crate::sampler::SamplerRng;
use crate::sampler::SamplingConfig;
use crate::state::{AnchorPool, MtpPendingReplay, RecurrentStateSnapshot};
use crate::tokenizer::Qwen4Tokenizer;
use crate::vision::{EncodedVisionSpan, Qwen4VitWeightsF32, RgbFrameView};
use crate::w4m::{ActiveUnionPlan, TaskFamily, TaskId, UnionDiff, DEFAULT_TOTAL_L1_CAP};

pub const NUM_EMOTION_DIMS: usize = 16;
pub const MAX_ACTIVE_LORA_SLOTS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramMode {
    /// Daily 144K: full active union experts + `blk.40` MTP + resident ViT.
    Daily,
    /// Game 40K: disables `blk.40` MTP, unloads ViT to Pinned RAM, shrinks VMM pool.
    Game,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextLayer {
    L1Immutable = 0,
    L2Capability = 1,
    L3ProfileBridge = 2,
    L4History = 3,
    L5Sensory = 4,
}

/// Incremental Token-level 5-layer consciousness stream (zero string re-tokenization).
#[derive(Clone, Debug)]
pub struct LivingStream {
    pub layers: [Vec<u32>; 5],
}

impl Default for LivingStream {
    fn default() -> Self {
        Self::new()
    }
}

impl LivingStream {
    pub fn new() -> Self {
        Self {
            layers: std::array::from_fn(|_| Vec::new()),
        }
    }

    pub fn append_segment(&mut self, layer: ContextLayer, tokens: &[u32]) {
        self.layers[layer as usize].extend_from_slice(tokens);
    }

    pub fn truncate_to(&mut self, total_tokens: usize) {
        let mut remaining = total_tokens;
        for seg in &mut self.layers {
            if seg.len() <= remaining {
                remaining -= seg.len();
            } else {
                seg.truncate(remaining);
                remaining = 0;
            }
        }
    }

    #[inline]
    pub fn exact_token_count(&self) -> usize {
        self.layers.iter().map(|s| s.len()).sum()
    }

    pub fn flattened_tokens(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.exact_token_count());
        for seg in &self.layers {
            out.extend_from_slice(seg);
        }
        out
    }
}

/// Lock-free 16-dim emotion state link shared directly with `wife-mind::Emotions`.
/// Each slot holds `f32::to_bits()`. Updated mid-turn with zero locking!
#[derive(Clone)]
pub struct EmotionStateLink {
    pub raw_bits: Arc<[AtomicU32; NUM_EMOTION_DIMS]>,
    pub total_l1_cap: f32,
}

impl EmotionStateLink {
    pub fn new(total_l1_cap: f32) -> Self {
        Self {
            raw_bits: Arc::new(std::array::from_fn(|_| AtomicU32::new(0.0f32.to_bits()))),
            total_l1_cap,
        }
    }

    pub fn with_shared(shared: Arc<[AtomicU32; NUM_EMOTION_DIMS]>, total_l1_cap: f32) -> Self {
        Self {
            raw_bits: shared,
            total_l1_cap,
        }
    }

    pub fn set_emotion(&self, idx: usize, val: f32) {
        if idx < NUM_EMOTION_DIMS {
            self.raw_bits[idx].store(val.to_bits(), Ordering::Release);
        }
    }

    /// Snapshot 16 scales with strict L1 cap enforcement (default `7.5`).
    pub fn snapshot_capped_scales(&self) -> [f32; NUM_EMOTION_DIMS] {
        let mut out = [0.0f32; NUM_EMOTION_DIMS];
        let mut l1 = 0.0f32;
        for (i, dst) in out.iter_mut().enumerate() {
            let v = f32::from_bits(self.raw_bits[i].load(Ordering::Acquire));
            let clean = if v.is_finite() { v } else { 0.0 };
            *dst = clean;
            l1 += clean.abs();
        }
        if l1 > self.total_l1_cap && l1 > 0.0 {
            let scale = self.total_l1_cap / l1;
            for v in &mut out {
                *v *= scale;
            }
        }
        out
    }
}

/// Active Multi-LoRA descriptor (up to 4 concurrent adapters, arbitrary `rank <= 64`).
#[derive(Clone, Debug)]
pub struct ActiveLoraSlot {
    pub name: String,
    pub rank: u16,
    pub scale: f32,
}

#[derive(Clone, Debug, Default)]
pub struct ActiveLoraSlots {
    pub slots: [Option<ActiveLoraSlot>; MAX_ACTIVE_LORA_SLOTS],
}

impl ActiveLoraSlots {
    pub fn set_slot(&mut self, idx: usize, slot: Option<ActiveLoraSlot>) -> Result<()> {
        if idx >= MAX_ACTIVE_LORA_SLOTS {
            bail!("LoRA slot index {idx} out of range 0..{}", MAX_ACTIVE_LORA_SLOTS);
        }
        if let Some(ref s) = slot {
            if s.rank == 0 || s.rank > 64 {
                bail!("LoRA rank {} out of supported range 1..=64", s.rank);
            }
        }
        self.slots[idx] = slot;
        Ok(())
    }

    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }
}

/// Lightweight Zero-Copy Prefix Branch derived from `LivingBrain`'s main KV stream.
pub struct BranchHandle {
    pub task_id: TaskId,
    pub preemptible: bool,
    pub steer_enabled: bool,
    pub kv_view: PagedKvPool,
    pub suffix_tokens: Vec<u32>,
    pub prefix_token_count: usize,
}

impl BranchHandle {
    pub fn is_subtitle_non_preemptible(&self) -> bool {
        (self.task_id.0 == "subtitle" || self.task_id.0.starts_with("subtitle_")) && !self.preemptible
    }
}

/// Output of `LivingBrain::run_branch_aux_json` (Zero-Copy Prefix Branch + FSM Fast-Forward).
#[derive(Clone, Debug)]
pub struct BranchAuxResult {
    pub text: String,
    pub parsed: Value,
    pub generated_tokens: usize,
    pub forced_tokens: usize,
    pub preempted: bool,
    pub is_subtitle_non_preemptible: bool,
}

/// Host-owned across cooperative yields. A subtitle resumes with exactly the
/// same grammar state, sampler stream and already emitted token IDs.
#[cfg(not(cpu_only))]
pub struct BranchProgress {
    fsm: JsonSchemaFsm,
    rng: SamplerRng,
    generated: Vec<u32>,
    forced: usize,
    repeat_breaker: crate::RepeatLoopBreaker,
}

#[cfg(not(cpu_only))]
impl BranchProgress {
    pub fn new(schema: &Value, seed: u64) -> Result<Self> {
        Ok(Self::from_program(JsonSchemaFsm::try_compile(schema)?, seed))
    }

    pub fn from_program(fsm: JsonSchemaFsm, seed: u64) -> Self {
        Self {
            fsm,
            rng: SamplerRng::new(seed),
            generated: Vec::new(),
            forced: 0,
            repeat_breaker: crate::RepeatLoopBreaker::new(),
        }
    }

    pub(crate) fn record_forced(&mut self, logical: &str, tokens: &[u32]) -> Result<()> {
        self.forced += tokens.len();
        self.generated.extend_from_slice(tokens);
        if self.repeat_breaker.push_slice(tokens) {
            bail!(
                "infinite repeat loop detected in branch generation (task={logical}, emitted={})",
                self.generated.len()
            );
        }
        Ok(())
    }

    pub(crate) fn record_sampled(&mut self, logical: &str, token: u32) -> Result<()> {
        self.generated.push(token);
        if self.repeat_breaker.push(token) {
            bail!(
                "infinite repeat loop detected in branch generation (task={logical}, emitted={})",
                self.generated.len()
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct LivingBrainConfig {
    pub language: String,
    pub vram_mode: VramMode,
    pub num_gdn_layers: usize,
    pub num_qsa_layers: usize,
    pub gdn_state_elems: usize,
    pub gdn_conv_elems: usize,
    pub ple_hist_elems: usize,
    pub n_kv_heads: usize,
    pub qsa_head_dim: usize,
    pub qsa_idx_dim: usize,
    pub total_l1_cap: f32,
}

impl LivingBrainConfig {
    /// Construct a Daily-mode brain config with an explicitly specified `her_lang`
    /// (never defaults silently to `"zh"`).
    pub fn qwen4_35b_daily(her_lang: impl Into<String>) -> Self {
        let lang = her_lang.into();
        debug_assert!(!lang.trim().is_empty(), "LivingBrainConfig requires explicit her_lang");
        Self {
            language: lang,
            vram_mode: VramMode::Daily,
            num_gdn_layers: 30,
            num_qsa_layers: 10,
            gdn_state_elems: 32 * 128 * 128,
            gdn_conv_elems: 8192 * 3,
            ple_hist_elems: 8192 * 9,
            n_kv_heads: 2,
            qsa_head_dim: 256,
            qsa_idx_dim: 128,
            total_l1_cap: DEFAULT_TOTAL_L1_CAP,
        }
    }
}

/// Single-organism Wife brain kernel (`crates/wife-infer` P2a core).
pub struct LivingBrain {
    pub cfg: LivingBrainConfig,
    pub stream: LivingStream,
    pub kv_pool: PagedKvPool,
    pub gdn_state_f32: Vec<Vec<f32>>,
    pub gdn_conv_f32: Vec<Vec<f32>>,
    pub ple_conv_hist_f32: Vec<f32>,
    pub last_two_tokens: [i64; 2],
    pub anchors: AnchorPool,
    pub mtp_replay: MtpPendingReplay,
    pub union_plan: ActiveUnionPlan,
    pub emotions: EmotionStateLink,
    /// Shared lock-free latest bounded GDN `DeltaS` surprise drift scalar in `[0.0, 1.0]`.
    pub gdn_surprise_drift_bits: Arc<AtomicU32>,
    pub lora_slots: ActiveLoraSlots,
    /// Pending speculative ASR prefill token length (committed on final ASR confirm).
    asr_prefill_base_len: Option<usize>,
    /// Last encoded visual span injected into L5 (kept for M-RoPE bookkeeping).
    pub last_vision_span: Option<EncodedVisionSpan>,
    /// Native Rust Qwen4 tokenizer loaded from `.w4m` (must be set before tokenizing/decoding).
    pub tokenizer: Option<Arc<Qwen4Tokenizer>>,
    /// Optional real 41-layer GPU runner (populated via `attach_gpu_runner`).
    #[cfg(not(cpu_only))]
    pub gpu_runner: Option<crate::qwen4_runner::Qwen4GpuRunner>,
    /// Optional `cuMem` VMM guard for `Daily <-> Game` instant physical VRAM switching.
    #[cfg(not(cpu_only))]
    pub vram_guard: Option<crate::vram_guard::VramGuard>,
}

/// Typed request for dialogue streaming with optional I1 structured assistant prefill (`prefill4`).
pub struct SpeechStreamRequest<'a> {
    pub seed_tokens: &'a [u32],
    pub assistant_prefill: Option<&'a str>,
    pub max_new_tokens: usize,
    pub sampling: &'a SamplingConfig,
}

impl LivingBrain {
    pub fn new(
        cfg: LivingBrainConfig,
        union_plan: ActiveUnionPlan,
        emotions: EmotionStateLink,
    ) -> Self {
        let kv_pool = PagedKvPool::new(
            cfg.num_qsa_layers,
            cfg.n_kv_heads,
            cfg.qsa_head_dim,
            cfg.qsa_idx_dim,
        );
        let gdn_state_f32 = (0..cfg.num_gdn_layers)
            .map(|_| vec![0.0f32; cfg.gdn_state_elems])
            .collect();
        let gdn_conv_f32 = (0..cfg.num_gdn_layers)
            .map(|_| vec![0.0f32; cfg.gdn_conv_elems])
            .collect();
        let ple_conv_hist_f32 = vec![0.0f32; cfg.ple_hist_elems];
        Self {
            cfg,
            stream: LivingStream::new(),
            kv_pool,
            gdn_state_f32,
            gdn_conv_f32,
            ple_conv_hist_f32,
            last_two_tokens: [-1, -1],
            anchors: AnchorPool::default(),
            mtp_replay: MtpPendingReplay::new(),
            union_plan,
            emotions,
            gdn_surprise_drift_bits: Arc::new(AtomicU32::new(0.0f32.to_bits())),
            lora_slots: ActiveLoraSlots::default(),
            asr_prefill_base_len: None,
            last_vision_span: None,
            tokenizer: None,
            #[cfg(not(cpu_only))]
            gpu_runner: None,
            #[cfg(not(cpu_only))]
            vram_guard: None,
        }
    }

    #[cfg(not(cpu_only))]
    pub fn attach_gpu_runner(&mut self, mut runner: crate::qwen4_runner::Qwen4GpuRunner) {
        runner.bind_gdn_surprise_drift_handle(Arc::clone(&self.gdn_surprise_drift_bits));
        self.gpu_runner = Some(runner);
    }

    pub fn gdn_surprise_drift_handle(&self) -> Arc<AtomicU32> {
        Arc::clone(&self.gdn_surprise_drift_bits)
    }

    pub fn last_gdn_surprise_drift(&self) -> f32 {
        let v = f32::from_bits(self.gdn_surprise_drift_bits.load(Ordering::Acquire));
        if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
    }

    #[cfg(not(cpu_only))]
    pub fn attach_vram_guard(&mut self, guard: crate::vram_guard::VramGuard) {
        self.vram_guard = Some(guard);
    }

    pub fn set_tokenizer(&mut self, tokenizer: Qwen4Tokenizer) {
        self.tokenizer = Some(Arc::new(tokenizer));
    }

    pub fn tokenizer_required(&self) -> Result<&Arc<Qwen4Tokenizer>> {
        self.tokenizer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("LivingBrain tokenizer not installed"))
    }

    pub fn mtp_enabled(&self) -> bool {
        self.cfg.vram_mode == VramMode::Daily
    }

    pub fn append_context_segment(&mut self, layer: ContextLayer, tokens: &[u32]) {
        self.stream.append_segment(layer, tokens);
    }

    pub fn capture_anchor(&self) -> RecurrentStateSnapshot {
        RecurrentStateSnapshot::capture(
            &self.gdn_state_f32,
            &self.gdn_conv_f32,
            &self.ple_conv_hist_f32,
            self.last_two_tokens,
            &self.kv_pool,
        )
    }

    pub fn commit_turn_anchor(&mut self) {
        let snap = self.capture_anchor();
        self.anchors.push_turn_anchor(snap);
    }

    pub fn pin_static_prefix_anchor(&mut self) {
        let snap = self.capture_anchor();
        self.anchors.set_static_prefix(snap);
    }

    /// Create a Zero-Copy Prefix Branch for auxiliary tasks (`listen/act/reflect/subtitle`).
    /// Background structured tasks ALWAYS disable emotion steering (`steer_enabled = false`).
    /// Route B `subtitle` is hard-routed as non-preemptible (`preemptible = false`).
    pub fn branch_aux_call(
        &self,
        task_id: TaskId,
        suffix_tokens: &[u32],
        requested_preemptible: bool,
    ) -> BranchHandle {
        let is_subtitle = task_id.0 == "subtitle" || task_id.0.starts_with("subtitle_");
        let preemptible = if is_subtitle {
            false
        } else {
            requested_preemptible
        };
        let steer_enabled = TaskFamily::is_dialogue(&task_id.0);
        let kv_view = if is_subtitle {
            // Route B subtitle uses an isolated lightweight KV without borrowing full prefix
            PagedKvPool::new(
                self.cfg.num_qsa_layers,
                self.cfg.n_kv_heads,
                self.cfg.qsa_head_dim,
                self.cfg.qsa_idx_dim,
            )
        } else {
            self.kv_pool.fork_prefix_branch()
        };
        BranchHandle {
            task_id,
            preemptible,
            steer_enabled,
            kv_view,
            suffix_tokens: suffix_tokens.to_vec(),
            prefix_token_count: if is_subtitle {0} else {self.stream.exact_token_count()},
        }
    }

    /// Speculative ASR prefill entry: saves anchor on first partial transcript,
    /// allowing instant rollback if streaming ASR revises earlier words.
    pub fn speculative_prefill_asr(&mut self, confirmed_tokens: &[u32]) {
        if self.asr_prefill_base_len.is_none() {
            self.asr_prefill_base_len = Some(self.stream.exact_token_count());
            self.commit_turn_anchor();
        }
        if let Some(base)=self.asr_prefill_base_len {self.stream.truncate_to(base);}
        self.stream.append_segment(ContextLayer::L5Sensory, confirmed_tokens);
    }

    pub fn finalize_asr_prefill(&mut self) {
        self.asr_prefill_base_len = None;
    }

    pub fn asr_prefill_base_len(&self) -> Option<usize> {
        self.asr_prefill_base_len
    }

    /// Exact delivered-token truncation rollback on user barge-in / interruption.
    /// Restores the best anchor at or before `delivered_total_tokens` and trims
    /// `LivingStream` to match what was actually spoken out loud.
    pub fn rollback_to_delivered_tokens(&mut self, delivered_total_tokens: usize) -> Result<usize> {
        if delivered_total_tokens>self.stream.exact_token_count(){bail!("delivery exceeds generated length");}
        let anchor = self.anchors.best_anchor_at_or_before(delivered_total_tokens)
            .ok_or_else(|| anyhow::anyhow!("no anchor available at or before {delivered_total_tokens}"))?;
        #[cfg(not(cpu_only))]
        if self.gpu_runner.as_ref().is_some_and(|r| r.seq_pos != delivered_total_tokens) {
            let lora = self.lora_scale_array();
            let task = format!("speech_{}", self.cfg.language);
            let tokens: Vec<_> = self.stream.layers.iter().flatten()
                .take(delivered_total_tokens).copied().collect();
            let cvec = self.emotions.snapshot_capped_scales();
            if let Some(runner) = self.gpu_runner.as_mut() {
                runner.replay_context(&tokens, &task, &cvec, &lora)?;
            }
        }
        let anchor_len = anchor.seq_len;
        anchor.restore_into(
            &mut self.gdn_state_f32,
            &mut self.gdn_conv_f32,
            &mut self.ple_conv_hist_f32,
            &mut self.last_two_tokens,
            &mut self.kv_pool,
        );
        #[cfg(not(cpu_only))]
        if let Some(r)=&self.gpu_runner {self.last_two_tokens=r.last_two_tokens;}
        self.anchors.discard_after(delivered_total_tokens);
        self.stream.truncate_to(delivered_total_tokens);
        self.asr_prefill_base_len = None;
        Ok(anchor_len)
    }

    /// Production alias matching doc 04 section 0.4: exact delivered-token commit & truncation rollback.
    pub fn commit_delivered_tokens(&mut self, delivered_total_tokens: usize) -> Result<usize> {
        self.rollback_to_delivered_tokens(delivered_total_tokens)
    }

    /// Unconstrained Speech streaming loop (100% free generation, zero schema/grammar mask!)
    /// reading live mid-turn `Arc<[AtomicU32; 16]>` emotion scales on EVERY generated token!
    #[cfg(not(cpu_only))]
    pub fn stream_speech(
        &mut self,
        seed_tokens: &[u32],
        max_new_tokens: usize,
        sampling: &SamplingConfig,
        cancel: &AtomicBool,
        mut on_token: impl FnMut(u32, &str),
    ) -> Result<Vec<u32>> {
        self.stream_speech_with_prefill(
            SpeechStreamRequest {
                seed_tokens,
                assistant_prefill: None,
                max_new_tokens,
                sampling,
            },
            cancel,
            &mut on_token,
        )
    }

    /// Stream dialogue generation with optional structured `assistant_prefill` (`I1_prefill4`).
    /// Prefills the prefix tokens right after `seed_tokens` and emits the prefix text first so
    /// downstream JSON decoders receive the complete single-line JSON seamlessly.
    #[cfg(not(cpu_only))]
    pub fn stream_speech_with_prefill(
        &mut self,
        req: SpeechStreamRequest<'_>,
        cancel: &AtomicBool,
        mut on_token: impl FnMut(u32, &str),
    ) -> Result<Vec<u32>> {
        req.sampling.validate()?;
        let task_name = format!("speech_{}", self.cfg.language);
        let task_name = task_name.as_str();
        let mut rng = SamplerRng::new(req.sampling.seed);
        let tok = Arc::clone(self.tokenizer_required()?);
        let mut decoder = tok.new_stream_decoder();
        let mut generated = Vec::new();
        let prefill_str = req.assistant_prefill.filter(|s| !s.is_empty());
        let prefill_ids = prefill_str.map(|s| tok.encode(s)).unwrap_or_default();
        let history_len = self.stream.exact_token_count();
        let lora_scales = self.lora_scale_array();

        let runner = self
            .gpu_runner
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("stream_speech requires attached gpu_runner"))?;

        if runner.seq_pos > history_len {
            bail!("stream and GPU lengths disagree");
        }
        let occupied = history_len
            .saturating_add(req.seed_tokens.len())
            .saturating_add(prefill_ids.len());
        if occupied >= runner.context_limit() {
            bail!("no generation context remains");
        }
        let max_new_tokens =
            crate::generation_budget(req.max_new_tokens, occupied, runner.context_limit());
        let cancelled = || cancel.load(Ordering::Acquire);
        let pending: Vec<_> = self
            .stream
            .layers
            .iter()
            .flatten()
            .skip(runner.seq_pos)
            .copied()
            .collect();
        if !runner.prefill_interruptible(
            &pending,
            task_name,
            true,
            &self.emotions.snapshot_capped_scales(),
            &lora_scales,
            &cancelled,
        )? {
            return Ok(generated);
        }
        self.asr_prefill_base_len = None;
        if req.seed_tokens.is_empty() {
            bail!("speech requires a seed");
        }
        if cancel.load(Ordering::Acquire) {
            return Ok(generated);
        }
        let cvec0 = self.emotions.snapshot_capped_scales();
        let start = runner.seq_pos;
        let complete = runner.prefill_interruptible(
            req.seed_tokens,
            task_name,
            true,
            &cvec0,
            &lora_scales,
            &cancelled,
        )?;
        self.stream
            .append_segment(ContextLayer::L5Sensory, &req.seed_tokens[..runner.seq_pos - start]);
        if !complete {
            return Ok(generated);
        }
        if !prefill_ids.is_empty() {
            let p_start = runner.seq_pos;
            let p_complete = runner.prefill_interruptible(
                &prefill_ids,
                task_name,
                true,
                &cvec0,
                &lora_scales,
                &cancelled,
            )?;
            let committed = runner.seq_pos - p_start;
            self.stream
                .append_segment(ContextLayer::L5Sensory, &prefill_ids[..committed]);
            if !p_complete {
                return Ok(generated);
            }
            generated.extend_from_slice(&prefill_ids);
            if let Some(prefix) = prefill_str {
                on_token(0, prefix);
            }
        }
        for _ in 0..max_new_tokens {
            if cancel.load(Ordering::Acquire) {
                break;
            }
            let tok_id = runner.sample_last_logits_gpu(req.sampling, &mut rng, &generated, None)?;
            if tok_id == tok.special.im_end || tok_id == tok.special.ple_eos {
                break;
            }
            generated.push(tok_id);
            self.stream.append_segment(ContextLayer::L5Sensory, &[tok_id]);
            let piece = decoder.push_token(&tok, tok_id);
            on_token(tok_id, &piece);
            let cvec = self.emotions.snapshot_capped_scales();
            runner.forward_tokens_graphed_noread(&[tok_id], task_name, true, &cvec, &lora_scales)?;
        }
        let tail = decoder.flush();
        if !tail.is_empty() {
            on_token(0, &tail);
        }
        Ok(generated)
    }

    /// Run a Zero-Copy Prefix Branch auxiliary call with native Rust `JsonSchemaFsm`
    /// and **Forced-Token Fast-Forward** (batches deterministic JSON skeleton tokens!).
    #[cfg(not(cpu_only))]
    pub fn run_branch_aux_json(
        &mut self,
        task_id: TaskId,
        suffix_tokens: &[u32],
        schema: &Value,
        sampling: &SamplingConfig,
        requested_preemptible: bool,
        cancel: &AtomicBool,
    ) -> Result<BranchAuxResult> {
        let isolated = task_id.family() == TaskFamily::Subtitle;
        self.run_branch(
            task_id,
            suffix_tokens,
            schema,
            sampling,
            requested_preemptible,
            isolated,
            || cancel.load(Ordering::Acquire),
            crate::RUNAWAY_MAX_TOKENS,
            &[0.; 4],
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(not(cpu_only))]
    pub fn run_branch(
        &mut self,
        task_id: TaskId,
        suffix_tokens: &[u32],
        schema: &Value,
        sampling: &SamplingConfig,
        requested_preemptible: bool,
        isolated: bool,
        cancel: impl Fn() -> bool,
        limit: usize,
        lora_scales: &[f32; 4],
        image: Option<(usize, &EncodedVisionSpan)>,
    ) -> Result<BranchAuxResult> {
        let mut progress = BranchProgress::new(schema, sampling.seed)?;
        let can_cancel = requested_preemptible && task_id.family() != TaskFamily::Subtitle;
        self.run_branch_slice(&task_id.0, &task_id.0, suffix_tokens, schema, sampling,
            isolated, || can_cancel && cancel(), limit, lora_scales, image, &mut progress)
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(not(cpu_only))]
    pub fn run_branch_slice(
        &mut self, logical: &str, task: &str, tokens: &[u32], schema: &Value,
        sampling: &SamplingConfig, isolated: bool, pause: impl Fn() -> bool,
        limit: usize, lora: &[f32; 4], image: Option<(usize, &EncodedVisionSpan)>,
        progress: &mut BranchProgress,
    ) -> Result<BranchAuxResult> {
        sampling.validate()?;
        let subtitle = TaskFamily::from_task_name(logical) == TaskFamily::Subtitle;
        let tok = Arc::clone(self.tokenizer_required()?);
        let runner = self.gpu_runner.as_mut().ok_or_else(|| anyhow::anyhow!("missing GPU runner"))?;
        let bytes = tok.vocab_token_bytes(runner.vocab_size());
        let index = tok.vocab_byte_index(runner.vocab_size());
        let cv = [0.; NUM_EMOTION_DIMS];
        let cached = isolated && image.is_none();
        let input = if cached && !progress.generated.is_empty() {
            std::borrow::Cow::Owned([tokens, progress.generated.as_slice()].concat())
        } else {
            std::borrow::Cow::Borrowed(tokens)
        };
        let decode = |r: &mut crate::Qwen4GpuRunner| -> Result<bool> {
            let mut text = tokens;
            if let Some((position, span)) = image {
                let (prefix, suffix) = tokens.split_at_checked(position)
                    .ok_or_else(|| anyhow::anyhow!("invalid image insertion position"))?;
                if !r.prefill_interruptible(prefix, task, false, &cv, lora, &pause)?
                    || !r.forward_image_interruptible(span, task, false, &cv, lora, &pause)? {
                    return Ok(false);
                }
                text = suffix;
            }
            if !cached && !r.prefill_interruptible(text, task, false, &cv, lora, &pause)? {
                return Ok(false);
            }
            if !cached && !r.prefill_interruptible(&progress.generated, task, false, &cv, lora, &pause)? {
                return Ok(false);
            }
            if r.seq_pos == 0 {
                r.forward_tokens_graphed_noread(&[0], task, false, &cv, lora)?;
            }
            let budget = crate::generation_budget(limit, r.seq_pos - progress.generated.len(), r.context_limit());
            enum Prepared {
                Mask(Vec<u64>),
                Greedy(u32),
            }
            let greedy = sampling.temperature == 0.0 || sampling.top_k == 1;
            let mut prepared = None;
            while progress.generated.len() < budget && !progress.fsm.is_terminal() {
                if pause() {
                    if subtitle { r.park_task(tokens, &progress.generated); }
                    return Ok(false);
                }
                let skeleton = progress.fsm.collect_forced_tokens_indexed(bytes, index, budget - progress.generated.len());
                if !skeleton.is_empty() {
                    // The forced sequence advances the FSM before the next
                    // sample. Its incoming mask is no longer applicable.
                    prepared = None;
                    progress.record_forced(logical, &skeleton)?;
                    if !r.prefill_interruptible(&skeleton, task, false, &cv, lora, &pause)? {
                        return Ok(false);
                    }
                    if progress.generated.len() == budget || progress.fsm.is_terminal() { break; }
                }
                let choice = prepared.take().unwrap_or_else(|| Prepared::Mask(
                    progress.fsm.build_token_bitmask_indexed(bytes, index, Some(tok.special.im_end))
                ));
                if pause() {
                    if subtitle { r.park_task(tokens, &progress.generated); }
                    return Ok(false);
                }
                let next = match choice {
                    Prepared::Mask(mask) => r.sample_last_logits_gpu(sampling, &mut progress.rng, &progress.generated, Some(&mask))?,
                    Prepared::Greedy(token) => token,
                };
                if progress.fsm.is_complete() && next == tok.special.im_end { break; }
                if !progress.fsm.advance_bytes(&bytes[next as usize]) {
                    bail!("FSM rejected sampled token {next}");
                }
                progress.record_sampled(logical, next)?;
                if !progress.fsm.is_terminal() {
                    // The accepted token fixes the next grammar state.
                    // Build its exact mask while the graph computes logits.
                    // Pausing drops the local mask without consuming RNG.
                    let mask = || progress.fsm.build_token_bitmask_indexed(bytes, index, Some(tok.special.im_end));
                    if progress.generated.len() == budget {
                        r.forward_tokens_graphed_noread(&[next], task, false, &cv, lora)?;
                    } else if greedy && progress.fsm.supports_plain_string_mtp(index, 1) {
                        // The string has room for any ordinary token. Its
                        // exit and escape tokens still use the full mask.
                        let id = r.advance_greedy_branch(next, task, lora, sampling, &progress.generated, mask)?;
                        prepared = Some(Prepared::Greedy(id));
                    } else {
                        r.forward_token_overlapped(next, task, false, &cv, lora, || {
                            prepared = Some(Prepared::Mask(mask()));
                        })?;
                    }
                }
            }
            anyhow::ensure!(progress.fsm.is_complete(), "incomplete structured generation");
            Ok(true)
        };
        let complete = if cached {
            let boundary = tokens.iter().enumerate().rev().filter(|(_, id)| **id == tok.special.im_start)
                .nth(1).map_or(0, |(i, _)| i);
            runner.with_task_branch(logical, task, lora, &input, boundary, &pause, decode)?.unwrap_or(false)
        } else {
            runner.with_branch(isolated, decode)?
        };
        let (text, parsed) = if complete {
            let text = String::from_utf8(progress.generated.iter()
                .flat_map(|&id| bytes[id as usize].iter().copied()).collect())?;
            let parsed = serde_json::from_str(&text)?;
            anyhow::ensure!(crate::grammar::validate_against_schema(&parsed, schema), "generated value violates schema");
            (text, parsed)
        } else {
            (String::new(), Value::Null)
        };
        Ok(BranchAuxResult {
            text, parsed, generated_tokens: progress.generated.len(), forced_tokens: progress.forced,
            preempted: !complete, is_subtitle_non_preemptible: subtitle,
        })
    }

    #[cfg(not(cpu_only))]
    fn lora_scale_array(&self) -> [f32; MAX_ACTIVE_LORA_SLOTS] {
        let mut out = [0.0f32; MAX_ACTIVE_LORA_SLOTS];
        for (i, slot) in self.lora_slots.slots.iter().enumerate() {
            if let Some(s) = slot {
                out[i] = s.scale;
            }
        }
        out
    }

    /// Encode an in-memory `RgbFrameView` via 27-layer ViT (in Game mode, temporarily borrows
    /// `cuMem` VMM chunks and releases them immediately after encoding!), append vision span
    /// placeholders into L5, and return 3D M-RoPE coords.
    pub fn describe_image_rgb(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        prompt_tokens: &[u32],
        vit_weights: &Qwen4VitWeightsF32,
    ) -> Result<(EncodedVisionSpan, (Vec<i32>, Vec<i32>, Vec<i32>))> {
        let view = RgbFrameView::new(width, height, rgb)?;
        #[cfg(not(cpu_only))]
        let span = if self.cfg.vram_mode == VramMode::Game {
            if let Some(guard) = self.vram_guard.as_mut() {
                let need = crate::vmm::VMM_CHUNK_BYTES;
                guard.with_temporary_vit(need, |_pool| crate::vision::vit_forward_gpu(vit_weights, view))?
            } else {
                crate::vision::vit_forward_gpu(vit_weights, view)?
            }
        } else {
            crate::vision::vit_forward_gpu(vit_weights, view)?
        };
        #[cfg(cpu_only)]
        let span = crate::vision::vit_forward_cpu_ref(vit_weights, view)?;

        let base_pos = self.stream.exact_token_count() as i32;
        let coords = span.mrope_3d_coords(base_pos);
        let n_img = span.num_tokens();
        let vis = crate::vision::VisionSpecialTokens::from_tokenizer(self.tokenizer_required()?);
        let mut tokens = Vec::with_capacity(n_img + 2 + prompt_tokens.len());
        tokens.push(vis.vision_start);
        tokens.resize(1 + n_img, vis.image_pad);
        tokens.push(vis.vision_end);
        tokens.extend_from_slice(prompt_tokens);
        self.stream.append_segment(ContextLayer::L5Sensory, &tokens);
        self.last_vision_span = Some(span.clone());
        Ok((span, coords))
    }

    /// Replace the active mask union plan (e.g. when `his_lang` subtitle/listen masks change;
    /// companion `her_lang` is strictly `"ja"`), clearing KV/recurrent states and returning diff.
    pub fn replace_plan(&mut self, new_plan: ActiveUnionPlan) -> UnionDiff {
        let diff = self.union_plan.diff_against(&new_plan);
        self.union_plan = new_plan;
        self.reset_character_state();
        diff
    }

    pub fn reset_character_state(&mut self) {
        self.kv_pool.clear();
        for s in &mut self.gdn_state_f32 {
            s.fill(0.0);
        }
        for c in &mut self.gdn_conv_f32 {
            c.fill(0.0);
        }
        self.ple_conv_hist_f32.fill(0.0);
        self.last_two_tokens = [-1, -1];
        self.anchors.clear();
        self.stream=LivingStream::new();
        self.mtp_replay=MtpPendingReplay::new();
        self.last_vision_span=None;
        self.lora_slots=ActiveLoraSlots::default();
        for i in 0..16 {self.emotions.set_emotion(i,0.);}
        self.gdn_surprise_drift_bits.store(0.0f32.to_bits(), Ordering::Release);
        self.asr_prefill_base_len = None;
    }

    /// Switch Daily <-> Game mode (Game disables `blk.40` MTP to avoid double cold-expert DMA).
    pub fn set_vram_mode(&mut self, mode: VramMode) {
        self.cfg.vram_mode = mode;
    }

    /// Zero-copy `RgbFrameView` injection into ViT and L5 placeholder accounting.
    pub fn inject_vision_frame(
        &mut self,
        frame: RgbFrameView<'_>,
        vit_weights: &Qwen4VitWeightsF32,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<i32>)> {
        #[cfg(not(cpu_only))]
        let span = crate::vision::vit_forward_gpu(vit_weights, frame)?;
        #[cfg(cpu_only)]
        let span = crate::vision::vit_forward_cpu_ref(vit_weights, frame)?;

        let base_pos = self.stream.exact_token_count() as i32;
        let coords = span.mrope_3d_coords(base_pos);
        let n_img = span.num_tokens();
        let vis = crate::vision::VisionSpecialTokens::from_tokenizer(self.tokenizer_required()?);
        let mut img_tokens = Vec::with_capacity(n_img + 2);
        img_tokens.push(vis.vision_start);
        img_tokens.resize(1 + n_img, vis.image_pad);
        img_tokens.push(vis.vision_end);
        self.stream.append_segment(ContextLayer::L5Sensory, &img_tokens);
        self.last_vision_span = Some(span);
        Ok(coords)
    }
}

// ===========================================================================
// Real-GPU RTX 4070 Ti SUPER numerical alignment test suite (P2a Gate)
// ===========================================================================
#[cfg(all(test, not(cpu_only)))]
mod gpu_tests {
    use super::*;
    use crate::codec::{f32_to_f16, unpack_expert_slab_exact};
    use crate::cuda_ffi::*;
    use crate::vision::{vit_forward_cpu_ref, vit_forward_gpu, Qwen4VitConfig, VitBlockWeightsF32};
    use crate::w4m::{TaskMaskTable, WeightCodec, HUFF_LUT_SIZE};

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*seed >> 40) as f32) / ((1u32 << 24) as f32);
        (u - 0.5) * 0.6
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "length mismatch: {} vs {}", a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    }

    fn rms_norm_cpu(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let d = w.len();
        let sq: f32 = x.iter().map(|v| v * v).sum();
        let inv = 1.0 / (sq / d as f32 + eps).sqrt();
        x.iter().zip(w).map(|(v, wi)| v * inv * wi).collect()
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn silu(x: f32) -> f32 {
        x * sigmoid(x)
    }

    fn softplus(x: f32) -> f32 {
        if x > 20.0 {
            x
        } else {
            (1.0 + x.exp()).ln()
        }
    }

    #[test]
    fn production_shapes_qsa_last_position_lm_head_and_vit_attention() -> anyhow::Result<()> {
        let _guard=GPU_TEST_MUTEX.lock().unwrap_or_else(|e|e.into_inner());
        init_cuda_device(0)?;
        let stream=CudaStream::new()?;
        let zero=|n| -> anyhow::Result<DeviceBuffer<f32>> {
            let buf=DeviceBuffer::alloc(n)?;
            buf.zero_async(&stream)?;
            Ok(buf)
        };
        let n=131072usize;
        let kv=DeviceBuffer::<u16>::alloc(n*1024)?;
        kv.zero_async(&stream)?;
        let ptrs=DeviceBuffer::from_slice(&(0..n).map(|i|kv.as_ptr().wrapping_add(i*1024) as u64).collect::<Vec<_>>())?;
        // All index scores tie. Selected blocks must include block 0, never block 512.
        let mut v=vec![0u16;1024];
        v[512]=f32_to_f16(2.);
        kv.copy_from_slice(&v)?;
        let x=zero(2048)?;
        let w=zero(8192*2048)?;
        let output_weight=zero(2048*4096)?;
        stream.sync()?;
        output_weight.copy_from_slice(&[1.])?;
        let proj = |w: &DeviceBuffer<f32>| Qwen4Projection {
            weights: w.as_ptr().cast(), slots: [Qwen4ProjectionSlot::default(); 4],
            q6: 0, count: 0, scratch: std::ptr::null_mut(), scratch_bytes: 0, panels: std::ptr::null(),
        };
        let tail=zero(515)?;
        let pool=DeviceBuffer::<u16>::alloc(n/4*128)?;
        pool.zero_async(&stream)?;
        let y=zero(2048)?;
        let scratch=zero(3*4096+2*512+640+n/4+512)?;
        let sp=DeviceBuffer::from_slice(&[Qwen4StepParams{seq_pos:n as i32-1,..Default::default()}])?;
        let capture=stream.capture(||check_rt(unsafe{qwen4_qsa_step_kv_f16(
            x.as_ptr(),sp.as_ptr(),proj(&w),proj(&w),proj(&w),proj(&output_weight),
            w.as_ptr(),w.as_ptr(),w.as_ptr(),w.as_ptr(),w.as_ptr(),ptrs.as_ptr(),0,
            tail.as_ptr().cast_mut(),pool.as_ptr().cast_mut(),y.as_ptr().cast_mut(),scratch.as_ptr().cast_mut(),
            1,n as i32,2048,16,2,256,4,128,4,2048,64,1e7,11,10,1e-6,stream.raw())},"131K QSA"))?;
        capture.instantiate()?.launch(&stream)?;
        stream.sync()?;
        assert!((y.to_vec()?[0]-1./2048.).abs()<1e-7);
        let head=DeviceBuffer::<u8>::alloc(248320*8*210)?;
        head.zero_async(&stream)?;
        let logits=zero(248320)?;
        check_rt(unsafe{qwen4_q6k_gemv_gemm(head.as_ptr(),x.as_ptr(),logits.as_ptr().cast_mut(),1,248320,2048,stream.raw())},"full lm_head")?;
        let patches=768*512/256;
        let qkv=zero(patches*3*1152)?;
        let context=zero(patches*1152)?;
        check_rt(unsafe{qwen4_vit_fa2_d72_f32(qkv.as_ptr(),context.as_ptr().cast_mut(),patches as i32,16,72,stream.raw())},"768x512 full attention")?;
        stream.sync()?;
        assert!(logits.to_vec()?.iter().chain(&context.to_vec()?).all(|&v|v==0.));
        Ok(())
    }

    #[test]
    fn gpu_hc4_premix_combine_steer_and_mtp_eh_proj() {
        let _g = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        init_cuda_device(0).unwrap();
        let stream = CudaStream::new().unwrap();
        let mut seed = 101u64;
        let (t, hc, d, hc_lr) = (2usize, 4usize, 64usize, 16usize);
        let hc_dim = hc * d;
        let eps = 1e-6f32;

        let res_hc: Vec<f32> = (0..t * hc_dim).map(|_| lcg(&mut seed)).collect();
        let hc_norm: Vec<f32> = (0..hc_dim).map(|_| 1.0 + lcg(&mut seed) * 0.2).collect();
        let w_down: Vec<f32> = (0..hc_lr * hc_dim).map(|_| lcg(&mut seed)).collect();
        let w_up: Vec<f32> = (0..hc_dim * hc_lr).map(|_| lcg(&mut seed)).collect();
        let w_inject: Vec<f32> = (0..hc * hc_dim).map(|_| lcg(&mut seed)).collect();
        let block_out: Vec<f32> = (0..t * d).map(|_| lcg(&mut seed)).collect();

        // HC-4 pre-mix GPU
        let d_res = DeviceBuffer::from_slice(&res_hc).unwrap();
        let d_norm = DeviceBuffer::from_slice(&hc_norm).unwrap();
        let d_wd = DeviceBuffer::from_slice(&w_down).unwrap();
        let d_wu = DeviceBuffer::from_slice(&w_up).unwrap();
        let d_wi = DeviceBuffer::from_slice(&w_inject).unwrap();
        let d_mix = DeviceBuffer::<f32>::alloc(t * d).unwrap();
        let d_inj = DeviceBuffer::<f32>::alloc(t * hc).unwrap();
        check_rt(
            unsafe {
                qwen4_hc_pre_mix_f32(
                    d_res.as_ptr(),
                    d_norm.as_ptr(),
                    d_wd.as_ptr(),
                    d_wu.as_ptr(),
                    d_wi.as_ptr(),
                    d_mix.as_ptr() as *mut f32,
                    d_inj.as_ptr() as *mut f32,
                    t as i32,
                    hc as i32,
                    d as i32,
                    hc_lr as i32,
                    eps,
                    stream.raw(),
                )
            },
            "hc_pre_mix",
        )
        .unwrap();
        let mix_gpu = d_mix.to_vec().unwrap();
        let inj_gpu = d_inj.to_vec().unwrap();

        // CPU ref
        let mut mix_cpu = vec![0.0f32; t * d];
        let mut inj_cpu = vec![0.0f32; t * hc];
        for ti in 0..t {
            let mut xn = vec![0.0f32; hc_dim];
            for c in 0..hc {
                let n = rms_norm_cpu(
                    &res_hc[ti * hc_dim + c * d..ti * hc_dim + (c + 1) * d],
                    &hc_norm[c * d..(c + 1) * d],
                    eps,
                );
                xn[c * d..(c + 1) * d].copy_from_slice(&n);
            }
            let mut lo = vec![0.0f32; hc_lr];
            for r in 0..hc_lr {
                let dot: f32 = (0..hc_dim).map(|k| w_down[r * hc_dim + k] * xn[k]).sum();
                lo[r] = silu(dot / hc as f32);
            }
            for c in 0..hc {
                let dot: f32 = (0..hc_dim).map(|k| w_inject[c * hc_dim + k] * xn[k]).sum();
                inj_cpu[ti * hc + c] = dot / hc as f32;
            }
            for i in 0..d {
                let mut s = 0.0f32;
                for c in 0..hc {
                    let row = c * d + i;
                    let g: f32 = (0..hc_lr).map(|j| w_up[row * hc_lr + j] * lo[j]).sum();
                    s += xn[row] * sigmoid(g);
                }
                mix_cpu[ti * d + i] = s / hc as f32;
            }
        }
        assert!(max_abs_diff(&mix_gpu, &mix_cpu) <= 1e-4);
        assert!(max_abs_diff(&inj_gpu, &inj_cpu) <= 1e-4);

        // HC-4 combine (steering runs via .w4cv v2 angular rotation)
        let d_bout = DeviceBuffer::from_slice(&block_out).unwrap();
        check_rt(
            unsafe {
                qwen4_hc_combine_steer_f32(
                    d_res.as_ptr() as *mut f32,
                    d_bout.as_ptr(),
                    d_inj.as_ptr(),
                    std::ptr::null(),
                    0,
                    t as i32,
                    hc as i32,
                    d as i32,
                    stream.raw(),
                )
            },
            "hc_combine_steer",
        )
        .unwrap();
        stream.sync().unwrap();
        let res_out_gpu = d_res.to_vec().unwrap();
        let mut res_out_cpu = res_hc.clone();
        for ti in 0..t {
            for c in 0..hc {
                let sc = 2.0 * sigmoid(inj_cpu[ti * hc + c]);
                for i in 0..d {
                    let cur = block_out[ti * d + i];
                    res_out_cpu[ti * hc_dim + c * d + i] += cur * sc;
                }
            }
        }
        assert!(max_abs_diff(&res_out_gpu, &res_out_cpu) <= 1e-4);

        // MTP blk.40 eh_proj (grouped per-stream pre_fc_norm_hidden [hc * D])
        let emb: Vec<f32> = (0..t * d).map(|_| lcg(&mut seed)).collect();
        let hnorm_w: Vec<f32> = (0..hc_dim)
            .map(|i| {
                let c = (i / d) as f32;
                (0.2 + 0.3 * c) + lcg(&mut seed) * 0.2
            })
            .collect();
        let enorm_w: Vec<f32> = (0..d).map(|_| 1.0 + lcg(&mut seed) * 0.2).collect();
        let eh_w: Vec<f32> = (0..d * 2 * d).map(|_| lcg(&mut seed)).collect();
        let d_emb = DeviceBuffer::from_slice(&emb).unwrap();
        let d_hn = DeviceBuffer::from_slice(&hnorm_w).unwrap();
        let d_en = DeviceBuffer::from_slice(&enorm_w).unwrap();
        let d_ehw = DeviceBuffer::from_slice(&eh_w).unwrap();
        let d_ehout = DeviceBuffer::<f32>::alloc(t * hc_dim).unwrap();
        check_rt(
            unsafe {
                qwen4_mtp_eh_proj_f32(
                    d_res.as_ptr(),
                    d_emb.as_ptr(),
                    d_hn.as_ptr(),
                    d_en.as_ptr(),
                    d_ehw.as_ptr(),
                    d_ehout.as_ptr() as *mut f32,
                    t as i32,
                    hc as i32,
                    d as i32,
                    eps,
                    stream.raw(),
                )
            },
            "mtp_eh_proj",
        )
        .unwrap();
        stream.sync().unwrap();
        let eh_gpu = d_ehout.to_vec().unwrap();
        let mut eh_cpu = vec![0.0f32; t * hc_dim];
        for ti in 0..t {
            let en = rms_norm_cpu(&emb[ti * d..(ti + 1) * d], &enorm_w, eps);
            for c in 0..hc {
                let hn = rms_norm_cpu(
                    &res_out_cpu[ti * hc_dim + c * d..ti * hc_dim + (c + 1) * d],
                    &hnorm_w[c * d..(c + 1) * d],
                    eps,
                );
                for o in 0..d {
                    let mut acc = 0.0f32;
                    for k in 0..d {
                        acc += eh_w[o * 2 * d + k] * en[k] + eh_w[o * 2 * d + d + k] * hn[k];
                    }
                    eh_cpu[ti * hc_dim + c * d + o] = acc;
                }
            }
        }
        assert!(max_abs_diff(&eh_gpu, &eh_cpu) <= 1e-4);
    }

    #[test]
    fn gpu_gdn_sigmoid_gate_and_chunkwise_alignment() {
        let _g = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        init_cuda_device(0).unwrap();
        let stream = CudaStream::new().unwrap();
        let mut seed = 202u64;
        let (t, hidden, nk, nv, d) = (12usize, 32usize, 2usize, 4usize, 16usize);
        let k_dim = nk * d;
        let v_dim = nv * d;
        let c_dim = 2 * k_dim + v_dim;
        let eps = 1e-6f32;

        let x: Vec<f32> = (0..t * hidden).map(|_| lcg(&mut seed)).collect();
        let w_qkv: Vec<f32> = (0..c_dim * hidden).map(|_| lcg(&mut seed)).collect();
        let w_z: Vec<f32> = (0..v_dim * hidden).map(|_| lcg(&mut seed)).collect();
        let w_a: Vec<f32> = (0..nv * hidden).map(|_| lcg(&mut seed)).collect();
        let w_b: Vec<f32> = (0..nv * hidden).map(|_| lcg(&mut seed)).collect();
        let w_out: Vec<f32> = (0..hidden * v_dim).map(|_| lcg(&mut seed)).collect();
        let conv_w: Vec<f32> = (0..c_dim * 4).map(|_| lcg(&mut seed)).collect();
        let a_log: Vec<f32> = (0..nv).map(|_| lcg(&mut seed) - 1.0).collect();
        let dt_bias: Vec<f32> = (0..nv).map(|_| lcg(&mut seed)).collect();
        let norm_w: Vec<f32> = (0..d).map(|_| 0.8 + lcg(&mut seed) * 0.4).collect(); // UNFOLDED!
        let state_init: Vec<f32> = (0..nv * d * d).map(|_| lcg(&mut seed) * 0.2).collect();
        let conv_init: Vec<f32> = (0..c_dim * 3).map(|_| lcg(&mut seed) * 0.2).collect();

        // GPU chunkwise prefill
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_wqkv = DeviceBuffer::from_slice(&w_qkv).unwrap();
        let d_wz = DeviceBuffer::from_slice(&w_z).unwrap();
        let d_wa = DeviceBuffer::from_slice(&w_a).unwrap();
        let d_wb = DeviceBuffer::from_slice(&w_b).unwrap();
        let d_wout = DeviceBuffer::from_slice(&w_out).unwrap();
        let d_cw = DeviceBuffer::from_slice(&conv_w).unwrap();
        let d_al = DeviceBuffer::from_slice(&a_log).unwrap();
        let d_dt = DeviceBuffer::from_slice(&dt_bias).unwrap();
        let d_nw = DeviceBuffer::from_slice(&norm_w).unwrap();
        let d_s = DeviceBuffer::from_slice(&state_init).unwrap();
        let d_cs = DeviceBuffer::from_slice(&conv_init).unwrap();
        let d_y = DeviceBuffer::<f32>::alloc(t * hidden).unwrap();

        check_rt(
            unsafe {
                qwen4_deltanet_chunkwise_prefill(
                    d_x.as_ptr(),
                    d_wqkv.as_ptr(),
                    d_wz.as_ptr(),
                    d_wa.as_ptr(),
                    d_wb.as_ptr(),
                    d_wout.as_ptr(),
                    d_cw.as_ptr(),
                    d_al.as_ptr(),
                    d_dt.as_ptr(),
                    d_nw.as_ptr(),
                    d_s.as_ptr() as *mut f32,
                    d_cs.as_ptr() as *mut f32,
                    d_y.as_ptr() as *mut f32,
                    t as i32,
                    hidden as i32,
                    nk as i32,
                    nv as i32,
                    d as i32,
                    eps,
                    stream.raw(),
                )
            },
            "gdn_chunkwise",
        )
        .unwrap();
        let y_gpu = d_y.to_vec().unwrap();
        let s_gpu = d_s.to_vec().unwrap();
        let cs_gpu = d_cs.to_vec().unwrap();

        // CPU exact reference (h_k = h_v >> 1, 1/sqrt(d), sigmoid(z) gate)
        let mm = |inp: &[f32], w: &[f32], od: usize, id: usize| -> Vec<f32> {
            let mut o = vec![0.0f32; t * od];
            for ti in 0..t {
                for r in 0..od {
                    let mut acc = 0.0f32;
                    for k in 0..id {
                        acc += inp[ti * id + k] * w[r * id + k];
                    }
                    o[ti * od + r] = acc;
                }
            }
            o
        };
        let qkv = mm(&x, &w_qkv, c_dim, hidden);
        let z = mm(&x, &w_z, v_dim, hidden);
        let a = mm(&x, &w_a, nv, hidden);
        let b = mm(&x, &w_b, nv, hidden);

        let mut conv_out = vec![0.0f32; t * c_dim];
        let mut cs_cpu = conv_init.clone();
        for ch in 0..c_dim {
            let get_p = |p: usize| -> f32 {
                if p < 3 {
                    conv_init[ch * 3 + p]
                } else {
                    qkv[(p - 3) * c_dim + ch]
                }
            };
            for ti in 0..t {
                let v = get_p(ti) * conv_w[ch * 4]
                    + get_p(ti + 1) * conv_w[ch * 4 + 1]
                    + get_p(ti + 2) * conv_w[ch * 4 + 2]
                    + get_p(ti + 3) * conv_w[ch * 4 + 3];
                conv_out[ti * c_dim + ch] = silu(v);
            }
            for k in 0..3 {
                cs_cpu[ch * 3 + k] = get_p(t + k);
            }
        }
        // L2-norm q and k
        for ti in 0..t {
            for hk in 0..(2 * nk) {
                let sl = &mut conv_out[ti * c_dim + hk * d..ti * c_dim + (hk + 1) * d];
                let inv = 1.0 / (sl.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                for v in sl {
                    *v *= inv;
                }
            }
        }
        let mut s_cpu = state_init.clone();
        let mut gated = vec![0.0f32; t * v_dim];
        let scale = 1.0 / (d as f32).sqrt();
        for ti in 0..t {
            for hv in 0..nv {
                let hk = hv >> 1;
                let g = (-a_log[hv].exp() * softplus(a[ti * nv + hv] + dt_bias[hv])).exp();
                let beta = sigmoid(b[ti * nv + hv]);
                let qt = &conv_out[ti * c_dim + hk * d..ti * c_dim + (hk + 1) * d];
                let kt = &conv_out[ti * c_dim + k_dim + hk * d..ti * c_dim + k_dim + (hk + 1) * d];
                let vt = &conv_out[ti * c_dim + 2 * k_dim + hv * d..ti * c_dim + 2 * k_dim + (hv + 1) * d];
                let sh = &mut s_cpu[hv * d * d..(hv + 1) * d * d];
                let mut o = vec![0.0f32; d];
                for dv in 0..d {
                    let mut v_pred = 0.0f32;
                    for dk in 0..d {
                        sh[dk * d + dv] *= g;
                        v_pred += kt[dk] * sh[dk * d + dv];
                    }
                    let delta = (vt[dv] - v_pred) * beta;
                    let mut oa = 0.0f32;
                    for dk in 0..d {
                        sh[dk * d + dv] += kt[dk] * delta;
                        oa += qt[dk] * sh[dk * d + dv];
                    }
                    o[dv] = oa * scale;
                }
                let on = rms_norm_cpu(&o, &norm_w, eps);
                for dv in 0..d {
                    gated[ti * v_dim + hv * d + dv] = on[dv] * sigmoid(z[ti * v_dim + hv * d + dv]);
                }
            }
        }
        let y_cpu = mm(&gated, &w_out, hidden, v_dim);
        let dy = max_abs_diff(&y_gpu, &y_cpu);
        let ds = max_abs_diff(&s_gpu, &s_cpu);
        let dc = max_abs_diff(&cs_gpu, &cs_cpu);
        assert!(dy <= 2e-4 && ds <= 2e-4 && dc <= 2e-4, "GDN diff y={dy} s={ds} c={dc}");
    }

    #[test]
    fn gpu_ple_layer1_9step_dilated_conv() {
        let _g = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        init_cuda_device(0).unwrap();
        let stream = CudaStream::new().unwrap();
        let mut seed = 303u64;
        let (t, hc, d, dilation) = (12usize, 4usize, 32usize, 3usize);
        let hc_dim = hc * d;
        let hist = 3 * dilation;
        let eps = 1e-6f32;

        let res_in: Vec<f32> = (0..t * hc_dim).map(|_| lcg(&mut seed)).collect();
        let ple_emb: Vec<f32> = (0..t * d).map(|_| lcg(&mut seed)).collect();
        let w_key: Vec<f32> = (0..hc_dim * d).map(|_| lcg(&mut seed)).collect();
        let w_val: Vec<f32> = (0..d * d).map(|_| lcg(&mut seed)).collect();
        let nk: Vec<f32> = (0..hc_dim).map(|_| 1.0 + lcg(&mut seed) * 0.2).collect();
        let nq: Vec<f32> = (0..hc_dim).map(|_| 1.0 + lcg(&mut seed) * 0.2).collect();
        let nc: Vec<f32> = (0..hc_dim).map(|_| 1.0 + lcg(&mut seed) * 0.2).collect();
        let cw: Vec<f32> = (0..hc_dim * 4).map(|_| lcg(&mut seed)).collect();
        let hist_init: Vec<f32> = (0..hc_dim * hist).map(|_| lcg(&mut seed) * 0.2).collect();

        let d_res = DeviceBuffer::from_slice(&res_in).unwrap();
        let d_emb = DeviceBuffer::from_slice(&ple_emb).unwrap();
        let d_wk = DeviceBuffer::from_slice(&w_key).unwrap();
        let d_wv = DeviceBuffer::from_slice(&w_val).unwrap();
        let d_nk = DeviceBuffer::from_slice(&nk).unwrap();
        let d_nq = DeviceBuffer::from_slice(&nq).unwrap();
        let d_nc = DeviceBuffer::from_slice(&nc).unwrap();
        let d_cw = DeviceBuffer::from_slice(&cw).unwrap();
        let d_hist = DeviceBuffer::from_slice(&hist_init).unwrap();
        let d_out = DeviceBuffer::<f32>::alloc(t * hc_dim).unwrap();
        let d_gate = DeviceBuffer::<f32>::alloc(t * hc).unwrap();

        check_rt(
            unsafe {
                qwen4_ple_layer1_f32(
                    d_res.as_ptr(),
                    d_emb.as_ptr(),
                    d_wk.as_ptr(),
                    d_wv.as_ptr(),
                    d_nk.as_ptr(),
                    d_nq.as_ptr(),
                    d_nc.as_ptr(),
                    d_cw.as_ptr(),
                    d_hist.as_ptr() as *mut f32,
                    d_out.as_ptr() as *mut f32,
                    d_gate.as_ptr() as *mut f32,
                    t as i32,
                    hc as i32,
                    d as i32,
                    dilation as i32,
                    eps,
                    stream.raw(),
                )
            },
            "ple_layer1",
        )
        .unwrap();
        let out_gpu = d_out.to_vec().unwrap();
        let gate_gpu = d_gate.to_vec().unwrap();
        let hist_gpu = d_hist.to_vec().unwrap();

        // CPU ref
        let mut gated = vec![0.0f32; t * hc_dim];
        let mut normed = vec![0.0f32; t * hc_dim];
        let mut gate_cpu = vec![0.0f32; t * hc];
        for ti in 0..t {
            let emb = &ple_emb[ti * d..(ti + 1) * d];
            let mut val = vec![0.0f32; d];
            for i in 0..d {
                val[i] = (0..d).map(|j| w_val[i * d + j] * emb[j]).sum();
            }
            for c in 0..hc {
                let mut kc = vec![0.0f32; d];
                for i in 0..d {
                    kc[i] = (0..d).map(|j| w_key[(c * d + i) * d + j] * emb[j]).sum();
                }
                let qc = &res_in[ti * hc_dim + c * d..ti * hc_dim + (c + 1) * d];
                let kn = rms_norm_cpu(&kc, &nk[c * d..(c + 1) * d], eps);
                let qn = rms_norm_cpu(qc, &nq[c * d..(c + 1) * d], eps);
                let s: f32 = kn.iter().zip(&qn).map(|(a, b)| a * b).sum::<f32>() / (d as f32).sqrt();
                let mag = s.abs().max(1e-6).sqrt();
                let signed_mag = if s > 0.0 { mag } else if s < 0.0 { -mag } else { 0.0 };
                let g = sigmoid(signed_mag);
                gate_cpu[ti * hc + c] = g;
                let gc: Vec<f32> = val.iter().map(|v| v * g).collect();
                let nc_out = rms_norm_cpu(&gc, &nc[c * d..(c + 1) * d], eps);
                gated[ti * hc_dim + c * d..ti * hc_dim + (c + 1) * d].copy_from_slice(&gc);
                normed[ti * hc_dim + c * d..ti * hc_dim + (c + 1) * d].copy_from_slice(&nc_out);
            }
        }
        let mut out_cpu = vec![0.0f32; t * hc_dim];
        let mut hist_cpu = hist_init.clone();
        for ch in 0..hc_dim {
            let get_p = |p: usize| -> f32 {
                if p < hist {
                    hist_init[ch * hist + p]
                } else {
                    normed[(p - hist) * hc_dim + ch]
                }
            };
            for ti in 0..t {
                let cv = get_p(ti) * cw[ch * 4]
                    + get_p(ti + dilation) * cw[ch * 4 + 1]
                    + get_p(ti + 2 * dilation) * cw[ch * 4 + 2]
                    + get_p(ti + 3 * dilation) * cw[ch * 4 + 3];
                let off = ti * hc_dim + ch;
                out_cpu[off] = res_in[off] + gated[off] + silu(cv);
            }
            for h in 0..hist {
                hist_cpu[ch * hist + h] = get_p(t + h);
            }
        }
        assert!(max_abs_diff(&gate_gpu, &gate_cpu) <= 1e-4);
        assert!(max_abs_diff(&out_gpu, &out_cpu) <= 2e-4);
        assert!(max_abs_diff(&hist_gpu, &hist_cpu) <= 2e-4);
    }

    #[test]
    fn gpu_huff_q4_and_q5magsign_match_dequant_ref_and_lora_rank37() {
        let _g = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        init_cuda_device(0).unwrap();
        let stream = CudaStream::new().unwrap();
        let tools_dir = match std::env::var("WIFE_BRAIN_TOOLS_DIR")
            .ok()
            .filter(|s| !s.is_empty() && std::path::Path::new(s).is_dir())
        {
            Some(d) => d,
            None => return,
        };
        let Some(py) = crate::w4m::find_python_with_imports(&["numpy"]) else {
            return;
        };
        let script = r#"
import os, sys, json, numpy as np
sys.path.insert(0, os.environ['WIFE_BRAIN_TOOLS_DIR'])
from qwen4_engine import w4m_format as wf
rng = np.random.default_rng(123)
hidden, inter = 128, 128
gu = rng.normal(0, 0.25, (2*inter, hidden)).astype(np.float32)
dn = rng.normal(0, 0.25, (hidden, inter)).astype(np.float32)

h4_gu_q, h4_gu_s = wf._compute_group_scales(gu, 7)
h4_dn_q, h4_dn_s = wf._compute_group_scales(dn, 7)
h4_gu = wf.encode_huff_q4_from_quantized(h4_gu_q, h4_gu_s)
h4_dn = wf.encode_huff_q4_from_quantized(h4_dn_q, h4_dn_s, codebook=h4_gu.codebook)
h4_slab, _ = wf.pack_expert_slab(h4_gu, h4_dn, codebook_id=0)

h5_gu_q, h5_gu_s = wf._compute_group_scales(gu, 15)
h5_dn_q, h5_dn_s = wf._compute_group_scales(dn, 15)
h5_gu = wf.encode_huff_q5_magsign_from_quantized(h5_gu_q, h5_gu_s)
h5_dn = wf.encode_huff_q5_magsign_from_quantized(h5_dn_q, h5_dn_s, codebook=h5_gu.codebook)
h5_slab, _ = wf.pack_expert_slab(h5_gu, h5_dn, codebook_id=1)

print(json.dumps({
    "h4_slab": h4_slab.hex(),
    "h5_slab": h5_slab.hex(),
    "luts": (h4_gu.codebook.lut + h5_gu.codebook.lut).hex(),
}))
"#;
        let out = std::process::Command::new(py)
            .env("WIFE_BRAIN_TOOLS_DIR", &tools_dir)
            .arg("-c")
            .arg(script)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        let unhex = |s: &str| -> Vec<u8> {
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
                .collect()
        };
        let (hidden, inter) = (128usize, 128usize);
        let h4_slab = unhex(v["h4_slab"].as_str().unwrap());
        let h5_slab = unhex(v["h5_slab"].as_str().unwrap());
        let luts = unhex(v["luts"].as_str().unwrap());

        // 0-bit GPU Huff decode check against Rust exact unpack
        let (h4_hdr, h4_gu_ref, h4_gu_sc, h4_dn_ref, h4_dn_sc) =
            unpack_expert_slab_exact(&h4_slab, &luts, hidden, inter).unwrap();
        let (h5_hdr, h5_gu_ref, h5_gu_sc, h5_dn_ref, h5_dn_sc) =
            unpack_expert_slab_exact(&h5_slab, &luts, hidden, inter).unwrap();

        let d_h4 = DeviceBuffer::from_slice(&h4_slab).unwrap();
        let d_h5 = DeviceBuffer::from_slice(&h5_slab).unwrap();
        let d_luts = DeviceBuffer::from_slice(&luts).unwrap();
        let d_i8 = DeviceBuffer::<i8>::alloc(2 * inter * hidden).unwrap();

        check_rt(
            unsafe {
                qwen4_huff_decode_matrix_i8(
                    d_h4.as_ptr().add(h4_hdr.gate_up_huff_off as usize),
                    std::ptr::null(),
                    d_luts.as_ptr(),
                    d_h4.as_ptr().add(h4_hdr.gate_up_tile_offs_off as usize) as *const u32,
                    std::ptr::null(),
                    d_i8.as_ptr() as *mut i8,
                    (2 * inter) as i32,
                    hidden as i32,
                    WeightCodec::HuffQ4 as i32,
                    stream.raw(),
                )
            },
            "huff_q4_decode_i8",
        )
        .unwrap();
        stream.sync().unwrap();
        assert_eq!(d_i8.to_vec().unwrap(), h4_gu_ref, "GPU HuffQ4 != exact int8");

        check_rt(
            unsafe {
                qwen4_huff_decode_matrix_i8(
                    d_h5.as_ptr().add(h5_hdr.gate_up_huff_off as usize),
                    d_h5.as_ptr().add(h5_hdr.gate_up_sign_off as usize),
                    d_luts.as_ptr().add(HUFF_LUT_SIZE),
                    d_h5.as_ptr().add(h5_hdr.gate_up_tile_offs_off as usize) as *const u32,
                    (d_h5.as_ptr().add(h5_hdr.gate_up_tile_offs_off as usize) as *const u32)
                        .add(2 * inter),
                    d_i8.as_ptr() as *mut i8,
                    (2 * inter) as i32,
                    hidden as i32,
                    WeightCodec::HuffQ5MagSign as i32,
                    stream.raw(),
                )
            },
            "huff_q5_decode_i8",
        )
        .unwrap();
        stream.sync().unwrap();
        assert_eq!(d_i8.to_vec().unwrap(), h5_gu_ref, "GPU HuffQ5MagSign != exact int8");

        // Compare fused HuffQ4+HuffQ5MagSign MoE output against exact dequantized FP32 reference.
        let mut seed = 404u64;
        let x: Vec<f32> = (0..hidden).map(|_| lcg(&mut seed)).collect();
        let top_e = vec![0i32, 1i32];
        let top_w = vec![0.6f32, 0.4f32];
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_te = DeviceBuffer::from_slice(&top_e).unwrap();
        let d_tw = DeviceBuffer::from_slice(&top_w).unwrap();
        let d_h_ptrs = DeviceBuffer::from_slice(&[d_h4.as_ptr() as u64, d_h5.as_ptr() as u64]).unwrap();
        let d_yh = DeviceBuffer::<f32>::alloc(hidden).unwrap();

        let eval_expert_ref = |gu_q: &[i8], gu_sc: &[u16], dn_q: &[i8], dn_sc: &[u16]| -> Vec<f32> {
            let gu_f = crate::codec::dequantize_with_group_scales(gu_q, gu_sc, 2 * inter, hidden).unwrap();
            let dn_f = crate::codec::dequantize_with_group_scales(dn_q, dn_sc, hidden, inter).unwrap();
            let mut h_act = vec![0.0f32; inter];
            for i in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for c in 0..hidden {
                    g += gu_f[i * hidden + c] * x[c];
                    u += gu_f[(inter + i) * hidden + c] * x[c];
                }
                h_act[i] = silu(g) * u;
            }
            let mut y = vec![0.0f32; hidden];
            for d in 0..hidden {
                let mut acc = 0.0f32;
                for c in 0..inter {
                    acc += dn_f[d * inter + c] * h_act[c];
                }
                y[d] = acc;
            }
            y
        };
        let y_e0 = eval_expert_ref(&h4_gu_ref, &h4_gu_sc, &h4_dn_ref, &h4_dn_sc);
        let y_e1 = eval_expert_ref(&h5_gu_ref, &h5_gu_sc, &h5_dn_ref, &h5_dn_sc);
        let y_ref: Vec<f32> = (0..hidden)
            .map(|d| top_w[0] * y_e0[d] + top_w[1] * y_e1[d])
            .collect();

        let d_h_act = DeviceBuffer::<f32>::alloc(2 * 2 * inter).unwrap();
        let d_y_tmp = DeviceBuffer::<f32>::alloc(2 * hidden).unwrap();
        let moe_ws = Qwen4MoeWorkspace {
            h_act: d_h_act.as_ptr().cast_mut(),
            y_tmp: d_y_tmp.as_ptr().cast_mut(),
            sh_gate: std::ptr::null_mut(),
            sh_up: std::ptr::null_mut(),
            sh_scale: std::ptr::null_mut(),
            staging_base: std::ptr::null_mut(),
            staging_stride: 0,
            all_slab_sizes: std::ptr::null(),
            effective_ptrs: std::ptr::null_mut(),
            host_base: 0,
            host_end: 0,
            num_experts: 2,
            x_q8: std::ptr::null_mut(),
            h_q8: std::ptr::null_mut(),
            unpack_scratch: std::ptr::null_mut(),
            unpack_stride: 0,
            router_logits: std::ptr::null_mut(),
        };
        check_rt(
            unsafe {
                qwen4_any_codec_moe_fused_ws(
                    d_x.as_ptr(),
                    d_te.as_ptr(),
                    d_tw.as_ptr(),
                    d_h_ptrs.as_ptr() as *const *const u8,
                    d_luts.as_ptr(),
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    d_yh.as_ptr() as *mut f32,
                    moe_ws,
                    0,
                    1,
                    hidden as i32,
                    inter as i32,
                    2,
                    stream.raw(),
                )
            },
            "huff_moe",
        )
        .unwrap();
        stream.sync().unwrap();
        let diff_ref = max_abs_diff(&y_ref, &d_yh.to_vec().unwrap());
        assert!(diff_ref <= 1e-4, "Huff MoE vs dequantized FP32 reference drift: {diff_ref}");

        // Unified ActiveLoraSlots[4] including rank=37 (LPFchan lm_head)
        let (r0, r1, out_d) = (37usize, 8usize, 64usize);
        let a0: Vec<u16> = (0..r0 * hidden).map(|_| f32_to_f16(lcg(&mut seed))).collect();
        let b0: Vec<u16> = (0..out_d * r0).map(|_| f32_to_f16(lcg(&mut seed))).collect();
        let a1: Vec<u16> = (0..r1 * hidden).map(|_| f32_to_f16(lcg(&mut seed))).collect();
        let b1: Vec<u16> = (0..out_d * r1).map(|_| f32_to_f16(lcg(&mut seed))).collect();
        let d_a0 = DeviceBuffer::from_slice(&a0).unwrap();
        let d_b0 = DeviceBuffer::from_slice(&b0).unwrap();
        let d_a1 = DeviceBuffer::from_slice(&a1).unwrap();
        let d_b1 = DeviceBuffer::from_slice(&b1).unwrap();
        let y_init: Vec<f32> = (0..out_d).map(|_| lcg(&mut seed)).collect();
        let d_yl = DeviceBuffer::from_slice(&y_init).unwrap();
        let slots = [
            Qwen4LoraSlot { a: d_a0.as_ptr(), b: d_b0.as_ptr(), rank: r0 as i32, scale: 0.75 },
            Qwen4LoraSlot { a: d_a1.as_ptr(), b: d_b1.as_ptr(), rank: r1 as i32, scale: 0.5 },
            Qwen4LoraSlot::default(),
            Qwen4LoraSlot::default(),
        ];
        check_rt(
            unsafe {
                qwen4_lora_multi_add_f16(
                    d_x.as_ptr(),
                    d_yl.as_ptr() as *mut f32,
                    slots.as_ptr(),
                    2,
                    1,
                    hidden as i32,
                    out_d as i32,
                    stream.raw(),
                )
            },
            "lora_multi_add",
        )
        .unwrap();
        stream.sync().unwrap();
        let y_lora_gpu = d_yl.to_vec().unwrap();
        let mut y_lora_cpu = y_init;
        for (a, b, r, sc) in [(&a0, &b0, r0, 0.75f32), (&a1, &b1, r1, 0.5f32)] {
            let mut mid = vec![0.0f32; r];
            for ri in 0..r {
                for k in 0..hidden {
                    mid[ri] += crate::codec::f16_to_f32(a[ri * hidden + k]) * x[k];
                }
            }
            for o in 0..out_d {
                let mut acc = 0.0f32;
                for ri in 0..r {
                    acc += crate::codec::f16_to_f32(b[o * r + ri]) * mid[ri];
                }
                y_lora_cpu[o] += sc * acc;
            }
        }
        assert!(max_abs_diff(&y_lora_gpu, &y_lora_cpu) <= 1e-4);
    }

    #[test]
    fn gpu_qsa_relu_tail_and_vit_d72_alignment() {
        let _g = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        init_cuda_device(0).unwrap();
        let stream = CudaStream::new().unwrap();
        let mut seed = 505u64;

        // 1. QSA sparse attention (L=15 -> 3 full 4-token blocks + tail L%4=3!)
        let (t, hidden, nh, nkvh, hd, idx_h, idx_d) = (15usize, 32usize, 4usize, 2usize, 64usize, 2usize, 64usize);
        let x: Vec<f32> = (0..t * hidden).map(|_| lcg(&mut seed)).collect();
        let pos_3d: Vec<i32> = (0..3 * t).map(|i| (i % t) as i32).collect();
        let w_q: Vec<f32> = (0..nh * 2 * hd * hidden).map(|_| lcg(&mut seed)).collect();
        let w_k: Vec<f32> = (0..nkvh * hd * hidden).map(|_| lcg(&mut seed)).collect();
        let w_v: Vec<f32> = (0..nkvh * hd * hidden).map(|_| lcg(&mut seed)).collect();
        let w_o: Vec<f32> = (0..hidden * nh * hd).map(|_| lcg(&mut seed)).collect();
        let qn: Vec<f32> = (0..hd).map(|_| 1.0 + lcg(&mut seed) * 0.1).collect();
        let kn: Vec<f32> = (0..hd).map(|_| 1.0 + lcg(&mut seed) * 0.1).collect();
        let idx_proj: Vec<f32> = (0..(idx_h * idx_d + idx_d) * hidden).map(|_| lcg(&mut seed)).collect();
        let iqn: Vec<f32> = (0..idx_d).map(|_| 1.0 + lcg(&mut seed) * 0.1).collect();
        let ikn: Vec<f32> = (0..idx_d).map(|_| 1.0 + lcg(&mut seed) * 0.1).collect();

        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_p = DeviceBuffer::from_slice(&pos_3d).unwrap();
        let d_wq = DeviceBuffer::from_slice(&w_q).unwrap();
        let d_wk = DeviceBuffer::from_slice(&w_k).unwrap();
        let d_wv = DeviceBuffer::from_slice(&w_v).unwrap();
        let d_wo = DeviceBuffer::from_slice(&w_o).unwrap();
        let d_qn = DeviceBuffer::from_slice(&qn).unwrap();
        let d_kn = DeviceBuffer::from_slice(&kn).unwrap();
        let d_ip = DeviceBuffer::from_slice(&idx_proj).unwrap();
        let d_iqn = DeviceBuffer::from_slice(&iqn).unwrap();
        let d_ikn = DeviceBuffer::from_slice(&ikn).unwrap();
        let d_y = DeviceBuffer::<f32>::alloc(t * hidden).unwrap();
        let d_pk = DeviceBuffer::<f32>::alloc((t / 4) * idx_d).unwrap();
        let d_sc = DeviceBuffer::<f32>::alloc(t / 4).unwrap();

        check_rt(
            unsafe {
                qwen4_qsa_attention_f32(
                    d_x.as_ptr(),
                    d_p.as_ptr(),
                    d_wq.as_ptr(),
                    d_wk.as_ptr(),
                    d_wv.as_ptr(),
                    d_wo.as_ptr(),
                    d_qn.as_ptr(),
                    d_kn.as_ptr(),
                    d_ip.as_ptr(),
                    d_iqn.as_ptr(),
                    d_ikn.as_ptr(),
                    d_y.as_ptr() as *mut f32,
                    d_pk.as_ptr() as *mut f32,
                    d_sc.as_ptr() as *mut f32,
                    t as i32,
                    hidden as i32,
                    nh as i32,
                    nkvh as i32,
                    hd as i32,
                    idx_h as i32,
                    idx_d as i32,
                    4,
                    8, // budget=8 -> top 2 blocks out of 3 + tail L%4=3
                    64,
                    1e7,
                    11,
                    10,
                    1e-6,
                    stream.raw(),
                )
            },
            "qsa_attention",
        )
        .unwrap();
        let y_gpu = d_y.to_vec().unwrap();
        let pk_gpu = d_pk.to_vec().unwrap();
        let sc_gpu = d_sc.to_vec().unwrap();
        assert!(y_gpu.iter().all(|v| v.is_finite()));
        assert!(sc_gpu.iter().all(|&v| v >= 0.0 && v.is_finite())); // ReLU non-negative!

        // Exact CPU FP32 QSA reference check (interleaved [Q|gate], M-RoPE, 4-tok pooled_k, ReLU, Top-2 + L%4=3 tail)
        let mrope_cpu = |vec: &mut [f32], rotary_dim: usize, theta: f32, pt: i32, ph: i32, pw: i32| {
            let half = rotary_dim / 2;
            for p in 0..half {
                let inv_freq = theta.powf(-((2 * p) as f32) / (rotary_dim as f32));
                let pos = if (p % 3) == 1 && (p / 3) < 11 {
                    ph
                } else if (p % 3) == 2 && (p / 3) < 10 {
                    pw
                } else {
                    pt
                };
                let ang = pos as f32 * inv_freq;
                let (c, s) = (ang.cos(), ang.sin());
                let (x1, x2) = (vec[p], vec[p + half]);
                vec[p] = x1 * c - x2 * s;
                vec[p + half] = x2 * c + x1 * s;
            }
        };
        let mut q_cpu = vec![0.0f32; t * nh * hd];
        let mut g_cpu = vec![0.0f32; t * nh * hd];
        let mut k_cpu = vec![0.0f32; t * nkvh * hd];
        let mut v_cpu = vec![0.0f32; t * nkvh * hd];
        for ti in 0..t {
            let xt = &x[ti * hidden..(ti + 1) * hidden];
            let (pt, ph, pw) = (pos_3d[ti], pos_3d[t + ti], pos_3d[2 * t + ti]);
            for h in 0..nh {
                let mut qv = vec![0.0f32; hd];
                for i in 0..hd {
                    let qr = (h * 2 * hd + i) * hidden;
                    let gr = (h * 2 * hd + hd + i) * hidden;
                    qv[i] = (0..hidden).map(|k| w_q[qr + k] * xt[k]).sum();
                    g_cpu[(ti * nh + h) * hd + i] = (0..hidden).map(|k| w_q[gr + k] * xt[k]).sum();
                }
                let mut qnorm = rms_norm_cpu(&qv, &qn, 1e-6);
                mrope_cpu(&mut qnorm, 64, 1e7, pt, ph, pw);
                q_cpu[(ti * nh + h) * hd..(ti * nh + h + 1) * hd].copy_from_slice(&qnorm);
            }
            for kv in 0..nkvh {
                let mut kvv = vec![0.0f32; hd];
                for i in 0..hd {
                    let kr = (kv * hd + i) * hidden;
                    kvv[i] = (0..hidden).map(|k| w_k[kr + k] * xt[k]).sum();
                    v_cpu[(ti * nkvh + kv) * hd + i] = (0..hidden).map(|k| w_v[kr + k] * xt[k]).sum();
                }
                let mut knorm = rms_norm_cpu(&kvv, &kn, 1e-6);
                mrope_cpu(&mut knorm, 64, 1e7, pt, ph, pw);
                k_cpu[(ti * nkvh + kv) * hd..(ti * nkvh + kv + 1) * hd].copy_from_slice(&knorm);
            }
        }
        let mut iq_cpu = vec![0.0f32; t * idx_h * idx_d];
        let mut ik_raw_cpu = vec![0.0f32; t * idx_d];
        for ti in 0..t {
            let xt = &x[ti * hidden..(ti + 1) * hidden];
            let (pt, ph, pw) = (pos_3d[ti], pos_3d[t + ti], pos_3d[2 * t + ti]);
            for h in 0..idx_h {
                let mut v = vec![0.0f32; idx_d];
                for i in 0..idx_d {
                    let r = (h * idx_d + i) * hidden;
                    v[i] = (0..hidden).map(|k| idx_proj[r + k] * xt[k]).sum();
                }
                let mut vn = rms_norm_cpu(&v, &iqn, 1e-6);
                mrope_cpu(&mut vn, 64, 1e7, pt, ph, pw);
                iq_cpu[(ti * idx_h + h) * idx_d..(ti * idx_h + h + 1) * idx_d].copy_from_slice(&vn);
            }
            for i in 0..idx_d {
                let r = (idx_h * idx_d + i) * hidden;
                ik_raw_cpu[ti * idx_d + i] = (0..hidden).map(|k| idx_proj[r + k] * xt[k]).sum();
            }
        }
        let n_pool = t / 4;
        let mut pk_cpu = vec![0.0f32; n_pool * idx_d];
        for b in 0..n_pool {
            let ft = b * 4;
            let mut mean = vec![0.0f32; idx_d];
            for r in 0..4 {
                for i in 0..idx_d {
                    mean[i] += 0.25 * ik_raw_cpu[(ft + r) * idx_d + i];
                }
            }
            let mut mn = rms_norm_cpu(&mean, &ikn, 1e-6);
            mrope_cpu(&mut mn, 64, 1e7, pos_3d[ft], pos_3d[t + ft], pos_3d[2 * t + ft]);
            pk_cpu[b * idx_d..(b + 1) * idx_d].copy_from_slice(&mn);
        }
        assert!(max_abs_diff(&pk_gpu, &pk_cpu) <= 1e-4, "QSA pooled_k mismatch");

        let idx_scale = 1.0 / (idx_d as f32).sqrt();
        let attn_scale = 1.0 / (hd as f32).sqrt();
        let mut ctx_cpu = vec![0.0f32; t * nh * hd];
        let mut sc_last_cpu = vec![0.0f32; n_pool];
        for ti in 0..t {
            let full_b = (ti + 1) / 4;
            let mut sc = vec![0.0f32; full_b];
            for b in 0..full_b {
                let mut s_sum = 0.0f32;
                for h in 0..idx_h {
                    let dot: f32 = (0..idx_d)
                        .map(|d| iq_cpu[(ti * idx_h + h) * idx_d + d] * pk_cpu[b * idx_d + d])
                        .sum();
                    if dot > 0.0 {
                        s_sum += dot;
                    }
                }
                sc[b] = s_sum * idx_scale;
            }
            if ti == t - 1 {
                sc_last_cpu.copy_from_slice(&sc);
            }
            let mut order: Vec<usize> = (0..full_b).collect();
            order.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then_with(|| a.cmp(&b)));
            order.truncate(2);
            let mut toks = Vec::new();
            for b in order {
                for r in 0..4 {
                    toks.push(b * 4 + r);
                }
            }
            for s_tok in (full_b * 4)..=ti {
                toks.push(s_tok);
            }
            for h in 0..nh {
                let kvh = h / (nh / nkvh);
                let mut ascores = Vec::with_capacity(toks.len());
                let mut max_s = f32::NEG_INFINITY;
                for &st in &toks {
                    let dot: f32 = (0..hd)
                        .map(|d| q_cpu[(ti * nh + h) * hd + d] * k_cpu[(st * nkvh + kvh) * hd + d])
                        .sum();
                    let val = dot * attn_scale;
                    ascores.push(val);
                    if val > max_s {
                        max_s = val;
                    }
                }
                let mut sum_e = 0.0f32;
                for a in &mut ascores {
                    *a = (*a - max_s).exp();
                    sum_e += *a;
                }
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for (idx, &st) in toks.iter().enumerate() {
                        acc += (ascores[idx] / sum_e) * v_cpu[(st * nkvh + kvh) * hd + d];
                    }
                    ctx_cpu[(ti * nh + h) * hd + d] = acc * sigmoid(g_cpu[(ti * nh + h) * hd + d]);
                }
            }
        }
        let mut y_cpu = vec![0.0f32; t * hidden];
        for ti in 0..t {
            for o in 0..hidden {
                y_cpu[ti * hidden + o] = (0..nh * hd)
                    .map(|k| ctx_cpu[ti * nh * hd + k] * w_o[o * nh * hd + k])
                    .sum();
            }
        }
        let dq_sc = max_abs_diff(&sc_gpu, &sc_last_cpu);
        let dq_y = max_abs_diff(&y_gpu, &y_cpu);
        assert!(dq_sc <= 1e-4 && dq_y <= 2e-4, "QSA diff sc={dq_sc}, y={dq_y}");

        // 2. ViT d_head = 72 exact alignment (CPU vs GPU)
        let vit_cfg = Qwen4VitConfig {
            depth: 2,
            patch_size: 8,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            hidden_size: 144, // 2 heads * head_dim=72!
            num_heads: 2,
            intermediate_size: 128,
            num_pos_embed_side: 4,
            out_hidden_size: 64,
            rope_theta: 10_000.0,
            norm_eps: 1e-6,
        };
        let patch_dim = 3 * vit_cfg.temporal_patch_size * vit_cfg.patch_size * vit_cfg.patch_size;
        let mk = |n: usize, s: &mut u64| -> Vec<f32> { (0..n).map(|_| lcg(s) * 0.2).collect() };
        let ones = |n: usize| vec![1.0f32; n];
        let zeros = |n: usize| vec![0.0f32; n];
        let vit_w = Qwen4VitWeightsF32 {
            patch_embed_w: mk(vit_cfg.hidden_size * patch_dim, &mut seed),
            patch_embed_b: mk(vit_cfg.hidden_size, &mut seed),
            pos_embed_w: mk(16 * vit_cfg.hidden_size, &mut seed),
            blocks: (0..vit_cfg.depth)
                .map(|_| VitBlockWeightsF32 {
                    norm1_w: ones(vit_cfg.hidden_size),
                    norm1_b: zeros(vit_cfg.hidden_size),
                    qkv_w: mk(3 * vit_cfg.hidden_size * vit_cfg.hidden_size, &mut seed),
                    qkv_b: mk(3 * vit_cfg.hidden_size, &mut seed),
                    proj_w: mk(vit_cfg.hidden_size * vit_cfg.hidden_size, &mut seed),
                    proj_b: mk(vit_cfg.hidden_size, &mut seed),
                    norm2_w: ones(vit_cfg.hidden_size),
                    norm2_b: zeros(vit_cfg.hidden_size),
                    fc1_w: mk(vit_cfg.intermediate_size * vit_cfg.hidden_size, &mut seed),
                    fc1_b: mk(vit_cfg.intermediate_size, &mut seed),
                    fc2_w: mk(vit_cfg.hidden_size * vit_cfg.intermediate_size, &mut seed),
                    fc2_b: mk(vit_cfg.hidden_size, &mut seed),
                })
                .collect(),
            merger_norm_w: ones(vit_cfg.hidden_size),
            merger_norm_b: zeros(vit_cfg.hidden_size),
            merger_fc1_w: mk((vit_cfg.hidden_size * 4) * (vit_cfg.hidden_size * 4), &mut seed),
            merger_fc1_b: mk(vit_cfg.hidden_size * 4, &mut seed),
            merger_fc2_w: mk(vit_cfg.out_hidden_size * (vit_cfg.hidden_size * 4), &mut seed),
            merger_fc2_b: mk(vit_cfg.out_hidden_size, &mut seed),
            cfg: vit_cfg,
        };
        let rgb: Vec<u8> = (0..(32 * 32 * 3)).map(|i| ((i * 37) % 256) as u8).collect();
        let frame = RgbFrameView::new(32, 32, &rgb).unwrap();
        let cpu_span = vit_forward_cpu_ref(&vit_w, frame).unwrap();
        let gpu_span = vit_forward_gpu(&vit_w, frame).unwrap();
        assert_eq!(gpu_span.num_tokens(), 4);
        let d_vit = max_abs_diff(&gpu_span.read_embeddings().unwrap(), &cpu_span.read_embeddings().unwrap());
        assert!(d_vit <= 2e-4, "ViT d_head=72 diff={d_vit}");
        let odd=RgbFrameView::new(17,7,&rgb[..17*7*3]).unwrap();
        let odd_ref=vit_forward_cpu_ref(&vit_w,odd).unwrap();
        let odd_gpu=vit_forward_gpu(&vit_w,odd).unwrap();
        assert_eq!(odd_gpu.num_tokens(),2);
        assert!(max_abs_diff(&odd_ref.read_embeddings().unwrap(),&odd_gpu.read_embeddings().unwrap())<2e-4);
        let mut invalid=vit_w.clone();
        invalid.blocks[0].qkv_w.pop();
        assert!(vit_forward_gpu(&invalid,frame).is_err());

        // End-to-end LivingBrain integration check (branch, rollback, subtitle non-preemptible)
        let plan = ActiveUnionPlan::build(&[TaskMaskTable::full_identity("ja", "speech_ja")], None).unwrap();
        let mut cfg = LivingBrainConfig::qwen4_35b_daily("ja");
        cfg.num_gdn_layers = 1;
        cfg.num_qsa_layers = 1;
        cfg.gdn_state_elems = 16;
        cfg.gdn_conv_elems = 12;
        cfg.ple_hist_elems = 9;
        let mut brain = LivingBrain::new(cfg, plan, EmotionStateLink::new(7.5));
        brain.append_context_segment(ContextLayer::L1Immutable, &[1, 2, 3, 4]);
        brain.pin_static_prefix_anchor();
        brain.speculative_prefill_asr(&[10, 11, 12]);
        assert_eq!(brain.stream.exact_token_count(), 7);
        let sub = brain.branch_aux_call(TaskId("subtitle".into()), &[20], true);
        assert!(sub.is_subtitle_non_preemptible());
        let act = brain.branch_aux_call(TaskId("act".into()), &[30], true);
        assert!(act.preemptible && !act.steer_enabled);
        brain.rollback_to_delivered_tokens(5).unwrap();
        assert_eq!(brain.stream.exact_token_count(), 5);
        brain.set_vram_mode(VramMode::Game);
        assert!(!brain.mtp_enabled());
    }

    #[test]
    fn gpu_router_masked_q6k_ple_gather_and_paged_decode_f16() {
        let _g = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        init_cuda_device(0).unwrap();
        let stream = CudaStream::new().unwrap();
        let mut seed = 707u64;

        // 1. Masked Top-K router
        let (hidden, num_experts, top_k) = (16usize, 16usize, 4usize);
        let x: Vec<f32> = (0..hidden).map(|_| lcg(&mut seed)).collect();
        let gate_w: Vec<f32> = (0..num_experts * hidden).map(|_| lcg(&mut seed)).collect();
        // Activate only even experts except 0 (so 2,4,6,8,10,12,14)
        let mask: [u64; 4] = [0x0000_0000_0000_5554u64, 0, 0, 0];
        let g2s: Vec<i16> = (0..num_experts).map(|e| (e * 3) as i16).collect();
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_gw = DeviceBuffer::from_slice(&gate_w).unwrap();
        let d_m = DeviceBuffer::from_slice(&mask).unwrap();
        let d_g2s = DeviceBuffer::from_slice(&g2s).unwrap();
        let d_ids = DeviceBuffer::<i32>::alloc(top_k).unwrap();
        let d_slots = DeviceBuffer::<i16>::alloc(top_k).unwrap();
        let d_w = DeviceBuffer::<f32>::alloc(top_k).unwrap();
        check_rt(
            unsafe {
                qwen4_router_masked_top8(
                    d_x.as_ptr(),
                    d_gw.as_ptr(),
                    d_m.as_ptr(),
                    d_g2s.as_ptr(),
                    d_ids.as_ptr() as *mut i32,
                    d_slots.as_ptr() as *mut i16,
                    d_w.as_ptr() as *mut f32,
                    1,
                    hidden as i32,
                    num_experts as i32,
                    top_k as i32,
                    stream.raw(),
                )
            },
            "router_masked",
        )
        .unwrap();
        stream.sync().unwrap();
        let ids_gpu = d_ids.to_vec().unwrap();
        let slots_gpu = d_slots.to_vec().unwrap();
        let w_gpu = d_w.to_vec().unwrap();
        let mut logits = Vec::new();
        for e in 0..num_experts {
            if ((mask[0] >> e) & 1) == 1 {
                let l: f32 = (0..hidden).map(|k| x[k] * gate_w[e * hidden + k]).sum();
                logits.push((e as i32, l));
            }
        }
        logits.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top_ref = &logits[..top_k];
        assert_eq!(ids_gpu, top_ref.iter().map(|x| x.0).collect::<Vec<_>>());
        assert_eq!(slots_gpu, top_ref.iter().map(|x| (x.0 * 3) as i16).collect::<Vec<_>>());
        assert!((w_gpu.iter().sum::<f32>() - 1.0).abs() <= 1e-5);

        // 2. Q6_K GEMV + PLE Q8_0 gather cross-verified with Python w4m_format.py
        if let (Some(tools_dir), Some(py)) = (
            std::env::var("WIFE_BRAIN_TOOLS_DIR")
                .ok()
                .filter(|s| !s.is_empty() && std::path::Path::new(s).is_dir()),
            crate::w4m::find_python_with_imports(&["numpy"]),
        ) {
            let script = r#"
import os, sys, json, numpy as np
sys.path.insert(0, os.environ['WIFE_BRAIN_TOOLS_DIR'])
from qwen4_engine import w4m_format as wf
rng = np.random.default_rng(99)
w = rng.normal(0, 0.3, (4, 256)).astype(np.float32)
x = rng.normal(0, 0.5, (256,)).astype(np.float32)
q6 = wf.quantize_q6_k(w)
w_dec = wf.dequantize_q6_k(q6, w.shape)
y_ref = (w_dec @ x).tolist()
ple = rng.normal(0, 0.4, (8, 64)).astype(np.float32)
ple_q8 = wf.quantize_q8_0(ple)
ple_dec = wf.dequantize_q8_0(ple_q8, ple.shape)
rows = [5, 1, 7]
print(json.dumps({
    "q6": q6.hex(),
    "x": x.tolist(),
    "y_ref": y_ref,
    "ple_q8": ple_q8.hex(),
    "ple_ref": ple_dec[rows].ravel().tolist(),
    "rows": rows,
}))
"#;
            let out = std::process::Command::new(py)
                .env("WIFE_BRAIN_TOOLS_DIR", &tools_dir)
                .arg("-c")
                .arg(script)
                .output()
                .unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
            let unhex = |s: &str| -> Vec<u8> {
                (0..s.len())
                    .step_by(2)
                    .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
                    .collect()
            };
            let q6_b = unhex(v["q6"].as_str().unwrap());
            let x_q6: Vec<f32> = serde_json::from_value(v["x"].clone()).unwrap();
            let y_ref: Vec<f32> = serde_json::from_value(v["y_ref"].clone()).unwrap();
            let d_q6 = DeviceBuffer::from_slice(&q6_b).unwrap();
            let d_xq6 = DeviceBuffer::from_slice(&x_q6).unwrap();
            let d_yq6 = DeviceBuffer::<f32>::alloc(4).unwrap();
            check_rt(
                unsafe {
                    qwen4_q6k_gemv_gemm(
                        d_q6.as_ptr(),
                        d_xq6.as_ptr(),
                        d_yq6.as_ptr() as *mut f32,
                        1,
                        4,
                        256,
                        stream.raw(),
                    )
                },
                "q6k_gemv",
            )
            .unwrap();
            stream.sync().unwrap();
            let got_q6 = d_yq6.to_vec().unwrap();
            let q6_diff = max_abs_diff(&got_q6, &y_ref);
            let q6_cos = {
                let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
                for (&a, &b) in got_q6.iter().zip(&y_ref) {
                    dot += a as f64 * b as f64; na += (a as f64).powi(2); nb += (b as f64).powi(2);
                }
                dot / (na * nb).sqrt().max(1e-12)
            };
            assert!(q6_cos >= 0.9999 && q6_diff <= 0.05, "q6k cos={q6_cos} diff={q6_diff}");

            let ple_b = unhex(v["ple_q8"].as_str().unwrap());
            let ple_ref: Vec<f32> = serde_json::from_value(v["ple_ref"].clone()).unwrap();
            let rows: Vec<u64> = serde_json::from_value(v["rows"].clone()).unwrap();
            let d_ple = DeviceBuffer::from_slice(&ple_b).unwrap();
            let d_rows = DeviceBuffer::from_slice(&rows).unwrap();
            let d_pout = DeviceBuffer::<f32>::alloc(rows.len() * 64).unwrap();
            check_rt(
                unsafe {
                    qwen4_ple_gather_q8_0_f32(
                        d_ple.as_ptr(),
                        d_rows.as_ptr(),
                        d_pout.as_ptr() as *mut f32,
                        1,
                        rows.len() as i32,
                        64,
                        stream.raw(),
                    )
                },
                "ple_gather_q8_0",
            )
            .unwrap();
            stream.sync().unwrap();
            assert!(max_abs_diff(&d_pout.to_vec().unwrap(), &ple_ref) <= 1e-6);
        }

        // 3. QSA FP16 paged KV decode (page_tokens=16, total_len=19, select block 0 + block 2 + tail 16..19)
        let (nh, nkvh, hd, page_toks) = (4usize, 2usize, 8usize, 16usize);
        let q_rot: Vec<f32> = (0..nh * hd).map(|_| lcg(&mut seed)).collect();
        let gate: Vec<f32> = (0..nh * hd).map(|_| lcg(&mut seed)).collect();
        let mut p0_k = vec![0u16; page_toks * nkvh * hd];
        let mut p0_v = vec![0u16; page_toks * nkvh * hd];
        let mut p1_k = vec![0u16; page_toks * nkvh * hd];
        let mut p1_v = vec![0u16; page_toks * nkvh * hd];
        for tok in 0..19 {
            for i in 0..(nkvh * hd) {
                let kf = f32_to_f16(lcg(&mut seed));
                let vf = f32_to_f16(lcg(&mut seed));
                if tok < 16 {
                    p0_k[tok * nkvh * hd + i] = kf;
                    p0_v[tok * nkvh * hd + i] = vf;
                } else {
                    p1_k[(tok - 16) * nkvh * hd + i] = kf;
                    p1_v[(tok - 16) * nkvh * hd + i] = vf;
                }
            }
        }
        let d_qr = DeviceBuffer::from_slice(&q_rot).unwrap();
        let d_gt = DeviceBuffer::from_slice(&gate).unwrap();
        let d_p0k = DeviceBuffer::from_slice(&p0_k).unwrap();
        let d_p0v = DeviceBuffer::from_slice(&p0_v).unwrap();
        let d_p1k = DeviceBuffer::from_slice(&p1_k).unwrap();
        let d_p1v = DeviceBuffer::from_slice(&p1_v).unwrap();
        let d_kp = DeviceBuffer::from_slice(&[d_p0k.as_ptr() as u64, d_p1k.as_ptr() as u64]).unwrap();
        let d_vp = DeviceBuffer::from_slice(&[d_p0v.as_ptr() as u64, d_p1v.as_ptr() as u64]).unwrap();
        let d_sel = DeviceBuffer::from_slice(&[0i32, 2i32]).unwrap();
        let d_ctx = DeviceBuffer::<f32>::alloc(nh * hd).unwrap();
        check_rt(
            unsafe {
                qwen4_qsa_paged_decode_f16(
                    d_qr.as_ptr(),
                    d_gt.as_ptr(),
                    d_kp.as_ptr() as *const *const u16,
                    d_vp.as_ptr() as *const *const u16,
                    d_sel.as_ptr(),
                    2,
                    16,
                    19,
                    page_toks as i32,
                    nh as i32,
                    nkvh as i32,
                    hd as i32,
                    d_ctx.as_ptr() as *mut f32,
                    stream.raw(),
                )
            },
            "qsa_paged_decode_f16",
        )
        .unwrap();
        stream.sync().unwrap();
        let ctx_gpu = d_ctx.to_vec().unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        let toks = [0usize, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18];
        let mut ctx_cpu = vec![0.0f32; nh * hd];
        for h in 0..nh {
            let kvh = h / (nh / nkvh);
            let mut sc = Vec::new();
            let mut ms = f32::NEG_INFINITY;
            for &tk in &toks {
                let (pk, slot) = if tk < 16 { (&p0_k, tk) } else { (&p1_k, tk - 16) };
                let dot: f32 = (0..hd)
                    .map(|d| {
                        q_rot[h * hd + d]
                            * crate::codec::f16_to_f32(pk[(slot * nkvh + kvh) * hd + d])
                    })
                    .sum();
                let s = dot * scale;
                sc.push(s);
                if s > ms {
                    ms = s;
                }
            }
            let ex: Vec<f32> = sc.iter().map(|s| (*s - ms).exp()).collect();
            let sum_e: f32 = ex.iter().sum();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for (idx, &tk) in toks.iter().enumerate() {
                    let (pv, slot) = if tk < 16 { (&p0_v, tk) } else { (&p1_v, tk - 16) };
                    acc += (ex[idx] / sum_e)
                        * crate::codec::f16_to_f32(pv[(slot * nkvh + kvh) * hd + d]);
                }
                ctx_cpu[h * hd + d] = acc * sigmoid(gate[h * hd + d]);
            }
        }
        assert!(max_abs_diff(&ctx_gpu, &ctx_cpu) <= 1e-5);
    }

    #[test]
    fn e2e_41l_w4m_graph_mtp_pending_replay_branch_fsm_emotion_vit() {
        let _g = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let tools_dir = match std::env::var("WIFE_BRAIN_TOOLS_DIR")
            .ok()
            .filter(|s| !s.is_empty() && std::path::Path::new(s).is_dir())
        {
            Some(d) => d,
            None => return,
        };
        let Some(py) =
            crate::w4m::find_python_with_imports(&["numpy", "torch", "safetensors", "blake3"])
        else {
            return;
        };
        let tmp_dir = std::env::temp_dir().join("wife_infer_p3_e2e_41l");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let w4m_path = tmp_dir.join("qwen4_41l_e2e.w4m");
        let ple_path = tmp_dir.join("qwen4_41l_e2e.w4ple");
        let cv_path = tmp_dir.join("emo16.w4cv");
        let lora_path = tmp_dir.join("lm_head_r37.w4lora");

        let script = format!(
            r#"
import os, sys, json, struct, numpy as np, torch
from pathlib import Path
from safetensors.torch import save_file
sys.path.insert(0, os.environ['WIFE_BRAIN_TOOLS_DIR'])
from qwen4_engine.pack_w4m import pack_w4m
from qwen4_engine import w4m_format as wf

root = Path(r"{}")
model_dir = root / "hf"
model_dir.mkdir(parents=True, exist_ok=True)
num_layers = 40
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
        "hc_lowrank": hc_lr,
        "linear_num_key_heads": nk,
        "linear_num_value_heads": nv,
        "linear_key_head_dim": gd,
        "num_attention_heads": nh,
        "num_key_value_heads": nkvh,
        "head_dim": hd,
        "indexer_n_heads": idx_h,
        "indexer_head_dim": idx_d,
        "indexer_compress_ratio": 4,
        "indexer_budget": 8,
        "rope_theta": 10000000.0,
        "rms_norm_eps": 1e-6,
        "layer_types": layer_types,
        "ple_layer_ids": [2],
        "ple_embed_dim": 512,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "split_ngram_parts": 2,
    }},
    "vision_start_token_id": 252,
    "vision_end_token_id": 253,
    "image_token_id": 254,
    "vision_config": {{
        "depth": 27,
        "patch_size": 8,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "hidden_size": 144,
        "num_heads": 2,
        "intermediate_size": 128,
        "num_position_embeddings": 16,
        "out_hidden_size": hidden,
    }},
}}
(model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

rng = np.random.default_rng(42)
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

# Layer-1 PLE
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

# blk.40 MTP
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

# Full 27-layer ViT
vh, vi = 144, 128
patch_dim = 3 * 2 * 8 * 8
ts["model.visual.patch_embed.proj.weight"] = tn((vh, patch_dim), 0.05)
ts["model.visual.patch_embed.proj.bias"] = t0((vh,))
ts["model.visual.pos_embed.weight"] = tn((16, vh), 0.02)
for b in range(27):
    vp = f"model.visual.blocks.{{b}}"
    ts[f"{{vp}}.norm1.weight"] = torch.ones((vh,))
    ts[f"{{vp}}.norm1.bias"] = t0((vh,))
    ts[f"{{vp}}.attn.qkv.weight"] = tn((3 * vh, vh), 0.04)
    ts[f"{{vp}}.attn.qkv.bias"] = t0((3 * vh,))
    ts[f"{{vp}}.attn.proj.weight"] = tn((vh, vh), 0.04)
    ts[f"{{vp}}.attn.proj.bias"] = t0((vh,))
    ts[f"{{vp}}.norm2.weight"] = torch.ones((vh,))
    ts[f"{{vp}}.norm2.bias"] = t0((vh,))
    ts[f"{{vp}}.mlp.linear_fc1.weight"] = tn((vi, vh), 0.04)
    ts[f"{{vp}}.mlp.linear_fc1.bias"] = t0((vi,))
    ts[f"{{vp}}.mlp.linear_fc2.weight"] = tn((vh, vi), 0.04)
    ts[f"{{vp}}.mlp.linear_fc2.bias"] = t0((vh,))
ts["model.visual.merger.norm.weight"] = torch.ones((vh,))
ts["model.visual.merger.norm.bias"] = t0((vh,))
ts["model.visual.merger.linear_fc1.weight"] = tn((vh * 4, vh * 4), 0.03)
ts["model.visual.merger.linear_fc1.bias"] = t0((vh * 4,))
ts["model.visual.merger.linear_fc2.weight"] = tn((hidden, vh * 4), 0.03)
ts["model.visual.merger.linear_fc2.bias"] = t0((hidden,))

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
with open(r"{}.blake3", "w", encoding="utf-8") as bf:
    bf.write(summary["header_blake3"])

# Write rank=37 .w4lora on lm_head.weight (LPFchan style!)
rank = 37
la = rng.normal(0, 0.1, (rank, hidden)).astype(np.float16).tobytes()
lb = rng.normal(0, 0.1, (vocab, rank)).astype(np.float16).tobytes()
idx_off = 128
data_off_l = wf.align_up(idx_off + wf.W4LORA_TARGET_DESC_SIZE, wf.SLAB_STRIDE_ALIGN)
td = wf.W4LoraTargetDesc("lm_head.weight", data_off_l, data_off_l + len(la), hidden, vocab, rank, int(wf.WeightCodec.FP16), 1.0)
lh = wf.W4LoraHeader(
    num_targets=1, max_rank=rank, default_alpha=float(rank), default_scale=1.0,
    base_model_blake3=bytes.fromhex(summary["header_blake3"]),
    index_offset=idx_off, data_offset=data_off_l,
    total_file_bytes=data_off_l + len(la) + len(lb),
)
with open(r"{}", "wb") as f:
    f.write(lh.pack())
    f.write(td.pack() + b"\x00" * (data_off_l - idx_off - wf.W4LORA_TARGET_DESC_SIZE))
    f.write(la + lb)
print("OK")
"#,
            tmp_dir.display(),
            w4m_path.display(),
            ple_path.display(),
            cv_path.display(),
            lora_path.display()
        );
        let out = std::process::Command::new(py)
            .env("WIFE_BRAIN_TOOLS_DIR", &tools_dir)
            .arg("-c")
            .arg(&script)
            .output()
            .unwrap();
        assert!(out.status.success(), "python pack_w4m failed: {}", String::from_utf8_lossy(&out.stderr));

        let digest_hex = std::fs::read_to_string(format!("{}.blake3", cv_path.display())).unwrap();
        let mut digest = [0u8; 32];
        for i in 0..32 {
            digest[i] = u8::from_str_radix(&digest_hex[i * 2..i * 2 + 2], 16).unwrap();
        }
        let mut cv_seed = 0x55AAu64;
        let cv_vecs: Vec<f32> = (0..17 * 16 * 128).map(|_| lcg(&mut cv_seed)).collect();
        let cv_names: Vec<String> = crate::qwen4_runner::W4CV_ORDER
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let cv_cfgs: std::collections::BTreeMap<String, crate::arch7_seka::GcadAxisConfig> =
            cv_names
                .iter()
                .map(|n| {
                    (
                        n.clone(),
                        crate::arch7_seka::default_axis_gcad_config(
                            n,
                            crate::arch7_seka::DEFAULT_GCAD_MAX_ANGLE_RAD,
                        ),
                    )
                })
                .collect();
        let cv_bytes = crate::arch7_seka::serialize_w4cv_v2_bytes(
            &crate::arch7_seka::W4CvV2Bundle {
                header: crate::arch7_seka::W4CvV2Header {
                    magic: crate::w4m::W4CV_MAGIC,
                    format_version: crate::arch7_seka::W4CV_V2_CONTAINER_VERSION,
                    arch_id: crate::w4m::ARCH_ID_QWEN4_35B_A3B,
                    flags: crate::arch7_seka::W4CV_FLAG_ANGULAR_ROTATION
                        | crate::arch7_seka::W4CV_FLAG_GCAD_CROPPING
                        | crate::arch7_seka::W4CV_FLAG_HAS_AXIS_META,
                    layer_start: 12,
                    layer_end_inclusive: 28,
                    num_layers: 17,
                    num_channels: 16,
                    hidden_size: 128,
                    dtype: crate::w4m::WeightCodec::Fp16 as u16,
                    _pad0: 0,
                    default_total_l1_cap: crate::w4m::DEFAULT_TOTAL_L1_CAP,
                    base_model_blake3: digest,
                    names_offset: 0,
                    names_bytes: 0,
                    data_offset: 0,
                    data_bytes: 0,
                    total_file_bytes: 0,
                    cvec_schema_version: crate::arch7_seka::W4CV_V2_SCHEMA_VERSION,
                    steering_mode: crate::arch7_seka::STEERING_MODE_ANGULAR_GCAD,
                    meta_bytes: 0,
                    max_angle_rad: crate::arch7_seka::DEFAULT_GCAD_MAX_ANGLE_RAD,
                },
                axis_names: cv_names,
                vectors: cv_vecs,
                axis_configs: cv_cfgs,
            },
        )
        .unwrap();
        std::fs::write(&cv_path, cv_bytes).unwrap();

        let mask_ja = TaskMaskTable::full_identity("ja", "speech_ja");
        let mask_act = TaskMaskTable::full_identity("ja", "act");
        let mask_sub = TaskMaskTable::full_identity("ja", "subtitle");
        let plan = ActiveUnionPlan::build(&[mask_ja, mask_act, mask_sub], None).unwrap();

        let mut runner = crate::qwen4_runner::Qwen4GpuRunner::load_from_w4m(
            &w4m_path,
            &plan,
            &crate::qwen4_runner::Qwen4LoadOptions {
                ple_companion_path: Some(&ple_path),
                cvec_path: Some(&cv_path),
                lora_paths: &[lora_path.as_path()],
                max_seq_len: 64,
                initial_game: false,
                with_vision: true,
            },
        )
        .unwrap();
        assert!(runner.forward_tokens_graphed(&[1],"unknown",false,&[0.;16],&[0.;4]).is_err());
        assert!(runner.forward_tokens_graphed(&[256],"act",false,&[0.;16],&[0.;4]).is_err());
        assert_eq!(runner.seq_pos,0);
        assert_eq!(runner.lora_active_ranks(), &[37]);
        assert_eq!(runner.cfg.num_layers, 40);
        assert!(runner.cfg.has_mtp);
        assert_eq!(runner.vit_weights.as_ref().unwrap().cfg.depth, 27);

        let vit_w = runner.vit_weights.clone().unwrap();
        let zero_cv = [0.0f32; 16];
        let mut active_cv = [0.0f32; 16];
        active_cv[0] = 2.5;
        let zero_lora = [0.0f32; 4];
        let active_lora = [0.75f32, 0.0, 0.0, 0.0];

        // 1. Verify CUDA Graph capture once per M=1,2,3 and ZERO recaptures across switches!
        let _ = runner.forward_tokens_graphed(&[1], "speech_ja", false, &zero_cv, &zero_lora).unwrap();
        let _ = runner.forward_tokens_graphed(&[2, 3], "speech_ja", true, &active_cv, &active_lora).unwrap();
        let _ = runner.forward_tokens_graphed(&[4, 5, 6], "act", false, &zero_cv, &zero_lora).unwrap();
        assert_eq!(runner.graph_capture_count, 3, "only 3 CUDA Graphs (M=1,2,3) allowed!");
        let captures_before = runner.graph_capture_count;
        let l_no_emo = runner.forward_tokens_graphed(&[7], "speech_ja", false, &zero_cv, &zero_lora).unwrap();
        let _ = runner.forward_tokens_graphed(&[8], "act", true, &active_cv, &active_lora).unwrap();
        assert_eq!(runner.graph_capture_count, captures_before, "ZERO recaptures on task/LoRA/emotion switch!");

        // Prove emotion steering + rank=37 LoRA genuinely alter GPU output on exact same Graph!
        runner.reset_state().unwrap();
        let l_base = runner.forward_tokens_graphed(&[10], "speech_ja", false, &zero_cv, &zero_lora).unwrap();
        runner.reset_state().unwrap();
        let l_emo = runner.forward_tokens_graphed(&[10], "speech_ja", true, &active_cv, &zero_lora).unwrap();
        runner.reset_state().unwrap();
        let l_lora = runner.forward_tokens_graphed(&[10], "speech_ja", false, &zero_cv, &active_lora).unwrap();
        let emo_delta = max_abs_diff(&l_base, &l_emo);
        let lora_delta = max_abs_diff(&l_base, &l_lora);
        assert!(emo_delta > 1e-3, "live emotion steering must change logits, delta={emo_delta}");
        assert!(lora_delta > 1e-3, "rank=37 LoRA must change logits, delta={lora_delta}");
        assert!(l_no_emo.iter().all(|v| v.is_finite()));

        // 2. Verify blk.40 MTP draft + FORCED draft rejection Pending-Replay matches single-step ref <= 1e-4!
        runner.reset_state().unwrap();
        let _ = runner.prefill_tokens(&[1, 2], "speech_ja", false, &zero_cv, &zero_lora).unwrap();
        let snap_pre = runner.capture_snapshot().unwrap();
        // Ground-truth single-step continuation: [3] then [9] then [11]
        let _ = runner.forward_tokens_graphed(&[3], "speech_ja", false, &zero_cv, &zero_lora).unwrap();
        let _ = runner.forward_tokens_graphed(&[9], "speech_ja", false, &zero_cv, &zero_lora).unwrap();
        let ref_cont = runner.forward_tokens_graphed(&[11], "speech_ja", false, &zero_cv, &zero_lora).unwrap();

        // MTP path: draft from blk.40, verify [3, draft0, draft1] with forced reject at index 1!
        runner.restore_snapshot(&snap_pre).unwrap();
        let draft0 = runner.mtp_draft_next_token(3, "speech_ja").unwrap();
        let (accepted, _, rejected) = runner
            .mtp_verify_with_pending_replay(
                &[3, draft0, 99],
                "speech_ja",
                false,
                &zero_cv,
                &zero_lora,
                Some(1),
            )
            .unwrap();
        assert!(rejected);
        assert_eq!(accepted, vec![3]);
        let _ = runner.forward_tokens_graphed(&[9], "speech_ja", false, &zero_cv, &zero_lora).unwrap();
        let mtp_cont = runner.forward_tokens_graphed(&[11], "speech_ja", false, &zero_cv, &zero_lora).unwrap();
        let mtp_diff = max_abs_diff(&ref_cont, &mtp_cont);
        assert!(mtp_diff <= 1e-4, "MTP Pending-Replay rollback diff={mtp_diff} > 1e-4");

        // A prefill cancellation must unwind the private lane even after its
        // first submission. Resuming a parked subtitle must retain its logits.
        let main_logits = runner.read_last_logits().unwrap();
        let main_pos = runner.seq_pos;
        let checks = std::cell::Cell::new(0usize);
        runner.with_branch(true, |r| {
            let finished = r.prefill_interruptible(&[5, 6, 7], "subtitle", false,
                &zero_cv, &zero_lora, &|| {
                    checks.set(checks.get() + 1);
                    checks.get() == 3
                })?;
            assert!(!finished);
            assert_eq!(r.seq_pos, 3);
            Ok(())
        }).unwrap();
        assert_eq!(runner.seq_pos, main_pos);
        assert_eq!(runner.read_last_logits().unwrap(), main_logits);
        let parked = runner.with_task_branch("subtitle", "subtitle", &zero_lora,
            &[5, 6, 7], 2, &|| false, |r| {
                r.forward_tokens_graphed_noread(&[8], "subtitle", false, &zero_cv, &zero_lora)?;
                r.park_task(&[5, 6, 7], &[8]);
                r.read_last_logits()
            }).unwrap().unwrap();
        let launches = runner.graph_launch_count;
        let resumed = runner.with_task_branch("subtitle", "subtitle", &zero_lora,
            &[5, 6, 7, 8], 2, &|| false, |r| r.read_last_logits()).unwrap().unwrap();
        assert_eq!(parked, resumed);
        assert_eq!(runner.graph_launch_count, launches);
        assert_eq!(runner.read_last_logits().unwrap(), main_logits);

        // Branch error, private subtitle write, and VMM remap must not affect continuation.
        let before=runner.capture_snapshot().unwrap();
        let reference=runner.forward_tokens_graphed(&[13],"act",false,&zero_cv,&zero_lora).unwrap();
        runner.restore_snapshot(&before).unwrap();
        for isolated in [true,false] {
            let res:Result<()>=runner.with_branch(isolated,|r|{
                r.forward_tokens_graphed(&[5,6,7],"act",false,&zero_cv,&zero_lora)?;
                r.forward_tokens_graphed(&[8,9,10],"act",false,&zero_cv,&zero_lora)?;
                bail!("deliberate branch failure");
            });
            assert!(res.is_err());
            assert_eq!(runner.seq_pos,before.position());
        }
        runner.set_game(true).unwrap();
        let game=runner.forward_tokens_graphed(&[13],"act",false,&zero_cv,&zero_lora).unwrap();
        assert!(max_abs_diff(&game,&reference)<1e-4);
        runner.restore_snapshot(&before).unwrap();
        runner.set_game(false).unwrap();
        let daily=runner.forward_tokens_graphed(&[13],"act",false,&zero_cv,&zero_lora).unwrap();
        assert!(max_abs_diff(&daily,&reference)<1e-4);
        let retired = before.clone();
        runner.reset_state().unwrap();
        assert!(runner.read_last_logits().is_err());
        runner.forward_tokens_graphed_noread(&[1,2,3], "act", false, &zero_cv, &zero_lora).unwrap();
        assert!(runner.restore_snapshot(&retired).is_err());
        runner.reset_state().unwrap();
        // 3. Full LivingBrain integration: stream_speech + live emotion + branch_aux_json + FSM + ViT
        let emo = EmotionStateLink::new(7.5);
        emo.set_emotion(0, 1.5);
        let mut lb_cfg = LivingBrainConfig::qwen4_35b_daily("ja");
        lb_cfg.num_gdn_layers = 1;
        lb_cfg.num_qsa_layers = 1;
        lb_cfg.gdn_state_elems = 8;
        lb_cfg.gdn_conv_elems = 6;
        lb_cfg.ple_hist_elems = 9;
        let mut brain = LivingBrain::new(lb_cfg, plan, emo.clone());
        let mut vocab = serde_json::Map::new();
        let mut bs: Vec<u8> = (b'!'..=b'~')
            .chain(0xA1..=0xAC)
            .chain(0xAE..=0xFF)
            .collect();
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut extra = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + extra);
                extra += 1;
            }
        }
        for (b, c) in bs.into_iter().zip(cs.into_iter()) {
            let ch = char::from_u32(c).unwrap();
            vocab.insert(ch.to_string(), serde_json::json!(b as u64));
        }
        brain.set_tokenizer(
            Qwen4Tokenizer::from_tokenizer_json_value(&serde_json::json!({
                "model": { "vocab": vocab, "merges": [] },
                "added_tokens": []
            }))
            .unwrap(),
        );
        runner.reset_state().unwrap();
        brain.attach_gpu_runner(runner);
        brain.attach_vram_guard(
            crate::vram_guard::VramGuard::new(
                0,
                4 * crate::vmm::VMM_CHUNK_BYTES,
                4 * crate::vmm::VMM_CHUNK_BYTES,
                2 * crate::vmm::VMM_CHUNK_BYTES,
            )
            .unwrap(),
        );
        brain.pin_static_prefix_anchor();
        brain.speculative_prefill_asr(&[10, 11]);
        let cancel = AtomicBool::new(false);
        let mut streamed_pieces = 0usize;
        let sp_out = brain
            .stream_speech(
                &[12, 13],
                4,
                &crate::sampler::SamplingConfig::greedy(),
                &cancel,
                |_tok, _piece| {
                    // Change emotion MID-TURN via lock-free AtomicU32!
                    emo.set_emotion(0, 0.0);
                    emo.set_emotion(1, 2.0);
                    streamed_pieces += 1;
                },
            )
            .unwrap();
        assert!(!sp_out.is_empty());
        assert!(streamed_pieces >= 1);
        brain.commit_delivered_tokens(1).unwrap();
        assert_eq!(brain.stream.exact_token_count(), 1);

        // Zero-Copy Prefix Branch + FSM Forced-Token Fast-Forward on real 41L model!
        let profile_schema = serde_json::json!({
            "type": "object",
            "required": ["action", "id"],
            "additionalProperties": false,
            "properties": {
                "action": { "enum": ["add", "update"] },
                "id": { "type": "string", "x-wire-format": "profile-id", "minLength": 2, "maxLength": 4 }
            }
        });
        let aux_res = brain
            .run_branch_aux_json(
                TaskId("act".into()),
                &[20, 21],
                &profile_schema,
                &crate::sampler::SamplingConfig {
                    temperature: 1.0,
                    top_k: 0,
                    top_p: 1.0,
                    seed: 99,
                    ..Default::default()
                },
                true,
                &cancel,
            )
            .unwrap();
        assert!(aux_res.forced_tokens > 0);
        assert!(crate::grammar::validate_against_schema(&aux_res.parsed, &profile_schema));

        // Game-mode temporary VMM borrow/release for 27L ViT encoding
        brain.set_vram_mode(VramMode::Game);
        let rgb = vec![128u8; 32 * 32 * 3];
        let (vspan, _coords) = brain.describe_image_rgb(&rgb, 32, 32, &[30], &vit_w).unwrap();
        assert_eq!(vspan.num_tokens(), 4);
        assert_eq!(brain.vram_guard.as_ref().unwrap().vit_pool.mapped_bytes(), 0);

        // Batched Tensor-Core vision prefill (36 vision tokens > 3) + M=3 MTP draft + LogitTelemetry!
        brain.set_vram_mode(VramMode::Daily);
        let r_mut = brain.gpu_runner.as_mut().unwrap();
        r_mut.set_game(false).unwrap();
        r_mut.reset_state().unwrap();
        let big_span = crate::vision::EncodedVisionSpan::from_host_f32(
            6,
            6,
            (0..36 * 128).map(|i| (((i * 19 + 3) % 53) as f32) * 0.005 - 0.13).collect(),
        );
        // Warm up once, then measure batched Tensor-Core vision prefill (36 patches + start/end = 38 tokens)
        let vis_ok_warm = r_mut
            .forward_image_interruptible(&big_span, "speech_ja", false, &zero_cv, &zero_lora, &|| false)
            .unwrap();
        assert!(vis_ok_warm);
        let batched_logits = r_mut.read_last_logits().unwrap();
        assert!(batched_logits.iter().all(|x| x.is_finite()));
        assert_eq!(r_mut.seq_pos, 38); // vision_start + 36 patches + vision_end

        r_mut.reset_state().unwrap();
        let t_batched_vis = std::time::Instant::now();
        let vis_ok = r_mut
            .forward_image_interruptible(&big_span, "speech_ja", false, &zero_cv, &zero_lora, &|| false)
            .unwrap();
        let batched_vis_ms = t_batched_vis.elapsed().as_secs_f64() * 1000.0;
        assert!(vis_ok);
        let batched_logits2 = r_mut.read_last_logits().unwrap();
        let max_vis_repeat_diff = max_abs_diff(&batched_logits, &batched_logits2);
        assert!(max_vis_repeat_diff < 1e-4, "batched vision prefill non-deterministic: {max_vis_repeat_diff}");

        let mut tel_acc = crate::sampler::LogitTelemetryAccumulator::default();
        r_mut.observe_last_logits_telemetry(&mut tel_acc).unwrap();
        let tel = tel_acc.finish().expect("logit telemetry populated");
        assert!(tel.mean_entropy.is_finite() && tel.mean_entropy >= 0.0);
        assert!(tel.min_top1_top2_margin.is_finite() && tel.min_top1_top2_margin >= 0.0);

        // M=3 MTP two-step self-draft + verify on real GPU
        r_mut.reset_state().unwrap();
        r_mut.prefill_tokens_noread(&[1, 2, 3, 4], "speech_ja", false, &zero_cv, &zero_lora).unwrap();
        let cur_t = r_mut.sample_last_logits_gpu(
            &crate::sampler::SamplingConfig::greedy(),
            &mut crate::sampler::SamplerRng::new(7),
            &[],
            None,
        ).unwrap();
        let [d1, d2] = r_mut.mtp_draft_two_tokens(cur_t, "speech_ja").unwrap();
        let (acc_m3, next_m3, _rej_m3) = r_mut
            .mtp_verify_step_gpu(&[cur_t, d1, d2], "speech_ja", false, &zero_cv, &zero_lora)
            .unwrap();
        assert!(!acc_m3.is_empty() && acc_m3[0] == cur_t);
        assert!(next_m3 < 256);

        let r_ref = brain.gpu_runner.as_ref().unwrap();
        println!(
            "[P3 E2E 41L] graphs_captured={} graph_launches={} emo_delta={emo_delta:.5} lora37_delta={lora_delta:.5} mtp_rollback_diff={mtp_diff:.2e} batched_vis_36tok_ms={batched_vis_ms:.2} m3_acc={} entropy={:.3} margin={:.3} aux_json={} forced={}/{}",
            r_ref.graph_capture_count,
            r_ref.graph_launch_count,
            acc_m3.len(),
            tel.mean_entropy,
            tel.min_top1_top2_margin,
            aux_res.text,
            aux_res.forced_tokens,
            aux_res.generated_tokens
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[cfg(not(cpu_only))]
    #[test]
    fn branch_progress_repeat_breaker_persists_across_yields_and_returns_err() {
        let schema = serde_json::json!({
            "type": "object",
            "required": ["subtitle"],
            "additionalProperties": false,
            "properties": { "subtitle": { "type": "string" } }
        });
        let mut progress = BranchProgress::new(&schema, 42).unwrap();
        // Slice 1 before preemption: forced JSON skeleton + 10 repeating 4-gram cycles.
        progress.record_forced("subtitle", &[100, 101, 102]).unwrap();
        for i in 0..10u32 {
            for tok in [11, 22, 33, 44, 500 + i] {
                progress.record_sampled("subtitle", tok).unwrap();
            }
        }
        // Slice 2 after resume: same BranchProgress retains repeat counts across yields.
        for i in 10..15u32 {
            for tok in [11, 22, 33, 44, 500 + i] {
                progress.record_sampled("subtitle", tok).unwrap();
            }
        }
        progress.record_sampled("subtitle", 11).unwrap();
        progress.record_sampled("subtitle", 22).unwrap();
        progress.record_sampled("subtitle", 33).unwrap();
        let err = progress
            .record_sampled("subtitle", 44)
            .expect_err("16th 4-gram occurrence across resumed slices must return Err");
        assert!(
            err.to_string().contains("infinite repeat loop"),
            "unexpected error: {err}"
        );

        // Forced skeleton tokens also feed the breaker and trip with Err on runaway loops.
        let mut forced_prog = BranchProgress::new(&schema, 7).unwrap();
        let mut loop_tokens = Vec::new();
        for _ in 0..20 {
            loop_tokens.extend_from_slice(&[7, 8, 9, 10]);
        }
        let forced_err = forced_prog
            .record_forced("act", &loop_tokens)
            .expect_err("forced skeleton loop must trip repeat breaker with Err");
        assert!(forced_err.to_string().contains("infinite repeat loop"));
    }
}
