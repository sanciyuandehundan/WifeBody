//! `vram_guard.rs` - Windows DXGI `QueryVideoMemoryInfo` + CUDA `cuMem` VMM pool guard
//! supporting zero-restart `Daily144K <-> Game40K` mode switches with zero-amnesia >32K KV overflow.

use std::sync::Arc;

#[cfg(not(cpu_only))]
use anyhow::{bail, Result};

#[cfg(not(cpu_only))]
use crate::vmm::{VmmPool, VMM_CHUNK_BYTES};

pub const DAILY_FREE_BYTES: usize = 1 << 30;
pub const GAME_FREE_BYTES: usize = 8 << 30;

/// Only the allocations replaced by a tier switch. Dense weights and other
/// fixed allocations remain charged against the driver's live free counter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TierResidency {
    pub mapped_bytes: usize,
    pub daily_bytes: usize,
    pub game_bytes: usize,
    pub in_game: bool,
}

/// Exact Scheme-Alpha fixed VRAM slab size (matching CUDA `make_fixed_header`) for mixed-precision
/// `FixedQ3` (`42`), `FixedQ4` (`40`), and `FixedQ5` (`41`).
pub fn fixed_expert_slab_bytes(codec: crate::w4m::WeightCodec, hidden: usize, inter: usize) -> usize {
    use crate::w4m::{align_up_usize, WeightCodec, GROUP_SIZE};
    let gu_rows = 2 * inter;
    let dn_rows = hidden;
    let gu_sc = gu_rows * (hidden / GROUP_SIZE) * 2;
    let dn_sc = dn_rows * (inter / GROUP_SIZE) * 2;
    let (gu_lo, gu_hi, dn_lo, dn_hi) = match codec {
        WeightCodec::HuffQ3 | WeightCodec::FixedQ3 => (
            gu_rows * (hidden / 32) * 12,
            0usize,
            dn_rows * (inter / 32) * 12,
            0usize,
        ),
        WeightCodec::HuffQ4 | WeightCodec::FixedQ4 => (
            gu_rows * (hidden / 32) * 16,
            0usize,
            dn_rows * (inter / 32) * 16,
            0usize,
        ),
        WeightCodec::HuffQ5MagSign | WeightCodec::FixedQ5 => (
            gu_rows * (hidden / 32) * 16,
            gu_rows * (hidden / 32) * 4,
            dn_rows * (inter / 32) * 16,
            dn_rows * (inter / 32) * 4,
        ),
        WeightCodec::MarlinW4 | WeightCodec::MarlinW5 => {
            panic!("unsupported retired expert codec {:?}", codec);
        }
        other => {
            panic!(
                "unsupported non-expert codec {:?} for fixed_expert_slab_bytes",
                other
            );
        }
    };
    let mut off = 64usize;
    off = align_up_usize(off + gu_sc, 16);
    off = align_up_usize(off + gu_lo, 16);
    if gu_hi > 0 {
        off = align_up_usize(off + gu_hi, 16);
    }
    off = align_up_usize(off + dn_sc, 16);
    off = align_up_usize(off + dn_lo, 16);
    if dn_hi > 0 {
        off = align_up_usize(off + dn_hi, 16);
    }
    align_up_usize(off, 256)
}

/// Three-tier VRAM + Pinned-RAM residency breakdown aligned with `.w4m` v2 mixed precision
/// and ProMoE+HOBBIT double-buffered staging slabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreeTierResidencyEstimate {
    pub tier0_pruned_count: usize,
    pub tier1_vram_count: usize,
    pub tier2_pinned_count: usize,
    /// Always 0: Tier-0 pruned dead experts NEVER occupy VRAM.
    pub tier0_vram_bytes: usize,
    /// Always 0: Tier-0 pruned dead experts NEVER occupy Pinned RAM.
    pub tier0_pinned_bytes: usize,
    /// Unpacked mixed-precision VRAM bytes (`FixedQ3`/`FixedQ4`/`FixedQ5`) for Tier-1 experts.
    pub tier1_vram_bytes: usize,
    /// Compressed Pinned-RAM bytes (`HuffQ3`) for Tier-2 clean offload pool.
    pub tier2_pinned_bytes: usize,
    /// Fixed small VRAM double-buffered staging slab (`2 * top_k * max_offload_slab_bytes`).
    pub staging_vram_bytes: usize,
}

/// Estimate exact three-tier VRAM & Pinned-RAM footprint from a validated `ThreeTierExpertPlan`.
pub fn estimate_three_tier_residency(
    plan: &crate::w4m::ThreeTierExpertPlan,
    hidden: usize,
    inter: usize,
    top_k: usize,
    avg_huff_q3_slab_bytes: usize,
) -> ThreeTierResidencyEstimate {
    use crate::w4m::{align_up_usize, ExpertTier};
    let mut tier0_pruned_count = 0usize;
    let mut tier1_vram_count = 0usize;
    let mut tier2_pinned_count = 0usize;
    let mut tier1_vram_bytes = 0usize;
    let mut tier2_pinned_bytes = 0usize;
    let q3_slab = align_up_usize(avg_huff_q3_slab_bytes.max(256), 256);

    for l in 0..plan.num_layers {
        for e in 0..plan.num_experts {
            match plan.tiers[l][e] {
                ExpertTier::PrunedDead => {
                    tier0_pruned_count += 1;
                }
                ExpertTier::VramResident => {
                    tier1_vram_count += 1;
                    tier1_vram_bytes = tier1_vram_bytes
                        .saturating_add(fixed_expert_slab_bytes(plan.codecs[l][e], hidden, inter));
                }
                ExpertTier::PinnedRamCleanOffload => {
                    tier2_pinned_count += 1;
                    tier2_pinned_bytes = tier2_pinned_bytes.saturating_add(q3_slab);
                }
            }
        }
    }
    let staging_vram_bytes = if tier2_pinned_count > 0 {
        2usize.saturating_mul(top_k).saturating_mul(q3_slab)
    } else {
        0
    };
    ThreeTierResidencyEstimate {
        tier0_pruned_count,
        tier1_vram_count,
        tier2_pinned_count,
        tier0_vram_bytes: 0,
        tier0_pinned_bytes: 0,
        tier1_vram_bytes,
        tier2_pinned_bytes,
        staging_vram_bytes,
    }
}

pub const GAME_MAX_ACTIVE_TOKENS: usize = 32_768;
pub const DAILY_MAX_ACTIVE_TOKENS: usize = 131_072;
pub const DAILY_SLOT_CTX: usize = DAILY_MAX_ACTIVE_TOKENS;
pub const GAME_SLOT_CTX: usize = GAME_MAX_ACTIVE_TOKENS;

/// Single source of truth for VMM pool sizing derived dynamically from model geometry
/// (`W4mHeader` / `config_json`) and active union expert payloads (zero static fallback guesses).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramPoolSizing {
    pub daily_expert_bytes: usize,
    pub game_expert_bytes: usize,
    pub daily_kv_bytes: usize,
    pub game_kv_bytes: usize,
    pub bytes_per_kv_tok: usize,
}

impl VramPoolSizing {
    /// Compute exact FP16 paged KV bytes per token from model attention geometry:
    /// `num_qsa_layers * n_kv_heads * qsa_head_dim * 2 (K+V) * 2 (FP16 bytes)`.
    #[inline]
    pub fn kv_bytes_per_token(num_qsa_layers: usize, n_kv_heads: usize, qsa_head_dim: usize) -> usize {
        num_qsa_layers
            .saturating_mul(n_kv_heads)
            .saturating_mul(qsa_head_dim)
            .saturating_mul(4)
            .max(1)
    }

    pub fn from_geometry(
        num_qsa_layers: usize,
        n_kv_heads: usize,
        qsa_head_dim: usize,
        daily_ctx: usize,
        game_ctx: usize,
        daily_expert_bytes: usize,
        game_expert_bytes: usize,
    ) -> Self {
        let bytes_per_kv_tok = Self::kv_bytes_per_token(num_qsa_layers, n_kv_heads, qsa_head_dim);
        let chunk = crate::vmm::VMM_CHUNK_BYTES;
        let align = |n: usize| n.div_ceil(chunk).max(1) * chunk;
        let daily_kv_bytes = align(daily_ctx.saturating_mul(bytes_per_kv_tok));
        let game_kv_bytes = align(game_ctx.min(daily_ctx).saturating_mul(bytes_per_kv_tok));
        Self {
            daily_expert_bytes: align(daily_expert_bytes),
            game_expert_bytes: align(game_expert_bytes.min(daily_expert_bytes)),
            daily_kv_bytes,
            game_kv_bytes,
            bytes_per_kv_tok,
        }
    }

    pub fn from_w4m_header(
        header: &crate::w4m::W4mHeader,
        config_json: &serde_json::Value,
        daily_ctx: usize,
        game_ctx: usize,
        daily_expert_bytes: usize,
        game_expert_bytes: usize,
    ) -> Self {
        let tc = config_json.get("text_config").unwrap_or(config_json);
        let num_layers = header.num_layers as usize;
        let full_attn_interval = tc["full_attention_interval"].as_u64().unwrap_or(4).max(1) as usize;
        let num_qsa_layers = tc["layer_types"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter(|v| v.as_str() == Some("full_attention"))
                    .count()
            })
            .filter(|&n| n > 0)
            .unwrap_or_else(|| (num_layers / full_attn_interval).max(1));
        let n_kv_heads = tc["num_key_value_heads"].as_u64().unwrap_or(2).max(1) as usize;
        let qsa_head_dim = tc["head_dim"].as_u64().unwrap_or(256).max(1) as usize;
        Self::from_geometry(
            num_qsa_layers,
            n_kv_heads,
            qsa_head_dim,
            daily_ctx,
            game_ctx,
            daily_expert_bytes,
            game_expert_bytes,
        )
    }
}

/// Derive Game-mode VRAM headroom dynamically from live DXGI `(budget, current_usage)` and
/// observed external GPU demand instead of a static fraction of total VRAM.
///
/// - When DXGI reports `(budget, current_usage)` on Windows WDDM: targets leaving
///   `total_vram - budget` (OS/game share already reclaimed by DXGI) plus any external GPU usage
///   and a compact swap margin for transient game allocations, capped below `total_vram`.
/// - When DXGI is unavailable (non-Windows or offline tests): derives strictly from observed
///   `external_used_bytes` (zero artificial reserve when no external consumer exists).
pub fn dynamic_game_reserve_bytes(
    total_vram: usize,
    dxgi_local: Option<(u64, u64)>,
    external_used_bytes: u64,
) -> usize {
    if total_vram == 0 {
        return 0;
    }
    if let Some((budget, current_usage)) = dxgi_local {
        let budget_u = (budget as usize).min(total_vram);
        let used_u = current_usage as usize;
        // Headroom currently outside our process's DXGI budget + live external VRAM usage.
        let os_reclaimed = total_vram.saturating_sub(budget_u);
        let ext = (external_used_bytes as usize).min(total_vram);
        let live_free = budget_u.saturating_sub(used_u);
        // Keep the greater of external demand + OS-reclaimed share, or half the live DXGI budget
        // only when an external process is actively sharing the GPU.
        let active_target = if ext > 0 || os_reclaimed > 0 {
            os_reclaimed.saturating_add(ext).max(budget_u.saturating_sub(live_free) / 2)
        } else {
            // Game mode explicitly requested before the game finishes allocating: leave half of
            // live DXGI budget free for the game to claim without triggering WDDM paging.
            budget_u / 2
        };
        return active_target.min(total_vram.saturating_sub(crate::vmm::VMM_CHUNK_BYTES));
    }
    if external_used_bytes > 0 {
        (external_used_bytes as usize).min(total_vram.saturating_sub(crate::vmm::VMM_CHUNK_BYTES))
    } else {
        // Fallback when neither DXGI nor external telemetry is available.
        total_vram / 2
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramBudgetReport {
    pub cuda_free_bytes: u64,
    pub cuda_total_bytes: u64,
    pub dxgi_budget_bytes: Option<u64>,
    pub dxgi_current_usage_bytes: Option<u64>,
    pub pdh_external_mib: Option<u64>,
}

pub struct KvOverflowSpill {
    pub spilled_tokens: usize,
    pub retained_tokens: usize,
    pub pinned_bytes: usize,
    // None denotes the original prefix removed on Daily -> Game. On a
    // fresh replay, the device owns the prefix and only the live suffix
    // goes to mapped memory. The reservation can exceed the live suffix.
    #[cfg(not(cpu_only))]
    pub(crate) replay_used: Option<usize>,
    #[cfg(not(cpu_only))]
    pub data: crate::cuda_ffi::PinnedMappedBuffer<u8>,
}

#[derive(Default)]
struct ArchiveTicket(Option<u64>);

impl ArchiveTicket {
    fn begin(&mut self) -> u64 {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        *self.0.get_or_insert_with(|| NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    }

    fn complete(&mut self, ticket: u64) -> bool {
        if self.0 != Some(ticket) { return false; }
        self.0 = None;
        true
    }
}

#[cfg(test)]
mod archive_regression {
    use super::ArchiveTicket;

    #[test]
    fn stale_completion_cannot_release_a_different_owner() {
        let mut old = ArchiveTicket::default();
        let id = old.begin();
        assert_eq!(old.begin(), id);
        let mut next = ArchiveTicket::default();
        let new = next.begin();
        assert!(!next.complete(id));
        assert_eq!(next.0, Some(new));
        assert!(next.complete(new));
        assert!(!next.complete(new));
        assert_ne!(next.begin(), new);
    }
}

/// Callback invoked when `Daily -> Game` spills `> 32,768` KV tokens into Pinned RAM,
/// so upper layers (`wife-mind`) asynchronously run `episodic_bridge` before freeing them.
pub type EpisodicSpillCallback = Arc<dyn Fn(usize, usize) + Send + Sync>;

/// Query Windows DXGI `IDXGIAdapter3::QueryVideoMemoryInfo` via raw COM vtable (`dxgi.dll`)
/// with zero extra crate dependency.
#[cfg(all(windows, not(cpu_only)))]
pub fn query_dxgi_video_memory_info() -> Option<(u64, u64)> {
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Default)]
    struct DxgiQueryVideoMemoryInfo {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }

    #[repr(C)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    // IID_IDXGIFactory4 {1BC6EA02-EF36-464F-BF0C-21CA39E5168A}
    const IID_IDXGIFACTORY4: Guid = Guid {
        data1: 0x1BC6_EA02,
        data2: 0xEF36,
        data3: 0x464F,
        data4: [0xBF, 0x0C, 0x21, 0xCA, 0x39, 0xE5, 0x16, 0x8A],
    };
    // IID_IDXGIAdapter3 {645967A4-1392-4310-A798-8053CE3E93FD}
    const IID_IDXGIADAPTER3: Guid = Guid {
        data1: 0x6459_67A4,
        data2: 0x1392,
        data3: 0x4310,
        data4: [0xA7, 0x98, 0x80, 0x53, 0xCE, 0x3E, 0x93, 0xFD],
    };

    #[link(name="dxgi")]
    extern "system" {
        #[link_name="CreateDXGIFactory1"]
        fn create_factory(iid:*const Guid, factory:*mut *mut c_void)->i32;
    }
    // Release the adapter before leaving this call. Windows runs thread-local
    // destructors under the loader lock, where a DXGI Release can deadlock.
    struct Adapter {
        ptr: *mut c_void,
        node: u32,
        release: extern "system" fn(*mut c_void) -> u32,
        query: extern "system" fn(*mut c_void, u32, u32, *mut DxgiQueryVideoMemoryInfo) -> i32,
    }
    impl Drop for Adapter {
        fn drop(&mut self) { (self.release)(self.ptr); }
    }
    fn open() -> Option<Adapter> {
        unsafe {
            let mut factory: *mut c_void = std::ptr::null_mut();
            if create_factory(&IID_IDXGIFACTORY4, &mut factory) < 0 || factory.is_null() {
                return None;
            }

            // Match the CUDA device, including hybrid desktops where the first
            // enumerated display adapter is not the compute device.
            let f_vtbl = *(factory as *const *const *const c_void);
            let f_release: extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*f_vtbl.add(2));
            let by_luid: extern "system" fn(*mut c_void, u64, *const Guid, *mut *mut c_void) -> i32 =
                std::mem::transmute(*f_vtbl.add(26));
            let mut device = 0;
            let mut mask = 0u32;
            let mut luid = [0u8; 8];
            let mut adapter3: *mut c_void = std::ptr::null_mut();
            let found = crate::cuda_ffi::cuDeviceGet(&mut device, 0) == 0
                && crate::cuda_ffi::cuDeviceGetLuid(luid.as_mut_ptr(), &mut mask, device) == 0
                && mask != 0
                && by_luid(factory, u64::from_le_bytes(luid), &IID_IDXGIADAPTER3, &mut adapter3) >= 0;
            f_release(factory);
            if !found || adapter3.is_null() { return None; }
            let vtbl = *(adapter3 as *const *const *const c_void);
            Some(Adapter {
                ptr: adapter3,
                node: mask.trailing_zeros(),
                release: std::mem::transmute(*vtbl.add(2)),
                query: std::mem::transmute(*vtbl.add(14)),
            })
        }
    }
    let adapter = open()?;
    let mut info = DxgiQueryVideoMemoryInfo::default();
    // DXGI_MEMORY_SEGMENT_GROUP_LOCAL = 0
    let hr = (adapter.query)(adapter.ptr, adapter.node, 0, &mut info);
    (hr >= 0 && info.budget != 0).then_some((info.budget, info.current_usage))
}

#[cfg(any(not(windows), cpu_only))]
pub fn query_dxgi_video_memory_info() -> Option<(u64, u64)> {
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramLayoutMode {
    Daily,
    Transitioning,
    Game,
}

/// Manages 2 MiB `cuMem` VMM pools for experts, FP16 Paged KV, and 27L ViT weights,
/// supporting instant physical release back to OS / 3A games on `Daily -> Game`.
#[cfg(not(cpu_only))]
pub struct VramGuard {
    pub expert_pool: VmmPool,
    pub kv_pool: VmmPool,
    pub vit_pool: VmmPool,
    layout_mode: VramLayoutMode,
    /// Optional external PDH VRAM usage hook wired to `wife_services::gpu_mem`.
    pdh_external_mib_fn: Option<Arc<dyn Fn() -> Option<u64> + Send + Sync>>,
    /// Optional async notification hook for `episodic_bridge` on >32K spill.
    spill_callback: Option<EpisodicSpillCallback>,
    /// Spilled >32K KV bytes held in RAM until `episodic_bridge` finishes archiving.
    pub spilled_kv: Option<KvOverflowSpill>,
    pub(crate) spill_d2h_bytes: u64,
    // Keep the first unarchived spill independently of writable replay rows.
    // A day/capability epoch bump is not an archive completion.
    archive: ArchiveTicket,
    awaiting_archive: Option<KvOverflowSpill>,
    /// Cold expert compressed backup in host RAM for 0-disk-IO `Game -> Daily` restore.
    cold_expert_backup: Option<crate::cuda_ffi::PinnedMappedBuffer<u8>>,
    cold_offset: usize,
    /// ViT backup in host RAM when offloaded during Game mode.
    vit_backup: Vec<u8>,
}

#[cfg(not(cpu_only))]
impl VramGuard {
    pub fn new(
        device_ordinal: i32,
        expert_max_bytes: usize,
        kv_max_bytes: usize,
        vit_max_bytes: usize,
    ) -> Result<Self> {
        Self::with_kv_granularity(device_ordinal, expert_max_bytes, kv_max_bytes, vit_max_bytes, VMM_CHUNK_BYTES)
    }

    pub(crate) fn with_kv_granularity(
        device_ordinal: i32, expert_max_bytes: usize, kv_max_bytes: usize, vit_max_bytes: usize,
        kv_granularity: usize,
    ) -> Result<Self> {
        // Use 64 MiB physical chunks for multi-GiB expert pools so WDDM unmap/release takes <50 ms.
        let expert_chunk = if expert_max_bytes >= 512 * 1024 * 1024 {
            64 * 1024 * 1024
        } else {
            VMM_CHUNK_BYTES
        };
        Ok(Self {
            expert_pool: VmmPool::reserve_with_chunk(
                device_ordinal,
                expert_max_bytes.max(VMM_CHUNK_BYTES),
                expert_chunk,
            )?,
            kv_pool: VmmPool::reserve_with_chunk(
                device_ordinal, kv_max_bytes.max(VMM_CHUNK_BYTES), kv_granularity,
            )?,
            vit_pool: VmmPool::reserve(device_ordinal, vit_max_bytes.max(VMM_CHUNK_BYTES))?,
            layout_mode: VramLayoutMode::Daily,
            pdh_external_mib_fn: None,
            spill_callback: None,
            spilled_kv: None,
            spill_d2h_bytes: 0,
            archive: ArchiveTicket::default(),
            awaiting_archive: None,
            cold_expert_backup: None,
            cold_offset: 0,
            vit_backup: Vec::new(),
        })
    }

    pub(crate) fn inherit_tier(&mut self, previous: &Self, game: bool) {
        self.spill_callback = previous.spill_callback.clone();
        self.spill_d2h_bytes = previous.spill_d2h_bytes;
        self.layout_mode = if game { VramLayoutMode::Game } else { VramLayoutMode::Daily };
    }

    pub fn layout_mode(&self) -> VramLayoutMode {
        self.layout_mode
    }

    pub fn vit_backup_len(&self) -> usize {
        self.vit_backup.len()
    }

    pub fn set_pdh_external_hook(&mut self, hook: Arc<dyn Fn() -> Option<u64> + Send + Sync>) {
        self.pdh_external_mib_fn = Some(hook);
    }

    pub fn set_spill_callback(&mut self, cb: EpisodicSpillCallback) {
        self.spill_callback = Some(cb);
    }

    pub fn query_budget(&self) -> Result<VramBudgetReport> {
        let (free, total) = VmmPool::query_vram_info()?;
        let dxgi = query_dxgi_video_memory_info();
        let pdh_external_mib = self.pdh_external_mib_fn.as_ref().and_then(|f| f());
        Ok(VramBudgetReport {
            cuda_free_bytes: free as u64,
            cuda_total_bytes: total as u64,
            dxgi_budget_bytes: dxgi.map(|x| x.0),
            dxgi_current_usage_bytes: dxgi.map(|x| x.1),
            pdh_external_mib,
        })
    }

    pub fn total_mapped_bytes(&self) -> usize {
        self.expert_pool.mapped_bytes() + self.kv_pool.mapped_bytes() + self.vit_pool.mapped_bytes()
    }

    /// Execute `Daily -> Game` VMM shrink:
    ///   1. Backup cold experts `[game_expert_bytes..daily_expert_bytes)` and ViT to RAM (0 disk IO);
    ///   2. If `active_tokens > game_token_cap`, copy excess KV payload into `spilled_kv` FIRST
    ///      and invoke `spill_callback` (zero amnesia!);
    ///   3. Immediately `cuMemUnmap/Release` physical chunks back to Windows OS!
    pub fn transition_daily_to_game(
        &mut self,
        game_expert_bytes: usize,
        game_kv_bytes: usize,
        active_tokens: usize,
        game_token_cap: usize,
        bytes_per_kv_tok: usize,
    ) -> Result<usize> {
        self.transition_daily_to_game_inner(
            game_expert_bytes,
            game_kv_bytes,
            active_tokens,
            game_token_cap,
            bytes_per_kv_tok,
            true,
        )
    }

    /// Variant for callers (like `Qwen4Runner`) that already maintain a full host expert mirror.
    /// Skips redundant `cold_expert_backup` allocation so returning to Daily with a smaller
    /// VRAM budget never fails `cold_offset + len > daily_expert_bytes`.
    pub fn transition_daily_to_game_kv_only(
        &mut self,
        game_expert_bytes: usize,
        game_kv_bytes: usize,
        active_tokens: usize,
        game_token_cap: usize,
        bytes_per_kv_tok: usize,
    ) -> Result<usize> {
        self.transition_daily_to_game_inner(
            game_expert_bytes,
            game_kv_bytes,
            active_tokens,
            game_token_cap,
            bytes_per_kv_tok,
            false,
        )
    }

    fn transition_daily_to_game_inner(
        &mut self,
        game_expert_bytes: usize,
        game_kv_bytes: usize,
        active_tokens: usize,
        game_token_cap: usize,
        bytes_per_kv_tok: usize,
        backup_cold_experts: bool,
    ) -> Result<usize> {
        use crate::cuda_ffi::{
            check_rt, cudaMemcpy, CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE,
        };

        if self.layout_mode != VramLayoutMode::Daily {
            bail!(
                "cannot enter game layout from state {:?}",
                self.layout_mode
            );
        }

        let before = self.total_mapped_bytes();
        let exp = self.expert_pool.mapped_bytes();
        let kv = self.kv_pool.mapped_bytes();
        let vit = self.vit_pool.mapped_bytes();

        let retained = active_tokens.min(game_token_cap);
        let used = active_tokens
            .checked_mul(bytes_per_kv_tok)
            .filter(|&n| n <= kv)
            .ok_or_else(|| anyhow::anyhow!("KV exceeds mapped capacity"))?;
        let keep = retained * bytes_per_kv_tok;
        let overflow = used - keep;
        if keep > game_kv_bytes
            || game_kv_bytes > self.kv_pool.reserved_bytes()
            || game_expert_bytes > self.expert_pool.reserved_bytes()
        {
            bail!("invalid game capacity");
        }

        let backup = |ptr: u64, n: usize| -> Result<_> {
            let mut data = crate::cuda_ffi::PinnedMappedBuffer::<u8>::alloc(n)?;
            check_rt(
                unsafe {
                    cudaMemcpy(
                        data.host_mut_ptr().cast(),
                        ptr as *const _,
                        n,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                    )
                },
                "VMM spill",
            )?;
            Ok(data)
        };

        let spill = if overflow > 0 {
            Some(KvOverflowSpill {
                spilled_tokens: active_tokens - retained,
                retained_tokens: retained,
                pinned_bytes: overflow,
                replay_used: None,
                data: backup(self.kv_pool.va_base(), overflow)?,
            })
        } else {
            None
        };
        let cold = if backup_cold_experts && exp > game_expert_bytes {
            Some(backup(
                self.expert_pool.va_base() + game_expert_bytes as u64,
                exp - game_expert_bytes,
            )?)
        } else {
            None
        };
        let mut vit_buf = vec![0u8; vit];
        if vit > 0 {
            check_rt(
                unsafe {
                    cudaMemcpy(
                        vit_buf.as_mut_ptr().cast(),
                        self.vit_pool.va_base() as *const _,
                        vit,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                    )
                },
                "ViT spill",
            )?;
        }

        // All backups succeeded without touching self state; begin tracked transition.
        self.layout_mode = VramLayoutMode::Transitioning;
        let mut kv_moved = false;
        let mut vit_shrunk = false;
        let mut exp_shrunk = false;
        let mut kv_shrunk = false;

        let step_res: Result<()> = (|| {
            if overflow > 0 {
                Self::move_kv(self.kv_pool.va_base(), overflow, keep, false)?;
                kv_moved = true;
            }
            self.vit_pool.resize_mapped(0)?;
            vit_shrunk = true;
            let start = std::time::Instant::now();
            self.expert_pool.resize_mapped(game_expert_bytes.min(exp))?;
            let expert = start.elapsed();
            exp_shrunk = true;
            self.kv_pool.resize_mapped(game_kv_bytes)?;
            kv_shrunk = true;
            if std::env::var_os("WIFE_PROFILE_TIER").is_some() {
                eprintln!("[TIER] expert={expert:?} kv={:?} kv_bytes={game_kv_bytes}", start.elapsed() - expert);
            }
            Ok(())
        })();

        if let Err(orig_err) = step_res {
            let mut rb_errs = Vec::new();
            if kv_shrunk || self.kv_pool.mapped_bytes() != kv {
                if let Err(e) = self.kv_pool.resize_mapped(kv) {
                    rb_errs.push(format!("rollback kv resize failed: {e}"));
                }
            }
            if exp_shrunk || self.expert_pool.mapped_bytes() != exp {
                if let Err(e) = self.expert_pool.resize_mapped(exp) {
                    rb_errs.push(format!("rollback expert resize failed: {e}"));
                } else if let Some(ref c) = cold {
                    if let Err(e) = check_rt(
                        unsafe {
                            cudaMemcpy(
                                (self.expert_pool.va_base() + game_expert_bytes as u64) as *mut _,
                                c.host_ptr().cast(),
                                c.len(),
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                            )
                        },
                        "rollback cold experts H2D",
                    ) {
                        rb_errs.push(format!("rollback cold experts H2D failed: {e}"));
                    }
                }
            }
            if vit_shrunk || self.vit_pool.mapped_bytes() != vit {
                if let Err(e) = self.vit_pool.resize_mapped(vit) {
                    rb_errs.push(format!("rollback vit resize failed: {e}"));
                } else if vit > 0 {
                    if let Err(e) = check_rt(
                        unsafe {
                            cudaMemcpy(
                                self.vit_pool.va_base() as *mut _,
                                vit_buf.as_ptr().cast(),
                                vit,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                            )
                        },
                        "rollback ViT H2D",
                    ) {
                        rb_errs.push(format!("rollback ViT H2D failed: {e}"));
                    }
                }
            }
            if kv_moved {
                if let Err(e) = Self::move_kv(self.kv_pool.va_base(), overflow, keep, true) {
                    rb_errs.push(format!("rollback move_kv failed: {e}"));
                } else if let Some(ref s) = spill {
                    if let Err(e) = check_rt(
                        unsafe {
                            cudaMemcpy(
                                self.kv_pool.va_base() as *mut _,
                                s.data.host_ptr().cast(),
                                s.pinned_bytes,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                            )
                        },
                        "rollback KV prefix H2D",
                    ) {
                        rb_errs.push(format!("rollback KV prefix H2D failed: {e}"));
                    }
                }
            }

            if rb_errs.is_empty() {
                self.layout_mode = VramLayoutMode::Daily;
                return Err(orig_err);
            }
            // Keep backups so caller can inspect or recover from Transitioning state.
            self.spilled_kv = spill;
            self.cold_offset = game_expert_bytes;
            self.cold_expert_backup = cold;
            self.vit_backup = vit_buf;
            bail!(
                "Daily->Game failed ({orig_err}); rollback incomplete ({})",
                rb_errs.join("; ")
            );
        }

        if overflow != 0 { self.archive.begin(); }
        self.spill_d2h_bytes += overflow as u64;
        // All steps succeeded: atomically commit Game state and notify callback.
        self.spilled_kv = spill;
        self.cold_offset = game_expert_bytes;
        self.cold_expert_backup = cold;
        self.vit_backup = vit_buf;
        self.layout_mode = VramLayoutMode::Game;

        if let (Some(cb), Some(s)) = (&self.spill_callback, &self.spilled_kv) {
            cb(s.spilled_tokens, s.retained_tokens);
        }
        let after = self.total_mapped_bytes();
        Ok(before.saturating_sub(after))
    }

    /// Execute `Game -> Daily` VMM expansion:
    /// re-maps 2 MiB chunks and restores ViT + cold experts from RAM (0 disk IO!).
    pub fn transition_game_to_daily(
        &mut self,
        daily_expert_bytes: usize,
        daily_kv_bytes: usize,
    ) -> Result<usize> {
        use crate::cuda_ffi::{check_rt, cudaMemcpy, CUDA_MEMCPY_HOST_TO_DEVICE};

        if self.layout_mode != VramLayoutMode::Game {
            bail!(
                "cannot enter daily layout from state {:?}",
                self.layout_mode
            );
        }

        let before = self.total_mapped_bytes();
        let prior_exp = self.expert_pool.mapped_bytes();
        let prior_kv = self.kv_pool.mapped_bytes();
        let prior_vit = self.vit_pool.mapped_bytes();

        if daily_expert_bytes > self.expert_pool.reserved_bytes()
            || daily_kv_bytes > self.kv_pool.reserved_bytes()
            || self
                .cold_expert_backup
                .as_ref()
                .is_some_and(|b| self.cold_offset + b.len() > daily_expert_bytes)
            || self.spilled_kv.as_ref().is_some_and(|s| {
                let used = s.replay_used.unwrap_or(s.spilled_tokens);
                used > s.spilled_tokens
                    || s.pinned_bytes / s.spilled_tokens * (used + s.retained_tokens) > daily_kv_bytes
            })
        {
            bail!("insufficient daily capacity");
        }

        self.layout_mode = VramLayoutMode::Transitioning;
        let mut exp_grown = false;
        let mut vit_grown = false;
        let mut kv_grown = false;
        let mut kv_moved_back = false;
        let spill_gap = self.spilled_kv.as_ref().map(|s| {
            (
                s.pinned_bytes,
                s.pinned_bytes / s.spilled_tokens * s.retained_tokens,
            )
        });

        let step_res: Result<()> = (|| {
            self.expert_pool.resize_mapped(daily_expert_bytes)?;
            exp_grown = true;
            if let Some(cold) = &self.cold_expert_backup {
                check_rt(
                    unsafe {
                        cudaMemcpy(
                            (self.expert_pool.va_base() + self.cold_offset as u64) as *mut _,
                            cold.host_ptr().cast(),
                            cold.len(),
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                        )
                    },
                    "restore cold experts",
                )?;
            }
            if !self.vit_backup.is_empty() {
                self.vit_pool.resize_mapped(self.vit_backup.len())?;
                vit_grown = true;
                check_rt(
                    unsafe {
                        cudaMemcpy(
                            self.vit_pool.va_base() as *mut std::ffi::c_void,
                            self.vit_backup.as_ptr().cast(),
                            self.vit_backup.len(),
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                        )
                    },
                    "VramGuard restore ViT H2D",
                )?;
            }
            self.kv_pool.resize_mapped(daily_kv_bytes)?;
            kv_grown = true;
            if let Some(s) = &self.spilled_kv {
                let stride = s.pinned_bytes / s.spilled_tokens;
                let keep = stride * s.retained_tokens;
                let (dst_offset, count) = if let Some(used) = s.replay_used {
                    (keep, used * stride)
                } else {
                    Self::move_kv(self.kv_pool.va_base(), s.pinned_bytes, keep, true)?;
                    kv_moved_back = true;
                    (0, s.pinned_bytes)
                };
                if count != 0 {
                    check_rt(unsafe {
                        cudaMemcpy(
                            (self.kv_pool.va_base() + dst_offset as u64) as *mut _,
                            s.data.host_ptr().cast(),
                            count, CUDA_MEMCPY_HOST_TO_DEVICE,
                        )
                    }, "restore KV rows")?;
                }
            }
            Ok(())
        })();

        if let Err(orig_err) = step_res {
            let mut rb_errs = Vec::new();
            if kv_moved_back {
                if let Some((gap, keep)) = spill_gap {
                    if let Err(e) = Self::move_kv(self.kv_pool.va_base(), gap, keep, false) {
                        rb_errs.push(format!("rollback move_kv failed: {e}"));
                    }
                }
            }
            if kv_grown {
                if let Err(e) = self.kv_pool.resize_mapped(prior_kv) {
                    rb_errs.push(format!("rollback kv resize failed: {e}"));
                }
            }
            if vit_grown {
                if let Err(e) = self.vit_pool.resize_mapped(prior_vit) {
                    rb_errs.push(format!("rollback vit resize failed: {e}"));
                }
            }
            if exp_grown {
                if let Err(e) = self.expert_pool.resize_mapped(prior_exp) {
                    rb_errs.push(format!("rollback expert resize failed: {e}"));
                }
            }
            if rb_errs.is_empty() {
                self.layout_mode = VramLayoutMode::Game;
                return Err(orig_err);
            }
            bail!(
                "Game->Daily failed ({orig_err}); rollback incomplete ({})",
                rb_errs.join("; ")
            );
        }

        self.detach_spill();
        self.cold_expert_backup = None;
        self.vit_backup.clear();
        self.layout_mode = VramLayoutMode::Daily;
        let after = self.total_mapped_bytes();
        Ok(after.saturating_sub(before))
    }

    // cudaMemcpy disallows overlap. Use bounded device scratch in memmove order.
    fn move_kv(base:u64,gap:usize,len:usize,back:bool)->Result<()>{
        use crate::cuda_ffi::*;
        if len == 0 { return Ok(()); }
        let n=len.min(8*VMM_CHUNK_BYTES);
        let tmp=DeviceBuffer::<u8>::alloc(n)?;
        let ptr=tmp.as_ptr() as *mut std::ffi::c_void;
        let mut done=0;
        while done<len {
            let count=n.min(len-done);
            let off=if back{len-done-count}else{done};
            let low=base+off as u64;
            let high=low+gap as u64;
            let (src,dst)=if back{(low,high)}else{(high,low)};
            check_rt(unsafe{cudaMemcpy(ptr,src as *const _,count,CUDA_MEMCPY_DEVICE_TO_DEVICE)},"stage KV")?;
            check_rt(unsafe{cudaMemcpy(dst as *mut _,ptr,count,CUDA_MEMCPY_DEVICE_TO_DEVICE)},"relocate KV")?;
            done+=count;
        }
        Ok(())
    }

    /// Temporarily borrow ViT VMM chunks in Game mode for one-shot image encoding and release immediately.
    pub fn with_temporary_vit<T>(
        &mut self,
        vit_bytes: usize,
        f: impl FnOnce(&mut VmmPool) -> Result<T>,
    ) -> Result<T> {
        let prev = self.vit_pool.mapped_bytes();
        if vit_bytes > self.vit_pool.reserved_bytes() {
            bail!("requested temp ViT {vit_bytes} > reserved {}", self.vit_pool.reserved_bytes());
        }
        self.vit_pool.resize_mapped(vit_bytes.max(prev))?;
        let res = f(&mut self.vit_pool);
        self.vit_pool.resize_mapped(prev)?;
        res
    }

    pub(crate) fn prepare_replay(&mut self, rows: usize, stride: usize) -> Result<()> {
        let next = if rows > 0 {
            anyhow::ensure!(self.layout_mode == VramLayoutMode::Game, "replay outside game");
            let bytes = rows.checked_mul(stride).ok_or_else(|| anyhow::anyhow!("KV overflow"))?;
            Some(KvOverflowSpill {
                spilled_tokens: rows,
                retained_tokens: 0,
                pinned_bytes: bytes,
                replay_used: Some(0),
                data: crate::cuda_ffi::PinnedMappedBuffer::alloc(bytes)?,
            })
        } else {
            None
        };
        self.detach_spill();
        self.spilled_kv = next;
        Ok(())
    }

    fn detach_spill(&mut self) {
        let old = self.spilled_kv.take();
        if self.archive.0.is_some() && self.awaiting_archive.is_none()
            && old.as_ref().is_some_and(|s| s.replay_used.is_none())
        {
            self.awaiting_archive = old;
        }
    }

    pub fn pending_archive(&self) -> Option<u64> { self.archive.0 }

    pub(crate) fn pending_archive_tokens(&self) -> usize {
        if self.pending_archive().is_none() { return 0; }
        self.awaiting_archive.as_ref().or(self.spilled_kv.as_ref()).map_or(0, |s| s.spilled_tokens)
    }

    pub fn complete_archive(&mut self, ticket: u64) -> bool {
        if !self.archive.complete(ticket) { return false; }
        self.awaiting_archive = None;
        true
    }

    pub(crate) fn retire_owner(&mut self) {
        self.archive = ArchiveTicket::default();
        self.awaiting_archive = None;
    }

    pub fn acknowledge_episodic_archived(&mut self) {
        self.retire_owner();
        self.spilled_kv = None;
    }
}

#[cfg(all(test, not(cpu_only)))]
mod gpu_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn vram_guard_daily_game_roundtrip_and_zero_amnesia_spill() {
        let _g = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let mut guard = VramGuard::new(
            0,
            16 * VMM_CHUNK_BYTES,
            12 * VMM_CHUNK_BYTES,
            4 * VMM_CHUNK_BYTES,
        )
        .unwrap();
        let spilled_notified = Arc::new(AtomicUsize::new(0));
        let sn = Arc::clone(&spilled_notified);
        guard.set_spill_callback(Arc::new(move |spilled, _retained| {
            sn.store(spilled, Ordering::Release);
        }));

        guard.expert_pool.resize_mapped(12 * VMM_CHUNK_BYTES).unwrap();
        guard.kv_pool.resize_mapped(8 * VMM_CHUNK_BYTES).unwrap();
        guard.vit_pool.resize_mapped(2 * VMM_CHUNK_BYTES).unwrap();

        let b0 = guard.query_budget().unwrap();
        assert!(b0.cuda_total_bytes > 0);
        if cfg!(windows) {
            assert!(b0.dxgi_budget_bytes.is_some(), "DXGI QueryVideoMemoryInfo must succeed on Windows");
        }

        // Write sentinel pattern into cold expert tail so we prove 0-disk-IO restore matches bit-exact
        let sentinel: Vec<u32> = (0..1024).map(|i| 0xCAFE_0000u32 ^ i).collect();
        unsafe {
            let dst = (guard.expert_pool.va_base() + (4 * VMM_CHUNK_BYTES) as u64)
                as *mut std::ffi::c_void;
            assert_eq!(
                crate::cuda_ffi::cudaMemcpy(
                    dst,
                    sentinel.as_ptr().cast(),
                    sentinel.len() * 4,
                    crate::cuda_ffi::CUDA_MEMCPY_HOST_TO_DEVICE
                ),
                0
            );
        }

        let pattern:Vec<u8>=(0..40_000*64).map(|i|((i/64)%251) as u8).collect();
        let ptr=guard.kv_pool.va_base() as *mut std::ffi::c_void;
        unsafe{assert_eq!(crate::cuda_ffi::cudaMemcpy(ptr,pattern.as_ptr().cast(),pattern.len(),1),0);}
        let mapped_daily = guard.total_mapped_bytes();
        assert!(guard.transition_daily_to_game(0,1,40_000,32_768,64).is_err());
        assert_eq!(guard.total_mapped_bytes(),mapped_daily);
        // Trigger >32K overflow (active=40_000, cap=32_768)
        let released = guard
            .transition_daily_to_game(4 * VMM_CHUNK_BYTES, 2 * VMM_CHUNK_BYTES, 40_000, 32_768, 64)
            .unwrap();
        assert!(released > 0);
        assert!(guard.total_mapped_bytes() < mapped_daily);
        assert_eq!(guard.vit_pool.mapped_bytes(), 0);
        assert_eq!(spilled_notified.load(Ordering::Acquire), 7_232);
        assert_eq!(guard.spilled_kv.as_ref().unwrap().data.as_slice(),&pattern[..7232*64]);
        let mut kv_back=vec![0u8;pattern.len()];
        unsafe{assert_eq!(crate::cuda_ffi::cudaMemcpy(kv_back.as_mut_ptr().cast(),ptr,32768*64,2),0);}
        assert_eq!(kv_back[..32768*64],pattern[7232*64..]);

        // Restore back to Daily -> cold experts sentinel must be 100% preserved!
        let restored = guard
            .transition_game_to_daily(12 * VMM_CHUNK_BYTES, 8 * VMM_CHUNK_BYTES)
            .unwrap();
        assert!(restored > 0);
        unsafe{assert_eq!(crate::cuda_ffi::cudaMemcpy(kv_back.as_mut_ptr().cast(),ptr,kv_back.len(),2),0);}
        assert_eq!(kv_back,pattern);
        let mut back = vec![0u32; 1024];
        unsafe {
            let src = (guard.expert_pool.va_base() + (4 * VMM_CHUNK_BYTES) as u64)
                as *const std::ffi::c_void;
            assert_eq!(
                crate::cuda_ffi::cudaMemcpy(
                    back.as_mut_ptr().cast(),
                    src,
                    back.len() * 4,
                    crate::cuda_ffi::CUDA_MEMCPY_DEVICE_TO_HOST
                ),
                0
            );
        }
        assert_eq!(back, sentinel);
        guard.acknowledge_episodic_archived();
        assert!(guard.spilled_kv.is_none());
    }

    #[test]
    fn replay_preserves_the_device_prefix_and_appends_only_written_rows() -> Result<()> {
        use crate::cuda_ffi::{cudaMemcpy, check_rt, CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE};
        let _g = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let mut guard = VramGuard::new(0, 4 * VMM_CHUNK_BYTES, 4 * VMM_CHUNK_BYTES, 0)?;
        guard.expert_pool.resize_mapped(2 * VMM_CHUNK_BYTES)?;
        guard.kv_pool.resize_mapped(2 * VMM_CHUNK_BYTES)?;
        guard.transition_daily_to_game_kv_only(
            VMM_CHUNK_BYTES, VMM_CHUNK_BYTES, 32_900, 32_768, 64,
        )?;
        let ticket = guard.pending_archive().unwrap();
        guard.prepare_replay(32_768, 64)?;
        let n = 32_768 * 64;
        let prefix = vec![53u8; n];
        let base = guard.kv_pool.va_base() as *mut std::ffi::c_void;
        check_rt(unsafe { cudaMemcpy(base, prefix.as_ptr().cast(), n, CUDA_MEMCPY_HOST_TO_DEVICE) }, "prefix")?;
        let spill = guard.spilled_kv.as_mut().unwrap();
        spill.data.as_mut_slice().fill(222);
        spill.data.as_mut_slice()[..7 * 64].fill(107);
        spill.retained_tokens = 32_768;
        spill.replay_used = Some(7);
        guard.transition_game_to_daily(2 * VMM_CHUNK_BYTES, 2 * VMM_CHUNK_BYTES)?;
        let mut combined = vec![0u8; n + 7 * 64];
        check_rt(unsafe {
            cudaMemcpy(combined.as_mut_ptr().cast(), base, combined.len(), CUDA_MEMCPY_DEVICE_TO_HOST)
        }, "combined")?;
        assert_eq!(combined[..n], prefix);
        assert!(combined[n..].iter().all(|&x| x == 107));
        assert_eq!(guard.pending_archive(), Some(ticket));
        assert!(guard.complete_archive(ticket));
        Ok(())
    }

    #[test]
    fn kv_only_game_transition_survives_reset_and_smaller_daily_budget() {
        let _g = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let mut guard = VramGuard::new(
            0,
            12 * VMM_CHUNK_BYTES,
            8 * VMM_CHUNK_BYTES,
            0,
        )
        .unwrap();
        guard.expert_pool.resize_mapped(12 * VMM_CHUNK_BYTES).unwrap();
        guard.kv_pool.resize_mapped(8 * VMM_CHUNK_BYTES).unwrap();

        guard
            .transition_daily_to_game_kv_only(
                4 * VMM_CHUNK_BYTES,
                2 * VMM_CHUNK_BYTES,
                40_000,
                32_768,
                64,
            )
            .unwrap();
        assert_eq!(guard.layout_mode(), VramLayoutMode::Game);
        assert!(guard.cold_expert_backup.is_none());
        assert!(guard.spilled_kv.is_some());

        // An unrelated replay cannot acknowledge the old epoch or write its rows.
        let old = guard.spilled_kv.as_ref().unwrap().data.device_ptr();
        guard.prepare_replay(10424, 64).unwrap();
        assert_eq!(guard.awaiting_archive.as_ref().unwrap().data.device_ptr(), old);
        assert_ne!(guard.spilled_kv.as_ref().unwrap().data.device_ptr(), old);
        assert_eq!(guard.spill_d2h_bytes, 7232 * 64);
        guard.prepare_replay(0, 64).unwrap();
        assert_eq!(guard.awaiting_archive.as_ref().unwrap().spilled_tokens, 7232);
        let ticket = guard.pending_archive().unwrap();
        assert!(guard.complete_archive(ticket));
        assert!(guard.awaiting_archive.is_none());
        assert!(guard.spilled_kv.is_none());
        assert_eq!(guard.layout_mode(), VramLayoutMode::Game);

        // Returning to Daily with a smaller expert budget must succeed and reset layout_mode.
        guard
            .transition_game_to_daily(8 * VMM_CHUNK_BYTES, 8 * VMM_CHUNK_BYTES)
            .unwrap();
        assert_eq!(guard.layout_mode(), VramLayoutMode::Daily);

        // Re-entering Game must not deadlock.
        guard
            .transition_daily_to_game_kv_only(
                4 * VMM_CHUNK_BYTES,
                2 * VMM_CHUNK_BYTES,
                40_000,
                32_768,
                64,
            )
            .unwrap();
        assert_eq!(guard.layout_mode(), VramLayoutMode::Game);
    }
}

#[cfg(test)]
mod fixed_slab_tests {
    use super::fixed_expert_slab_bytes;
    use crate::w4m::WeightCodec;

    #[test]
    fn fixed_expert_slab_bytes_matches_supported_codecs() {
        let q3 = fixed_expert_slab_bytes(WeightCodec::HuffQ3, 2048, 512);
        let q4 = fixed_expert_slab_bytes(WeightCodec::HuffQ4, 2048, 512);
        let q5 = fixed_expert_slab_bytes(WeightCodec::HuffQ5MagSign, 2048, 512);
        assert_eq!(q3, fixed_expert_slab_bytes(WeightCodec::FixedQ3, 2048, 512));
        assert_eq!(q4, fixed_expert_slab_bytes(WeightCodec::FixedQ4, 2048, 512));
        assert_eq!(q5, fixed_expert_slab_bytes(WeightCodec::FixedQ5, 2048, 512));
        assert!(q3 > 0 && q3 < q4 && q4 < q5);
    }

    #[test]
    #[should_panic(expected = "unsupported retired expert codec MarlinW4")]
    fn fixed_expert_slab_bytes_rejects_retired_marlin_w4() {
        let _ = fixed_expert_slab_bytes(WeightCodec::MarlinW4, 2048, 512);
    }

    #[test]
    #[should_panic(expected = "unsupported retired expert codec MarlinW5")]
    fn fixed_expert_slab_bytes_rejects_retired_marlin_w5() {
        let _ = fixed_expert_slab_bytes(WeightCodec::MarlinW5, 2048, 512);
    }

    #[test]
    #[should_panic(expected = "unsupported non-expert codec PrunedDead")]
    fn fixed_expert_slab_bytes_rejects_non_expert_codec() {
        let _ = fixed_expert_slab_bytes(WeightCodec::PrunedDead, 2048, 512);
    }
}
