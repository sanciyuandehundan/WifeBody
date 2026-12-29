//! Safe RAII wrappers for CUDA 13.2 Runtime, Driver VMM APIs, Pinned Mapped RAM (UVA),
//! and FFI bindings to `qwen4_text_kernels.cu`, `qwen4_moe_kernels.cu`, and
//! `qwen4_vision_kernels.cu`.

use std::ffi::c_void;
#[cfg(not(cpu_only))]
use std::marker::PhantomData;
use std::ptr;

use anyhow::{bail, Result};

pub type CudaStreamRaw = *mut c_void;
pub type CudaEventRaw = *mut c_void;
pub type CudaGraphRaw = *mut c_void;
pub type CudaGraphExecRaw = *mut c_void;
pub type CUdeviceptr = u64;
pub type CUmemGenericAllocationHandle = u64;

pub const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;
pub const CUDA_HOST_ALLOC_DEFAULT: u32 = 0x00;
pub const CUDA_HOST_ALLOC_MAPPED: u32 = 0x02;
pub const CUDA_EVENT_DISABLE_TIMING: u32 = 0x02;
pub const CUDA_STREAM_NON_BLOCKING: u32 = 0x01;
pub const CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL: i32 = 1;
pub const CUDA_ERROR_NOT_READY: i32 = 600;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Qwen4LogitBlock {
    pub deltas: [f32; 256],
    pub count: u32,
    pub runner_up_delta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen4RestoreRange {
    pub dst: *mut f32,
    pub src: *const f32,
    pub count: usize,
}

/// Exact 64B cache-line aligned device-host shared doorbell matching `Qwen4MissDoorbellEntry`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen4MissDoorbellEntry {
    pub seq_no: u32,
    pub layer: u32,
    pub promote_count: u32,
    pub tick: u32,
    pub expert_ids: [i32; 8],
    pub lru_slots: [i16; 8],
}

/// Exact 64B cache-line aligned Copy Engine completion flag matching `Qwen4DmaDoneEntry`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen4DmaDoneEntry {
    pub done_seq: u32,
    pub status: u32,
    pub transferred: u32,
    pub _pad: [u32; 13],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen4GameCacheState {
    pub table: *mut i16,
    pub owners: *mut i16,
    pub streak: *mut u8,
    pub counters: *mut u32,
    pub submitted: *mut u64,
    pub timed_out: *mut u32,
}

/// Exact 256B fixed-address GPU parameter block matching `Qwen4StepParams`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct Qwen4StepParams {
    pub token_ids: [i32; 4],
    pub pos_t: [i32; 4],
    pub pos_h: [i32; 4],
    pub pos_w: [i32; 4],
    pub seq_pos: i32,
    pub m_tokens: i32,
    pub task_mask_idx: i32,
    pub steer_enabled: i32,
    pub lora_active_count: i32,
    pub lora_rank: [i32; 4],
    pub lora_scale: [f32; 4],
    pub cvec_scales: [f32; 16],
    pub use_vision_embed: i32,
    pub router_temp_ptr: u64,
    pub routed_scale_ptr: u64,
    pub qsa_pin_blocks: i32,
    pub deltas_enabled: i32,
    pub deltas_weight_cap: f32,
    pub deltas_inv_scale: f32,
    pub cvec_v2_mode: i32,
    pub cvec_v2_num_channels: i32,
    pub cvec_v2_global_max_rad: f32,
    pub cvec_v2_total_l1_cap: f32,
    pub qsa_l1_token_end: i32,
    pub qsa_pasta_alpha: f32,
    pub _pad: [i32; 4],
}

impl Default for Qwen4StepParams {
    fn default() -> Self {
        Self {
            token_ids: [0; 4],
            pos_t: [0; 4],
            pos_h: [0; 4],
            pos_w: [0; 4],
            seq_pos: 0,
            m_tokens: 1,
            task_mask_idx: 0,
            steer_enabled: 0,
            lora_active_count: 0,
            lora_rank: [0; 4],
            lora_scale: [0.0; 4],
            cvec_scales: [0.0; 16],
            use_vision_embed: 0,
            router_temp_ptr: 0,
            routed_scale_ptr: 0,
            qsa_pin_blocks: 0,
            deltas_enabled: 0,
            deltas_weight_cap: 0.0,
            deltas_inv_scale: 1.0,
            cvec_v2_mode: 0,
            cvec_v2_num_channels: 0,
            cvec_v2_global_max_rad: 0.0,
            cvec_v2_total_l1_cap: 0.0,
            qsa_l1_token_end: 0,
            qsa_pasta_alpha: 0.0,
            _pad: [0; 4],
        }
    }
}

unsafe impl bytemuck::Zeroable for Qwen4MissDoorbellEntry {}
unsafe impl bytemuck::Pod for Qwen4MissDoorbellEntry {}
const _: () = assert!(std::mem::size_of::<Qwen4MissDoorbellEntry>() == 64);
unsafe impl bytemuck::Zeroable for Qwen4DmaDoneEntry {}
unsafe impl bytemuck::Pod for Qwen4DmaDoneEntry {}
const _: () = assert!(std::mem::size_of::<Qwen4DmaDoneEntry>() == 64);
unsafe impl bytemuck::Zeroable for Qwen4StepParams {}
unsafe impl bytemuck::Pod for Qwen4StepParams {}
const _: () = assert!(std::mem::size_of::<Qwen4StepParams>() == 256);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen4LoraSlot {
    pub a: *const u16,
    pub b: *const u16,
    pub rank: i32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Qwen4ProjectionSlot {
    pub a: *const u16,
    pub b_t: *const u16,
    pub rank: i32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen4Projection {
    pub weights: *const c_void,
    pub slots: [Qwen4ProjectionSlot; 4],
    pub q6: i32,
    pub count: i32,
    pub scratch: *mut f32,
    pub scratch_bytes: usize,
    pub panels: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen4Arch7QsaOpts {
    pub seka_u_pos: *const f32,
    pub seka_u_neg: *const f32,
    pub seka_gain_pos: *const f32,
    pub seka_gain_neg: *const f32,
    pub seka_rank_pos: i32,
    pub seka_rank_neg: i32,
    pub seka_prefix_tokens: i32,
    pub pin_prefix_blocks: i32,
    pub pasta_token_end: i32,
    pub pasta_alpha: f32,
    pub gdn_block_drift: *const f32,
    pub deltas_weight_cap: f32,
    pub deltas_inv_scale: f32,
    pub mem_k_pre_rope: *const f32,
    pub mem_k_virt_rot: *const f32,
    pub mem_v_slots: *const f32,
    pub mem_k_rot_scratch: *mut f32,
    pub mem_num_slots: i32,
    pub mem_near_query: i32,
    pub mem_attn_scale: f32,
}

impl Default for Qwen4Arch7QsaOpts {
    fn default() -> Self {
        Self {
            seka_u_pos: ptr::null(),
            seka_u_neg: ptr::null(),
            seka_gain_pos: ptr::null(),
            seka_gain_neg: ptr::null(),
            seka_rank_pos: 0,
            seka_rank_neg: 0,
            seka_prefix_tokens: 0,
            pin_prefix_blocks: 0,
            pasta_token_end: 0,
            pasta_alpha: 0.0,
            gdn_block_drift: ptr::null(),
            deltas_weight_cap: 0.0,
            deltas_inv_scale: 1.0,
            mem_k_pre_rope: ptr::null(),
            mem_k_virt_rot: ptr::null(),
            mem_v_slots: ptr::null(),
            mem_k_rot_scratch: ptr::null_mut(),
            mem_num_slots: 0,
            mem_near_query: 0,
            mem_attn_scale: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen4GcadAxisParam {
    pub gate_mode: i32,
    pub gate_threshold: f32,
    pub gate_slope: f32,
    pub max_angle_rad: f32,
    pub crop_cos_min: f32,
    pub crop_cos_max: f32,
    pub max_delta_ratio: f32,
    pub emo_slot: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen4QsaPinPastaTestParams {
    pub m: i32,
    pub seq_pos_base: i32,
    pub layer: i32,
    pub nh: i32,
    pub nk: i32,
    pub d: i32,
    pub ratio: i32,
    pub keep: i32,
    pub stride: i32,
    pub pin_blocks: i32,
    pub pasta_token_end: i32,
    pub pasta_alpha: f32,
}

const _: () = assert!(std::mem::size_of::<Qwen4GcadAxisParam>() == 32);

unsafe impl bytemuck::Zeroable for Qwen4GcadAxisParam {}
unsafe impl bytemuck::Pod for Qwen4GcadAxisParam {}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen4SekaEditParams {
    pub layer: i32,
    pub seq_pos_base: i32,
    pub m_tokens: i32,
    pub prefix_tokens: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub rank_pos: i32,
    pub rank_neg: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen4GdnDriftParams {
    pub m_tokens: i32,
    pub nk: i32,
    pub nv: i32,
    pub head_dim: i32,
    pub reset_accum: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen4MemInceptionRopeParams {
    pub n_kv_heads: i32,
    pub num_slots: i32,
    pub head_dim: i32,
    pub rotary_dim: i32,
    pub sec_h: i32,
    pub sec_w: i32,
    pub near_query: i32,
    pub fixed_anchor: i32,
    pub step_ti: i32,
    pub theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen4CvecV2SteerParams {
    pub m_tokens: i32,
    pub num_channels: i32,
    pub hidden: i32,
    pub global_max_angle_rad: f32,
    pub total_l1_cap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen4ProMoESubsetIo {
    pub x: *const f32,
    pub top_weights: *const f32,
    pub eff_ptrs: *const *const u8,
    pub codebooks_lut: *const u8,
    pub y_out: *mut f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen4ProMoESubsetParams {
    pub slot_mask: u32,
    pub unpack_first: i32,
    pub overwrite: i32,
    pub quantize_x: i32,
    pub hidden: i32,
    pub inter: i32,
    pub top_k: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen4EnhancedSampleIo {
    pub logits: *const f32,
    pub allowed_mask: *const u64,
    pub history_mask: *const u64,
    pub latb_foreign_mask: *const u64,
    pub dry_ids: *const i32,
    pub dry_vals: *const f32,
    pub out_id: *mut i32,
    pub scratch_u32: *mut u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen4EnhancedSampleParams {
    pub vocab: i32,
    pub dry_count: i32,
    pub top_k: i32,
    pub edt_enabled: i32,
    pub presence_penalty: f32,
    pub repeat_penalty: f32,
    pub latb_confidence_margin: f32,
    pub latb_soft_penalty: f32,
    pub temperature: f32,
    pub min_p: f32,
    pub top_p: f32,
    pub edt_min_temp: f32,
    pub edt_max_temp: f32,
    pub edt_low_entropy: f32,
    pub edt_high_entropy: f32,
    pub rand_u: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen4MoeWorkspace {
    pub h_act: *mut f32,
    pub y_tmp: *mut f32,
    pub sh_gate: *mut f32,
    pub sh_up: *mut f32,
    pub sh_scale: *mut f32,
    pub router_logits: *mut f32,
    pub staging_base: *mut u8,
    pub staging_stride: usize,
    pub host_base: u64,
    pub host_end: u64,
    pub all_slab_sizes: *const u32,
    pub effective_ptrs: *mut *const u8,
    pub num_experts: i32,
    pub x_q8: *mut c_void,
    pub h_q8: *mut c_void,
    pub unpack_scratch: *mut u8,
    pub unpack_stride: usize,
}

/// Strictly 16 MiB (8,388,608 FP16 elements) shared weight unpack scratch for Step 4 TC Prefill.
pub const QWEN4_TC_W_F16_ELEMS: usize = 8 * 1024 * 1024;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen4TcMatrix {
    pub q6: usize,
    pub half_data: usize,
    pub elements: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen4TcWorkspace {
    pub cublas_handle: *mut c_void,
    pub w_f16_scratch: *mut u16,
    pub w_f16_elems: usize,
    pub x_f16_scratch: *mut u16,
    pub x_f16_elems: usize,
    pub hc_up_tmp: *mut f32,
    pub gdn_o_raw: *mut f32,
    pub qsa_ik_raw: *mut f32,
    pub qsa_scores: *mut f32,
    pub qsa_ids: *mut i32,
    pub moe_grp_counts: *mut i32,
    pub moe_grp_offsets: *mut i32,
    pub moe_active_eids: *mut i32,
    pub moe_active_offs: *mut i32,
    pub moe_active_cnts: *mut i32,
    pub moe_n_active: *mut i32,
    pub moe_sorted_pair: *mut i32,
    pub moe_sorted_wt: *mut f32,
    pub moe_h_f16: *mut u16,
    pub moe_eff_ptrs: *mut *const u8,
    pub moe_cold_scratch: *mut u8,
    pub moe_cold_stride: usize,
    pub max_cold_slots: i32,
    pub moe_cold_ids: *mut i32,
    pub slab_bytes: *const u32,
    pub staging: *mut u8,
    pub staging_stride: usize,
    pub moe_cold_counter: *mut i32,
    pub max_m: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub active_bound: i32,
    pub moe_pair_y: *mut f32,
    pub matrices: *const Qwen4TcMatrix,
    pub matrix_count: usize,
}

#[cfg(not(cpu_only))]
pub struct CublasHandle {
    raw: *mut c_void,
}

#[cfg(not(cpu_only))]
unsafe impl Send for CublasHandle {}

#[cfg(not(cpu_only))]
impl CublasHandle {
    pub fn new() -> Result<Self> {
        let mut raw: *mut c_void = ptr::null_mut();
        let rc = unsafe { qwen4_tc_cublas_create(&mut raw) };
        if rc != 0 || raw.is_null() {
            bail!("cublasCreate_v2 failed with code {rc}");
        }
        Ok(Self { raw })
    }
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }
}

#[cfg(not(cpu_only))]
impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = qwen4_tc_cublas_destroy(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

impl Default for Qwen4LoraSlot {
    fn default() -> Self {
        Self {
            a: ptr::null(),
            b: ptr::null(),
            rank: 0,
            scale: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUmemLocation {
    pub type_: i32, // 1 = CU_MEM_LOCATION_TYPE_DEVICE
    pub id: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUmemAllocationProp {
    pub type_: i32,          // 1 = CU_MEM_ALLOCATION_TYPE_PINNED
    pub requested_handle_types: i32, // 0 = NONE
    pub location: CUmemLocation,
    pub win32_handle_meta_data: *mut c_void,
    pub alloc_flags: CUmemAllocFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CUmemAllocFlags {
    pub compression_type: u8,
    pub gpu_direct_rdma_capable: u8,
    pub usage: u16,
    pub reserved: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUmemAccessDesc {
    pub location: CUmemLocation,
    pub flags: i32, // 3 = CU_MEM_ACCESS_FLAGS_PROT_READWRITE
}

#[cfg(not(cpu_only))]
extern "C" {
    // CUDA Runtime
    pub fn cudaGetDeviceCount(count: *mut i32) -> i32;
    pub fn cudaSetDevice(device: i32) -> i32;
    pub fn cudaFree(dev_ptr: *mut c_void) -> i32;
    pub fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
    pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
    pub fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: i32,
        stream: CudaStreamRaw,
    ) -> i32;
    pub fn cudaMemsetAsync(dev_ptr: *mut c_void, value: i32, count: usize, stream: CudaStreamRaw) -> i32;
    pub fn cudaHostAlloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> i32;
    pub fn cudaFreeHost(ptr: *mut c_void) -> i32;
    pub fn cudaHostGetDevicePointer(p_device: *mut *mut c_void, p_host: *mut c_void, flags: u32) -> i32;
    pub fn cudaStreamCreate(stream: *mut CudaStreamRaw) -> i32;
    pub fn cudaStreamCreateWithFlags(stream: *mut CudaStreamRaw, flags: u32) -> i32;
    pub fn cudaStreamDestroy(stream: CudaStreamRaw) -> i32;
    pub fn cudaStreamSynchronize(stream: CudaStreamRaw) -> i32;
    pub fn cudaStreamQuery(stream: CudaStreamRaw) -> i32;
    pub fn cudaStreamWaitEvent(stream: CudaStreamRaw, event: CudaEventRaw, flags: u32) -> i32;
    pub fn cudaStreamBeginCapture(stream: CudaStreamRaw, mode: i32) -> i32;
    pub fn cudaStreamEndCapture(stream: CudaStreamRaw, graph: *mut CudaGraphRaw) -> i32;
    pub fn cudaGraphInstantiate(
        graph_exec: *mut CudaGraphExecRaw,
        graph: CudaGraphRaw,
        flags: u64,
    ) -> i32;
    pub fn cudaGraphLaunch(graph_exec: CudaGraphExecRaw, stream: CudaStreamRaw) -> i32;
    pub fn cudaGraphExecDestroy(graph_exec: CudaGraphExecRaw) -> i32;
    pub fn cudaGraphDestroy(graph: CudaGraphRaw) -> i32;
    pub fn cudaEventCreate(event: *mut CudaEventRaw) -> i32;
    pub fn cudaEventCreateWithFlags(event: *mut CudaEventRaw, flags: u32) -> i32;
    pub fn cudaEventDestroy(event: CudaEventRaw) -> i32;
    pub fn cudaEventRecord(event: CudaEventRaw, stream: CudaStreamRaw) -> i32;
    pub fn cudaEventSynchronize(event: CudaEventRaw) -> i32;
    pub fn cudaEventQuery(event: CudaEventRaw) -> i32;
    pub fn cudaEventElapsedTime(ms: *mut f32, start: CudaEventRaw, end: CudaEventRaw) -> i32;
    pub fn cudaDeviceSynchronize() -> i32;
    pub fn cudaGetErrorString(error: i32) -> *const std::os::raw::c_char;

    // CUDA Driver API (for cuMem VMM)
    pub fn cuInit(flags: u32) -> i32;
    pub fn cuDeviceGet(device: *mut i32, ordinal: i32) -> i32;
    #[cfg(windows)]
    pub fn cuDeviceGetLuid(luid: *mut u8, device_node_mask: *mut u32, device: i32) -> i32;
    pub fn cuMemGetAllocationGranularity(
        granularity: *mut usize,
        prop: *const CUmemAllocationProp,
        option: i32, // 0 = MINIMUM, 1 = RECOMMENDED
    ) -> i32;
    pub fn cuMemAddressReserve(
        ptr: *mut CUdeviceptr,
        size: usize,
        alignment: usize,
        addr: CUdeviceptr,
        flags: u64,
    ) -> i32;
    pub fn cuMemAddressFree(ptr: CUdeviceptr, size: usize) -> i32;
    pub fn cuMemCreate(
        handle: *mut CUmemGenericAllocationHandle,
        size: usize,
        prop: *const CUmemAllocationProp,
        flags: u64,
    ) -> i32;
    pub fn cuMemMap(ptr: CUdeviceptr, size: usize, offset: usize, handle: CUmemGenericAllocationHandle, flags: u64) -> i32;
    pub fn cuMemSetAccess(ptr: CUdeviceptr, size: usize, desc: *const CUmemAccessDesc, count: usize) -> i32;
    pub fn cuMemUnmap(ptr: CUdeviceptr, size: usize) -> i32;
    pub fn cuMemRelease(handle: CUmemGenericAllocationHandle) -> i32;
    pub fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> i32;

    // Text kernels
    pub fn qwen4_rms_norm_f32(
        x: *const f32,
        weight: *const f32,
        out: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_hc_pre_mix_f32(
        res_hc: *const f32,
        hc_norm: *const f32,
        w_down: *const f32,
        w_up: *const f32,
        w_inject: *const f32,
        mixed_out: *mut f32,
        inject_out: *mut f32,
        t: i32,
        hc: i32,
        d: i32,
        hc_lr: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_hc_combine_steer_f32(
        res_hc: *mut f32,
        block_out: *const f32,
        inject: *const f32,
        steer_delta: *const f32,
        steer_enabled: i32,
        t: i32,
        hc: i32,
        d: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_fuse_steer_vectors_f16(
        table: *const u16,
        scales: *const f32,
        out_deltas: *mut f32,
        num_layers: i32,
        num_emotions: i32,
        hidden: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_ple_gather_q8_0_f32(
        ple_table_q8: *const u8,
        row_ids: *const u64,
        ple_emb_out: *mut f32,
        t: i32,
        n_heads: i32,
        head_dim: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_ple_layer1_f32(
        res_hc_in: *const f32,
        ple_emb: *const f32,
        w_key: *const f32,
        w_value: *const f32,
        norm_key: *const f32,
        norm_query: *const f32,
        norm_conv: *const f32,
        conv1d_w: *const f32,
        conv_hist: *mut f32,
        res_hc_out: *mut f32,
        gate_out: *mut f32,
        t: i32,
        hc: i32,
        d: i32,
        dilation: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_deltanet_step_f32state(
        x: *const f32,
        w_qkv: *const f32,
        w_z: *const f32,
        w_a: *const f32,
        w_b: *const f32,
        w_out: *const f32,
        conv1d_w: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        norm_w: *const f32,
        state: *mut f32,
        conv_state: *mut f32,
        y_out: *mut f32,
        t: i32,
        hidden: i32,
        nk: i32,
        nv: i32,
        d: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_deltanet_chunkwise_prefill(
        x: *const f32,
        w_qkv: *const f32,
        w_z: *const f32,
        w_a: *const f32,
        w_b: *const f32,
        w_out: *const f32,
        conv1d_w: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        norm_w: *const f32,
        state: *mut f32,
        conv_state: *mut f32,
        y_out: *mut f32,
        t: i32,
        hidden: i32,
        nk: i32,
        nv: i32,
        d: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_qsa_attention_f32(
        x: *const f32,
        pos_3d: *const i32,
        w_q: *const f32,
        w_k: *const f32,
        w_v: *const f32,
        w_o: *const f32,
        q_norm: *const f32,
        k_norm: *const f32,
        idx_qk_proj: *const f32,
        idx_q_norm: *const f32,
        idx_k_norm: *const f32,
        y_out: *mut f32,
        pooled_k_out: *mut f32,
        idx_scores_last_out: *mut f32,
        t: i32,
        hidden: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_dim: i32,
        compress_ratio: i32,
        budget: i32,
        rotary_dim: i32,
        theta: f32,
        sec_h: i32,
        sec_w: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_qsa_paged_decode_f16(
        q_rot: *const f32,
        gate: *const f32,
        k_pages: *const *const u16,
        v_pages: *const *const u16,
        selected_blocks: *const i32,
        num_sel_blocks: i32,
        tail_start_tok: i32,
        total_len: i32,
        page_tokens: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        ctx_gated_out: *mut f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_mtp_eh_proj_f32(
        res_hc: *const f32,
        embed_tok: *const f32,
        hnorm_w: *const f32,
        enorm_w: *const f32,
        eh_proj_w: *const f32,
        out_hc: *mut f32,
        t: i32,
        hc: i32,
        d: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_hc_pre_mix_f32_ws(
        res_hc: *const f32,
        hc_norm: *const f32,
        w_down: *const f32,
        w_up: *const f32,
        w_inject: *const f32,
        mixed_out: *mut f32,
        inject_out: *mut f32,
        scratch_xn: *mut f32,
        scratch_lo: *mut f32,
        t: i32,
        hc: i32,
        d: i32,
        hc_lr: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_hc_pre_mix_q6k_ws(
        res_hc: *const f32,
        hc_norm: *const f32,
        w_down: *const c_void,
        w_down_q6: i32,
        w_up: *const c_void,
        w_up_q6: i32,
        w_inject: *const f32,
        mixed_out: *mut f32,
        inject_out: *mut f32,
        scratch_xn: *mut f32,
        scratch_lo: *mut f32,
        t: i32,
        hc: i32,
        d: i32,
        hc_lr: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
        res_hc: *mut f32,
        prev_block_out: *const f32,
        prev_inject: *const f32,
        prev_steer_delta: *const f32,
        step_params: *const c_void,
        hc_norm: *const f32,
        w_down: *const c_void,
        w_down_q6: i32,
        w_up: *const c_void,
        w_up_q6: i32,
        w_inject_f16: *const u16,
        mixed_out: *mut f32,
        inject_out: *mut f32,
        scratch_xn: *mut f32,
        scratch_xn_q8: *mut c_void,
        scratch_lo: *mut f32,
        scratch_lo_q8: *mut c_void,
        t: i32,
        hc: i32,
        d: i32,
        hc_lr: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_gdn_qkvzab_proj_q8(
        x: *const f32,
        x_q8: *const c_void,
        w_qkv: *const c_void,
        qkv_q6: i32,
        w_z: *const c_void,
        z_q6: i32,
        w_a: *const c_void,
        a_q6: i32,
        w_b: *const c_void,
        b_q6: i32,
        qkv_out: *mut f32,
        z_out: *mut f32,
        a_out: *mut f32,
        b_out: *mut f32,
        m: i32,
        hidden: i32,
        c_dim: i32,
        v_dim: i32,
        nv: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_gdn_core_d128_q8(
        qkv: *const f32,
        z: *const f32,
        a: *const f32,
        b: *const f32,
        conv1d_w: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        norm_w: *const f32,
        state: *mut f32,
        conv_state: *mut f32,
        conv_out: *mut f32,
        o_raw_tmp: *mut f32,
        gated_out: *mut f32,
        gated_q8_out: *mut c_void,
        t: i32,
        nk: i32,
        nv: i32,
        d: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_gdn_core_d128_q8_m2_snap(
        qkv: *const f32,
        z: *const f32,
        a: *const f32,
        b: *const f32,
        conv1d_w: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        norm_w: *const f32,
        state: *mut f32,
        conv_state: *mut f32,
        snap_state: *mut f32,
        snap_conv_state: *mut f32,
        conv_out: *mut f32,
        o_raw_tmp: *mut f32,
        gated_out: *mut f32,
        gated_q8_out: *mut c_void,
        nk: i32,
        nv: i32,
        d: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_ple_layer1_q6k_ws_m2_snap(
        res_hc_in: *const f32,
        ple_emb: *const f32,
        w_key: *const c_void,
        w_key_q6: i32,
        w_value: *const c_void,
        w_value_q6: i32,
        norm_key: *const f32,
        norm_query: *const f32,
        norm_conv: *const f32,
        conv1d_w: *const f32,
        conv_hist: *mut f32,
        snap_conv_hist: *mut f32,
        res_hc_out: *mut f32,
        gate_out: *mut f32,
        gated_buf: *mut f32,
        normed_buf: *mut f32,
        val_buf: *mut f32,
        hc: i32,
        d: i32,
        ple_width: i32,
        dilation: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_fixed_slab_bytes(codec: i32, hidden: i32, inter: i32) -> usize;

    pub fn qwen4_quantize_q8_1(
        x: *const f32,
        out_q8: *mut c_void,
        nb: i32,
        batch: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_q6k_gemv_from_q8(
        w_q6k: *const u8,
        x_q8: *const c_void,
        y: *mut f32,
        m: i32,
        rows: i32,
        cols: i32,
        scale: f32,
        apply_silu: i32,
        add_inplace: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_unpack_huff_to_fixed_batch(
        src_ptrs: *const *const u8,
        dst_ptrs: *const *mut u8,
        codebooks_lut: *const u8,
        count: i32,
        hidden: i32,
        inter: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_unpack_huff_to_fixed_single(
        src_slab: *const u8,
        dst_fixed: *mut u8,
        codebooks_lut: *const u8,
        hidden: i32,
        inter: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_fixed_moe_fused_ws(
        x: *const f32,
        top_experts: *const i32,
        top_weights: *const f32,
        slab_ptrs: *const *const u8,
        codebooks_lut: *const u8,
        sh_gate_w: *const c_void,
        sh_gate_q6: i32,
        sh_up_w: *const c_void,
        sh_up_q6: i32,
        sh_down_w: *const c_void,
        sh_down_q6: i32,
        sh_gate_inp: *const f32,
        y_out: *mut f32,
        ws: Qwen4MoeWorkspace,
        layer_idx: i32,
        t: i32,
        hidden: i32,
        inter: i32,
        top_k: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_fixed_moe_fused_m2_union_ws(
        x: *const f32,
        top_experts: *const i32,
        top_weights: *const f32,
        slab_ptrs: *const *const u8,
        sh_gate_w: *const c_void,
        sh_gate_q6: i32,
        sh_up_w: *const c_void,
        sh_up_q6: i32,
        sh_down_w: *const c_void,
        sh_down_q6: i32,
        sh_gate_inp: *const f32,
        y_out: *mut f32,
        ws: Qwen4MoeWorkspace,
        hidden: i32,
        inter: i32,
        top_k: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_qsa_step_kv_f16_fast_m2_snap(
        x: *const f32,
        x_q8: *const c_void,
        sp: *const Qwen4StepParams,
        w_q: Qwen4Projection,
        w_k: Qwen4Projection,
        w_v: Qwen4Projection,
        w_o: Qwen4Projection,
        q_norm: *const f32,
        k_norm: *const f32,
        idx_qk_proj_f16: *const u16,
        idx_q_norm: *const f32,
        idx_k_norm: *const f32,
        kv_rows: *const u64,
        layer: i32,
        raw_idx_k_tail: *mut f32,
        snap_raw_idx_k_tail: *mut f32,
        pooled_k_cache: *mut u16,
        y_out: *mut f32,
        workspace: *mut f32,
        split_ws: *mut f32,
        ctx_q8: *mut c_void,
        max_seq: i32,
        hidden: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_dim: i32,
        compress_ratio: i32,
        budget: i32,
        rotary_dim: i32,
        theta: f32,
        sec_h: i32,
        sec_w: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_qsa_step_kv_f16_fast(
        x: *const f32,
        x_q8: *const c_void,
        sp: *const Qwen4StepParams,
        w_q: Qwen4Projection,
        w_k: Qwen4Projection,
        w_v: Qwen4Projection,
        w_o: Qwen4Projection,
        q_norm: *const f32,
        k_norm: *const f32,
        idx_qk_proj_f16: *const u16,
        idx_q_norm: *const f32,
        idx_k_norm: *const f32,
        kv_rows: *const u64,
        layer: i32,
        raw_idx_k_tail: *mut f32,
        pooled_k_cache: *mut u16,
        y_out: *mut f32,
        workspace: *mut f32,
        split_ws: *mut f32,
        ctx_q8: *mut c_void,
        m: i32,
        max_seq: i32,
        hidden: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_dim: i32,
        compress_ratio: i32,
        budget: i32,
        rotary_dim: i32,
        theta: f32,
        sec_h: i32,
        sec_w: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_qsa_prefill_kv_f16_fast(
        x: *const f32,
        sp: *const Qwen4StepParams,
        seq_pos_base: i32,
        rope_pos_base: i32,
        w_q: Qwen4Projection,
        w_k: Qwen4Projection,
        w_v: Qwen4Projection,
        w_o: Qwen4Projection,
        q_norm: *const f32,
        k_norm: *const f32,
        idx_qk_proj_f16: *const u16,
        idx_q_norm: *const f32,
        idx_k_norm: *const f32,
        kv_rows: *const u64,
        layer: i32,
        raw_idx_k_tail: *mut f32,
        pooled_k_cache: *mut u16,
        y_out: *mut f32,
        workspace: *mut f32,
        m: i32,
        max_seq: i32,
        hidden: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_dim: i32,
        compress_ratio: i32,
        budget: i32,
        rotary_dim: i32,
        theta: f32,
        sec_h: i32,
        sec_w: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_ple_layer1_f32_ws(
        res_hc_in: *const f32,
        ple_emb: *const f32,
        w_key: *const f32,
        w_value: *const f32,
        norm_key: *const f32,
        norm_query: *const f32,
        norm_conv: *const f32,
        conv1d_w: *const f32,
        conv_hist: *mut f32,
        res_hc_out: *mut f32,
        gate_out: *mut f32,
        gated_buf: *mut f32,
        normed_buf: *mut f32,
        t: i32,
        hc: i32,
        d: i32,
        ple_width:i32,
        dilation: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_ple_layer1_q6k_ws(
        res_hc_in: *const f32,
        ple_emb: *const f32,
        w_key: *const c_void,
        w_key_q6: i32,
        w_value: *const c_void,
        w_value_q6: i32,
        norm_key: *const f32,
        norm_query: *const f32,
        norm_conv: *const f32,
        conv1d_w: *const f32,
        conv_hist: *mut f32,
        res_hc_out: *mut f32,
        gate_out: *mut f32,
        gated_buf: *mut f32,
        normed_buf: *mut f32,
        val_buf: *mut f32,
        t: i32,
        hc: i32,
        d: i32,
        ple_width: i32,
        dilation: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_deltanet_step_f32state_ws(
        x: *const f32,
        w_qkv: *const f32,
        w_z: *const f32,
        w_a: *const f32,
        w_b: *const f32,
        w_out: *const f32,
        conv1d_w: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        norm_w: *const f32,
        state: *mut f32,
        conv_state: *mut f32,
        y_out: *mut f32,
        ws_qkv: *mut f32,
        ws_conv_out: *mut f32,
        ws_z: *mut f32,
        ws_a: *mut f32,
        ws_b: *mut f32,
        ws_gated: *mut f32,
        t: i32,
        hidden: i32,
        nk: i32,
        nv: i32,
        d: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    // MoE / Quant / LoRA kernels
    pub fn qwen4_router_masked_top8(
        hidden_states: *const f32,
        gate_weight: *const f32,
        mask_u64x4: *const u64,
        global_to_slot: *const i16,
        out_expert_ids: *mut i32,
        out_pool_slots: *mut i16,
        out_weights: *mut f32,
        t: i32,
        hidden: i32,
        num_experts: i32,
        top_k: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_q6k_gemv_gemm(
        w_q6k: *const u8,
        x: *const f32,
        y: *mut f32,
        t: i32,
        rows: i32,
        cols: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_marlin_w4_w5_moe_fused(
        x: *const f32,
        top_experts: *const i32,
        top_weights: *const f32,
        slab_ptrs: *const *const u8,
        sh_gate_w: *const f32,
        sh_up_w: *const f32,
        sh_down_w: *const f32,
        sh_gate_inp: *const f32,
        y_out: *mut f32,
        t: i32,
        hidden: i32,
        inter: i32,
        top_k: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_huff_q4_q5magsign_moe_fused(
        x: *const f32,
        top_experts: *const i32,
        top_weights: *const f32,
        slab_ptrs: *const *const u8,
        codebooks_lut: *const u8,
        sh_gate_w: *const f32,
        sh_up_w: *const f32,
        sh_down_w: *const f32,
        sh_gate_inp: *const f32,
        y_out: *mut f32,
        t: i32,
        hidden: i32,
        inter: i32,
        top_k: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_huff_decode_matrix_i8(
        huff_bytes: *const u8,
        sign_bytes: *const u8,
        lut_128: *const u8,
        row_huff_offs: *const u32,
        row_sign_offs: *const u32,
        out_i8: *mut i8,
        rows: i32,
        cols: i32,
        codec: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_lora_multi_add_f16(
        x: *const f32,
        y: *mut f32,
        slots_host: *const Qwen4LoraSlot,
        active_count: i32,
        t: i32,
        in_dim: i32,
        out_dim: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_any_codec_moe_fused(
        x: *const f32,
        top_experts: *const i32,
        top_weights: *const f32,
        slab_ptrs: *const *const u8,
        codebooks_lut: *const u8,
        sh_gate_w: *const f32,
        sh_up_w: *const f32,
        sh_down_w: *const f32,
        sh_gate_inp: *const f32,
        y_out: *mut f32,
        t: i32,
        hidden: i32,
        inter: i32,
        top_k: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_shared_expert_add_ws(
        x: *const f32,
        sh_gate_w: *const c_void,
        sh_gate_q6: i32,
        sh_up_w: *const c_void,
        sh_up_q6: i32,
        sh_down_w: *const c_void,
        sh_down_q6: i32,
        sh_gate_inp: *const f32,
        y_inout: *mut f32,
        ws: Qwen4MoeWorkspace,
        m: i32,
        hidden: i32,
        inter: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_moe_stage_daily_ws(
        top_experts: *const i32,
        top_weights: *const f32,
        slab_ptrs: *const *const u8,
        ws: Qwen4MoeWorkspace,
        layer_idx: i32,
        ti: i32,
        top_k: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_moe_gate_up_daily_ws(
        x: *const f32,
        top_experts: *const i32,
        top_weights: *const f32,
        eff_ptrs: *const *const u8,
        codebooks_lut: *const u8,
        ws: Qwen4MoeWorkspace,
        ti: i32,
        hidden: i32,
        inter: i32,
        top_k: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_moe_down_daily_ws(
        top_experts: *const i32,
        top_weights: *const f32,
        slab_ptrs: *const *const u8,
        eff_ptrs: *const *const u8,
        codebooks_lut: *const u8,
        ws: Qwen4MoeWorkspace,
        ti: i32,
        hidden: i32,
        inter: i32,
        top_k: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_moe_reduce_daily_ws(
        y_out: *mut f32,
        ws: Qwen4MoeWorkspace,
        ti: i32,
        hidden: i32,
        top_k: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_any_codec_moe_fused_ws(
        x: *const f32,
        top_experts: *const i32,
        top_weights: *const f32,
        slab_ptrs: *const *const u8,
        codebooks_lut: *const u8,
        sh_gate_w: *const c_void,
        sh_gate_q6: i32,
        sh_up_w: *const c_void,
        sh_up_q6: i32,
        sh_down_w: *const c_void,
        sh_down_q6: i32,
        sh_gate_inp: *const f32,
        y_out: *mut f32,
        ws: Qwen4MoeWorkspace,
        layer_idx: i32,
        t: i32,
        hidden: i32,
        inter: i32,
        top_k: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_promoe_compute_subset_ws(
        io: Qwen4ProMoESubsetIo,
        ws: Qwen4MoeWorkspace,
        params: Qwen4ProMoESubsetParams,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_game_resolve_routes(
        state: Qwen4GameCacheState,
        request: *mut Qwen4MissDoorbellEntry,
        done: *const Qwen4DmaDoneEntry,
        ids: *const i32,
        slots: *const *const u8,
        original: *const *const u8,
        resolved: *mut *const u8,
        layer: i32, num_experts: i32, hot: i32, k_lru: i32, m: i32, top_k: i32,
        timeout_ns: u64, stream: CudaStreamRaw,
    ) -> i32;

    // DMA / Graph-capturable end-to-end 41-layer kernels
    pub fn qwen4_embed_broadcast_hc_step_f32(
        embed_table: *const f32,
        sp: *const Qwen4StepParams,
        vision_override: *const f32,
        out_hc: *mut f32,
        m: i32,
        hc: i32,
        hidden: i32,
        vocab_size: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_embed_lookup_f32(
        embed_table: *const f32,
        sp: *const Qwen4StepParams,
        out_emb: *mut f32,
        m: i32,
        hidden: i32,
        vocab_size: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_ple_dequant_staged_q8_0_f32(
        staged_q8: *const u8,
        ple_emb_out: *mut f32,
        t: i32,
        n_heads: i32,
        head_dim: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_fuse_steer_step_f16(
        table: *const u16,
        sp: *const Qwen4StepParams,
        out_deltas: *mut f32,
        num_layers: i32,
        hidden: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_hc_combine_steer_step_f32(
        res_hc: *mut f32,
        block_out: *const f32,
        inject: *const f32,
        steer_delta: *const f32,
        sp: *const Qwen4StepParams,
        m: i32,
        hc: i32,
        d: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_router_step_top8(
        hidden_states: *const f32,
        gate_weight: *const f32,
        all_task_masks: *const u64,
        sp: *const Qwen4StepParams,
        layer_idx: i32,
        num_layers: i32,
        out_expert_ids: *mut i32,
        out_weights: *mut f32,
        m: i32,
        hidden: i32,
        num_experts: i32,
        top_k: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_router_step_top8_ws(
        hidden_states: *const f32,
        gate_weight: *const u16,
        all_task_masks: *const u64,
        all_router_bias: *const u16,
        sp: *const Qwen4StepParams,
        router_logits_ws: *mut f32,
        done_cnt: *mut i32,
        layer_idx: i32,
        num_layers: i32,
        out_expert_ids: *mut i32,
        out_weights: *mut f32,
        m: i32,
        hidden: i32,
        num_experts: i32,
        top_k: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_project_group(
        matrices: *const Qwen4Projection, outputs: *const *mut f32, widths: *const i32,
        count: i32, sp: *const Qwen4StepParams, x: *const f32, m: i32, cols: i32,
        stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_projection_panel_bytes() -> usize;
    pub fn qwen4_pack_projection(
        raw: *const u8, dst: *mut u8, blocks: usize, stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_project(w:Qwen4Projection,x:*const f32,y:*mut f32,sp:*const Qwen4StepParams,
        m:i32,cols:i32,rows:i32,stream:CudaStreamRaw)->i32;
    pub fn qwen4_shared_expert_proj_add_ws(
        x: *const f32,
        sh_gate: Qwen4Projection,
        sh_up: Qwen4Projection,
        sh_down: Qwen4Projection,
        sh_gate_inp: *const f32,
        sh_gate_buf: *mut f32,
        sh_up_buf: *mut f32,
        sh_down_buf: *mut f32,
        sh_scale_buf: *mut f32,
        y_inout: *mut f32,
        sp: *const Qwen4StepParams,
        m: i32,
        hidden: i32,
        inter: i32,
        stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_qsa_step_kv_f16(
        x: *const f32,
        sp: *const Qwen4StepParams,
        w_q: Qwen4Projection,
        w_k: Qwen4Projection,
        w_v: Qwen4Projection,
        w_o: Qwen4Projection,
        q_norm: *const f32,
        k_norm: *const f32,
        idx_qk_proj: *const f32,
        idx_q_norm: *const f32,
        idx_k_norm: *const f32,
        kv_rows:*const u64,
        layer:i32,
        raw_idx_k_tail: *mut f32,
        pooled_k_cache: *mut u16,
        y_out: *mut f32,
        workspace: *mut f32,
        m: i32,
        max_seq: i32,
        hidden: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_dim: i32,
        compress_ratio: i32,
        budget: i32,
        rotary_dim: i32,
        theta: f32,
        sec_h: i32,
        sec_w: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_qsa_prefill_kv_f16(
        x: *const f32,
        sp: *const Qwen4StepParams,
        seq_pos_base: i32,
        rope_pos_base: i32,
        w_q: Qwen4Projection,
        w_k: Qwen4Projection,
        w_v: Qwen4Projection,
        w_o: Qwen4Projection,
        q_norm: *const f32,
        k_norm: *const f32,
        idx_qk_proj: *const f32,
        idx_q_norm: *const f32,
        idx_k_norm: *const f32,
        kv_rows: *const u64,
        layer: i32,
        raw_idx_k_tail: *mut f32,
        pooled_k_cache: *mut u16,
        y_out: *mut f32,
        workspace: *mut f32,
        m: i32,
        max_seq: i32,
        hidden: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_dim: i32,
        compress_ratio: i32,
        budget: i32,
        rotary_dim: i32,
        theta: f32,
        sec_h: i32,
        sec_w: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_linear_f32(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        m: i32,
        in_dim: i32,
        out_dim: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_lora_step_add_f16(
        x: *const f32,
        y: *mut f32,
        a_ptrs: *const *const u16,
        b_ptrs: *const *const u16,
        sp: *const Qwen4StepParams,
        m: i32,
        in_dim: i32,
        out_dim: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_copy_f32(src: *const f32, dst: *mut f32, count: i32, stream: CudaStreamRaw) -> i32;
    pub fn qwen4_add_inplace_f32(dst: *mut f32, src: *const f32, count: i32, stream: CudaStreamRaw) -> i32;
    pub fn qwen4_logit_support(
        logits: *const f32, vocab: i32, scratch: *mut c_void,
        mapped: *mut Qwen4LogitBlock, stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_argmax_rows_f32(
        logits: *const f32,
        out_ids: *mut i32,
        m: i32,
        vocab: i32,
        part_vals: *mut f32,
        part_ids: *mut i32,
        stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_restore_ranges(
        ranges: *const Qwen4RestoreRange, n: i32, result: *const i32, stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_mtp_decide(
        rows: *mut u32, draft: i32, accept_u: f32, sample_u: f32,
        result: *mut i32, stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_sample_token_f32(
        logits: *const f32,
        vocab: i32,
        allowed_mask: *const u64,
        history_mask: *const u64,
        presence_penalty: f32,
        repeat_penalty: f32,
        dry_ids: *const i32,
        dry_vals: *const f32,
        dry_count: i32,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        rand_u: f32,
        out_id: *mut i32,
        scratch_u32: *mut u32,
        stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_sample_token_f32_enhanced(
        io: Qwen4EnhancedSampleIo,
        params: Qwen4EnhancedSampleParams,
        stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_router_logits_f16(
        hidden_states: *const f32,
        gate_weight: *const u16,
        out_logits: *mut f32,
        m: i32,
        hidden: i32,
        num_experts: i32,
        stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_dequant_q6k_to_f32(w_q6k: *const u8, out_f32: *mut f32, rows: i32, cols: i32, stream: CudaStreamRaw) -> i32;

    // Vision kernels
    pub fn qwen4_vit_preprocess_rgb24(
        rgb24: *const u8,
        patches_out: *mut f32,
        width: i32,
        height: i32,
        patch_size: i32,
        t_patch: i32,
        merge_size: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_vit_pos_embed_bilinear_add(
        pos_embed: *const f32,
        x_in_out: *mut f32,
        side: i32,
        grid_h: i32,
        grid_w: i32,
        hidden: i32,
        merge_size: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_vit_layernorm_f32(
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_vit_rope_2d_f32(
        qkv: *mut f32,
        grid_h: i32,
        grid_w: i32,
        heads: i32,
        head_dim: i32,
        merge_size: i32,
        theta: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_vit_fa2_d72_f32(
        qkv: *const f32,
        out: *mut f32,
        n_tokens: i32,
        heads: i32,
        head_dim: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_vit_gelu_tanh_inplace(x: *mut f32, count: i32, stream: CudaStreamRaw) -> i32;

    pub fn qwen4_vit_linear_bias_f32(
        x: *const f32,
        w: *const f32,
        b: *const f32,
        y: *mut f32,
        n: i32,
        in_dim: i32,
        out_dim: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_vit_add_inplace_f32(
        a: *mut f32,
        b: *const f32,
        count: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    // Step 4 Tensor Core Prefill kernels (cuBLAS + WMMA Grouped MoE + Causal FA2 + Chunk GDN)
    pub fn qwen4_tc_unpack_matrices(
        matrices: *const Qwen4TcMatrix, count: usize, stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_tc_cublas_create(out_handle: *mut *mut c_void) -> i32;
    pub fn qwen4_tc_cublas_destroy(handle: *mut c_void) -> i32;
    pub fn qwen4_tc_f32_to_f16(
        x: *const f32,
        out: *mut u16,
        n: usize,
        stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_tc_f16_gemm(
        cublas_handle: *mut c_void,
        x_f16: *const u16,
        w_f16: *const u16,
        y_f32: *mut f32,
        m: i32,
        cols: i32,
        rows: i32,
        alpha: f32,
        beta: f32,
        y_stride: i32,
        stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_tc_q6k_gemm_from_f16x(
        tc: Qwen4TcWorkspace,
        w_q6k: *const u8,
        x_f16: *const u16,
        y_f32: *mut f32,
        m: i32,
        cols: i32,
        rows: i32,
        alpha: f32,
        beta: f32,
        y_stride: i32,
        stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_tc_q6k_gemm(
        tc: Qwen4TcWorkspace,
        w_q6k: *const u8,
        x_f32: *const f32,
        y_f32: *mut f32,
        m: i32,
        cols: i32,
        rows: i32,
        alpha: f32,
        beta: f32,
        y_stride: i32,
        stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_tc_hc_combine_and_pre_mix(
        tc: Qwen4TcWorkspace,
        res_hc: *mut f32,
        prev_block_out: *const f32,
        prev_inject: *const f32,
        prev_steer_delta: *const f32,
        step_params: *const c_void,
        hc_norm: *const f32,
        w_down: *const c_void,
        w_down_q6: i32,
        w_up: *const c_void,
        w_up_q6: i32,
        w_inject_f16: *const u16,
        mixed_out: *mut f32,
        inject_out: *mut f32,
        scratch_xn: *mut f32,
        scratch_lo: *mut f32,
        m: i32,
        hc: i32,
        d: i32,
        hc_lr: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_tc_router_top8(
        tc: Qwen4TcWorkspace,
        x: *const f32,
        gate_w_f16: *const u16,
        all_task_masks: *const u64,
        all_router_bias: *const u16,
        step_params: *const c_void,
        logits_buf: *mut f32,
        layer_idx: i32,
        num_layers: i32,
        out_ids: *mut i32,
        out_weights: *mut f32,
        m: i32,
        hidden: i32,
        num_experts: i32,
        top_k: i32,
        stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_tc_grouped_moe_fixed(
        tc: Qwen4TcWorkspace,
        x: *const f32,
        top_experts: *const i32,
        top_weights: *const f32,
        slab_ptrs: *const *const u8,
        codebooks_lut: *const u8,
        sh_gate_w: *const c_void,
        sh_gate_q6: i32,
        sh_up_w: *const c_void,
        sh_up_q6: i32,
        sh_down_w: *const c_void,
        sh_down_q6: i32,
        sh_gate_inp: *const f32,
        sh_gate_buf: *mut f32,
        sh_up_buf: *mut f32,
        sh_scale_buf: *mut f32,
        y_out: *mut f32,
        m: i32,
        hidden: i32,
        inter: i32,
        top_k: i32,
        stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_tc_gdn_prefill(
        tc: Qwen4TcWorkspace,
        x: *const f32,
        w_qkv: *const c_void,
        qkv_q6: i32,
        w_z: *const c_void,
        z_q6: i32,
        w_a: *const c_void,
        a_q6: i32,
        w_b: *const c_void,
        b_q6: i32,
        w_out: *const c_void,
        out_q6: i32,
        conv1d_w: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        norm_w: *const f32,
        state: *mut f32,
        conv_state: *mut f32,
        ws_qkv: *mut f32,
        ws_conv_out: *mut f32,
        ws_z: *mut f32,
        ws_a: *mut f32,
        ws_b: *mut f32,
        ws_gated: *mut f32,
        y_out: *mut f32,
        m: i32,
        hidden: i32,
        nk: i32,
        nv: i32,
        d: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;
    pub fn qwen4_tc_qsa_prefill_fa2(
        tc: Qwen4TcWorkspace,
        x: *const f32,
        seq_pos_base: i32,
        rope_pos_base: i32,
        w_q: *const c_void,
        q_q6: i32,
        w_k: *const c_void,
        k_q6: i32,
        w_v: *const c_void,
        v_q6: i32,
        w_o: *const c_void,
        o_q6: i32,
        q_norm: *const f32,
        k_norm: *const f32,
        idx_qk_proj_f16: *const u16,
        idx_q_norm: *const f32,
        idx_k_norm: *const f32,
        kv_rows: *const u64,
        layer: i32,
        raw_idx_k_tail: *mut f32,
        pooled_k_cache: *mut u16,
        y_out: *mut f32,
        workspace: *mut f32,
        m: i32,
        max_seq: i32,
        hidden: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_dim: i32,
        compress_ratio: i32,
        budget: i32,
        rotary_dim: i32,
        theta: f32,
        sec_h: i32,
        sec_w: i32,
        eps: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    // Arch-7 kernels: SEKA, GDN DeltaS/DASC, Memory Inception, .w4cv v2 angular+GCAD, QSA Arch-7
    pub fn qwen4_seka_edit_kv_rows_f16(
        kv_rows: *const u64,
        u_pos: *const f32,
        u_neg: *const f32,
        gain_pos: *const f32,
        gain_neg: *const f32,
        p: Qwen4SekaEditParams,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_seka_edit_kv_rows_step_f16(
        kv_rows: *const u64,
        u_pos: *const f32,
        u_neg: *const f32,
        gain_pos: *const f32,
        gain_neg: *const f32,
        sp: *const Qwen4StepParams,
        step_ti: i32,
        p: Qwen4SekaEditParams,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_seka_edit_tensor_f32(
        k_inout: *mut f32,
        u_pos: *const f32,
        u_neg: *const f32,
        gain_pos: *const f32,
        gain_neg: *const f32,
        p: Qwen4SekaEditParams,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_gdn_state_frob_norm_f32(
        state: *const f32,
        init_norms_out: *mut f32,
        nv: i32,
        head_dim: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_gdn_accum_drift_f32(
        conv_out: *const f32,
        o_raw: *const f32,
        a: *const f32,
        b: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        dasc_weights: *const f32,
        init_norms: *const f32,
        token_drift_accum: *mut f32,
        p: Qwen4GdnDriftParams,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_gdn_pool_block_drift_f32(
        token_drift_accum: *const f32,
        drift_tail: *mut f32,
        snap_drift_tail: *mut f32,
        block_drift_out: *mut f32,
        sp: *const Qwen4StepParams,
        seq_pos_base: i32,
        m_tokens: i32,
        compress_ratio: i32,
        inv_gdn_count: f32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_mem_inception_rotate_k_f32(
        k_pre_rope: *const f32,
        k_rot_out: *mut f32,
        sp: *const Qwen4StepParams,
        p: Qwen4MemInceptionRopeParams,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_cvec_v2_angular_steer_f32(
        hidden_inout: *mut f32,
        layer_unit_vecs: *const f32,
        channel_weights: *const f32,
        axis_cfgs: *const Qwen4GcadAxisParam,
        sp: *const Qwen4StepParams,
        p: Qwen4CvecV2SteerParams,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_qsa_select_blocks_arch7_test(
        base_scores: *const f32,
        gdn_block_drift: *const f32,
        deltas_weight_cap: f32,
        deltas_inv_scale: f32,
        n_blocks: i32,
        keep: i32,
        pin_blocks: i32,
        out_scores: *mut f32,
        out_ids: *mut i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_select_blocks_dynamic_sp_test(
        scores: *const f32,
        ids: *mut i32,
        sp: *const Qwen4StepParams,
        ti: i32,
        ratio: i32,
        keep: i32,
        pin_override: i32,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_qsa_l1_pin_pasta_decode_test(
        q: *const f32,
        kv_rows: *const *mut u16,
        scores: *const f32,
        ids: *mut i32,
        split_ws: *mut f32,
        ctx_split: *mut f32,
        ctx_single: *mut f32,
        ctx_dense: *mut f32,
        sp: *const Qwen4StepParams,
        p: Qwen4QsaPinPastaTestParams,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_qsa_step_kv_f16_fast_arch7(
        x: *const f32,
        x_q8: *const c_void,
        sp: *const Qwen4StepParams,
        w_q: Qwen4Projection,
        w_k: Qwen4Projection,
        w_v: Qwen4Projection,
        w_o: Qwen4Projection,
        q_norm: *const f32,
        k_norm: *const f32,
        idx_qk_proj_f16: *const u16,
        idx_q_norm: *const f32,
        idx_k_norm: *const f32,
        kv_rows: *const u64,
        layer: i32,
        raw_idx_k_tail: *mut f32,
        pooled_k_cache: *mut u16,
        y_out: *mut f32,
        workspace: *mut f32,
        split_ws: *mut f32,
        ctx_q8: *mut c_void,
        m: i32,
        max_seq: i32,
        hidden: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_dim: i32,
        compress_ratio: i32,
        budget: i32,
        rotary_dim: i32,
        theta: f32,
        sec_h: i32,
        sec_w: i32,
        eps: f32,
        arch7: *const Qwen4Arch7QsaOpts,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_qsa_step_kv_f16_fast_m2_snap_arch7(
        x: *const f32,
        x_q8: *const c_void,
        sp: *const Qwen4StepParams,
        w_q: Qwen4Projection,
        w_k: Qwen4Projection,
        w_v: Qwen4Projection,
        w_o: Qwen4Projection,
        q_norm: *const f32,
        k_norm: *const f32,
        idx_qk_proj_f16: *const u16,
        idx_q_norm: *const f32,
        idx_k_norm: *const f32,
        kv_rows: *const u64,
        layer: i32,
        raw_idx_k_tail: *mut f32,
        snap_raw_idx_k_tail: *mut f32,
        pooled_k_cache: *mut u16,
        y_out: *mut f32,
        workspace: *mut f32,
        split_ws: *mut f32,
        ctx_q8: *mut c_void,
        max_seq: i32,
        hidden: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_dim: i32,
        compress_ratio: i32,
        budget: i32,
        rotary_dim: i32,
        theta: f32,
        sec_h: i32,
        sec_w: i32,
        eps: f32,
        arch7: *const Qwen4Arch7QsaOpts,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_qsa_prefill_kv_f16_fast_arch7(
        x: *const f32,
        sp: *const Qwen4StepParams,
        seq_pos_base: i32,
        rope_pos_base: i32,
        w_q: Qwen4Projection,
        w_k: Qwen4Projection,
        w_v: Qwen4Projection,
        w_o: Qwen4Projection,
        q_norm: *const f32,
        k_norm: *const f32,
        idx_qk_proj_f16: *const u16,
        idx_q_norm: *const f32,
        idx_k_norm: *const f32,
        kv_rows: *const u64,
        layer: i32,
        raw_idx_k_tail: *mut f32,
        pooled_k_cache: *mut u16,
        y_out: *mut f32,
        workspace: *mut f32,
        m: i32,
        max_seq: i32,
        hidden: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_dim: i32,
        compress_ratio: i32,
        budget: i32,
        rotary_dim: i32,
        theta: f32,
        sec_h: i32,
        sec_w: i32,
        eps: f32,
        arch7: *const Qwen4Arch7QsaOpts,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_tc_qsa_prefill_fa2_arch7(
        tc: Qwen4TcWorkspace,
        x: *const f32,
        seq_pos_base: i32,
        rope_pos_base: i32,
        w_q: *const c_void,
        q_q6: i32,
        w_k: *const c_void,
        k_q6: i32,
        w_v: *const c_void,
        v_q6: i32,
        w_o: *const c_void,
        o_q6: i32,
        q_norm: *const f32,
        k_norm: *const f32,
        idx_qk_proj_f16: *const u16,
        idx_q_norm: *const f32,
        idx_k_norm: *const f32,
        kv_rows: *const u64,
        layer: i32,
        raw_idx_k_tail: *mut f32,
        pooled_k_cache: *mut u16,
        y_out: *mut f32,
        workspace: *mut f32,
        m: i32,
        max_seq: i32,
        hidden: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        idx_heads: i32,
        idx_dim: i32,
        compress_ratio: i32,
        budget: i32,
        rotary_dim: i32,
        theta: f32,
        sec_h: i32,
        sec_w: i32,
        eps: f32,
        arch7: *const Qwen4Arch7QsaOpts,
        stream: CudaStreamRaw,
    ) -> i32;

    pub fn qwen4_qsa_l1_pin_pasta_prefill_test(
        q_all: *const f32,
        kv_rows: *const *mut u16,
        scores: *const f32,
        ids: *mut i32,
        ctx_fa2: *mut f32,
        ctx_sparse: *mut f32,
        m: i32,
        seq_pos_base: i32,
        layer: i32,
        nh: i32,
        nk: i32,
        d: i32,
        ratio: i32,
        keep: i32,
        stride: i32,
        pin_blocks: i32,
        pasta_token_end: i32,
        pasta_alpha: f32,
        stream: CudaStreamRaw,
    ) -> i32;
}

#[cfg(not(cpu_only))]
pub fn check_rt(code: i32, ctx: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe {
        let p = cudaGetErrorString(code);
        if p.is_null() {
            "unknown CUDA error".to_string()
        } else {
            std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    bail!("CUDA error in {ctx} (code {code}): {msg}");
}

#[cfg(not(cpu_only))]
pub fn check_cu(code: i32, ctx: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    bail!("CUDA Driver error in {ctx} (code {code})");
}

#[cfg(not(cpu_only))]
pub fn init_cuda_device(ordinal: i32) -> Result<i32> {
    let mut count = 0i32;
    check_rt(unsafe { cudaGetDeviceCount(&mut count) }, "cudaGetDeviceCount")?;
    if count <= ordinal {
        bail!("CUDA device {ordinal} unavailable (found {count})");
    }
    check_rt(unsafe { cudaSetDevice(ordinal) }, "cudaSetDevice")?;
    check_cu(unsafe { cuInit(0) }, "cuInit")?;
    let mut cu_dev = 0i32;
    check_cu(unsafe { cuDeviceGet(&mut cu_dev, ordinal) }, "cuDeviceGet")?;
    Ok(cu_dev)
}

#[cfg(cpu_only)]
pub fn init_cuda_device(_ordinal: i32) -> Result<i32> {
    bail!("wife-infer built with cpu_only; CUDA unavailable")
}

#[cfg(not(cpu_only))]
pub struct CudaStream {
    raw: CudaStreamRaw,
}

#[cfg(not(cpu_only))]
unsafe impl Send for CudaStream {}


#[cfg(not(cpu_only))]
impl CudaStream {
    pub fn new() -> Result<Self> {
        let mut raw: CudaStreamRaw = ptr::null_mut();
        check_rt(unsafe { cudaStreamCreate(&mut raw) }, "cudaStreamCreate")?;
        Ok(Self { raw })
    }

    pub fn new_non_blocking() -> Result<Self> {
        let mut raw: CudaStreamRaw = ptr::null_mut();
        check_rt(
            unsafe { cudaStreamCreateWithFlags(&mut raw, CUDA_STREAM_NON_BLOCKING) },
            "cudaStreamCreateWithFlags(NON_BLOCKING)",
        )?;
        Ok(Self { raw })
    }

    pub fn raw(&self) -> CudaStreamRaw {
        self.raw
    }

    pub fn sync(&self) -> Result<()> {
        check_rt(unsafe { cudaStreamSynchronize(self.raw) }, "cudaStreamSynchronize")
    }

    /// Returns `true` if all work completed, `false` if still running.
    /// Crucially, calling `cudaStreamQuery` on Windows WDDM also FLUSHES pending Copy Engine work!
    pub fn query(&self) -> Result<bool> {
        let rc = unsafe { cudaStreamQuery(self.raw) };
        if rc == 0 {
            Ok(true)
        } else if rc == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            check_rt(rc, "cudaStreamQuery")?;
            unreachable!()
        }
    }

    pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
        check_rt(unsafe { cudaStreamWaitEvent(self.raw, event.raw, 0) }, "cudaStreamWaitEvent")
    }

    pub fn capture(&self, enqueue: impl FnOnce() -> Result<()>) -> Result<CudaGraph> {
        struct Capture<'a>(&'a CudaStream);
        impl Drop for Capture<'_> {
            fn drop(&mut self) { let _ = self.0.end_capture(); }
        }
        self.begin_capture()?;
        let guard = Capture(self);
        enqueue()?;
        std::mem::forget(guard);
        self.end_capture()
    }

    fn begin_capture(&self) -> Result<()> {
        check_rt(
            unsafe { cudaStreamBeginCapture(self.raw, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "cudaStreamBeginCapture",
        )
    }

    fn end_capture(&self) -> Result<CudaGraph> {
        let mut g: CudaGraphRaw = ptr::null_mut();
        check_rt(unsafe { cudaStreamEndCapture(self.raw, &mut g) }, "cudaStreamEndCapture")?;
        Ok(CudaGraph { raw: g })
    }
}

#[cfg(not(cpu_only))]
pub struct CudaGraph {
    raw: CudaGraphRaw,
}

#[cfg(not(cpu_only))]
unsafe impl Send for CudaGraph {}


#[cfg(not(cpu_only))]
impl CudaGraph {
    pub fn instantiate(&self) -> Result<CudaGraphExec> {
        let mut exec: CudaGraphExecRaw = ptr::null_mut();
        check_rt(
            unsafe { cudaGraphInstantiate(&mut exec, self.raw, 0) },
            "cudaGraphInstantiate",
        )?;
        Ok(CudaGraphExec { raw: exec })
    }
}

#[cfg(not(cpu_only))]
impl Drop for CudaGraph {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { cudaGraphDestroy(self.raw) };
        }
    }
}

#[cfg(not(cpu_only))]
pub struct CudaGraphExec {
    raw: CudaGraphExecRaw,
}

#[cfg(not(cpu_only))]
unsafe impl Send for CudaGraphExec {}


#[cfg(not(cpu_only))]
impl CudaGraphExec {
    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        check_rt(
            unsafe { cudaGraphLaunch(self.raw, stream.raw()) },
            "cudaGraphLaunch",
        )
    }
}

#[cfg(not(cpu_only))]
impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { cudaGraphExecDestroy(self.raw) };
        }
    }
}

#[cfg(not(cpu_only))]
impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { cudaStreamDestroy(self.raw) };
        }
    }
}

#[cfg(not(cpu_only))]
pub struct CudaEvent {
    raw: CudaEventRaw,
}

#[cfg(not(cpu_only))]
unsafe impl Send for CudaEvent {}


#[cfg(not(cpu_only))]
impl CudaEvent {
    pub fn new() -> Result<Self> {
        let mut raw: CudaEventRaw = ptr::null_mut();
        check_rt(unsafe { cudaEventCreate(&mut raw) }, "cudaEventCreate")?;
        Ok(Self { raw })
    }

    pub fn new_disable_timing() -> Result<Self> {
        let mut raw: CudaEventRaw = ptr::null_mut();
        check_rt(
            unsafe { cudaEventCreateWithFlags(&mut raw, CUDA_EVENT_DISABLE_TIMING) },
            "cudaEventCreateWithFlags",
        )?;
        Ok(Self { raw })
    }

    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        check_rt(unsafe { cudaEventRecord(self.raw, stream.raw()) }, "cudaEventRecord")
    }

    pub fn sync(&self) -> Result<()> {
        check_rt(unsafe { cudaEventSynchronize(self.raw) }, "cudaEventSynchronize")
    }

    pub fn completed(&self) -> Result<bool> {
        let rc = unsafe { cudaEventQuery(self.raw) };
        if rc == CUDA_ERROR_NOT_READY { return Ok(false); }
        check_rt(rc, "cudaEventQuery")?;
        Ok(true)
    }

    pub fn elapsed_ms(&self, end: &CudaEvent) -> Result<f32> {
        let mut ms = 0.0f32;
        check_rt(
            unsafe { cudaEventElapsedTime(&mut ms, self.raw, end.raw) },
            "cudaEventElapsedTime",
        )?;
        Ok(ms)
    }
}

#[cfg(not(cpu_only))]
impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { cudaEventDestroy(self.raw) };
        }
    }
}

/// A checked, 256-byte-aligned layout for a group of tensors with the
/// same lifetime. Only the backing allocation owns a CUDA allocation.
#[cfg(not(cpu_only))]
#[derive(Default)]
pub(crate) struct DeviceLayout {
    bytes: usize,
}

#[cfg(not(cpu_only))]
pub(crate) struct Region<T: bytemuck::Pod> {
    start: usize,
    end: usize,
    len: usize,
    _pd: PhantomData<T>,
}

#[cfg(not(cpu_only))]
impl DeviceLayout {
    pub(crate) fn bytes(&self) -> usize { self.bytes }

    pub(crate) fn reserve<T: bytemuck::Pod>(&mut self, len: usize) -> Result<Region<T>> {
        let layout = std::alloc::Layout::array::<T>(len.max(1))?;
        if layout.size() == 0 || layout.align() > 256 { bail!("invalid CUDA region alignment"); }
        let Some(start) = self.bytes.checked_add(255).map(|v| v & !255) else { bail!("CUDA region offset"); };
        let Some(end) = start.checked_add(layout.size()) else { bail!("CUDA region length"); };
        self.bytes = end;
        Ok(Region { start, end, len, _pd: PhantomData })
    }

    pub(crate) fn allocate(self, storage: &mut Option<std::sync::Arc<DeviceBuffer<u8>>>)
        -> Result<&std::sync::Arc<DeviceBuffer<u8>>> {
        // A retained region belongs to the earlier invocation even if its
        // replacement would fit in the old byte range.
        if storage.as_ref().is_none_or(|s| {
            s.len() < self.bytes || std::sync::Arc::strong_count(s) != 1
        }) {
            *storage = None;
            *storage = Some(std::sync::Arc::new(DeviceBuffer::alloc(self.bytes)?));
        }
        Ok(storage.as_ref().unwrap())
    }
}

#[cfg(not(cpu_only))]
impl<T: bytemuck::Pod> Region<T> {
    pub(crate) fn bind(self, storage: &std::sync::Arc<DeviceBuffer<u8>>) -> Result<DeviceBuffer<T>> {
        if self.end > storage.len() { bail!("CUDA region exceeds backing allocation"); }
        Ok(DeviceBuffer {
            ptr: storage.ptr.wrapping_add(self.start).cast(),
            len: self.len,
            parent: Some(storage.clone()),
        })
    }
}

#[cfg(not(cpu_only))]
pub struct DeviceBuffer<T: bytemuck::Pod> {
    ptr: *mut T,
    len: usize,
    parent: Option<std::sync::Arc<DeviceBuffer<u8>>>,
}

#[cfg(not(cpu_only))]
unsafe impl<T: bytemuck::Pod + Send> Send for DeviceBuffer<T> {}
#[cfg(not(cpu_only))]
unsafe impl<T: bytemuck::Pod + Sync> Sync for DeviceBuffer<T> {}

#[cfg(not(cpu_only))]
impl<T: bytemuck::Pod> DeviceBuffer<T> {
    pub fn alloc(len: usize) -> Result<Self> {
        let layout = std::alloc::Layout::array::<T>(len.max(1))?;
        if layout.size() == 0 || layout.align() > 256 { bail!("unsupported CUDA element layout"); }
        let bytes = layout.size();
        let mut raw: *mut c_void = ptr::null_mut();
        check_rt(unsafe { cudaMalloc(&mut raw, bytes) }, "cudaMalloc")?;
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
            parent: None,
        })
    }

    pub(crate) fn matching_group<'a>(buffers: impl Iterator<Item = &'a Self>) -> Result<Vec<Self>> {
        let mut plan = DeviceLayout::default();
        let ranges = buffers.map(|b| plan.reserve::<T>(b.len())).collect::<Result<Vec<_>>>()?;
        if ranges.is_empty() { return Ok(Vec::new()); }
        let mut allocation = None;
        let storage = plan.allocate(&mut allocation)?;
        ranges.into_iter().map(|region| region.bind(storage)).collect()
    }

    pub fn from_slice(src: &[T]) -> Result<Self> {
        let buf = Self::alloc(src.len())?;
        if !src.is_empty() {
            buf.copy_from_slice(src)?;
        }
        Ok(buf)
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn copy_from_slice(&self, src: &[T]) -> Result<()> {
        if src.len() > self.len {
            bail!("DeviceBuffer copy_from_slice overflow: {} > {}", src.len(), self.len);
        }
        let bytes = src.len() * std::mem::size_of::<T>();
        if bytes == 0 {
            return Ok(());
        }
        check_rt(
            unsafe {
                cudaMemcpy(
                    self.ptr.cast::<c_void>(),
                    src.as_ptr().cast::<c_void>(),
                    bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                )
            },
            "cudaMemcpy H2D",
        )?;
        // Drain default stream so non-blocking streams never race pageable H2D staging DMA.
        check_rt(unsafe { cudaStreamSynchronize(ptr::null_mut()) }, "cudaMemcpy H2D sync")
    }

    /// # Safety
    /// Keep the host range alive and exclusively reserved until stream completion.
    pub unsafe fn copy_from_slice_async(&self, src: &[T], stream: &CudaStream) -> Result<()> {
        unsafe { self.copy_from_slice_at_async(0, src, stream) }
    }

    /// # Safety
    /// The source must remain live and immutable until the stream completes.
    pub(crate) unsafe fn copy_from_slice_at_async(
        &self, offset: usize, src: &[T], stream: &CudaStream,
    ) -> Result<()> {
        if offset.checked_add(src.len()).is_none_or(|end| end > self.len) {
            bail!("DeviceBuffer copy_from_slice_async overflow: {offset} + {} > {}", src.len(), self.len);
        }
        let bytes = src.len() * std::mem::size_of::<T>();
        if bytes == 0 {
            return Ok(());
        }
        check_rt(
            unsafe {
                cudaMemcpyAsync(
                    self.ptr.add(offset).cast::<c_void>(),
                    src.as_ptr().cast::<c_void>(),
                    bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream.raw(),
                )
            },
            "cudaMemcpyAsync H2D",
        )
    }

    pub fn copy_from_device_async(&self, src: &DeviceBuffer<T>, stream: &CudaStream) -> Result<()> {
        let n = src.len.min(self.len);
        let bytes = n * std::mem::size_of::<T>();
        if bytes == 0 {
            return Ok(());
        }
        check_rt(
            unsafe {
                cudaMemcpyAsync(
                    self.ptr.cast::<c_void>(),
                    src.ptr.cast::<c_void>(),
                    bytes,
                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                    stream.raw(),
                )
            },
            "cudaMemcpyAsync D2D",
        )
    }

    /// # Safety
    /// Keep the host range alive and exclusively reserved until stream completion.
    pub unsafe fn to_vec_async(&self, dst: &mut [T], stream: &CudaStream) -> Result<()> {
        if dst.len() < self.len {
            bail!("DeviceBuffer to_vec_async underflow: {} < {}", dst.len(), self.len);
        }
        let bytes = self.len * std::mem::size_of::<T>();
        if bytes == 0 {
            return Ok(());
        }
        check_rt(
            unsafe {
                cudaMemcpyAsync(
                    dst.as_mut_ptr().cast::<c_void>(),
                    self.ptr.cast::<c_void>(),
                    bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream.raw(),
                )
            },
            "cudaMemcpyAsync D2H",
        )
    }

    pub fn to_vec(&self) -> Result<Vec<T>> {
        self.read_prefix(self.len)
    }

    pub fn read_prefix(&self,n:usize)->Result<Vec<T>> {
        if n>self.len {bail!("device read out of bounds");}
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut out: Vec<T> = Vec::with_capacity(n);
        let bytes = n * std::mem::size_of::<T>();
        check_rt(
            unsafe {
                cudaMemcpy(
                    out.as_mut_ptr().cast::<c_void>(),
                    self.ptr.cast::<c_void>(),
                    bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "cudaMemcpy D2H",
        )?;
        unsafe { out.set_len(n) };
        Ok(out)
    }

    pub fn zero_async(&self, stream: &CudaStream) -> Result<()> {
        let bytes = self.len * std::mem::size_of::<T>();
        if bytes == 0 {
            return Ok(());
        }
        check_rt(
            unsafe { cudaMemsetAsync(self.ptr.cast::<c_void>(), 0, bytes, stream.raw()) },
            "cudaMemsetAsync",
        )
    }
}

#[cfg(not(cpu_only))]
impl<T: bytemuck::Pod> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if self.parent.is_none() && !self.ptr.is_null() {
            unsafe { cudaFree(self.ptr.cast::<c_void>()) };
        }
    }
}

#[cfg(all(test, not(cpu_only)))]
mod layout_tests {
    use super::*;

    #[test]
    fn device_layout_aligns_mixed_types_and_rejects_overflow() -> Result<()> {
        let mut layout = DeviceLayout::default();
        let a = layout.reserve::<u8>(257)?;
        let b = layout.reserve::<u64>(3)?;
        let empty = layout.reserve::<f32>(0)?;
        assert_eq!((a.start, a.end), (0, 257));
        assert_eq!((b.start, b.end), (512, 536));
        assert_eq!((empty.start, empty.len), (768, 0));
        let bytes = layout.bytes;
        assert!(layout.reserve::<u64>(usize::MAX).is_err());
        assert_eq!(layout.bytes, bytes);
        assert!(DeviceLayout { bytes: usize::MAX }.reserve::<u8>(1).is_err());
        Ok(())
    }

    #[test]
    fn device_regions_keep_their_allocation_alive_and_isolate_reuse() -> Result<()> {
        let _guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        init_cuda_device(0)?;
        let mut storage = None;
        let mut layout = DeviceLayout::default();
        let first = layout.reserve::<u16>(3)?;
        let second = layout.reserve::<u32>(1)?;
        let owner = layout.allocate(&mut storage)?;
        let a = first.bind(owner)?;
        let b = second.bind(owner)?;
        a.copy_from_slice(&[4, 5, 6])?;
        b.copy_from_slice(&[7])?;
        assert_eq!((b.as_ptr() as usize) - (a.as_ptr() as usize), 256);
        assert!(a.copy_from_slice(&[1, 2, 3, 4]).is_err());
        assert!(DeviceLayout::default().reserve::<u32>(100)?.bind(owner).is_err());

        let mut next = DeviceLayout::default();
        let region = next.reserve::<u16>(3)?;
        let fresh = region.bind(next.allocate(&mut storage)?)?;
        fresh.copy_from_slice(&[11, 12, 13])?;
        assert_ne!(a.as_ptr(), fresh.as_ptr());
        drop(storage);
        assert_eq!(b.to_vec()?, [7]);
        drop(b);
        assert_eq!(a.to_vec()?, [4, 5, 6]);
        assert_eq!(fresh.to_vec()?, [11, 12, 13]);
        Ok(())
    }
}

/// Reusable H2D source. Only wait for the copy, never the following graph.
/// Recording the fence also covers early returns from the submitting code.
#[cfg(not(cpu_only))]
pub(crate) struct UploadSlot<T: bytemuck::Pod> {
    data: PinnedMappedBuffer<T>,
    done: CudaEvent,
    pending: bool,
}

#[cfg(not(cpu_only))]
impl<T: bytemuck::Pod> UploadSlot<T> {
    pub fn new(len: usize) -> Result<Self> {
        Ok(Self { data: PinnedMappedBuffer::alloc(len)?, done: CudaEvent::new_disable_timing()?, pending: false })
    }

    pub fn writable(&mut self) -> Result<&mut [T]> {
        if self.pending {
            self.done.sync()?;
            self.pending = false;
        }
        Ok(self.data.as_mut_slice())
    }

    pub fn submit(&mut self, n: usize, dst: &DeviceBuffer<T>, stream: &CudaStream) -> Result<()> {
        self.submit_at(n, 0, dst, stream)
    }

    pub fn submit_at(&mut self, n: usize, offset: usize, dst: &DeviceBuffer<T>, stream: &CudaStream) -> Result<()> {
        anyhow::ensure!(!self.pending && n <= self.data.len(), "invalid upload range");
        unsafe { dst.copy_from_slice_at_async(offset, &self.data.as_slice()[..n], stream)?; }
        if let Err(err) = self.done.record(stream) {
            stream.sync()?;
            return Err(err);
        }
        self.pending = true;
        Ok(())
    }

    pub fn upload(&mut self, src: &[T], dst: &DeviceBuffer<T>, stream: &CudaStream) -> Result<()> {
        anyhow::ensure!(src.len() <= self.data.len(), "upload slot overflow");
        self.writable()?[..src.len()].copy_from_slice(src);
        self.submit(src.len(), dst, stream)
    }
}

#[cfg(not(cpu_only))]
impl<T: bytemuck::Pod> Drop for UploadSlot<T> {
    fn drop(&mut self) {
        if self.pending { let _ = self.done.sync(); }
    }
}

/// Pinned host memory mapped into the CUDA unified virtual address space (UVA zero-copy).
#[cfg(not(cpu_only))]
pub struct PinnedMappedBuffer<T: bytemuck::Pod> {
    host_ptr: *mut T,
    dev_ptr: *mut T,
    len: usize,
}

#[cfg(not(cpu_only))]
unsafe impl<T: bytemuck::Pod + Send> Send for PinnedMappedBuffer<T> {}
#[cfg(not(cpu_only))]
unsafe impl<T: bytemuck::Pod + Sync> Sync for PinnedMappedBuffer<T> {}

#[cfg(not(cpu_only))]
impl<T: bytemuck::Pod> PinnedMappedBuffer<T> {
    pub fn alloc(len: usize) -> Result<Self> {
        let layout = std::alloc::Layout::array::<T>(len.max(1))?;
        if layout.size() == 0 || layout.align() > 256 { bail!("unsupported CUDA element layout"); }
        let bytes = layout.size();
        let mut hraw: *mut c_void = ptr::null_mut();
        check_rt(
            unsafe { cudaHostAlloc(&mut hraw, bytes, CUDA_HOST_ALLOC_MAPPED) },
            "cudaHostAlloc(MAPPED)",
        )?;
        let mut draw: *mut c_void = ptr::null_mut();
        let rc = unsafe { cudaHostGetDevicePointer(&mut draw, hraw, 0) };
        if rc != 0 {
            unsafe { cudaFreeHost(hraw) };
            check_rt(rc, "cudaHostGetDevicePointer")?;
        }
        unsafe { hraw.cast::<u8>().write_bytes(0, bytes) };
        Ok(Self {
            host_ptr: hraw.cast::<T>(),
            dev_ptr: draw.cast::<T>(),
            len,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.host_ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.len) }
    }

    pub fn host_ptr(&self) -> *const T {
        self.host_ptr
    }

    pub fn host_mut_ptr(&mut self) -> *mut T {
        self.host_ptr
    }

    pub fn device_ptr(&self) -> *const T {
        self.dev_ptr
    }

    pub fn device_mut_ptr(&self) -> *mut T {
        self.dev_ptr
    }
}

#[cfg(not(cpu_only))]
pub static GPU_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(not(cpu_only))]
impl<T: bytemuck::Pod> Drop for PinnedMappedBuffer<T> {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            unsafe { cudaFreeHost(self.host_ptr.cast::<c_void>()) };
        }
    }
}
