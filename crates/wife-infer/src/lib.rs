/// Shared runaway guards for native generation and exported host contracts.
pub const RUNAWAY_MAX_TOKENS: usize = 8192;
pub const RUNAWAY_MAX_CHARS: usize = 32768;

/// The prompt, cached history, images and branch prefix already occupy positions.
pub fn generation_budget(requested: usize, occupied: usize, context: usize) -> usize {
    requested.min(RUNAWAY_MAX_TOKENS).min(context.saturating_sub(occupied))
}

pub mod audio_llm_cpu;
pub mod cloud;
pub mod codec;
pub mod cpu_simd;
pub mod cuda_ffi;
pub mod dma_pipeline;
pub mod embed_cpu;
pub mod engine;
pub mod grammar;
pub mod kv_cache;
pub mod onnx_simd;
pub mod qwen4_runner;
pub mod sampler;
pub mod state;
pub mod tokenizer;
pub mod vision;
pub mod vmm;
pub mod vram_guard;
pub mod w4m;
pub mod zonos3_tts;

pub use audio_llm_cpu::{
    AudioLlmArch, AudioMelExtractor, AudioPcmRing, GgufLoraAdapter, NativeCpuAudioLlm,
};
pub use cpu_simd::{
    axpy_f32_simd, complex_mul_acc_f64_simd, complex_mul_acc_simd, complex_mul_f64_simd,
    cosine_similarity_f32_simd, detect_windows_e_core_mask, dot_f32_simd, dot_f64_simd,
    fft_radix2_inplace_simd, gelu_tanh_f32_simd, gemm_bf16_f32_par, gemm_q8_0_f32_par,
    gemv_bf16_f32_par, gemv_bf16_f32_simd, gemv_f16_f32_simd, gemv_f32_f32_simd,
    gemv_q4_0_f32_par, gemv_q4_0_f32_simd, gemv_q8_0_f32_par, gemv_q8_0_f32_simd, has_avx2_fma,
    l2_norm_f32_simd, l2_normalize_f32_inplace, layer_norm_f32_simd, ola_add_f64_simd,
    parse_e_core_mask_from_sysinfo, power_spectrum_f32_simd, rms_norm_f32_simd, silu_f32_simd,
    softmax_f32_simd, window_mul_f64_simd, ECoreThreadPool, FftPlanF32, FftPlanF64,
};
pub use embed_cpu::{
    simd_batch_cosine_top_k, simd_batch_cosine_top_k_slices, EmbedArch, GgmlDtype, GgufModel,
    NativeCpuEmbedder,
};
pub use dma_pipeline::{
    execute_diff_reload, load_expert_slabs_parallel_4t, DmaFeederStats, HotSwitchReport,
    PleMmapSource, PleStagingRing, ProMoEDoubleBufferPlanner, ProMoEExecutionPhase,
    ProMoELayerSchedule, ProMoEOverlapStats, DEFAULT_DMA_TIMEOUT_NS, DEFAULT_GAP_MERGE_BYTES,
};
#[cfg(not(cpu_only))]
pub use dma_pipeline::{DmaFeeder, ProMoECleanOffloadEngine, ProMoELayerOffloadBinding};
pub use engine::{
    ActiveLoraSlot, ActiveLoraSlots, BranchAuxResult, BranchHandle, ContextLayer,
    EmotionStateLink, LivingBrain, LivingBrainConfig, LivingStream, VramMode,
};
pub use grammar::{
    FsmCheckpoint, JsonFieldRegionCheckpoint, JsonFieldRegionTracker, JsonSchemaFsm,
};
pub use kv_cache::{KvPage, LayerPagedKv, PagedKvPool, PAGE_TOKENS};
pub use onnx_simd::{NativeOnnxSession, OnnxInput, SUPPORTED_ONNX_OPS};
pub use qwen4_runner::{load_vit_from_w4m, load_w4cv_f16, load_w4lora, Qwen4RuntimeConfig};
#[cfg(not(cpu_only))]
pub use qwen4_runner::{GpuStateSnapshot, Qwen4GpuRunner};
pub use sampler::{
    apply_min_p, compute_dry_penalties_with_breakers, distribution_from_logits_enhanced,
    sample_token, sample_token_enhanced, speculative_accept_or_resample_regional,
    AdaptiveLatbBias, DecodeFieldRegion, EdtConfig, EnhancedSamplingConfig,
    MtpRelaxedRegionConfig, RegionalSpeculativeInput, SamplerRng, SamplingConfig,
};
pub use state::{
    AnchorPool, MtpPendingReplay, RecurrentStateSnapshot, QWEN4_35B_RECURRENT_SNAPSHOT_BYTES,
};
pub use tokenizer::{Qwen4Tokenizer, SpecialTokens, StreamDecoder};
pub use vision::{
    EncodedVisionSpan, Qwen4VitConfig, Qwen4VitWeightsF32, RgbFrame, RgbFrameView,
    IMAGE_PAD_TOKEN_ID, VISION_END_TOKEN_ID, VISION_START_TOKEN_ID,
};
pub use vram_guard::{
    estimate_three_tier_residency, fixed_expert_slab_bytes, query_dxgi_video_memory_info,
    KvOverflowSpill, ThreeTierResidencyEstimate, VramBudgetReport,
};
#[cfg(not(cpu_only))]
pub use vram_guard::VramGuard;
pub use w4m::{
    ActiveUnionPlan, ExpertSlabEntry, ExpertSlabHeader, ExpertTier, ProMoERoutePartition,
    TaskId, TaskMaskTable, TensorDesc, ThreeTierExpertPlan, UnionDiff, W4CvHeader, W4LoraHeader,
    W4LoraTargetDesc, W4mFile, W4mHeader, W4mThreeTierConfig, WeightCodec,
    FLAG_HAS_TIER_METADATA, FLAG_MIXED_PRECISION_EXPERTS, TIER_PINNED_RAM_CLEAN_OFFLOAD,
    TIER_PRUNED_DEAD, TIER_VRAM_RESIDENT, W4M_FORMAT_VERSION_V1,
};
pub use zonos3_tts::{
    discover_zonos3_model_dir, estimate_zonos3_weight_bytes, load_npy_f32_1d, load_npy_i32_2d,
    query_live_free_vram_bytes, zonos3_catalog_rel_dir, zonos3_fits_live_vram, Zonos3Config,
    Zonos3ExecutionMode, Zonos3Runtime, Zonos3Stats, Zonos3SynthRequest, Zonos3VoiceAssets,
    Zonos3VoiceInfo, ZONOS3_SAMPLE_RATE,
};
