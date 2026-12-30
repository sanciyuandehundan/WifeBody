/// Shared runaway guards for native generation and exported host contracts.
pub const RUNAWAY_MAX_TOKENS: usize = 8192;
pub const RUNAWAY_MAX_CHARS: usize = 32768;

/// The prompt, cached history, images and branch prefix already occupy positions.
pub fn generation_budget(requested: usize, occupied: usize, context: usize) -> usize {
    requested.min(RUNAWAY_MAX_TOKENS).min(context.saturating_sub(occupied))
}

pub mod arch7_seka;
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
pub mod repeat_breaker;
pub mod sampler;
pub mod state;
pub mod tokenizer;
pub mod vision;
pub mod vmm;
pub mod vram_guard;
pub mod w4m;
pub mod zonos3_tts;

pub use arch7_seka::{
    angular_norm_preserving_rotate_cpu, apply_cvec_v2_layer_steering_cpu, apply_seka_key_edit_cpu,
    compute_bounded_surprise_prior_cpu, compute_dasc_layer_horizon,
    compute_gcad_adaptive_angle_cpu, default_axis_gcad_config, load_memory_inception_binary,
    load_seka_binary, load_w4cv_v2, memory_inception_positions, parse_memory_inception_bytes,
    parse_seka_bytes, parse_w4cv_v2_bytes, qsa_attention_l1_pin_pasta_cpu,
    rotate_memory_inception_keys_cpu, serialize_memory_inception_bytes, serialize_seka_bytes,
    serialize_w4cv_v2_bytes, GcadAxisConfig, GdnDeltaSConfig, GdnHorizonLayer, L1PrefixPinConfig,
    MemRopeCpuParams, MemoryAnchorMode, MemoryInceptionBank, MemoryInceptionLayer,
    QsaPinPastaCpuInput, SekaBundle, SekaEditRange, SekaLayerSpec, W4CvV2Bundle, W4CvV2Header,
    ANTI_ASSISTANT_AXIS, DEFAULT_GCAD_CROP_COS_MAX, DEFAULT_GCAD_CROP_COS_MIN,
    DEFAULT_GCAD_MAX_ANGLE_RAD, DEFAULT_GCAD_MAX_DELTA_RATIO, DEFAULT_PASTA_ALPHA,
    GATE_MODE_ABOVE_COS, GATE_MODE_ALWAYS, GATE_MODE_BELOW_COS, JA_LOCK_AXIS,
    MEM_INCEPTION_FLAG_NEAR_QUERY, MEM_INCEPTION_FORMAT_VERSION, MEM_INCEPTION_MAGIC,
    MEM_INCEPTION_MAX_BYTES, SEKA_FORMAT_VERSION, SEKA_MAGIC, STEERING_MODE_ANGULAR_GCAD,
    STEERING_MODE_LINEAR, W4CV_FLAG_ANGULAR_ROTATION, W4CV_FLAG_GCAD_CROPPING,
    W4CV_FLAG_HAS_ANTI_ASSISTANT, W4CV_FLAG_HAS_AXIS_META, W4CV_FLAG_HAS_JA_LOCK,
    W4CV_V1_CONTAINER_VERSION, W4CV_V2_CONTAINER_VERSION, W4CV_V2_SCHEMA_VERSION,
};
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
    EmotionStateLink, LivingBrain, LivingBrainConfig, LivingStream, SpeechStreamRequest, VramMode,
};
pub use grammar::{
    FsmCheckpoint, JsonFieldRegionCheckpoint, JsonFieldRegionTracker, JsonSchemaFsm,
};
pub use kv_cache::{KvPage, LayerPagedKv, PagedKvPool, PAGE_TOKENS};
pub use onnx_simd::{NativeOnnxSession, OnnxInput, SUPPORTED_ONNX_OPS};
pub use qwen4_runner::{load_vit_from_w4m, load_w4cv_f16, load_w4lora, Qwen4RuntimeConfig};
#[cfg(not(cpu_only))]
pub use qwen4_runner::{GpuStateSnapshot, Qwen4GpuRunner};
pub use repeat_breaker::RepeatLoopBreaker;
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
    RouterCalibrationTable, RouterLayerBatch, RouterStatsAccumulator, RouterStatsDump,
    RouterStatsDumpBuilder, RouterStatsGroup, RouterStatsPhase, TaskId, TaskMaskTable, TensorDesc,
    ThreeTierExpertPlan, UnionDiff, W4CvHeader, W4LoraHeader, W4LoraTargetDesc, W4mFile, W4mHeader,
    W4mThreeTierConfig, WeightCodec, FLAG_HAS_TIER_METADATA, FLAG_MIXED_PRECISION_EXPERTS,
    TIER_PINNED_RAM_CLEAN_OFFLOAD, TIER_PRUNED_DEAD, TIER_VRAM_RESIDENT, W4M_FORMAT_VERSION_V1,
};
pub use zonos3_tts::{
    discover_zonos3_model_dir, estimate_zonos3_weight_bytes, load_npy_f32_1d, load_npy_i32_2d,
    query_live_free_vram_bytes, zonos3_catalog_rel_dir, zonos3_fits_live_vram, Zonos3Config,
    Zonos3ExecutionMode, Zonos3Runtime, Zonos3Stats, Zonos3SynthRequest, Zonos3VoiceAssets,
    Zonos3VoiceInfo, ZONOS3_SAMPLE_RATE,
};
