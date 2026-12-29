# 06. Verification Gates, Code-Review Checklist & Native Peripheral Engines

> **Verification Law**: Every CUDA kernel, SIMD path, VRAM ledger line, and latency claim is verified exclusively by real measured hardware telemetry and numeric parity tests—never by CPU mocks or paper estimates. Natural-language probe evaluation uses LLM-based review rather than heuristic Python NLP rules.

---

## 1. End-to-End Engineering Verification Gates

### 1.1 Host Contract & Pure-ASCII Hygiene
- `cargo test --workspace --locked --offline` green in `< 15 s` across all crates (`wife-core`, `wife-i18n`, `wife-mind`, `wife-services`, `wife-infer`, `wife-ui`, `wife-app`), with heavy real-model hardware benchmarks explicitly gated via `#[ignore]` (see [inference-latency.md](../inference-latency.md)).
- Zero regexes, zero programmatic NLP, and zero CJK characters or `\u{...}` escapes in any source file; all human-language strings isolated in `locales/{zh,ja,en}/*.toml`.
- `Wife.exe golden` passes 100% deterministic `SpeechContract::decode` (pure-Japanese `voice` + `voice_kana` + atomic `body`) and byte-identical rendering parity with `wife-render.exe`.
- Empty-folder portable `Wife.exe` bootstrap creates `data/{characters,his_works,mobile,recordings}/`, `config/`, `models/{brains,asr,tts,ocr,vision_semantic,embedding,foley}/`, `speakers/`, `logs/`, `cache/`, and `addons/`, launching the 5-step blank-canvas First-Launch Wizard (`Models`, `CreateCharacter`, `HerVoice`, `Voiceprint`, `Walkthrough`) with zero installer or external runtime dependencies.

### 1.2 CUDA Numeric Parity & Stochastic MTP Gates

| Check | Reference | Pass Threshold |
|---|---|---|
| `HuffQ4` & `HuffQ5MagSign` round-trip | Original 4/5-bit quantized integers | **0-bit difference (exact)** |
| Layer-0 GatedDeltaNet (`sigmoid(z)` + `1/sqrt(128)` + `h_k=h_v>>1`) Decode & Chunkwise Prefill | `golden_l0_gdn` | `max_abs_diff <= 2e-4`, `cos_sim >= 0.9999` |
| Layer-1 PLE (`16x128` hash + EOS/`248056` + signed-sqrt-sigmoid + 9-step dilated conv) | `golden_l1_ple` (12 steps) | `max_abs_diff <= 3e-4`, `cos_sim >= 0.9999` |
| Layer-3 QSA (ReLU score + `L%4` tail + `[Q\|gate]` + M-RoPE) | `golden_l3_qsa` (short/long) | `max_abs_diff <= 5e-4`, `cos_sim >= 0.9998` |
| HC-4 pre-mix + `ffn_out` 16D steering + `hc_combine` + `hyper_connection_mixer` | Official reference | `max_abs_diff <= 2e-4` |
| Masked Top-8 MoE + Gated Shared Expert (41L shared pool) | Single-task pruned routing | **Index & weight `max_diff == 0`** |
| Lossless stochastic `blk.40` MTP (`temperature > 0`) + Pending-Replay rollback | Single-step non-MTP sequence | Post-rejection 32-step logits **`max_abs_diff <= 1e-4`** |
| Unified `ActiveLoraSlots[4]` (including non-power-of-two `LPFchan` ranks) | PyTorch FP32 `W + sum s_i B_i A_i` | `max_abs_diff <= 5e-4`, 0 ms switch, zero Graph recapture |
| 27L Qwen4 ViT (`d_head=72`, standard LN+bias, Full 2D, `2x2` pre-shuffle) | `golden_vit_27l` | `cos_sim >= 0.9990` |
| Full 40L `.w4m` v2 vs. official BF16 | `golden_e2e_16tok` | `e2e_logits_cos >= 0.990`, `JS_div <= 0.02 nats` |
| `63.09 MiB` recurrent snapshot + tail-page COW rollback | Full fresh Prefill | Post-rollback 32-step logits **`max_abs_diff <= 1e-4`** |
| Native Rust `JsonSchemaFsm` + Forced-Token Fast-Forward | 200 random-temperature Aux runs | **100.0% schema validity (200/200)**, `>= 1.8x` speedup |

### 1.3 Local RTX 4070 Ti SUPER (`16,376 MiB`) Real-Hardware Gates

| Scenario | Hard VRAM & Hardware Gate (`nvidia-smi` + DXGI + PDH) | Throughput & Latency Target |
|---|---|---|
| **Daily Mode (144K, MTP On)** | `>= 1 GiB` free desktop headroom (expected `~11.3 GiB` resident, gate `<= 13,312 MiB`); WebView2 pinned to hardware iGPU (`--use-adapter-luid`) | Decode `>= 65 tok/s` (target `85–115 tok/s`); Prefill `>= 1,500 tok/s`; cold boot `<= 3.0 s` |
| **Game Mode (40K, MTP Off)** | `>= 8 GiB` free game headroom (expected `~4.9 GiB` resident, gate `<= 5,500 MiB`, **OS free VRAM `>= 10,240 MiB`**) | Decode `>= 30 tok/s` (target `40–55 tok/s`); zero WDDM TDR; Daily -> Game `cuMem` VMM switch `~80 ms` (`<= 120 ms` incl. `>32K` KV spill) |
| **Mask / Adapter Atomic Diff-Reload** | Zero VRAM leak, zero stale KV/recurrent state | `<= 1.5 s` |
| **128K Long Context** | 128K Needle-in-a-Haystack | Recall `>= 98%`, Decode slowdown `<= 15%` |
| **Process Cleanliness** | Live process list & source tree | **0 external inference or Python runtime daemons** |

### 1.4 Independent Code-Review Checklist
Read full source files (never diff-only) across `crates/wife-infer`, `crates/wife-services`, and `WifeBrain/tools/qwen4_engine/*.py`, checking:
- CUDA out-of-bounds loads and 16B `uint4` guards, SMEM bank conflicts, warp sync barriers, `cuMem` VMM leak safety;
- `Qwen4MissDoorbellEntry` memory ordering (`__threadfence_system()`, `st_release_sys_u32` / `ld_acquire_sys_u32`), WDDM `cudaStreamQuery` flushing, and non-blocking `read_globaltimer_ns()` vs. `DEFAULT_DMA_TIMEOUT_NS` timeout handling in `game_resolve_routes_kernel` (zero GPU spin-wait);
- Layer-1 PLE 9-step dilated conv and MTP Pending-Replay rollback boundaries, COW tail-page refcounts, non-preemptible `subtitle_call` liveness, and FFI `unsafe` soundness.

### 1.5 Cloud B6000 Toolchain Verification
- `setup_cloud_kernels.py` verifies Triton `conv1d(k=4)+silu` + `fla` `sigmoid` GDN forward/backward parity + QSA `EFFICIENT_ATTENTION` with zero fallback.
- `GpuPowerLock` verifies steady-state 600W physical saturation across compute phases; VM is shut down and verified `TERMINATED` immediately on completion.

---

## 2. Native Peripheral Engines Inside `Wife.exe`

Every local AI and audio component runs natively inside `Wife.exe` with zero external runtime daemons:

| Component | Active Model(s) | Native Modules | Execution Target |
|---|---|---|---|
| **Japanese Companion TTS** | `ZONOS3-Mini` (`full_mr` + Japanese LACI/steering heads) | [zonos3_tts.rs](../../crates/wife-infer/src/zonos3_tts.rs), [tts_zonos.rs](../../crates/wife-services/src/engines/tts_zonos.rs), [tts_manager.rs](../../crates/wife-services/src/outputs/voice/tts_manager.rs) | Pure CPU streaming (`0 MiB` VRAM), 44.1 kHz stereo |
| **Real-Time Audio Understanding** | `Gemma-4-E4B` Q4_0 + `mmproj` + LoRA | [audio_llm_cpu.rs](../../crates/wife-infer/src/audio_llm_cpu.rs), [gemma4_e4b.rs](../../crates/wife-services/src/engines/gemma4_e4b.rs) | Pure CPU (E-cores, AVX2/FMA, `0 MiB` VRAM) |
| **Multimodal Memory Embedding** | `EmbeddingGemma-2` BF16 (+ optional `mmproj` projector) | [embed_cpu.rs](../../crates/wife-infer/src/embed_cpu.rs), [memory_cache.rs](../../crates/wife-services/src/engines/memory_cache.rs) | Pure CPU (E-cores, AVX2/FMA cosine top-K, `0 MiB` VRAM) |
| **VAD, Speaker & Turn Endpointing** | `FireRedVAD`, `WeSpeaker CAM++` (192-D), `TurnSense v1.1`, `LiveKit Turn v0.4.1-intl` | [ort_speech.rs](../../crates/wife-services/src/engines/ort_speech.rs), [livekit_turn.rs](../../crates/wife-services/src/engines/livekit_turn.rs), [onnx_simd.rs](../../crates/wife-infer/src/onnx_simd.rs) | Pure CPU ONNX/SIMD (`0 MiB` VRAM) |
| **Dual-Tier ASR** | `SenseVoiceSmall` (streaming) + `Qwen3-ASR-0.6B` (high-accuracy) | [ort_speech.rs](../../crates/wife-services/src/engines/ort_speech.rs), [qwen3_asr.rs](../../crates/wife-services/src/engines/qwen3_asr.rs) | Pure CPU ONNX/SIMD (`0 MiB` VRAM) |
| **Audio Tagging & Speech Emotion** | `CED-Mini` + `emotion2vec+ Large` | [ced_audio.rs](../../crates/wife-services/src/engines/ced_audio.rs), [emotion2vec.rs](../../crates/wife-services/src/engines/emotion2vec.rs) | Pure CPU ONNX/SIMD (`0 MiB` VRAM) |
| **Vision Semantic & Screen OCR** | `SigLIP2 Q4` + `PP-OCRv6-Small` (det + rec) | [ort_vision.rs](../../crates/wife-services/src/engines/ort_vision.rs), [onnx_simd.rs](../../crates/wife-infer/src/onnx_simd.rs) | Pure CPU ONNX/SIMD (`0 MiB` VRAM) |
| **Acoustic Capture, AEC & Spatial DSP** | Pure-Rust Two-Path NLMS + Geigel/NCC DTD AEC, Binaural HRTF, Foley & 3-Phase Sleep ASMR | [wasapi_in.rs](../../crates/wife-services/src/drivers/wasapi_in.rs), [binaural_physics.rs](../../crates/wife-services/src/outputs/voice/binaural_physics.rs), [foley.rs](../../crates/wife-services/src/outputs/voice/foley.rs), [sleep_ambience_dsp.rs](../../crates/wife-services/src/outputs/voice/sleep_ambience_dsp.rs), [cpu_simd.rs](../../crates/wife-infer/src/cpu_simd.rs) | Real-time CPU audio thread |
| **Desktop Shell Rendering** | Native `tao` + `wry` WebView2 (`WifeSpotlightBar` + on-demand Modal) | [window/mod.rs](../../crates/wife-ui/src/window/mod.rs) | Hardware iGPU via `--use-adapter-luid` (`0 MiB` dGPU VRAM) |
