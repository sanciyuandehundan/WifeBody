# 00. Wife Native Qwen4 Engine (`wife-infer`) Architecture Overview & Roadmap

> **Document Status**: Active Technical Specification v3.1 (Aligned with the Dual-Socket Continuous Living Mind `WifeBody` runtime—zero multi-tenant server, zero HTTP/OpenAI JSON round-trips, zero external Python/C++ runtime daemons).  
> **Scope**: `WifeBody` (`crates/wife-infer`, `wife-mind`, `wife-services`, `wife-ui`, `wife-app`) and the stateless cloud PyTorch/Triton toolchain (`WifeBrain/tools/qwen4_engine/`).  
> **Core Engineering Law**: First principles, root-cause fixes, zero patches, zero backward compatibility, zero regexes, zero programmatic NLP, zero CJK in code, dedicated cloud GPU physical saturation (`600W`), and explicit local desktop/game VRAM headroom via dynamic DXGI + `cuMem` VMM.

---

## 1. Architectural Motivation

Building a deeply coupled native Rust + CUDA engine eliminates the structural defects of black-box external inference servers:

1. **Pure-Japanese Per-Task Specialization**: Companion speech runs strictly in Japanese (`her_lang = ja` only; non-Japanese companion roles are permanently retired), emitting pure Japanese `voice` + `voice_kana` with async `his_lang` host subtitles. Running a single unmasked 256-expert generalist model mixes companion speech, structured background reasoning, reflection, subtitles, and vision, causing exit-layer language interference (`L34–L39` + `lm_head`) and wasted VRAM.
2. **Operator-Level Native Wife Capabilities**: Live 16-dimensional emotion steering fused directly after `ffn_out` before `hc_combine`, runtime FP16/FP32 Multi-LoRA (`ActiveLoraSlots[4]`) without BF16 merge drift, 5-layer zero-amnesia `ContextEpochState` (`63.09 MiB` recurrent state snapshot + tail-page COW), lossless stochastic `blk.40` MTP rejection sampling (`temperature > 0`), and Windows WDDM `cuMem` VMM instant ~80 ms Daily/Game VRAM release all require direct kernel-level ownership.
3. **True VRAM Compression Without KV Degradation**: Register-fused `HuffQ4` and `HuffQ5MagSign` (zero 3-bit degradation) paired with exact FP16 Paged KV (retaining only pooled full groups `pooled_k`) preserve JSON fidelity and Japanese language purity while shrinking expert footprints drastically.
4. **Single-Copy Disk Storage & Union Slicing**: Disk stores exactly one compressed 41-layer x 256-expert `.w4m` v2 container + companion `.w4ple` (or N-gram GGUF). Boot reads only the union slice required for the active task suite (`speech_ja`, `listen`, `act`, `profile`, `reflect`, `subtitle`, `episodic_bridge`, `calculator`, `vision`); shared experts live once in VRAM with microsecond 256-bit task-mask switching.
5. **Hardware-Tailored Host-to-Device Pipelines**: Layer-1 20.5B N-gram PLE reads just `16 x 128` dims (`2.125 KiB`/token) via OS Page Cache + `64 KiB` Pinned Ring overlapped completely with Layer 0 (`0.00 ms` stall). Game-mode cold experts use a dual-track Mapped `MissDoorbell` WDDM-flushed DMA Feeder + UVA Zero-Copy streaming path for one-shot cold misses.
6. **Multi-Architecture CUDA, iGPU UI Isolation & Native Peripheral Engines**: `wife-infer` compiles across `sm_86`, `sm_89`, and `sm_120` + PTX with dynamic SM count detection, embeds native Rust engines for `ZONOS3-Mini` TTS (`zonos3_tts.rs`), CPU `Gemma-4-E4B` audio LLM (`audio_llm_cpu.rs`), CPU SIMD `EmbeddingGemma-2` (`embed_cpu.rs`), and pure CPU ONNX/SIMD speech/vision (`FireRedVAD`, `WeSpeaker CAM++`, `SenseVoiceSmall`, `Qwen3-ASR-0.6B`, `TurnSense v1.1`, `LiveKit Turn v0.4.1-intl`, `CED-Mini`, `emotion2vec+ Large`, `SigLIP2 Q4`, `PP-OCRv6-Small`), while `wife-ui` pins WebView2 rendering to a distinct hardware iGPU (`--use-adapter-luid`) and `wasapi_in.rs` runs pure-Rust Two-Path NLMS + Geigel/NCC DTD echo cancellation.

---

## 2. Six Core Architectural Laws

| # | Law | Implementation |
|---|---|---|
| 1 | **Pure-Japanese Companion Speech & Per-Task Optimal Masks** | Companion speech runs strictly in `her_lang = ja` (`voice` + `voice_kana`) with async `his_lang` subtitles. Each task (`speech_ja`, `listen`, `act`, `profile`, `reflect`, `subtitle`, `episodic_bridge`, `calculator`, `vision`) carries its own calibrated 41-layer (40 main + `blk.40` MTP) expert mask. |
| 2 | **Single Copy on Disk, Union Slicing on Boot, Single Copy in VRAM** | One `.w4m` v2 + PLE copy on disk. Boot computes the active union mask, reads coalesced 4 KB-aligned slabs, stores shared experts once in VRAM, and switches tasks in microseconds via 256-bit masks. |
| 3 | **Single-Lifeform Deeply Coupled Kernel (Zero Server / Zero HTTP)** | Direct in-process coupling inside the acyclic Dual-Socket `Wife.exe` runtime: (1) incremental token-level 5-layer `LivingStream` (zero re-tokenization, exact O(1) token counts); (2) Zero-Copy Prefix Branching (auxiliary tasks share main KV pages read-only + lightweight tail branch); (3) Speculative ASR Prefill; (4) Delivered-Token Truncation on interrupt; (5) lock-free shared atomic 16D emotion memory; (6) zero-copy `Arc<RgbFrame>` -> 27L ViT directly into L5. |
| 4 | **True VRAM Compression + Dual-Track DMA + Dynamic DXGI `cuMem` VMM** | Register-fused `HuffQ4` + `HuffQ5MagSign` (+ GPU batch unpack to `FixedQ4`/`BitplaneQ5`) + exact FP16 Paged KV + Pinned RAM `embed_tokens` + `cuMem` VMM 2 MiB physical release (~80 ms Daily <-> Game switch, `>32K` KV spill to Pinned RAM, preserving `>= 1 GiB` Daily desktop headroom and `>= 8 GiB` Game headroom). |
| 5 | **Operator-Level Wife Features + Free Speech / FSM Aux** | 16D emotion vector fused into `hc_combine` (`DEFAULT_TOTAL_L1_CAP = 7.5`); `ActiveLoraSlots[4]` zero-recapture Multi-LoRA; `63.09 MiB` recurrent snapshot + COW tail pages; lossless stochastic `blk.40` MTP; 100% free generation for Speech + native JSON Schema FSM with Forced-Token Fast-Forward for Aux; full 27L ViT + M-RoPE. |
| 6 | **Cloud Pack, Local Final Artifact, Cloud Hardware Saturation** | All BF16 base ingest, 41-layer mask calibration, Mask-Aware `.w4lora` training, and `.w4m` v2 packing execute on cloud B6000 at real 600W `power.limit` (`GpuPowerLock`); local machine pulls final artifacts only. |

---

## 3. System Architecture Diagram

```mermaid
flowchart TD
    subgraph Host["Wife.exe Single Portable Process (Acyclic Dual-Socket Living Mind)"]
        UI["wife-ui (tao + wry WebView2)\niGPU --use-adapter-luid Ghost Capsule & Modal"]
        Mind["wife-mind (4-Layer Acyclic)\ncore_types -> storage/db -> domain -> cognition"]
        Svc["wife-services (Linear bootstrap.rs DAG)\nsenses/* -> LiveWorld -> Subconscious & ContinuousMind -> outputs/*"]
        Infer["crates/wife-infer (Rust + Multi-Arch CUDA + AVX2/FMA SIMD)"]
    end

    subgraph InferDetail["wife-infer Internal Subsystems"]
        Loader["W4M v2 Union Loader + cuMem VMM Pool\n41L Union Mask + 80ms Daily/Game + >32K Spill"]
        Kernels["Multi-Arch CUDA Kernels (sm_86/89/120 + PTX)\nHuffQ4 / HuffQ5MagSign / FixedQ4-BitplaneQ5\n30x GDN(sigmoid) + 10x QSA(ReLU FP16 KV)\nHC-4 + Masked Top-8 + Stochastic blk.40 MTP"]
        DMA["Dual-Track Host-Device Pipeline\nPLE 16x128 (2.125KiB) OS Cache + 64KB Ring\nGame Mapped Doorbell DMA + Cold UVA Zero-Copy"]
        Peripherals["Wife Features + Native Peripheral Engines\n16D hc_combine / ActiveLoraSlots[4] / 27L ViT\nZONOS3-Mini / Gemma-4-E4B / EmbeddingGemma-2 / ONNX SIMD"]
    end

    subgraph Storage["Local Single-Copy Storage (AppHome / Overlays)"]
        W4M["qwen4-wife.w4m (v2) + PLE\n41L x 256e + Backbone + 27L ViT + PLE"]
        Masks["masks/*.mask.json (expert_mass)"]
        Adapters["adapters/*.w4lora (FP16/FP32)"]
        CVecs["cvecs/*.w4cv (16D Emotion Table)"]
    end

    subgraph Cloud["Cloud B6000 Toolchain (WifeBrain/tools/qwen4_engine/)"]
        Packer["pack_w4m.py + export_golden_refs.py"]
        FusedPT["Triton conv1d(k=4)+silu / fla GDN(sigmoid)\nQSA EFFICIENT_ATTENTION / GpuPowerLock"]
        Calib["calibrate_masks.py (41L)"]
        Train["train_w4lora.py (Mask-Aware + DPOP/APO-zero)"]
    end

    UI <--> Svc
    Mind --> Svc --> Infer
    Infer --> Loader & Kernels & DMA & Peripherals
    W4M & Masks & Adapters & CVecs --> Loader
    Packer -.->|Final packed artifacts only| W4M
    FusedPT --> Calib --> Train --> Packer
```

---

## 4. Specification Suite Index

Located in `docs/wife-infer-qwen4/`:

| Document | Scope |
|---|---|
| [00_architecture_overview_and_roadmap.md](00_architecture_overview_and_roadmap.md) | Architecture overview, six core laws, and current implementation status |
| [01_w4m_format_and_task_masks.md](01_w4m_format_and_task_masks.md) | 41-layer `.w4m` v2 binary layout, PLE `uint64` hash constants, Gemma `1+w` folding, native `h_k = h_v >> 1`, `HuffQ5MagSign`, `expert_mass` masks, atomic mask/adapter hot-reload, and `models_shelf.rs` contract |
| [02_cuda_kernels_and_vram_compression.md](02_cuda_kernels_and_vram_compression.md) | Exact Qwen4 41L math (HC-4, Layer-1 PLE + 9-step dilated conv, GDN `sigmoid(z)` + `1/sqrt(128)`, QSA ReLU + `[Q\|gate]`, lossless stochastic `blk.40` MTP + Pending-Replay), RTX 4070 Ti SUPER Daily/Game VRAM ledger, and `cuMem` VMM |
| [03_host_device_dma_and_prefetch_pipeline.md](03_host_device_dma_and_prefetch_pipeline.md) | PLE OS Page Cache warmup + 64 KiB Pinned Ring; Game-mode Mapped `MissDoorbell` + WDDM-flushed DMA Feeder + one-shot cold UVA Zero-Copy streaming; coalesced NVMe I/O |
| [04_living_coupling_features_and_vision_engine.md](04_living_coupling_features_and_vision_engine.md) | Single-lifeform deep coupling, 16D emotion injection into `hc_combine`, `ActiveLoraSlots[4]`, `63.09 MiB` recurrent snapshot + COW + `>32K` spill, FSM Forced-Token Fast-Forward, and 27L ViT (`d_head=72`) |
| [05_cloud_pytorch_triton_and_training_toolchain.md](05_cloud_pytorch_triton_and_training_toolchain.md) | Cloud B6000 Triton kernels (`conv1d(k=4)+silu`, `sigmoid` GDN, `EFFICIENT_ATTENTION` QSA), `GpuPowerLock`, `.w4m` v2 packer, 41L mask calibration, Mask-Aware differential-LR `.w4lora` training, and `.w4cv` extraction |
| [06_verification_gates_and_peripheral_engines.md](06_verification_gates_and_peripheral_engines.md) | End-to-end numeric parity, stochastic MTP, hardware VRAM/power/VMM verification gates, cold code-review checklist, and native peripheral engines (`ZONOS3-Mini`, `Gemma-4-E4B`, `EmbeddingGemma-2`, `onnx_simd`, `FireRedVAD`, `WeSpeaker CAM++`, `SenseVoiceSmall`/`Qwen3-ASR`, `TurnSense v1.1`, `LiveKit Turn`, `CED-Mini`, `emotion2vec+ Large`, `SigLIP2 Q4`, `PP-OCRv6-Small`) |

---

## 5. Current Implementation Status

- **Completed in `WifeBody` (`crates/wife-infer`, `wife-mind`, `wife-services`, `wife-ui`, `wife-app`)**:
  - `.w4m` v2 / `.w4lora` / `.w4cv` binary container format, `pack_w4m.py`, and Golden Reference contract suite;
  - Multi-arch CUDA (`sm_86/89/120` + PTX, dynamic SM count) 41L Qwen4 runner, `HuffQ4`/`HuffQ5MagSign`, lossless stochastic `blk.40` MTP, ~80 ms `cuMem` VMM Daily/Game switching with `>32K` KV spill, 27L ViT, 16D `hc_combine` steering, `ActiveLoraSlots[4]`, and JSON Schema FSM with Forced-Token Fast-Forward;
  - Strictly acyclic Dual-Socket Continuous Living Mind (`bootstrap.rs` DAG, 4-layer `wife-mind`, 4-layer `WifeMemory v2` with `lived_attitudes` and offline CLS consolidation, pure-Japanese `her_lang = ja` `voice` + `voice_kana` protocol);
  - Native Rust peripheral engines (`zonos3_tts.rs`, `audio_llm_cpu.rs`, `embed_cpu.rs`, `onnx_simd.rs`, `cpu_simd.rs`, `ort_speech.rs`, `ort_vision.rs`, `qwen3_asr.rs`, `ced_audio.rs`, `emotion2vec.rs`, `livekit_turn.rs`), pure-Rust WASAPI Two-Path NLMS+DTD AEC (`wasapi_in.rs`), iGPU-pinned WebView2 shell (`window/mod.rs` `--use-adapter-luid`), portable `AppHome`, and `model_downloader.rs`;
  - Cloud B6000 Triton fused kernels + `GpuPowerLock` + Mask-Aware training toolchain in `WifeBrain/tools/qwen4_engine/`.
- **Ongoing Verification & Training Track**: Maintain `<15 s` workspace test hygiene with `#[ignore]`-gated real-model suites, verify end-to-end latency and VRAM headroom on consumer GPUs (e.g., RTX 4070 Ti SUPER), and feed frozen `wife-render.exe` binaries into isolated pure-Japanese Tier-2 vocal-control training rounds.
