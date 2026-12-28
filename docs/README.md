# WifeBody Documentation Index

| Topic | Document |
|---|---|
| Quick start, portable single-exe bootstrap & build | [WifeBody README](../README.md) |
| Dual-socket Continuous Living Mind architecture & module ownership | [Host Architecture](architecture.md) |
| 5-layer KV-cache prompt contract, pure-Japanese `voice` + `voice_kana` & offline validation | [Host Dialogue Contract](host_v43_contract_delta.md) |
| Emotional voice (`ZONOS3-Mini`), spatial presence, sleep ASMR & adult intimacy | [Emotional Audio & Spatial Design](emotional_audio_and_nsfw_asmr_design.md) |
| Local release latency & parity measurement guide | [Inference Latency Guide](inference-latency.md) |
| Native `wife-infer` `.w4m` v2 Qwen4 CUDA/SIMD engine design suite | [Engine Overview & Roadmap](wife-infer-qwen4/00_architecture_overview_and_roadmap.md) |
| Local WebSocket add-on API & mobile bridge | [Add-on API](addon_api.md) and [Mobile Companion](../mobile/README.md) |
| Licenses & third-party attributions | [ACKNOWLEDGEMENTS.md](../ACKNOWLEDGEMENTS.md), [NOTICE.md](../NOTICE.md), [LICENSE](../LICENSE) |

## Native Engine Specification Suite (`docs/wife-infer-qwen4/`)

| Document | Scope |
|---|---|
| [00_architecture_overview_and_roadmap.md](wife-infer-qwen4/00_architecture_overview_and_roadmap.md) | Architecture overview, six core laws, and delivery status |
| [01_w4m_format_and_task_masks.md](wife-infer-qwen4/01_w4m_format_and_task_masks.md) | `.w4m` v2 binary layout, 41L masks, PLE `uint64` hash constants, and `models_shelf.rs` contract |
| [02_cuda_kernels_and_vram_compression.md](wife-infer-qwen4/02_cuda_kernels_and_vram_compression.md) | Qwen4 41L math, `HuffQ4`/`HuffQ5MagSign`, stochastic `blk.40` MTP, VRAM headroom ledger, and `cuMem` VMM |
| [03_host_device_dma_and_prefetch_pipeline.md](wife-infer-qwen4/03_host_device_dma_and_prefetch_pipeline.md) | Layer-1 PLE OS Page Cache + Pinned Ring and Game-mode dual-track `MissDoorbell` DMA / UVA Zero-Copy |
| [04_living_coupling_features_and_vision_engine.md](wife-infer-qwen4/04_living_coupling_features_and_vision_engine.md) | Single-lifeform deep coupling, 16D `hc_combine` steering, `ActiveLoraSlots[4]`, `63.09 MiB` snapshots, FSM, and 27L ViT |
| [05_cloud_pytorch_triton_and_training_toolchain.md](wife-infer-qwen4/05_cloud_pytorch_triton_and_training_toolchain.md) | Cloud B6000 Triton kernels, `GpuPowerLock`, `.w4m` packer, 41L calibration, Mask-Aware `.w4lora`, and `.w4cv` |
| [06_verification_gates_and_peripheral_engines.md](wife-infer-qwen4/06_verification_gates_and_peripheral_engines.md) | Numeric parity, hardware VRAM/power/VMM verification gates, code-review checklist, and native peripheral engines |

Companion game-addon SDKs (`AddonSDKWife`) and offline training scripts live in separate companion repositories outside `WifeBody`.
