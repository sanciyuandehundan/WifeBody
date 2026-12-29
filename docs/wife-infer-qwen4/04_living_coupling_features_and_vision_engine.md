# 04. Single-Lifeform Deep Coupling, Operator-Level Features & 27L Vision Engine

> **Core Design**: Wife is one continuous living person inside the user's computer, not a stateless multi-tenant API server. `crates/wife-infer` couples directly in-process with `wife-mind` and `wife-services`—zero HTTP, zero OpenAI JSON serialization, zero duplicate auxiliary KV slots, and zero string re-tokenization.

---

## 1. Six Exclusive Benefits of Single-Lifeform Deep Coupling

| # | Coupling Point | Native Implementation |
|---|---|---|
| 1 | **Incremental Token-Level 5-Layer `LivingStream`** | L1 (invariant core), L2 (capabilities), L3 (character/profile/lived attitudes/bridge), L4 (append-only delivered history), and L5 (live scene) persist as immutable token blocks. Each turn tokenizes only newly arrived tokens with O(1) `exact_token_count()`. |
| 2 | **Zero-Copy Prefix Branching** | Auxiliary tasks (`listen`, `act`, `reflect`, `profile`, `episodic_bridge`, `calculator`) read-only share the main stream's Paged KV prefix pages and allocate only a tiny tail branch (`4,096` tokens Daily / `2,048` Game), saving `~280 MiB` VRAM and accelerating background Prefill by 5x–10x. Async `his_lang` `subtitle` runs on a lightweight 512-token prefix-free branch with `preemptible = false`. |
| 3 | **Speculative ASR Prefill** | Confirmed streaming ASR fragments (`SenseVoiceSmall` / `Qwen3-ASR-0.6B`) incrementally prefill L5 while the user is still speaking (rolling back a few tokens via tail-page COW if ASR revises), cutting perceived TTFT to ~20–40 ms. |
| 4 | **Delivered-Token Truncation on Interrupt** | `VoiceOutPipeline` ([voice_out/mod.rs](../../crates/wife-services/src/outputs/voice/voice_out/mod.rs)) reports the exact last spoken token boundary; on barge-in or interrupt, the engine restores the anchor in ~2.5 ms and commits strictly what was actually delivered. |
| 5 | **Atomic Shared 16D Emotion Memory (`EmotionStateLink`)** | `wife-mind::Emotions` and `SubconsciousAttention` ([subconscious.rs](../../crates/wife-services/src/mind_loop/subconscious.rs)) share `Arc<[AtomicU32; 16]>` (`f32` bits) directly with GPU stepping so mid-turn mood shifts (e.g., sleep ASMR wind-down or rising arousal) apply immediately on the very next token. |
| 6 | **Zero-Copy `Arc<RgbFrame>` -> 27L ViT -> L5** | Raw memory-resident `RgbFrame` buffers pass straight into GPU preprocessing + 27-layer ViT + Spatial Merger and inject vision patch tokens directly into L5 with zero JPEG/Base64 round-trips. |

---

## 2. Live 16-Dimensional Emotion Steering (`hc_combine` Fusion)

- Aligns 1:1 with `wife_mind::steering::CANONICAL_EMOTIONS_16` ([steering.rs](../../crates/wife-mind/src/domain/steering.rs)) and `DEFAULT_TOTAL_L1_CAP = 7.5` (overridable via `BrainManifest.total_l1_cap`):
  `["love", "longing", "happy", "shy", "excited", "relaxed", "aroused", "aggrieved", "worried", "anxious", "scared", "sad", "frustrated", "sleepy", "puzzled", "angry"]`.
- Stored as a single `.w4cv` file covering 17 layers (`L12..=L28 x 16 x 2048 FP16`, **`1.06 MiB`** VRAM).
- **Exact Injection Site**: Never inject before `hc_pre_mix` (which rescales through RMSNorm). Instead, compose `delta_l = sum_k s[k] * V_steer[l][k]` (`68 KiB`, `< 1.5 us`) and fuse `cur = ffn_out + delta_l` directly inside `qwen4_hc_combine_steer_f16` immediately after MoE + Gated Shared Expert output and prior to the `2.0 * sigmoid(inject[c])` 4-stream scatter—zero extra kernel launches.
- Auxiliary structured requests (`listen`, `act`, `profile`, `reflect`, `subtitle`, `calculator`) set `StepParams.steer_enabled = 0`.

---

## 3. Unified `ActiveLoraSlots[4]` Runtime Multi-LoRA

- All `.w4lora` adapters (`A`/`B` matrices) remain **FP16 resident with FP32 accumulation** (~85 MiB total), eliminating BF16 offline-merge quantization drift.
- Fixed device table `ActiveLoraSlots[4]` holds up to 4 concurrent `(adapter_ptr, rank <= 64, scale_f32)` entries, supporting arbitrary non-power-of-two ranks (such as `LPFchan` analytical `lm_head` Japanese purity LoRAs).
- Switching adapter combinations across requests (e.g., `[speech_ja, lpfchan_ja]` vs. `[listen]` vs. `[subtitle]` vs. `[]`) costs **0 ms with zero CUDA Graph recapture**.

---

## 4. `ContextEpochState` (`63.09 MiB` Snapshot, Tail-Page COW & Preemption)

- **Complete Recurrent State Snapshot (`63.09 MiB` in Pinned RAM, `0 MiB` VRAM)**:
  - 30L GDN FP32 state `S`: `60.00 MiB`
  - 30L GDN `conv1d(k=4)` 3-step state: `2.81 MiB`
  - Layer-1 PLE 9-step dilated conv (`k=4, d=3, 8192ch` FP32): `288 KiB`
  - Last 2 token IDs (for PLE 2/3-gram continuity) + partial 4-token QSA tail `k_idx` (0..3) + logical page table (~16 KiB).
- **4-Slot `AnchorPool` (`252 MiB` Pinned RAM) + Tail-Page COW**: Anchor 0 caches the `L1+L2+L3` prefix; Anchors 1..3 rotate across the last 3 committed turns. Partial shared tail pages (`< 16` tokens) copy-on-write (`16 KiB`) on mutation, guaranteeing rollback parity `<= 1e-4` in `~2.5 ms`.
- **Preemption & Non-Preemptible Subtitles**: Background tasks (`listen`, `act`, `profile`, `reflect`, `episodic_bridge`) run with `preemptible = true` and yield within `< 15 ms` when the user speaks. Async `his_lang` `subtitle_call()` runs with `task_id = "subtitle"` and `preemptible = false` so live subtitles never stall or cancel mid-utterance.

---

## 5. Free Speech Generation + Native Rust JSON Schema FSM ([grammar.rs](../../crates/wife-infer/src/grammar.rs))

- **Strict Channel Separation**: Primary Japanese companion dialogue (`Speech`, `req.schema == None`) runs **100% unconstrained free generation** to unlock lossless stochastic `blk.40` MTP. All structured auxiliary channels use native Rust `JsonSchemaFsm` (precompiled `248,320-bit = 31 KiB` legal-token bitmask fused into sampling; never set `presence_penalty > 0` or `repeat_penalty > 1.0`).
- **Forced-Token Fast-Forward (2.0x–2.5x Aux Speedup)**: Whenever the FSM has exactly one legal next token (JSON punctuation/keys), Rust collects all `K` forced tokens immediately, skips MTP, and advances KV/GDN in one `M = K + 1` batch forward pass.
- **MTP Synergy**: Lightweight `FsmCheckpoint` (`< 50 ns` copy) rolls back cleanly alongside Pending-Replay whenever an MTP draft token is rejected.

---

## 6. Native 27-Layer Qwen4 Vision Engine ([vision.rs](../../crates/wife-infer/src/vision.rs))

Consumes memory-resident `RgbFrame` directly via [qwen4_vision_kernels.cu](../../crates/wife-infer/cuda/qwen4_vision_kernels.cu):
1. **`2x2` Spatial Patch Pre-Shuffle**: Aligns to 32 px grid (`patch_size=16, spatial_merge_size=2, temporal_patch_size=2`, single image duplicated to 2 frames) inside the GPU normalize kernel.
2. **Position Embedding Interpolation**: Exact `bilinear` (`align_corners=True`) interpolation from `48x48` (`2304`) base grid + 2D Vision RoPE.
3. **Standard LayerNorm + Bias & Full 2D Attention**: All 27 layers (`hidden=1152, heads=16, intermediate=4304, gelu_pytorch_tanh`) use standard biased LayerNorm and full 2D attention.
4. **Native `d_head = 72` FlashAttention-2**: Dedicated padded-tile (`80`/`96`) FA2 kernel masking tail lanes so non-power-of-two head dims never fall back to naive attention.
5. **In-Place M-RoPE Injection**: Spatial Merger (`4608 -> 2048`) replaces `<|image_pad|>` (`248056`) embeddings between `<|vision_start|>` (`248053`) and `<|vision_end|>` (`248054`) with 3D `(pos_t, pos_h, pos_w)` positions. Daily mode keeps ViT VRAM-resident (`350 MiB`); Game mode offloads ViT to Pinned RAM (`0 MiB`) and streams it temporarily (~15 ms) via VMM only when seeing an image.

---

## 7. Host Integration & Pure-ASCII / Zero-Regex Contract

- **In-Process Kernel ([brain_native/mod.rs](../../crates/wife-services/src/engines/brain_native/mod.rs))**: Owns `Arc<Mutex<wife_infer::LivingBrain>>`, `EmotionStateLink`, `LiveWorld` views, and `VoiceOutPipeline` delivered-token callbacks inside the linear acyclic `bootstrap.rs` DAG. All external inference server wrappers and HTTP round-trips are permanently removed.
- **Zero-Regex, Zero-Programmatic-NLP, Zero-CJK Contract**: [acting.rs](../../crates/wife-mind/src/cognition/acting.rs), [reflection.rs](../../crates/wife-mind/src/cognition/reflection.rs), [snapshot.rs](../../crates/wife-mind/src/cognition/snapshot.rs), and [protocol.rs](../../crates/wife-mind/src/core_types/protocol.rs) validate structured JSON fields (e.g., `"action"`, `"voice_kana"`, `"body"`, plan/profile IDs, timestamps) strictly through typed Rust structural/numeric checks—zero regexes and zero CJK characters anywhere in source code. All localized text lives strictly in `locales/{zh,ja,en}/*.toml`.
