# Desktop Host Architecture

Each character has one authoritative SQLite store (`data/characters/<character>/`). Desktop, mobile, and local add-ons deliver factual observations into the same continuous living mind. Switching devices preserves shared history, ongoing concerns, emotion, and relative spatial position. Switching characters aborts in-flight turns cleanly and rebinds the character store, voice assets, sensory gates, and device policies.

## Acyclic Dual-Socket Continuous Living Mind

`WifeBody` enforces a strictly acyclic, plug-and-play **Dual-Socket Continuous Living-Mind** architecture assembled by a single linear top-down DAG in [bootstrap.rs](../crates/wife-services/src/bootstrap.rs):

```text
Config + ServicesSpec -> Engines -> Drivers -> LiveWorld -> OutputSinks
  -> Subconscious -> ContinuousMind -> Senses -> AddonServer
  -> SubconsciousPump & Bounded Schedulers
```

- **Zero `Weak` Cycles & Zero Toxic Fallbacks**: Every enabled model slot, sense, and output reports explicit `CapabilityHealth::{Active, DisabledByUser, Unavailable(reason)}`. Missing models or bind errors surface immediately rather than silently downgrading or returning fake success.
- **Strict 4-Layer `wife-mind` Hierarchy**:
  - **Layer 0 (`core_types/`)**: Pure contracts, slots, policies, protocol, time, and typed specs ([protocol.rs](../crates/wife-mind/src/core_types/protocol.rs), [slots.rs](../crates/wife-mind/src/core_types/slots.rs), [policy.rs](../crates/wife-mind/src/core_types/policy.rs), [spec.rs](../crates/wife-mind/src/core_types/spec.rs)).
  - **Layer 1 (`storage/`)**: Authoritative SQLite persistence ([db.rs](../crates/wife-mind/src/storage/db.rs)); never imports upper domain modules.
  - **Layer 2 (`domain/`)**: 4-layer `WifeMemory v2` ([memory/mod.rs](../crates/wife-mind/src/domain/memory/mod.rs)), experiential habituation ([lived_attitudes.rs](../crates/wife-mind/src/domain/lived_attitudes.rs)), emotions & steering ([emotions.rs](../crates/wife-mind/src/domain/emotions.rs), [steering.rs](../crates/wife-mind/src/domain/steering.rs)), intuition ([intuition.rs](../crates/wife-mind/src/domain/intuition.rs)), relationship ([relationship.rs](../crates/wife-mind/src/domain/relationship.rs)), daily slices ([daily_slices.rs](../crates/wife-mind/src/domain/daily_slices.rs)), threads ([threads.rs](../crates/wife-mind/src/domain/threads.rs)), and epoch state ([context_epoch.rs](../crates/wife-mind/src/domain/context_epoch.rs)).
  - **Layer 3 (`cognition/`)**: Sole 5-layer prompt assembler ([snapshot.rs](../crates/wife-mind/src/cognition/snapshot.rs)), comprehension ([listening.rs](../crates/wife-mind/src/cognition/listening.rs)), tool selection ([acting.rs](../crates/wife-mind/src/cognition/acting.rs)), reflection ([reflection.rs](../crates/wife-mind/src/cognition/reflection.rs)), offline CLS memory consolidation ([consolidation.rs](../crates/wife-mind/src/cognition/consolidation.rs)), and autonomous life ([life.rs](../crates/wife-mind/src/cognition/life.rs)).
- **Single-Source Declarative Manifests**: Tunable thresholds, budgets, timeouts, paths, and acoustic presets live strictly in [runtime_spec.toml](../resources/runtime_spec.toml), [model_catalog.json](../resources/model_catalog.json), [protocol_contract.json](../resources/protocol_contract.json), [spatial.json](../resources/spatial.json), and `resources/steering/*.json`.

## Layer 1 — Plug-and-Play Input Sockets (`senses/`)

Each sense lives in an isolated module under `crates/wife-services/src/senses/` with zero cross-sense imports, writing quantized/condensed state into `LiveWorld` (38 `SlotId`s in [world_state.rs](../crates/wife-services/src/senses/world_state.rs)) and emitting `SensoryPulse` signals:

| Sense | Module | Responsibilities & Anti-Flooding Contract |
|---|---|---|
| Microphone & Voice | [mic_voice/mod.rs](../crates/wife-services/src/senses/mic_voice/mod.rs) | Pure-Rust WASAPI capture + Two-Path NLMS + Geigel/NCC DTD echo cancellation ([wasapi_in.rs](../crates/wife-services/src/drivers/wasapi_in.rs)), `FireRedVAD`, `WeSpeaker CAM++` 192-D speaker verification, `SenseVoiceSmall` + `Qwen3-ASR-0.6B`, `TurnSense v1.1` + `LiveKit Turn v0.4.1-intl`, and `emotion2vec+ Large` speech emotion recognition. |
| PC System Audio | [pc_audio/mod.rs](../crates/wife-services/src/senses/pc_audio/mod.rs) | WASAPI loopback gated by `CED-Mini` (`ced_audio.rs`) + generation-versioned rolling semantic condensation via `TextCondenser` so movie/video audio never floods L5. |
| Screen & OCR | [screen/mod.rs](../crates/wife-services/src/senses/screen/mod.rs) | GDI capture ([win32_screen.rs](../crates/wife-services/src/drivers/win32_screen.rs)) bound to capture-time window metadata, `SigLIP2 Q4` semantic embeddings, `PP-OCRv6-Small` detection/recognition ([ort_vision.rs](../crates/wife-services/src/engines/ort_vision.rs)), and zero-copy `Arc<RgbFrame>` into 27L GPU ViT. |
| Camera | [camera/mod.rs](../crates/wife-services/src/senses/camera/mod.rs) | Authorized live frames with dark-frame rejection and social-privacy detection; never stored to gallery. |
| Ambient Audio | [ambient/mod.rs](../crates/wife-services/src/senses/ambient/mod.rs) | Non-speech acoustic events (`CED-Mini`) and `Gemma-4-E4B` CPU audio understanding ([gemma4_e4b.rs](../crates/wife-services/src/engines/gemma4_e4b.rs)) kept strictly separated from user speech. |
| Desktop OS | [desktop_os/mod.rs](../crates/wife-services/src/senses/desktop_os/mod.rs) | Dwell-debounced foreground window, media playback (SMTC), and input activity tracking ([win32_window.rs](../crates/wife-services/src/drivers/win32_window.rs), [win32_smtc.rs](../crates/wife-services/src/drivers/win32_smtc.rs), [win32_input.rs](../crates/wife-services/src/drivers/win32_input.rs)). |
| Mobile Telemetry | [mobile/mod.rs](../crates/wife-services/src/senses/mobile/mod.rs) | Quantized authorized biometrics, posture, sleep, and mobile media/voice ingress from `wife-mobile`. |
| Game World / Add-ons | [game_world/mod.rs](../crates/wife-services/src/senses/game_world/mod.rs) | Change-only `SlotId::ExternalContext` (`ExternalSourceKind::Addon`) with bounded token budget from connected local add-ons. |

Sensors never invoke main-brain turns directly or mutate audio output.

## Layer 2 — Continuous Living Mind (`mind_loop/`) & Cognitive Memory

| Component | Owner & Behavior |
|---|---|
| Subconscious Attention | [subconscious.rs](../crates/wife-services/src/mind_loop/subconscious.rs) continuously absorbs every `SensoryPulse` at 0 VRAM using `SigLIP2 Q4`, `EmbeddingGemma-2` (+ optional `mmproj` cross-modal Proust flash), `SensoryIntuition` 16D feeling deltas, `CED-Mini`, and speaker/posture state—updating live emotion even while silent or mid-utterance (`set_live_emotion()` into `hc_combine`). |
| Continuous Conscious Stream | [continuous_mind/mod.rs](../crates/wife-services/src/mind_loop/continuous_mind/mod.rs) snapshots `LiveWorld`, raw `RgbFrame`s, and recalled memory into [snapshot.rs](../crates/wife-mind/src/cognition/snapshot.rs) (`assemble_5layer_messages`), executes primary Japanese speech on the single `LivingStream` KV cache, and runs post-turn `listen`, `act`, `reflect`, and `archive` on zero-copy prefix branches. |
| Bounded Schedulers | [schedulers.rs](../crates/wife-services/src/mind_loop/schedulers.rs) runs `SubconsciousPump`, `ThinkingScheduler` (autonomous interests, plans, and sharing opportunities), and `OfflineMemoryScheduler` (CLS sleep consolidation during away/sleep idle). |
| 4-Layer `WifeMemory v2` | Single-file SQLite combining: (1) lossless append-only `events` ledger with `source_event_ids` drill-down; (2) bi-temporal episodic & typed-graph `memories` (`causes`/`follows`/`supersedes`/`about_same`, `valid_from`/`valid_until`, HippoRAG-style 2-hop PPR + AVX2 cosine top-K); (3) `lived_attitudes` experiential habituation ([lived_attitudes.rs](../crates/wife-mind/src/domain/lived_attitudes.rs)); (4) confirmed `user_understanding`, `preferences`, and `threads` consolidated offline via evidence-locked `E<id>` incremental ops. |
| Native Inference Kernel | [brain_native/mod.rs](../crates/wife-services/src/engines/brain_native/mod.rs) embeds `crates/wife-infer` in-process: `.w4m` v2 41L Qwen4 + `blk.40` lossless stochastic MTP, Zero-Copy Prefix Branching, streaming ASR prefill, delivered-token rollback, lock-free 16D `hc_combine` steering, zero-copy `RgbFrame` -> 27L ViT, and ~80 ms `cuMem` VMM Daily/Game switching. |

Unspoken inner thoughts and interrupted undelivered follow-beats provide private continuity only and never fabricate shared dialogue. Model guesses about unobserved environments remain marked as guesses and never overwrite confirmed user facts.

## Layer 3 — Plug-and-Play Output Sockets (`outputs/`) & Desktop Shell (`wife-ui`)

- **Voice & Spatial Presence (`outputs/voice/`)**: [voice_out/mod.rs](../crates/wife-services/src/outputs/voice/voice_out/mod.rs) streams pure-Japanese `voice` + `voice_kana` through native Rust `ZONOS3-Mini` ([tts_manager.rs](../crates/wife-services/src/outputs/voice/tts_manager.rs), [tts_zonos.rs](../crates/wife-services/src/engines/tts_zonos.rs), [zonos3_tts.rs](../crates/wife-infer/src/zonos3_tts.rs)), binaural HRTF ([binaural_physics.rs](../crates/wife-services/src/outputs/voice/binaural_physics.rs)), layered foley ([foley.rs](../crates/wife-services/src/outputs/voice/foley.rs)), sleep ASMR ([sleep_ambience_dsp.rs](../crates/wife-services/src/outputs/voice/sleep_ambience_dsp.rs)), and wordless proximity cues ([companionship_beds.rs](../crates/wife-services/src/outputs/voice/companionship_beds.rs)), while tracking primary beat, pause, follow-beat, async `his_lang` subtitles, and actual playback independently. See [emotional_audio_and_nsfw_asmr_design.md](emotional_audio_and_nsfw_asmr_design.md).
- **Desktop UI (`outputs/desktop_ui/` & `crates/wife-ui`)**: [desktop_ui/mod.rs](../crates/wife-services/src/outputs/desktop_ui/mod.rs) drives the native `tao` + `wry` (Windows WebView2) shell ([window/mod.rs](../crates/wife-ui/src/window/mod.rs)). `WifeSpotlightBar` stays click-through Ghost Mode by default with a borderless living-core nebula behind her user-uploaded portrait; WebView2 detects and pins to a distinct hardware iGPU via `--use-adapter-luid=<HighPart>,<LowPart>` so UI rendering never competes with the discrete GPU.
- **Mobile Relay (`outputs/mobile_relay/`) & Add-ons (`outputs/addons/`)**: [mobile_relay/mod.rs](../crates/wife-services/src/outputs/mobile_relay/mod.rs) and [ws_server.rs](../crates/wife-services/src/outputs/addons/ws_server.rs) implement `DownlinkAudioTransport` and `AddonToolDelegate`, communicating upstream strictly through `InboundSenseSink`.
- **Tools (`outputs/tools/`)**: [tool_dispatcher.rs](../crates/wife-services/src/outputs/tools/tool_dispatcher.rs) executes verified desktop/web/sandbox actions (`her_pc.rs`, `her_world.rs`, `her_sandbox.rs`, `chrome_search.rs`, `lookup.rs`, `bilibili.rs`) selected one step at a time by [acting.rs](../crates/wife-mind/src/cognition/acting.rs).

## Capability-Based Engines & Portable Runtime

- [traits.rs](../crates/wife-services/src/engines/traits.rs) exposes clean capability traits (`TextLlm`, `TextCondenser`, `AudioUnderstander`, `AudioTagger`, `AsrEngine`, `VadEngine`, `TurnEndpointEngine`, `SemanticTurnEngine`, `SpeakerEmbedder`, `SpeechEmotionRecognizer`, `SpeechTts`, `MultimodalEmbedder`, `ImageSemantic`, `OcrEngine`) so senses and outputs never couple to specific model filenames.
- [home.rs](../crates/wife-core/src/home.rs) (`AppHome`), [models_shelf.rs](../crates/wife-services/src/engines/models_shelf.rs), and [model_downloader.rs](../crates/wife-services/src/engines/model_downloader.rs) provide zero-install portable single-exe bootstrapping, read-only model overlays, explicit `.w4m` v2 manifest selection, and on-demand ModelScope/Hugging Face downloads.
- Zero regexes, zero programmatic NLP, and zero CJK characters exist anywhere in Rust/CUDA source code; all human-language strings live in `locales/{zh,ja,en}/*.toml`.

See [host_v43_contract_delta.md](host_v43_contract_delta.md) for the 5-layer prompt contract and [WifeBody README](../README.md) for portable build and latency telemetry instructions.
