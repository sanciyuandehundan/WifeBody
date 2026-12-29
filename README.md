# WifeBody

One continuous living person across desktop and mobile. She understands half-finished remarks from your exact words, active sensors, and shared history, while maintaining her own mood, curiosity, bias toward you, and ongoing plans.

Links: [Docs Index](docs/README.md) | [Host Architecture](docs/architecture.md) | [Host Dialogue Contract](docs/host_v43_contract_delta.md) | [Native Engine Suite](docs/wife-infer-qwen4/00_architecture_overview_and_roadmap.md) | [Mobile Companion](mobile/README.md)

## Quick Start (Portable Single Executable)

`Wife.exe` is a **zero-install, self-bootstrapping portable Windows x64 executable**. Drop `Wife.exe` into any empty folder and launch it from any working directory—no installer, no external Python venv, and no sibling-directory assumptions.

- **Root Resolution ([home.rs](crates/wife-core/src/home.rs))**: Resolves `CLI --home <dir>` > `WIFE_HOME` > `current_exe().parent()`. On first launch, `AppHome::bootstrap()` idempotently creates `data/{characters,his_works,mobile,recordings}/`, `config/`, `models/{brains,asr,tts,ocr,vision_semantic,embedding,foley}/`, `speakers/`, `logs/`, `cache/`, and `addons/`.
- **Blank-Canvas Onboarding & Embedded Static Assets**: Essential small assets (`locales/{zh,ja,en}/*.toml`, icons, `resources/model_catalog.json`, `resources/protocol_contract.json`, `resources/runtime_spec.toml`, `resources/spatial.json`, `resources/steering/*.json`) are compiled directly into `Wife.exe`. First-launch setup opens a 5-step wizard (`Models` live model downloader, `CreateCharacter` blank-canvas character creation with user-uploaded portrait, `HerVoice` voice reference setup, `Voiceprint` 10-prompt multi-condition enrollment, and `Walkthrough`)—zero mass-produced default character presets.
- **Single-Copy Model Overlays & Native Downloader**: Point `WIFE_EXTRA_MODEL_DIRS` or `config.model_search_dirs` at a shared local model vault to keep a single authoritative copy on disk. Missing model slots are fetched on demand by [model_downloader.rs](crates/wife-services/src/engines/model_downloader.rs) (ModelScope first, Hugging Face fallback, `.part` atomic resume, SHA-256 verification on initial ingest, path + byte-size verification on routine boot).

Character profiles, memories, lived attitudes, and relationship state live in `data/characters/<character>/`. Switching characters cancels in-flight turns cleanly; switching devices preserves the same character and conversation.

| Action | Entry & Behavior |
|---|---|
| Zero-UI Floating Presence | Clean-room native Rust `tao` + `wry` (Windows WebView2) shell ([window/mod.rs](crates/wife-ui/src/window/mod.rs)) renders `WifeSpotlightBar`—a borderless, transparent, always-on-top, capture-excluded (`WDA_EXCLUDEFROMCAPTURE`) living-core capsule with mouse-invisible click-through Ghost Mode enabled by default. Automatically pins WebView2 to a distinct hardware iGPU via `--use-adapter-luid=<HighPart>,<LowPart>` so UI never steals discrete GPU VRAM or compute. |
| Type to her | Press the configured typing hotkey (`hotkey_type_focus`, default `Alt+Space`) to summon and auto-focus the floating input bar; Esc hides it. Toggle the floating capsule with `hotkey_toggle_window` (default `Right Ctrl`). Mic toggle, push-to-talk, recap toggle, and hotkeys are configured in the on-demand Settings modal. |
| Interrupt mid-speech | Barge in by voice or click **Interrupt** while she is speaking. Delivered words stay committed in shared history; undelivered tokens and follow-beats roll back cleanly. |
| Text-only / mute typing | Disable voice replies globally or mute voice for typed turns without affecting voice input. |
| Connect phone | Pair iOS or Android from **Settings -> Mobile** via a one-time QR code for chat, real-time calls, photos, authorized telemetry, and headphone audio relay. Phones never run local models. |
| Replace voice reference | Select, preprocess, audition, and confirm 4-state voice reference clips in Settings. |
| Coexist with 3A games | Native `cuMem` VMM `VramGuard` ([vram_guard.rs](crates/wife-infer/src/vram_guard.rs)) switches smoothly between Daily (144K, `>= 1 GiB` desktop headroom) and Game (40K, `>= 8 GiB` game headroom) modes (~80 ms on RTX 4070 Ti SUPER) with `>32K` KV spill to Pinned RAM. |

## Dual-Socket Living Mind, Native Engine & Audio

- **Acyclic Dual-Socket Architecture ([bootstrap.rs](crates/wife-services/src/bootstrap.rs))**: Strictly acyclic 4-layer `wife-mind` (`core_types` -> `storage/db` -> `domain` -> `cognition`) coupled to a linear `wife-services` DAG (`Config + ServicesSpec -> Engines -> Drivers -> LiveWorld -> OutputSinks -> Subconscious -> ContinuousMind -> Senses -> AddonServer -> SubconsciousPump & Bounded Schedulers`). Zero `Weak` cycles and zero silent-downgrade fallbacks (`CapabilityHealth::{Active, DisabledByUser, Unavailable}`).
- **Single-Process Native Inference ([crates/wife-infer](crates/wife-infer/src/lib.rs))**: Pure Rust + multi-architecture CUDA (`sm_86/89/120` + PTX, dynamic SM count) native `.w4m` v2 Qwen4 41L (40 main layers + `blk.40` lossless stochastic MTP) + 27L ViT + native Rust `ZONOS3-Mini` TTS (`full_mr` + Japanese LACI/steering heads) + native CPU `Gemma-4-E4B` audio LLM + native AVX2/FMA `EmbeddingGemma-2` (+ optional `mmproj` projector) + pure CPU ONNX/SIMD speech and vision pipeline:
  - **Voice & Speech**: `FireRedVAD`, `WeSpeaker CAM++` (192-D multi-condition voiceprints), `SenseVoiceSmall` + `Qwen3-ASR-0.6B`, `TurnSense v1.1` + `LiveKit Turn v0.4.1-intl`, `CED-Mini` audio event tagging, and `emotion2vec+ Large` speech emotion recognition.
  - **Vision & Screen**: `SigLIP2 Q4` semantic vision embeddings and `PP-OCRv6-Small` detection/recognition.
  - Zero external inference server processes and zero Python runtime daemons.
- **Pure-Japanese Companion Voice + `his_lang` UI & Subtitles**: Companion speech is strictly pure Japanese (`her_lang = ja` only; non-Japanese companion roles are permanently retired), emitting Japanese `voice` + `voice_kana` with `body` vocal/spatial controls (`tone`, `mood`, `pace`, `whisper_tail`). User UI, errors, and non-preemptible async translated subtitles follow `his_lang` (`locales/{zh,ja,en}/*.toml`).
- **Pure-Rust WASAPI AEC & Spatial Presence**: Microphone capture ([wasapi_in.rs](crates/wife-services/src/drivers/wasapi_in.rs)) runs a 16 kHz timestamped `AecReferenceRing` and Two-Path NLMS adaptive FIR echo canceller with Geigel + Normalized Cross-Correlation (NCC) Double-Talk Detector (DTD) and bounded 32 ms software AGC. Playback supports standard wired, USB, and Bluetooth stereo headphones (neutral default acoustic profile + optional in-ear profile; zero single-brand hardware lock-in), unifying near-field KEMAR binaural HRTF, `ZONOS3-Mini` (44.1 kHz stereo), the 64-file clean public foley pack ([resources/foley/SOURCES.txt](resources/foley/SOURCES.txt)), and per-character tier-isolated oral/breath foley via [spatial.json](resources/spatial.json). Volume limits can be configured via `WIFE_MAX_LISTENING_DB` and `WIFE_DB_LOCK_REF_SPL`.
- **Formal Brain Selection & Privacy**: Active formal brains are selected explicitly from manifest files (`models/brains/` or configured overlays)—never auto-selected by filename or mtime. Unobserved or disabled sensors remain unknown (never fabricated). Credentials, pairing keys, recordings, character DBs, and logs stay strictly local.

## Build From Source

Requires Rust (stable MSVC toolchain), CUDA Toolkit (for GPU build), and [build_env.ps1](build_env.ps1). Workspace crates:
- `wife-app`: desktop binary (`wife-re`, published as `Wife.exe`)
- `wife-core`: config, bus, character store, privacy, `AppHome`
- `wife-i18n`: strict `her_lang = ja` / `his_lang` localization catalogs
- `wife-mind`: 4-layer cognitive core (`core_types`, `storage/db`, `domain`, `cognition`)
- `wife-services`: acyclic `bootstrap`, `drivers`, `engines`, `senses`, `mind_loop`, `outputs`, `wife-render`, and `wife-eval`
- `wife-infer`: native `.w4m` v2 CUDA/SIMD engines (`Qwen4`, 27L ViT, `ZONOS3-Mini`, `Gemma-4-E4B`, `EmbeddingGemma-2`, `onnx_simd`)
- `wife-ui`: `tao` + `wry` WebView2 desktop shell, iGPU LUID pinning, tray, and global hotkeys

```powershell
. .\build_env.ps1
cargo test --workspace --locked --offline --no-fail-fast
if ($LASTEXITCODE) { throw "Tests failed" }
cargo build --release --locked --offline --bin wife-re --bin wife-render
if ($LASTEXITCODE) { throw "Build failed" }
Copy-Item .\target\release\wife-re.exe .\Wife.exe -Force
.\Wife.exe golden
if ($LASTEXITCODE) { throw "Golden contract check failed" }
```

- Desktop binaries: `Wife.exe` (copied from `target/release/wife-re.exe`) and `target/release/wife-render.exe` (offline prompt/contract renderer).
- **Latency Telemetry**: Disabled by default. Set `WIFE_TIMING_DIR` to an existing absolute directory to record phase timings (no dialogue text or audio is logged), then summarize with `python -B -X utf8 scripts/latency_report.py --log <dir>\turns.jsonl`. See [docs/inference-latency.md](docs/inference-latency.md).

See [docs/README.md](docs/README.md) for architecture, dialogue contract, spatial audio, native engine specs, and add-on API. Licenses: [LICENSE](LICENSE), [NOTICE.md](NOTICE.md), [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md).
