# Third-Party Software, Model, and Audio Resource Acknowledgements

`WifeBody` (`Wife.exe`) is distributed as a self-bootstrapping, portable single-executable Windows x64 host compiled from Rust and native CUDA kernels. It contains no external Python runtime and no bundled model weights. Optional model assets are fetched on demand by the native Rust downloader (`wife-services::model_downloader`) according to [resources/model_catalog.json](resources/model_catalog.json), preferring ModelScope mirrors with Hugging Face fallback.

Full license terms for each third-party component remain governed by its upstream license. WifeBody's own source code is licensed under **AGPL-3.0-only** (see [LICENSE](LICENSE)).

---

## 1. Host Runtime, Native Inference Engine & Companion SDK

| Component | Role in Active Stack | Upstream / License |
|---|---|---|
| **WifeBody** (`crates/wife-app`, `wife-core`, `wife-i18n`, `wife-mind`, `wife-services`, `wife-infer`, `wife-ui`) | Portable desktop host (`Wife.exe`), single-process native CUDA Qwen4 engine (41L + 27L ViT, `sm_86`/`sm_89`/`sm_120` + PTX), native Rust Zonos3 TTS engine, native CPU audio LLM frontend, spatial audio pipeline, mobile companion bridge, and native UI | Wife project, **AGPL-3.0-only** ([LICENSE](LICENSE)) |
| **AddonSDKWife** | Companion game-addon SDK and wire contract shared with `WifeBody` | Wife project, **AGPL-3.0-only** |
| **Wife Native ONNX/SIMD Engine** (`crates/wife-infer/src/onnx_simd.rs`) | In-process pure-Rust AVX2/FMA static-graph ONNX executor (zero `onnxruntime.dll` dependency, 0 VRAM) for VAD, ASR, turn detection, speaker verification, audio tagging, SER, OCR, and semantic vision | Wife project, **AGPL-3.0-only** ([LICENSE](LICENSE)) |
| **NVIDIA CUDA Toolkit & Driver Runtime** | GPU compilation toolchain and dynamically loaded driver/runtime libraries for native CUDA Qwen4 inference (not redistributed inside `Wife.exe`) | NVIDIA Corporation, **NVIDIA CUDA EULA** |

---

## 2. Models (`resources/model_catalog.json`)

The active catalog pins each optional runtime model slot. Model weights are stored locally under `models/` or user-configured `model_search_dirs` and are never embedded inside `Wife.exe`.

### Brain, Audio Frontend, Memory Embedding & Speech Synthesis

| Model / Catalog Slot | Role in Active Stack | Upstream & License |
|---|---|---|
| **Wife Qwen4 35B-A3B Native** (`brain_primary`) | Primary multimodal conversational brain executed by the native CUDA Qwen4 engine; selected explicitly from configured manifests | Qwen4 architecture / Wife native weights (`sanciyuandehundan/wife-brain`); base architecture **Apache-2.0** |
| **Gemma 4 E4B** (`asr_audio_frontend`: `gemma-4-E4B_q4_0-it.gguf`, `gemma-4-E4B-it-mmproj.gguf`, `e4b-audio-lora.gguf`) | Native CPU audio understanding frontend (`audio_llm_cpu.rs`) | [google/gemma-4-E4B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf), **Gemma Terms of Use** |
| **EmbeddingGemma** (`embedding`: `embeddinggemma-2-BF16.gguf`, `mmproj-embeddinggemma-2-BF16.gguf`) | Long-term memory retrieval embeddings | [ggml-org/embeddinggemma-2-GGUF](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF) (upstream Google EmbeddingGemma), **Gemma Terms of Use** |
| **Zonos3-Mini** (`tts_engine`: `config.json`, `model.safetensors`, `voices.safetensors`) | Native Rust 44.1 kHz stereo neural speech synthesis and reference-voice conditioning (`zonos3_tts.rs`) | Zyphra Zonos3-Mini / Wife hosted bundle (`sanciyuandehundan/wife-brain`), **Apache-2.0** |

### Speech Recognition, Turn Detection, Speaker Verification & Audio Tagging

| Model / Catalog Slot | Role in Active Stack | Upstream & License |
|---|---|---|
| **SenseVoiceSmall** (`asr_streaming`: `model.int8.onnx`, `tokens.txt`) | Low-latency hot-path streaming/final speech recognition, acoustic event cues, and language identification | Code: [FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice) (**MIT**). Weights: [FunAudioLLM/SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) / [sherpa-onnx export](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17), **FunASR Model Open Source License Agreement 1.1** |
| **Qwen3-ASR-0.6B-ONNX-INT4** (`asr_high_accuracy`: `encoder.int4.onnx`, `decoder_merged.int4.onnx`, `embed_tokens.bin`) | Off-hot-path high-accuracy Chinese/uncertain transcript refinement with character/user hotword biasing | Upstream [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) / ONNX INT4 export [rhasspy/qwen3-asr-0.6b-onnx-int4-merged](https://huggingface.co/rhasspy/qwen3-asr-0.6b-onnx-int4-merged), **Apache-2.0** |
| **FireRedVAD** (`asr_vad`: `model.onnx`) | Low-latency 16 kHz microphone & mobile-uplink voice activity detection | Upstream [FireRedTeam/FireRedVAD](https://github.com/FireRedTeam/FireRedVAD) / ONNX export [istupakov/firered-vad-onnx](https://huggingface.co/istupakov/firered-vad-onnx), **Apache-2.0** |
| **TurnSense v1.1** (`asr_turn`: `model_int8.onnx`, `am.mvn`) | Acoustic end-of-turn completion and non-speech rejection during pauses | [brgroup/TurnSense](https://huggingface.co/brgroup/TurnSense), **Apache-2.0** |
| **LiveKit Turn Detector v0.4.1-intl** (`asr_turn_semantic`: `model_q8.onnx`, `tokenizer.json`, `languages.json`) | Multilingual semantic end-of-turn confirmation cascaded behind TurnSense when uncertain | [livekit/turn-detector](https://huggingface.co/livekit/turn-detector), **Apache-2.0** |
| **WeSpeaker CAM++** (`asr_speaker`: `campplus.onnx`) | Local 16 kHz 192-d speaker verification and diarization | [FunAudioLLM/Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) / 3D-Speaker CAM++, **Apache-2.0** |
| **CED-Mini** (`asr_audio_tagging`: `model.onnx`, `vocab.json`) | Ambient sound and 527-class AudioSet environmental audio tagging | [mispeech/ced-mini](https://huggingface.co/mispeech/ced-mini) / ONNX package [manyeyes/ced-mini-audio-tagging-onnx](https://www.modelscope.cn/models/manyeyes/ced-mini-audio-tagging-onnx), **Apache-2.0** |
| **emotion2vec+ Large** (`asr_ser`: `emotion2vec_plus_large.onnx`, `tokens.txt`) | Off-hot-path 9-class vocal emotion recognition | Upstream [emotion2vec/emotion2vec_plus_large](https://huggingface.co/emotion2vec/emotion2vec_plus_large) / ONNX export [Voldorn/emotion2vec-plus-large-onnx](https://huggingface.co/Voldorn/emotion2vec-plus-large-onnx), **MIT** |

### Screen OCR & Semantic Vision

| Model / Catalog Slot | Role in Active Stack | Upstream & License |
|---|---|---|
| **PP-OCRv6 Small** (`ocr`: `PP-OCRv6_small_det_onnx/inference.onnx`, `PP-OCRv6_small_rec_onnx/inference.onnx`) | On-screen text detection and vertical/horizontal reading via native ONNX/SIMD engine | [RapidAI/RapidOCR](https://huggingface.co/RapidAI/RapidOCR) / upstream [PaddlePaddle/PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), **Apache-2.0** |
| **SigLIP2 Base Patch16 224 Q4** (`vision_semantic`: `model_q4.onnx`, `tokenizer.json`, pinned revision `ba1f3b0843f24bc5417d38e19c37b287d719b2f4`) | Lightweight ONNX semantic scene classification when full multimodal vision is inactive | [onnx-community/siglip2-base-patch16-224-ONNX](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX) (upstream [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224)), **Apache-2.0** |

---

## 3. Spatial Audio, KEMAR HRTF & Foley Resources

The shared public pack under `resources/foley/` contains 64 clean audio/HRTF assets (`kemar_close.npy` + 63 dry WAV clips); exact clip timestamps, signal-processing notes, and per-file provenance are maintained in [resources/foley/SOURCES.txt](resources/foley/SOURCES.txt).

| Asset / Source | Role in Active Stack | Attribution & License |
|---|---|---|
| **Near-Field KEMAR HRTF** (`kemar_close.npy`) | Binaural close-range spatialization anchors for ear, cheek, and puff rendering | Adapted from Yuqing Li, *A near-field Head-Related Transfer Function (HRTF) data set of KEMAR with high distance resolution* (2023), [doi:10.5281/zenodo.7626148](https://doi.org/10.5281/zenodo.7626148), **CC BY 4.0** ([creativecommons.org/licenses/by/4.0](https://creativecommons.org/licenses/by/4.0/)). Directional difference deltas also reference the MIT Media Lab KEMAR compact HRIR dataset (Bill Gardner & Keith Martin, 1994, [sound.media.mit.edu/resources/KEMAR.html](https://sound.media.mit.edu/resources/KEMAR.html)) |
| **Close-Miked Kiss & Oral Foley** (`kiss_cheek.wav`, `kiss_ear.wav`, `oral/kiss_*`, `oral/lip_smack_*`, `oral/swallow_*`) | Tactile near-ear foley layers | Joseph Sardin (*Kisses #1*, [BigSoundBank](https://bigsoundbank.com/kisses-s0178.html)) and Freesound contributors `noahpardo`, `magicjoshua`, `AlexisAndrews`, `bmusic92`, `benniknop`, `magnuswaker`, and `DeVern` — all **CC0 1.0 Universal** ([creativecommons.org/publicdomain/zero/1.0](https://creativecommons.org/publicdomain/zero/1.0/)) |
| **Resting Heartbeat Recordings** (`oral/heartbeat_01.wav`–`08.wav`) | Real S1/S2 resting heartbeat foley for chest-contact playback | Recorded by Andy Jack and published by `JonasTisell` on [Freesound #670465](https://freesound.org/people/JonasTisell/sounds/670465/), **CC0 1.0 Universal** |
| **Locally Generated Material & Breath Foley** (`neural/hair_*`, `neural/cloth_*`, `neural/cushion_*`, `neural/inhale_*`) | Tactile cloth/hair/cushion rustle and unvoiced physical breath inhales | Generated locally via TangoFlux (material dry takes) and a physical breath model (unvoiced inhales); no external copyrighted recordings |

---

## 4. Core Rust Dependencies (`Cargo.toml`)

Exact crate versions and transitive dependencies are pinned in `Cargo.lock`. Direct workspace dependencies include:

| Crate(s) | Role | License |
|---|---|---|
| `tao`, `wry` | Native desktop windowing and Windows WebView2 rendering | MIT / Apache-2.0 |
| `tokio`, `tokio-tungstenite`, `futures-util` | Async runtime, local WebSocket mobile bridge, and streaming I/O | MIT |
| `reqwest` (`rustls-tls`), `url` | Native HTTPS model downloader and remote API client | MIT / Apache-2.0 |
| `rusqlite` (bundled SQLite) | Local character state, history, and memory database | MIT (SQLite: Public Domain) |
| `serde`, `serde_json`, `toml` | Configuration, contract serialization, and locale TOML loading | MIT / Apache-2.0 |
| `anyhow`, `thiserror`, `clap`, `chrono`, `tracing`, `tracing-subscriber` | Error handling, CLI parsing, time utilities, and structured logging | MIT / Apache-2.0 |
| `parking_lot`, `rand`, `image`, `memmap2`, `bytemuck`, `half`, `libloading`, `base64`, `crc32fast`, `windows-sys` | Concurrency, image encoding, mmap weight loading, dynamic library loading, and Win32 bindings | MIT / Apache-2.0 (some crates additionally offer Zlib/Unlicense) |
| `blake3` | Fast cryptographic hashing for locale and asset integrity | CC0-1.0 / Apache-2.0 / Apache-2.0 WITH LLVM-exception |

---

## Notice

This is an independent open-source project. Users remain responsible for complying with the license terms of any downloaded third-party models, voice references, or media assets they choose to use. If any rights holder believes an attribution or license reference in this document is inaccurate or incomplete, please open a GitHub issue so it can be corrected or the corresponding catalog entry removed.
