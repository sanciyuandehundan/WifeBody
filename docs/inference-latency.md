# Measuring Native Inference Latency & Parity

Use the same audio, image shapes, weights, adapters, locale pair, power settings, and
build profile on both revisions. Run one benchmark process at a time. Alternate
the two executables to reduce drift from clocks, WDDM scheduling, and page residency.
Keep the first call separate from repeated calls. Record load time even when the
service normally loads asynchronously.

## Local Release Tests

In PowerShell, use the installed stable MSVC toolchain and the real model root
containing the active native stack (`FireRedVAD`, `WeSpeaker CAM++`, `SenseVoiceSmall`,
`Qwen3-ASR-0.6B`, `TurnSense v1.1`, `LiveKit Turn v0.4.1-intl`, `CED-Mini`,
`emotion2vec+ Large`, `SigLIP2 Q4`, `EmbeddingGemma-2`, `PP-OCRv6-Small`,
`ZONOS3-Mini`, and `.w4m` v2 Qwen4).

```powershell
$env:Path = (Join-Path $HOME '.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin') + ';' + $env:Path
$env:RUSTFLAGS = '-D warnings'
$env:WIFE_BODY_MODELS_DIR = (Resolve-Path '.\models').Path
$env:WIFE_TEST_MODEL_ROOT = $env:WIFE_BODY_MODELS_DIR
$env:ZONOS3_MODEL_DIR = Join-Path $env:WIFE_BODY_MODELS_DIR 'tts\zonos3-mini-hf'
$env:WIFE_CED_AUDIO_ONNX = Join-Path $env:WIFE_BODY_MODELS_DIR 'asr\ced-audio-tagging\model.onnx'
```

Set `WIFE_SPEECH_TEST_WAV` to an absolute path to the same 16-bit PCM WAV in both runs.
The speech finalization test compares serial and joint inference on the same complete
utterance (including `FireRedVAD`, `WeSpeaker CAM++`, `SenseVoiceSmall`, `TurnSense v1.1`,
and optional `LiveKit Turn` semantic confirmation).

```powershell
cargo test --release -p wife-services real_speech_finalization_latency_and_parity -- --ignored --nocapture --test-threads=1
cargo test --release -p wife-infer real_zonos3_first_chunk_sweep -- --ignored --nocapture --test-threads=1
cargo test --release -p wife-infer real_zonos3_reference_preparation_preserves_every_chunk -- --ignored --nocapture --test-threads=1
```

For the complete real-model suite (gated behind `#[ignore]` so routine `cargo test --workspace` stays under 15 s), supply these additional local assets:

| Setting | Asset |
| --- | --- |
| `WIFE_BRAINS_DIR`, `WIFE_BRAIN_MANIFEST` | Shelf directory and selected `.w4m` v2 manifest filename |
| `WIFE_W4M_PATH`, `WIFE_PLE_PATH` | `.w4m` v2 trunk and its companion PLE file |
| `WIFE_STEP2_DIR`, `WIFE_MASKS_DIR`, `WIFE_CVEC_PATH` | Directory containing nested mask sets, selected Daily mask directory, and matching `.w4cv` control vectors |
| `WIFE_GOLDEN_DIR`, `WIFE_BRAIN_TOOLS_DIR`, `WIFE_TEST_PYTHON` | Official Golden Reference suites, `WifeBrain/tools/qwen4_engine` root, and reference Python interpreter |
| `WIFE_TEST_STUDIO_BUNDLE` | Installed `ZONOS3-Mini` studio steering bundle |

```powershell
cargo test --release -p wife-infer -p wife-services --tests --no-fail-fast -- --include-ignored --nocapture --test-threads=1
```

Read the fixture diagnostics and failure list. Tests that require an explicit asset
may return early when its environment variable is absent. To measure the direct
`.w4m` benchmark with adapters, set `WIFE_TEST_ADAPTERS` to the platform path list in
manifest slot order. The benchmark activates the first two slots. Leave the variable
unset for the bare trunk. The shelf tests read their own manifest.

## Timing a Live Turn

Set `WIFE_TIMING_DIR` to an existing absolute directory before starting `Wife.exe`.
Run [scripts/latency_report.py](../scripts/latency_report.py) with the same environment or pass
`--log` and the path to `turns.jsonl`. Rows carry a process run, turn ID, stage,
status, and monotonic microsecond timestamp. No prompts, transcripts, audio, or
device identities are logged by this recorder.

| Report field | What it includes |
| --- | --- |
| `last_vad_to_check` | Time from the last accepted desktop `FireRedVAD` frame to starting the endpoint check |
| `check_to_endpoint` | Endpoint inference, including parallel local speech models (`TurnSense v1.1`, `SenseVoiceSmall`/`Qwen3-ASR`, `WeSpeaker CAM++`) and any `LiveKit Turn` semantic confirmation |
| `endpoint_to_final_queue` | Remaining verification and preparation before publishing the transcript |
| `final_queue_to_input` | Scheduler, serialized turn admission, and any manual confirmation |
| `native_prefill_and_checkpoint` | Prompt work after any validated prefix reuse, through the final prompt checkpoint |
| `first_piece_to_content` | Time until `SpeechContract` yields its first Japanese `voice` delta |
| `content_to_tts` | Clause formation, including `voice_kana` pronunciation data when required |
| `tts_to_dry`, `dry_to_stereo` | First `ZONOS3-Mini` synthesis and binaural spatial rendering |
| `last_vad_to_first_pcm` | Time to the first successful sink submission, including endpoint wait |
| `last_vad_to_first_buffer_done` | Time to completion of the first local playback buffer |

An absent check is valid for other endpoint reasons. A phone segment does not
provide a desktop VAD clock. Forwarding audio cannot establish when the phone
played it. A sink can receive leading silence or breath before the first spoken
word. Measuring the acoustic KPI requires the input and actual output on a common
clock with the word boundaries identified.

## Parity Checks

Keep output inspection outside the timed intervals. For the fixed-seed `.w4m`
benchmark, compare its full digest across builds. It covers initial logits,
committed token IDs, and final logits. Real shelf tests also compare a repeated
turn against a cold replay. The vision transfer test compares every embedding
element for single and paired frames and exercises cancellation.

For `ZONOS3-Mini` synthesis, compare concatenated FP32 samples, final flush, and per-chunk
boundaries for an identical configuration. The chunk sweep separately verifies
that changing chunk boundaries preserves the waveform. Report real-time factor
as synthesis elapsed time divided by audio duration (lower is faster).
For ASR, compare language, token IDs, transcript, and each layer's K/V arrays
through the full decode. Agreement with an earlier build measures regression,
while accuracy against independent labels or reference weights is a separate
measurement.
