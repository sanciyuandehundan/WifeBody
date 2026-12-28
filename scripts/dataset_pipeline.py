"""Turn a folder of a character's recordings (audio or video) into clean, transcribed clips for voice training.

Runs in the character-material engine:
    engines\\dataset_venv\\Scripts\\python.exe scripts\\dataset_pipeline.py --config job.json
job.json: {"inputs": [folder, ...], "output": dataset folder, "language": "ja"}

Steps: decode -> drop unusable sources -> BS-RoFormer removes music -> UVR removes echo/reverb -> Silero VAD cuts
3-10 s phrases -> AP-BWE rebuilds the high band of low sample-rate sources -> quality gates -> SenseVoice and Whisper
transcribe -> loudness normalisation. Each run has its own workspace.
Progress is printed as JSON lines {"message", "progress"}; the result is <output>/manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import tempfile
import math
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audio_quality import basic_audio_quality_metrics  # noqa: E402
from scripts.zonos3_extract import parse_sensevoice_output  # noqa: E402

ENGINE = PROJECT_ROOT / "engines" / "dataset_engine"
MODELS = ENGINE / "pretrained_models"
SENSEVOICE_DIRS = (PROJECT_ROOT / "models" / "asr" / "SenseVoiceSmall",
                   MODELS / "SenseVoiceSmall")
INPUT_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".wma", ".mp4", ".mkv", ".mov", ".webm"}
BS_ROFORMER, UVR_DEREVERB = "model_bs_roformer_ep_317_sdr_12.9755.ckpt", "UVR-DeEcho-DeReverb.pth"
ROFORMER_MIN_SECONDS = 441 * 511 / 44100          # shorter inputs make MDXC produce an empty tensor
LANGUAGES = {"zh": "zh", "ja": "ja", "en": "en", "ko": "ko", "auto": "auto"}


def emit(message: str, progress: float | None = None) -> None:
    print(json.dumps({"message": message, "progress": progress}, ensure_ascii=False), flush=True)


@dataclass(frozen=True)
class Item:
    path: Path
    source: str
    source_rate: int


# -- audio helpers ------------------------------------------
def ffmpeg() -> str:
    local = ENGINE / "tools" / "ffmpeg.exe"
    return str(local) if local.exists() else "ffmpeg"


def run_ffmpeg(*args: str) -> None:
    result = subprocess.run([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", *args], capture_output=True,
                            text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"ffmpeg failed: {result.stderr[-400:]}")


def _parse_ffmpeg_probe(probe: str) -> tuple[int, float]:
    rate = 44100
    marker = " Hz"
    pos = probe.find(marker)
    while pos != -1:
        end = pos
        start = end
        while start > 0 and probe[start - 1].isdigit():
            start -= 1
        if start < end:
            rate = int(probe[start:end])
            break
        pos = probe.find(marker, pos + len(marker))

    seconds = 0.0
    dur_idx = probe.find("Duration:")
    if dur_idx != -1:
        tail = probe[dur_idx + len("Duration:"):].lstrip()
        token = tail.split(",", 1)[0].strip()
        parts = token.split(":")
        if len(parts) == 3:
            try:
                seconds = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
            except ValueError:
                seconds = 0.0
    return rate, seconds


def audio_info(path: Path) -> tuple[int, float]:
    import soundfile as sf
    try:
        info = sf.info(str(path))
        return int(info.samplerate), float(info.duration)
    except RuntimeError:          # video containers: ask ffmpeg
        probe = subprocess.run([ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True,
                               encoding="utf-8", errors="replace").stderr
        return _parse_ffmpeg_probe(probe)


def metrics_of(path: Path) -> dict[str, float]:
    import soundfile as sf
    samples, rate = sf.read(str(path), dtype="float32", always_2d=False)
    return basic_audio_quality_metrics(samples, rate)


def done(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 1024


# -- quality gates (thresholds tuned on real character material) --
def narrow_band(m: dict[str, float], source_rate: float) -> bool:
    return source_rate >= 32000 and m["effective_bandwidth_hz"] < 6000 and m["high_band_energy_ratio"] < 0.001


def heavy_reverb(m: dict[str, float], limit: float) -> bool:
    return m["reverb_tail_ratio"] > limit and m["reverb_tail_p75_s"] >= 0.18 and m["reverb_tail_transition_count"] >= 2


def source_rejection(m: dict[str, float], source_rate: int) -> str:
    """Defects no later step can repair; checked before the expensive models run."""
    if m["rms_db"] < -55:
        return "low_volume"
    if m["clipping_ratio"] > 0.01:
        return "severe_clipping"
    if m["dc_offset"] > 0.08:
        return "dc_offset"
    if m["speech_active_ratio"] < 0.15:
        return "too_little_speech"
    if heavy_reverb(m, 0.45):
        return "heavy_reverb"
    if narrow_band(m, source_rate):
        return "narrow_bandwidth"
    return ""


def clip_rejection(m: dict[str, float], source_rate: int) -> str:
    if m["duration_s"] < 1.0:
        return "too_short"
    if m["duration_s"] > 15.0:
        return "too_long"
    if m["rms_db"] < -45:
        return "low_volume"
    if m["clipping_ratio"] > 0.002:
        return "clipping"
    if m["snr_reliable"] >= 0.5 and m["estimated_snr_db"] < 8:
        return "low_snr"
    if narrow_band(m, source_rate):
        return "narrow_bandwidth"
    if heavy_reverb(m, 0.30):
        return "reverb_residual"
    if m["dc_offset"] > 0.08:
        return "dc_offset"
    return ""




# -- steps --------------------------------------------------
def collect(inputs: list[str]) -> list[Path]:
    files = []
    for raw in inputs:
        path = Path(raw)
        found = [path] if path.is_file() else sorted(path.rglob("*"))
        files += [p for p in found if p.is_file() and p.suffix.lower() in INPUT_SUFFIXES]
    unique, seen = [], set()
    for path in files:                          # the same recording twice would leak into training twice
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 << 20), b""):
                digest.update(block)
        if digest.hexdigest() not in seen:
            seen.add(digest.hexdigest())
            unique.append(path)
    return unique


def separate(items: list[Item], model: str, folder: Path, label: str) -> list[Item]:
    from audio_separator.separator import Separator

    folder.mkdir(parents=True, exist_ok=True)
    todo = [(i, item) for i, item in enumerate(items) if not done(folder / f"{i:05d}.wav")]
    if todo:
        separator = Separator(log_level=logging.WARNING, model_file_dir=str(MODELS / "audio-separator"),
                              output_dir=str(folder), output_format="WAV",
                              output_single_stem="Vocals" if model == BS_ROFORMER else "No Reverb",
                              use_soundfile=True, use_autocast=True, chunk_duration=600,
                              mdxc_params={"segment_size": 512, "override_model_segment_size": False, "batch_size": 1,
                                           "overlap": 16, "pitch_shift": 0},
                              vr_params={"batch_size": 1, "window_size": 512, "aggression": 5, "enable_tta": True,
                                         "enable_post_process": True, "post_process_threshold": 0.2,
                                         "high_end_process": True})
        separator.load_model(model_filename=model)
        for n, (i, item) in enumerate(todo, 1):
            source, length = item.path, 0.0
            if model == BS_ROFORMER:
                _rate, length = audio_info(item.path)
                if length < ROFORMER_MIN_SECONDS:            # pad short inputs with silence, trim afterwards
                    source = folder / f"{i:05d}.padded.wav"
                    run_ffmpeg("-i", str(item.path), "-af",
                               f"aresample=44100,apad=whole_len={int(ROFORMER_MIN_SECONDS * 44100) + 1}",
                               "-ac", "1", "-c:a", "pcm_s24le", str(source))
            produced = [folder / Path(p).name for p in separator.separate(str(source))]
            output = folder / f"{i:05d}.wav"
            if source != item.path:
                run_ffmpeg("-i", str(produced[0]), "-t", f"{length:.6f}", "-c:a", "pcm_s24le", str(output))
                produced[0].unlink()
                source.unlink()
            else:
                produced[0].replace(output)
            for extra in produced[1:]:
                extra.unlink(missing_ok=True)
            emit(f"{label} {n}/{len(todo)}")
    return [replace(item, path=folder / f"{i:05d}.wav") for i, item in enumerate(items)]


def merge_speech(stamps: list[dict], *, target_min: float = 3.0, target_max: float = 10.0, hard_max: float = 15.0,
                 max_gap: float = 1.5) -> list[dict]:
    """Join short VAD islands into 3-10 s phrases, keeping the natural pauses (GPT-SoVITS learns best from these)."""
    groups: list[dict] = []
    for stamp in sorted(({"start": float(s["start"]), "end": float(s["end"])} for s in stamps),
                        key=lambda s: s["start"]):
        if groups:
            last = groups[-1]
            combined = stamp["end"] - last["start"]
            if stamp["start"] - last["end"] <= max_gap and (
                    combined <= target_max or (last["end"] - last["start"] < target_min and combined <= hard_max)):
                last["end"] = max(last["end"], stamp["end"])
                continue
        groups.append(stamp)
    if len(groups) >= 2:                          # a short tail joins the phrase before it
        tail, previous = groups[-1], groups[-2]
        if tail["end"] - tail["start"] < target_min and tail["end"] - previous["start"] <= hard_max \
                and tail["start"] - previous["end"] <= max_gap:
            previous["end"] = tail["end"]
            groups.pop()
    return groups


def slice_speech(items: list[Item], folder: Path) -> list[Item]:
    import soundfile as sf
    from silero_vad import get_speech_timestamps, load_silero_vad, read_audio

    folder.mkdir(parents=True, exist_ok=True)
    model = load_silero_vad(onnx=True)
    clips = []
    for i, item in enumerate(items):
        existing = sorted(folder.glob(f"{i:05d}_*.wav"))
        if not existing:
            stamps = get_speech_timestamps(read_audio(str(item.path), sampling_rate=16000), model, threshold=0.5,
                                           sampling_rate=16000, min_speech_duration_ms=800, max_speech_duration_s=15,
                                           min_silence_duration_ms=350, speech_pad_ms=120, return_seconds=True)
            audio, rate = sf.read(str(item.path), dtype="float32", always_2d=False)
            for j, stamp in enumerate(merge_speech(stamps)):
                start, end = int(stamp["start"] * rate), min(len(audio), int(stamp["end"] * rate))
                if end > start:
                    sf.write(str(folder / f"{i:05d}_{j:04d}.wav"), audio[start:end], rate, subtype="PCM_24")
            existing = sorted(folder.glob(f"{i:05d}_*.wav"))
            emit(f"split {i + 1}/{len(items)}: {len(existing)} segments")
        clips += [replace(item, path=path) for path in existing]
    return clips


def upsample(items: list[Item], folder: Path, below_hz: int = 32000) -> list[Item]:
    """AP-BWE rebuilds the high frequencies of phrases from sources recorded at a low sample rate (48 kHz out)."""
    import soundfile as sf
    import torch

    from scripts import ap_bwe

    todo = [item for item in items if item.source_rate < below_hz and not done(folder / item.path.name)]
    if todo:
        emit(f"upsampling {len(todo)} low-sample-rate clips")
        folder.mkdir(parents=True, exist_ok=True)
        device, loaded = "cuda" if cuda() else "cpu", {}
        for item in todo:
            rate = ap_bwe.input_rate(item.source_rate)
            if rate not in loaded:
                loaded[rate] = ap_bwe.load(MODELS / "ap-bwe" / f"g_{rate // 1000}kto48k.ckpt", device)
            audio, clip_rate = sf.read(str(item.path), dtype="float32", always_2d=False)   # 48 kHz from decoding
            wide = ap_bwe.extend(loaded[rate], torch.from_numpy(audio)[None].to(device), rate)
            sf.write(str(folder / item.path.name), wide[0].cpu().numpy(), clip_rate, subtype="PCM_24")
    return [replace(item, path=folder / item.path.name) if item.source_rate < below_hz else item for item in items]


def cuda() -> bool:
    import torch
    return torch.cuda.is_available()


class Transcriber:
    """Dual-pass transcription keeping raw outputs; primary follows target or detected language."""

    def __init__(self, language: str) -> None:
        self.language = language
        self.device = "cuda" if cuda() else "cpu"
        import sentencepiece as spm
        from funasr import AutoModel
        from funasr.tokenizer.sentencepiece_tokenizer import SentencepiecesTokenizer
        from faster_whisper import WhisperModel

        def from_bytes(tokenizer: Any) -> None:   # sentencepiece cannot open files under non-ASCII paths
            if tokenizer.sp is None:
                tokenizer.sp = spm.SentencePieceProcessor(model_proto=Path(tokenizer.bpemodel).read_bytes())

        SentencepiecesTokenizer._build_sentence_piece_processor = from_bytes
        folder = next(d for d in SENSEVOICE_DIRS if (d / "model.pt").exists())
        self.sensevoice = AutoModel(model=str(folder), trust_remote_code=False, device=self.device,
                                    disable_update=True)
        self.whisper = WhisperModel(str(MODELS / "faster-whisper-large-v3"), device=self.device,
                                    compute_type="float16" if self.device == "cuda" else "int8")

    def __call__(self, path: Path) -> dict[str, Any]:
        raw = self.sensevoice.generate(input=str(path), language=self.language, use_itn=True)[0].get("text", "")
        heard = parse_sensevoice_output(raw)

        options = {"beam_size": 5, "best_of": 5, "condition_on_previous_text": False, "temperature": 0.0}
        if self.language != "auto":
            options["language"] = self.language
        segments, info = self.whisper.transcribe(str(path), **options)
        whisper = "".join(s.text for s in segments).strip()
        language = self.language if self.language != "auto" else (heard["language"] or info.language or "auto")
        sense = heard["text"]
        primary, alternate = (sense, whisper) if language == "zh" else (whisper, sense)
        return {
            "text": primary or alternate,
            "alternate": alternate if primary else "",
            "language": language,
            "heard_tag": heard["heard_tag"],
            "events": heard["events"],
            "sensevoice_text": sense,
            "whisper_text": whisper,
        }

def normalize(samples: Any, rate: int) -> Any:
    import numpy as np
    import pyloudnorm

    audio = np.asarray(samples, dtype=np.float32)
    audio = audio - float(np.mean(audio))
    loudness = pyloudnorm.Meter(rate).integrated_loudness(audio)
    if math.isfinite(loudness):
        audio = pyloudnorm.normalize.loudness(audio, loudness, -23.0)
    peak, limit = float(np.max(np.abs(audio))), 10 ** (-1 / 20)
    return np.clip(audio * (limit / peak if peak > limit else 1.0), -1.0, 1.0)


# -- the job ------------------------------------------------
def run(job: dict) -> Path:
    import soundfile as sf

    out = Path(job["output"])
    out.mkdir(parents=True, exist_ok=True)
    stages = Path(tempfile.mkdtemp(prefix="stages-", dir=out))
    language = LANGUAGES.get(job.get("language", "auto"), job.get("language", "auto"))
    rejected: list[dict] = []
    sources = collect(job["inputs"])
    if not sources:
        raise RuntimeError("no usable audio or video files found")
    emit(f"found {len(sources)} source files", 2)
    items = []
    for i, source in enumerate(sources):
        target = stages / "00_decoded" / f"{i:05d}.wav"
        if not done(target):
            target.parent.mkdir(parents=True, exist_ok=True)
            run_ffmpeg("-i", str(source), "-vn", "-ac", "1", "-ar", "48000", "-c:a", "pcm_s24le", str(target))
        rate = audio_info(source)[0]
        reason = source_rejection(metrics_of(target), rate)
        if reason:
            rejected.append({"source": str(source), "reason": reason})
        else:
            items.append(Item(target, str(source), rate))
    if not items:
        raise RuntimeError("no usable sources: " + "; ".join(f"{Path(r['source']).name} {r['reason']}" for r in rejected))
    emit("separating background music", 8)
    items = separate(items, BS_ROFORMER, stages / "10_vocals", "separate_bgm")
    emit("removing echo and reverb", 27)
    dry = separate(items, UVR_DEREVERB, stages / "20_dry", "dereverb")
    kept = []
    for before, after in zip(items, dry):         # the dereverb model sometimes makes a tail worse
        m0, m1 = metrics_of(before.path), metrics_of(after.path)
        if m1["reverb_tail_p75_s"] >= 0.18 and m1["reverb_tail_transition_count"] >= 2 and (
                m1["reverb_tail_ratio"] - m0["reverb_tail_ratio"] > 0.01 or m1["reverb_tail_ratio"] > 0.30):
            rejected.append({"source": after.source, "reason": "reverb_after_dereverb"})
        else:
            kept.append(after)
    emit("slicing speech phrases", 43)
    clips = slice_speech(kept, stages / "30_slices")
    clips = upsample(clips, stages / "40_bandwidth")
    emit("transcribing and checking quality", 65)
    transcribe = Transcriber(language)
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    entries = []
    for n, clip in enumerate(clips, 1):
        samples, rate = sf.read(str(clip.path), dtype="float32", always_2d=False)
        quality = basic_audio_quality_metrics(samples, rate)
        reason = clip_rejection(quality, clip.source_rate)
        if not reason:
            target = out / "wavs" / f"{len(entries) + 1:06d}.wav"
            normalized = normalize(samples, rate)
            sf.write(str(target), normalized, rate, subtype="PCM_24")
            asr = transcribe(target)
            entries.append({
                "audio": str(target.resolve()), "source": clip.source, "source_rate": clip.source_rate,
                **asr, "quality": basic_audio_quality_metrics(normalized, rate),
            })
        if reason:
            rejected.append({"source": clip.source, "clip": clip.path.name, "reason": reason})
        if n % 10 == 0 or n == len(clips):
            emit(f"checked {n}/{len(clips)}, kept {len(entries)}", 65 + 33 * n / len(clips))
    if not entries:
        raise RuntimeError("no clips passed quality gates")
    manifest = out / "manifest.json"
    manifest.write_text(json.dumps({"language": language, "entries": entries, "rejected": rejected},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    emit(f"done: kept {len(entries)}, rejected {len(rejected)}", 100)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess character audio material")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(json.loads(args.config.read_text(encoding="utf-8")))
        return 0
    except Exception as exc:
        print(json.dumps({"error": True, "message": f"preprocess failed: {type(exc).__name__} {exc}"}, ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
