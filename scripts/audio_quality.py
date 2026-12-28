"""Measure audio loudness, clipping, noise floor, active segments, reverb, and bandwidth."""

from __future__ import annotations

import math

import numpy as np


def _frame_db(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    return rms, 20.0 * np.log10(np.maximum(rms, 1e-8))


def _activity_threshold(frame_db: np.ndarray) -> float:
    return max(-48.0, float(np.percentile(frame_db, 95)) - 32.0)


def _spans(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _noise(audio: np.ndarray, rate: int) -> tuple[float, bool]:
    """SNR from 50 ms frames: speech frames against the quiet ones. Unreliable when there are no quiet frames
    (a tightly cropped clip), so such a clip is never rejected on a made-up number."""
    size = max(1, int(rate * 0.05))
    usable = audio[: audio.size - audio.size % size]
    if not usable.size:
        return 0.0, False
    rms, db = _frame_db(usable.reshape(-1, size))
    threshold = _activity_threshold(db)
    active, inactive = rms[db >= threshold], rms[db < threshold]
    if active.size < 2 or inactive.size < 2:
        return 0.0, False
    signal, noise = float(np.percentile(active, 50)), float(np.percentile(inactive, 75))
    return min(60.0, max(0.0, 20.0 * math.log10(max(signal, 1e-8) / max(noise, 1e-8)))), True


def _continuity(audio: np.ndarray, rate: int) -> dict[str, float]:
    """How much of the clip is speech (20 ms frames), and how much low-level decay follows the ends of speech:
    real silence leaves no tail, a decaying copy of the preceding speech (reverb) does."""
    step = 0.02
    size = max(1, int(round(rate * step)))
    count = audio.size // size
    if count <= 0:
        return {"speech_active_ratio": 1.0, "reverb_tail_ratio": 0.0, "reverb_tail_p75_s": 0.0,
                "reverb_tail_transition_count": 0.0}
    _rms, db = _frame_db(audio[: count * size].reshape(count, size))
    speech = db >= _activity_threshold(db)
    for left, right in _spans(speech):            # drop clicks under 60 ms ...
        if right - left < 3:
            speech[left:right] = False
    islands = _spans(speech)
    for left, right in zip(islands[:-1], islands[1:]):
        if right[0] - left[1] <= 4:               # ... and close gaps between phonemes up to 80 ms
            speech[left[1]:right[0]] = True
    if not len(_spans(speech)):
        return {"speech_active_ratio": 0.0, "reverb_tail_ratio": 0.0, "reverb_tail_p75_s": 0.0,
                "reverb_tail_transition_count": 0.0}

    noise_db, speech_db = float(np.percentile(db, 20)), float(np.percentile(db, 90))
    gate = noise_db + max(6.0, min(18.0, max(0.0, speech_db - noise_db) * 0.45))
    gate = max(-58.0, min(-24.0, min(gate, speech_db - 3.0)))
    loud = db >= gate
    window = max(1, int(round(0.30 / step)))
    flags: list[bool] = []
    ends: list[float] = []
    for transition in np.flatnonzero(loud[:-1] & ~loud[1:])[:40]:
        tail = db[int(transition) + 1: int(transition) + 1 + window]
        tail_like = (tail > noise_db + 3.0) & (tail < gate)
        flags.extend(bool(value) for value in tail_like)
        if tail_like.any():
            ends.append((int(np.flatnonzero(tail_like)[-1]) + 1) * step)
    return {"speech_active_ratio": round(float(np.mean(speech)), 4),
            "reverb_tail_ratio": round(float(np.mean(flags)) if flags else 0.0, 4),
            "reverb_tail_p75_s": round(float(np.percentile(ends, 75)) if ends else 0.0, 4),
            "reverb_tail_transition_count": float(len(ends))}


def _bandwidth(audio: np.ndarray, rate: int) -> dict[str, float]:
    """The frequency below which 99.9 % of the speech energy lies, and the share above 8 kHz (so a single
    encoder spike cannot make a narrow-band recording look healthy)."""
    size, hop = 2048, 1024
    if audio.size < size:
        audio = np.pad(audio, (0, size - audio.size))
    starts = np.arange(0, max(1, audio.size - size + 1), hop)
    if starts.size > 1500:                        # long recordings: an even sample of frames is enough
        starts = starts[np.linspace(0, starts.size - 1, 1500).astype(np.int64)]
    frames = np.stack([audio[int(start): int(start) + size] for start in starts])
    _rms, db = _frame_db(frames)
    active = frames[db >= _activity_threshold(db)]
    power = np.sum(np.square(np.abs(np.fft.rfft((active if active.size else frames)
                                                 * np.hanning(size).astype(np.float32), axis=1))), axis=0)
    frequencies = np.fft.rfftfreq(size, d=1.0 / rate)
    power[frequencies < 80.0] = 0.0
    total = float(np.sum(power))
    if total <= 1e-20:
        return {"effective_bandwidth_hz": 0.0, "high_band_energy_ratio": 0.0}
    index = min(len(frequencies) - 1, int(np.searchsorted(np.cumsum(power) / total, 0.999, side="left")))
    return {"effective_bandwidth_hz": round(float(frequencies[index]), 1),
            "high_band_energy_ratio": round(float(np.sum(power[frequencies >= 8000.0]) / total), 7)}


def basic_audio_quality_metrics(samples, sample_rate: int) -> dict[str, float]:
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    rate = int(sample_rate)
    if audio.size == 0 or rate <= 0 or not np.isfinite(audio).all():
        return {"duration_s": 0.0, "rms_db": -120.0, "clipping_ratio": 1.0, "dc_offset": 0.0,
                "estimated_snr_db": 0.0, "snr_reliable": 0.0, "speech_active_ratio": 0.0, "reverb_tail_ratio": 0.0,
                "reverb_tail_p75_s": 0.0, "reverb_tail_transition_count": 0.0, "effective_bandwidth_hz": 0.0,
                "high_band_energy_ratio": 0.0}
    snr, reliable = _noise(audio, rate)
    return {"duration_s": round(audio.size / float(rate), 4),
            "rms_db": round(20.0 * math.log10(max(float(np.sqrt(np.mean(np.square(audio)) + 1e-12)), 1e-8)), 3),
            "clipping_ratio": round(float(np.mean(np.abs(audio) >= 0.999)), 6),
            "dc_offset": round(float(abs(np.mean(audio))), 6),
            "estimated_snr_db": round(snr, 3), "snr_reliable": 1.0 if reliable else 0.0,
            **_continuity(audio, rate), **_bandwidth(audio, rate)}
