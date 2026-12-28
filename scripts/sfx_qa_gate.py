#!/usr/bin/env python3
"""Wave 16B SFX & Voice QA Gate (zero soundfile dependency; scipy + numpy + matplotlib).

Evaluates any WAV file against tier-specific thresholds (`t1_sleep`, `t2_soft`, `t3_nsfw`):
  - 4x oversampled True Peak (dBFS)
  - Hard clip sample count (|x| >= 0.999)
  - Baked flat-top clip runs (>= 3 consecutive samples with |dx| < 1e-5 and |x| >= 0.70)
  - Active Crest Factor (dB)
  - >4 kHz sibilance energy ratio
  - Spectral flatness (median & p90; catches Zonos metallic vocoder distortion e.g. 0.132)
  - Spectral centroid (Hz)
  - 1.2-5.0 Hz rhythmic wet-slap envelope autocorrelation peak

Outputs JSON report and a 3-panel spectrogram diagnostic PNG.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    matplotlib = None
    plt = None
    HAS_MPL = False  # noqa: E402
import numpy as np  # noqa: E402
from scipy.io import wavfile  # noqa: E402
from scipy.signal import resample_poly, stft  # noqa: E402

TIER_THRESHOLDS: dict[str, dict[str, float]] = {
    "t1_sleep": {
        "true_peak_db_max": -1.40,
        "hard_clips_max": 0,
        "flat_top_runs_max": 0,
        "crest_factor_db_min": 10.0,
        "sibilance_gt4k_max": 0.08,
        "spectral_flatness_p90_max": 0.08,
        "spectral_centroid_hz_max": 2600.0,
        "wet_slap_autocorr_max": 0.35,
    },
    "t2_soft": {
        "true_peak_db_max": -1.40,
        "hard_clips_max": 0,
        "flat_top_runs_max": 0,
        "crest_factor_db_min": 9.0,
        "sibilance_gt4k_max": 0.18,
        "spectral_flatness_p90_max": 0.10,
        "spectral_centroid_hz_max": 3600.0,
        "wet_slap_autocorr_max": 0.55,
    },
    "t3_nsfw": {
        "true_peak_db_max": -1.40,
        "hard_clips_max": 0,
        "flat_top_runs_max": 2,
        "crest_factor_db_min": 7.5,
        "sibilance_gt4k_max": 0.26,
        "spectral_flatness_p90_max": 0.11,
        "spectral_centroid_hz_max": 4600.0,
        "wet_slap_autocorr_max": 0.90,
    },
}


def load_wav_float(path: str | Path) -> tuple[int, np.ndarray]:
    """Load WAV via scipy.io.wavfile and normalize to float64 in [-1.0, 1.0], shape (N, C)."""
    sr, data = wavfile.read(str(path))
    arr = np.asarray(data)
    if arr.dtype == np.int16:
        x = arr.astype(np.float64) / 32768.0
    elif arr.dtype == np.int32:
        x = arr.astype(np.float64) / 2147483648.0
    elif arr.dtype == np.uint8:
        x = (arr.astype(np.float64) - 128.0) / 128.0
    else:
        x = arr.astype(np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return int(sr), x


def _count_flat_top_runs(x: np.ndarray, min_run: int = 3, amp_thresh: float = 0.70, diff_tol: float = 1e-5) -> int:
    """Count baked flat-top clip runs across all channels."""
    runs = 0
    for ch in range(x.shape[1]):
        sig = x[:, ch]
        if len(sig) < min_run:
            continue
        flat = (np.abs(sig[:-1]) >= amp_thresh) & (np.abs(sig[1:]) >= amp_thresh) & (np.abs(np.diff(sig)) <= diff_tol)
        # Convert boolean run of diffs of length >= (min_run - 1)
        padded = np.concatenate(([False], flat, [False]))
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        runs += int(np.sum((ends - starts) >= (min_run - 1)))
    return runs


def _envelope_autocorr_band(mono: np.ndarray, sr: int, f_lo: float = 1.2, f_hi: float = 5.0) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute normalized envelope autocorrelation peak in [f_lo, f_hi] Hz (rhythmic wet-slap detector)."""
    env_sr = 100
    hop = max(1, sr // env_sr)
    n_frames = len(mono) // hop
    if n_frames < 40:
        return 0.0, np.array([0.0]), np.array([0.0])
    framed = mono[: n_frames * hop].reshape(n_frames, hop)
    env = np.sqrt(np.mean(framed * framed, axis=1))
    env = env - float(np.mean(env))
    denom = float(np.dot(env, env))
    if denom <= 1e-18:
        return 0.0, np.array([0.0]), np.array([0.0])
    ac = np.correlate(env, env, mode="full")[n_frames - 1 :] / denom
    lags_s = np.arange(len(ac), dtype=np.float64) / (sr / hop)
    lo_s, hi_s = 1.0 / f_hi, 1.0 / f_lo
    mask = (lags_s >= lo_s) & (lags_s <= hi_s)
    peak = float(np.max(ac[mask])) if np.any(mask) else 0.0
    return peak, lags_s, ac


def evaluate_wav(
    wav_path: str | Path,
    tier: str = "t2_soft",
    png_out: str | Path | None = None,
    json_out: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a WAV file against tier thresholds and optionally write JSON + 3-panel PNG."""
    tier_key = tier.strip().lower()
    if tier_key not in TIER_THRESHOLDS:
        raise ValueError(f"Unknown tier {tier!r}; expected one of {sorted(TIER_THRESHOLDS)}")
    limits = TIER_THRESHOLDS[tier_key]

    wav_path = Path(wav_path)
    sr, stereo = load_wav_float(wav_path)
    n_samples, n_ch = stereo.shape
    duration_s = n_samples / float(sr) if sr > 0 else 0.0
    mono = np.mean(stereo, axis=1)

    # 1. 4x oversampled True Peak
    up4 = resample_poly(stereo, 4, 1, axis=0) if n_samples > 8 else stereo
    true_peak_lin = float(np.max(np.abs(up4), initial=0.0))
    true_peak_db = float(20.0 * np.log10(max(true_peak_lin, 1e-12)))

    # 2. Hard clips & baked flat-top runs
    hard_clips = int(np.sum(np.abs(stereo) >= 0.999))
    flat_top_runs = _count_flat_top_runs(stereo)

    # 3. Crest Factor (dB) on active region (>-50 dBFS)
    sample_peak = float(np.max(np.abs(stereo), initial=0.0))
    active_mask = np.abs(mono) > 10.0 ** (-50.0 / 20.0)
    active_sig = mono[active_mask] if np.sum(active_mask) > max(32, sr // 50) else mono
    rms_lin = float(np.sqrt(np.mean(active_sig * active_sig) + 1e-24))
    rms_db = float(20.0 * np.log10(max(rms_lin, 1e-12)))
    peak_db = float(20.0 * np.log10(max(sample_peak, 1e-12)))
    crest_factor_db = float(peak_db - rms_db)

    # 4. STFT metrics: >4 kHz sibilance ratio, spectral flatness, spectral centroid
    nperseg = min(1024, max(64, n_samples))
    freqs, times, zxx = stft(mono, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    power = (np.abs(zxx) ** 2) + 1e-24
    frame_energy = np.sum(power, axis=0)
    active_frames = frame_energy > (float(np.max(frame_energy)) * 1e-4)
    if not np.any(active_frames):
        active_frames = np.ones_like(frame_energy, dtype=bool)

    total_power = float(np.sum(power[:, active_frames]))
    gt4k_mask = freqs > 4000.0
    sibilance_gt4k = float(np.sum(power[gt4k_mask][:, active_frames]) / max(total_power, 1e-24))

    # Spectral flatness per frame (Wiener entropy: exp(mean(log(P))) / mean(P))
    p_band = power[freqs >= 80.0]
    if p_band.shape[0] == 0:
        p_band = power
    geom_mean = np.exp(np.mean(np.log(p_band), axis=0))
    arith_mean = np.mean(p_band, axis=0)
    flatness_frames = geom_mean / np.maximum(arith_mean, 1e-24)
    spectral_flatness_median = float(np.median(flatness_frames[active_frames]))
    spectral_flatness_p90 = float(np.percentile(flatness_frames[active_frames], 90))

    # Spectral centroid (Hz)
    centroid_frames = np.sum(freqs[:, None] * power, axis=0) / np.maximum(frame_energy, 1e-24)
    spectral_centroid_hz = float(np.mean(centroid_frames[active_frames]))

    # 5. 1.2-5.0 Hz rhythmic wet-slap autocorrelation
    wet_slap_autocorr, lags_s, ac = _envelope_autocorr_band(mono, sr, 1.2, 5.0)

    metrics = {
        "sample_rate": sr,
        "channels": n_ch,
        "duration_s": round(duration_s, 4),
        "true_peak_db": round(true_peak_db, 3),
        "hard_clips": hard_clips,
        "flat_top_runs": flat_top_runs,
        "rms_db": round(rms_db, 3),
        "crest_factor_db": round(crest_factor_db, 3),
        "sibilance_gt4k_ratio": round(sibilance_gt4k, 4),
        "spectral_flatness_median": round(spectral_flatness_median, 4),
        "spectral_flatness_p90": round(spectral_flatness_p90, 4),
        "spectral_centroid_hz": round(spectral_centroid_hz, 1),
        "wet_slap_autocorr": round(wet_slap_autocorr, 4),
    }

    failures: list[str] = []
    if true_peak_db > limits["true_peak_db_max"]:
        failures.append(f"true_peak_db {true_peak_db:.2f} > {limits['true_peak_db_max']:.2f}")
    if hard_clips > limits["hard_clips_max"]:
        failures.append(f"hard_clips {hard_clips} > {int(limits['hard_clips_max'])}")
    if flat_top_runs > limits["flat_top_runs_max"]:
        failures.append(f"flat_top_runs {flat_top_runs} > {int(limits['flat_top_runs_max'])}")
    if crest_factor_db < limits["crest_factor_db_min"]:
        failures.append(f"crest_factor_db {crest_factor_db:.2f} < {limits['crest_factor_db_min']:.2f}")
    if sibilance_gt4k > limits["sibilance_gt4k_max"]:
        failures.append(f"sibilance_gt4k {sibilance_gt4k:.4f} > {limits['sibilance_gt4k_max']:.4f}")
    if spectral_flatness_p90 > limits["spectral_flatness_p90_max"]:
        failures.append(
            f"spectral_flatness_p90 {spectral_flatness_p90:.4f} > {limits['spectral_flatness_p90_max']:.4f}"
        )
    if spectral_centroid_hz > limits["spectral_centroid_hz_max"]:
        failures.append(
            f"spectral_centroid_hz {spectral_centroid_hz:.1f} > {limits['spectral_centroid_hz_max']:.1f}"
        )
    if wet_slap_autocorr > limits["wet_slap_autocorr_max"]:
        failures.append(
            f"wet_slap_autocorr {wet_slap_autocorr:.4f} > {limits['wet_slap_autocorr_max']:.4f}"
        )

    passed = len(failures) == 0
    report: dict[str, Any] = {
        "file": str(wav_path),
        "tier": tier_key,
        "passed": passed,
        "failures": failures,
        "metrics": metrics,
        "thresholds": limits,
    }

    if png_out is not None:
        png_path = Path(png_out)
        png_path.parent.mkdir(parents=True, exist_ok=True)
        _render_3panel_png(
            png_path=png_path,
            title=f"{wav_path.name} [{tier_key}] - {'PASS' if passed else 'FAIL'}",
            sr=sr,
            stereo=stereo,
            freqs=freqs,
            times=times,
            power=power,
            flatness_frames=flatness_frames,
            lags_s=lags_s,
            ac=ac,
            report=report,
        )
        report["png_path"] = str(png_path)

    if json_out is not None:
        json_path = Path(json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        report["json_path"] = str(json_path)

    return report


def _render_3panel_png(
    *,
    png_path: Path,
    title: str,
    sr: int,
    stereo: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    power: np.ndarray,
    flatness_frames: np.ndarray,
    lags_s: np.ndarray,
    ac: np.ndarray,
    report: dict[str, Any],
) -> None:
    if not HAS_MPL:
        return
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), dpi=130)
    fig.suptitle(title, fontsize=12, fontweight="bold", color="#1b5e20" if report["passed"] else "#b71c1c")

    # Panel 1: Waveform + True Peak ceiling
    t = np.arange(stereo.shape[0], dtype=np.float64) / max(sr, 1)
    axes[0].plot(t, stereo[:, 0], lw=0.6, alpha=0.85, label="Ch 0 (L)")
    if stereo.shape[1] > 1:
        axes[0].plot(t, stereo[:, 1], lw=0.6, alpha=0.65, label="Ch 1 (R)")
    ceil_lin = 10.0 ** (-1.5 / 20.0)
    axes[0].axhline(ceil_lin, color="#d32f2f", ls="--", lw=0.8, label="-1.5 dBFS ceiling")
    axes[0].axhline(-ceil_lin, color="#d32f2f", ls="--", lw=0.8)
    m = report["metrics"]
    axes[0].set_title(
        f"Waveform | TP={m['true_peak_db']:.2f} dBFS | Clips={m['hard_clips']} | FlatRuns={m['flat_top_runs']} | Crest={m['crest_factor_db']:.1f} dB",
        fontsize=9.5,
    )
    axes[0].set_ylabel("Amp")
    axes[0].set_ylim(-1.05, 1.05)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(alpha=0.25)

    # Panel 2: Spectrogram with 4 kHz sibilance line
    spec_db = 10.0 * np.log10(np.maximum(power, 1e-12))
    vmax = float(np.percentile(spec_db, 99.5))
    vmin = vmax - 75.0
    im = axes[1].pcolormesh(times, freqs / 1000.0, spec_db, shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
    axes[1].axhline(4.0, color="#00e5ff", ls="--", lw=1.0, label="4.0 kHz LPF / Sibilance")
    axes[1].set_ylim(0.0, min(16.0, sr / 2000.0))
    axes[1].set_ylabel("Freq (kHz)")
    axes[1].set_title(
        f"Spectrogram | >4kHz={m['sibilance_gt4k_ratio']*100:.1f}% | Centroid={m['spectral_centroid_hz']:.0f} Hz",
        fontsize=9.5,
    )
    axes[1].legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=axes[1], pad=0.01, label="dB")

    # Panel 3: Spectral flatness timeline + 1.2-5.0 Hz autocorr inset
    axes[2].plot(times, flatness_frames, color="#1565c0", lw=1.0, label="Spectral Flatness")
    axes[2].axhline(
        report["thresholds"]["spectral_flatness_p90_max"],
        color="#ef6c00",
        ls="--",
        lw=0.9,
        label=f"Flatness p90 cap ({report['thresholds']['spectral_flatness_p90_max']:.2f})",
    )
    axes[2].set_ylim(0.0, max(0.25, float(np.max(flatness_frames, initial=0.1)) * 1.15))
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Flatness")
    axes[2].set_title(
        f"Vocoder Flatness (med={m['spectral_flatness_median']:.3f}, p90={m['spectral_flatness_p90']:.3f}) | Wet-Slap AC (1.2-5 Hz)={m['wet_slap_autocorr']:.3f}",
        fontsize=9.5,
    )
    axes[2].legend(loc="upper left", fontsize=8)
    axes[2].grid(alpha=0.25)

    ax_ac = axes[2].twinx()
    mask_ac = lags_s <= 1.0
    if np.any(mask_ac):
        ax_ac.plot(lags_s[mask_ac] * max(times[-1], 1.0), ac[mask_ac], color="#6a1b9a", alpha=0.55, lw=0.9, label="Env AC (0-1s lag)")
    ax_ac.set_ylabel("Env AC", color="#6a1b9a")
    ax_ac.set_ylim(-0.5, 1.05)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(str(png_path))
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave 16B SFX & Voice QA Gate")
    parser.add_argument("wav", help="Path to input WAV file")
    parser.add_argument("--tier", choices=sorted(TIER_THRESHOLDS), default="t2_soft", help="SFX tier profile")
    parser.add_argument("--json-out", default=None, help="Output JSON report path")
    parser.add_argument("--png-out", default=None, help="Output 3-panel spectrogram PNG path")
    parser.add_argument("--out-dir", default=None, help="Directory for default <stem>_qa.json and <stem>_qa.png")
    parser.add_argument("--no-fail-exit", action="store_true", help="Always exit 0 even when QA fails")
    args = parser.parse_args(argv)

    wav_path = Path(args.wav)
    json_out = args.json_out
    png_out = args.png_out
    if args.out_dir:
        out_dir = Path(args.out_dir)
        json_out = json_out or str(out_dir / f"{wav_path.stem}_qa.json")
        png_out = png_out or str(out_dir / f"{wav_path.stem}_qa.png")

    report = evaluate_wav(wav_path, tier=args.tier, png_out=png_out, json_out=json_out)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"] and not args.no_fail_exit:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
