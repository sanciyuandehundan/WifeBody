"""Speech bandwidth extension for sources recorded at a low sample rate: AP-BWE rebuilds 48 kHz speech from
8/12/16/24 kHz audio in one pass (hundreds of times faster than real time on a GPU).

AP-BWE: Ye-Xin Lu, Yang Ai, Hui-Peng Du, Zhen-Hua Ling, "Towards High-Quality and Efficient Speech Bandwidth
Extension with Parallel Amplitude and Phase Prediction", https://github.com/yxlu-0102/AP-BWE (MIT, code and
weights). The generator below follows models/model.py at 751710f; the weights come from the rsxdalv/AP-BWE mirror.

Copyright (c) 2023 Ye-Xin Lu. MIT License; the full text is in licenses/AP-BWE-MIT.txt.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

RATES = (24000, 16000, 12000, 8000)             # one model per input rate, all 48 kHz out
N_FFT, HOP, WIN, CHANNELS, LAYERS = 1024, 80, 320, 512, 8


def input_rate(source_rate: int) -> int:
    """The model for a source: 22.05 kHz counts as 24 kHz (it only lacks 11-12 kHz)."""
    return next((rate for rate in RATES if rate <= source_rate * 1.1), RATES[-1])


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, dim * 3)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(dim * 3, dim)
        self.gamma = nn.Parameter(torch.ones(dim) / LAYERS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(self.dwconv(x).transpose(1, 2))
        return x + (self.gamma * self.pwconv2(self.act(self.pwconv1(y)))).transpose(1, 2)


class Generator(nn.Module):
    """Amplitude and phase streams that talk to each other and extend the narrowband spectra."""

    def __init__(self) -> None:
        super().__init__()
        bins = N_FFT // 2 + 1
        self.conv_pre_mag = nn.Conv1d(bins, CHANNELS, 7, 1, padding=3)
        self.norm_pre_mag = nn.LayerNorm(CHANNELS, eps=1e-6)
        self.conv_pre_pha = nn.Conv1d(bins, CHANNELS, 7, 1, padding=3)
        self.norm_pre_pha = nn.LayerNorm(CHANNELS, eps=1e-6)
        self.convnext_mag = nn.ModuleList(ConvNeXtBlock(CHANNELS) for _ in range(LAYERS))
        self.convnext_pha = nn.ModuleList(ConvNeXtBlock(CHANNELS) for _ in range(LAYERS))
        self.norm_post_mag = nn.LayerNorm(CHANNELS, eps=1e-6)
        self.norm_post_pha = nn.LayerNorm(CHANNELS, eps=1e-6)
        self.linear_post_mag = nn.Linear(CHANNELS, bins)
        self.linear_post_pha_r = nn.Linear(CHANNELS, bins)
        self.linear_post_pha_i = nn.Linear(CHANNELS, bins)

    def forward(self, mag: torch.Tensor, pha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_mag = self.norm_pre_mag(self.conv_pre_mag(mag).transpose(1, 2)).transpose(1, 2)
        x_pha = self.norm_pre_pha(self.conv_pre_pha(pha).transpose(1, 2)).transpose(1, 2)
        for block_mag, block_pha in zip(self.convnext_mag, self.convnext_pha):
            x_mag = x_mag + x_pha
            x_pha = x_pha + x_mag
            x_mag, x_pha = block_mag(x_mag), block_pha(x_pha)
        mag_wb = mag + self.linear_post_mag(self.norm_post_mag(x_mag.transpose(1, 2))).transpose(1, 2)
        x_pha = self.norm_post_pha(x_pha.transpose(1, 2))
        pha_wb = torch.atan2(self.linear_post_pha_i(x_pha), self.linear_post_pha_r(x_pha)).transpose(1, 2)
        return mag_wb, pha_wb


def load(checkpoint: Path, device: str) -> Generator:
    model = Generator()
    model.load_state_dict(torch.load(str(checkpoint), map_location="cpu", weights_only=True)["generator"])
    return model.to(device).eval()


@torch.no_grad()
def extend(model: Generator, audio: torch.Tensor, rate: int) -> torch.Tensor:
    """48 kHz mono audio [1, T] whose real content stops at rate / 2 -> the same audio with the high band rebuilt."""
    import torchaudio.functional as F
    narrow = F.resample(F.resample(audio, 48000, rate), rate, 48000)[:, :audio.size(1)]
    window = torch.hann_window(WIN, device=audio.device)
    spec = torch.stft(narrow, N_FFT, HOP, WIN, window, center=True, pad_mode="reflect", return_complex=True)
    mag, pha = model(torch.log(spec.abs() + 1e-4), spec.angle())
    return torch.istft(torch.polar(torch.exp(mag), pha), N_FFT, HOP, WIN, window, center=True, length=audio.size(1))
