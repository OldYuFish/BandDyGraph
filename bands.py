"""Window-local frequency decomposition and joint, sample-dependent band gating."""

import math

import torch
from torch import nn
from torch.nn import functional as F


BANDS = (("delta", 1.0, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 13.0),
         ("beta", 13.0, 30.0), ("low_gamma", 30.0, 45.0))


class FixedFilterBank(nn.Module):
    """Window-local zero-phase raised-cosine filter bank (no fitted statistics)."""

    def __init__(self, length: int, sample_rate: float = 128.0):
        super().__init__()
        if length <= 1 or sample_rate <= 2 * BANDS[-1][2]:
            raise ValueError("Invalid window length / sampling rate")
        self.length = int(length)
        self.pad = min(int(2 * sample_rate), self.length - 1)
        self.fft_length = self.length + 2 * self.pad
        freq = torch.fft.rfftfreq(self.fft_length, d=1.0 / sample_rate)
        masks = []
        for _, low, high in BANDS:
            # Crossover at nominal boundary; transition spans +/-0.5 Hz.
            up = 0.5 - 0.5 * torch.cos(math.pi * ((freq - low + 0.5) / 1.0).clamp(0, 1))
            down = 0.5 + 0.5 * torch.cos(math.pi * ((freq - high + 0.5) / 1.0).clamp(0, 1))
            masks.append(up * down)
        self.register_buffer("masks", torch.stack(masks))

    def spectrum(self, x):
        if x.ndim != 3 or x.shape[-1] != self.length:
            raise ValueError(f"Expected (batch,channels,{self.length}), got {tuple(x.shape)}")
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.fft.rfft(F.pad(x.float(), (self.pad, self.pad), mode="reflect"))

    def band(self, spectrum, index):
        with torch.autocast(device_type=spectrum.device.type, enabled=False):
            z = torch.fft.irfft(spectrum * self.masks[index], n=self.fft_length)
            return z[..., self.pad:self.pad + self.length].contiguous()

    def forward(self, x):
        spectrum = self.spectrum(x)
        return torch.stack([self.band(spectrum, i) for i in range(len(self.masks))], dim=1)


class DynamicBandGate(nn.Module):
    """Score the five normalized descriptors jointly and reserve 2% for each band."""

    def __init__(self, feature_dim):
        super().__init__()
        self.project = nn.Linear(feature_dim, 8)
        self.score = nn.Linear(len(BANDS) * 8, len(BANDS))
        nn.init.normal_(self.score.weight, std=0.001)
        nn.init.zeros_(self.score.bias)

    def forward(self, features):
        with torch.autocast(device_type=features.device.type, enabled=False):
            # Normalize only the routing descriptor; classifier sees original feature amplitudes.
            descriptor = F.normalize(features.float(), dim=-1, eps=1e-6)
            hidden = torch.tanh(self.project(descriptor)).flatten(1)
            return 0.02 + 0.9 * self.score(hidden).softmax(-1)
