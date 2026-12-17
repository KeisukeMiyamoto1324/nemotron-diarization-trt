# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted for CUDA inference with TensorRT.

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .kernels import analysis_windows

HOP = 160
STFT_HALF = 256
WINDOW_HALF = 200


class AudioFeatures:
    def __init__(self, config: dict, device: torch.device) -> None:
        expected = (16_000, 160, 512, 400, 128)
        actual = tuple(config[key] for key in ("sampling_rate", "hop_length", "n_fft", "win_length", "feature_size"))
        if actual != expected:
            raise ValueError(f"Unsupported log-mel settings: {actual}")
        self.device = device
        self.preemphasis = config["preemphasis"]
        self.window = torch.hann_window(400, periodic=False, device=device)
        self.mel = self._filters().to(device)

    @staticmethod
    def _filters() -> Tensor:
        hz = np.linspace(0, 8000, 257)
        boundaries = np.linspace(0, 15 + np.log(8) / (np.log(6.4) / 27), 130)
        edges = np.where(boundaries < 15, boundaries * (200 / 3), 1000 * np.exp((boundaries - 15) * np.log(6.4) / 27))
        rises = (hz[None, :] - edges[:-2, None]) / np.diff(edges)[:-1, None]
        falls = (edges[2:, None] - hz[None, :]) / np.diff(edges)[1:, None]
        filters = np.maximum(0, np.minimum(rises, falls)) * (2 / (edges[2:] - edges[:-2]))[:, None]
        return torch.from_numpy(filters.astype(np.float32)).T.contiguous()

    def extract(self, wave: NDArray[np.float32], start: int, count: int, origin: int = 0) -> Tensor:
        if count == 0:
            return torch.empty((0, 128), device=self.device, dtype=torch.float16)
        cuda_wave = torch.from_numpy(wave).pin_memory().to(self.device, non_blocking=True)
        result = torch.empty((count, 128), device=self.device, dtype=torch.float16)
        for offset in range(0, count, 8192):
            size = min(8192, count - offset)
            frames = analysis_windows(cuda_wave, self.window, start + offset, size, origin, self.preemphasis)
            fft = torch.fft.rfft(frames)
            spectrum = fft.real.square() + fft.imag.square()
            mel = spectrum @ self.mel
            result[offset : offset + size].copy_((mel + 2**-24).log())
        return result
