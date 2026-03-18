"""Baseline denoising methods."""

from __future__ import annotations

import numpy as np
from scipy import signal

from audio_denoising_benchmark.methods.base import BaseDenoiser
from audio_denoising_benchmark.utils.audio import safe_clip


class PassthroughDenoiser(BaseDenoiser):
    """Return the input unchanged."""

    def __init__(self) -> None:
        super().__init__(name="passthrough", config={})

    def process(self, audio: np.ndarray, sample_rate: int, **kwargs: object) -> np.ndarray:
        return np.asarray(audio, dtype=np.float32).copy()


class MovingAverageDenoiser(BaseDenoiser):
    """Apply a short smoothing kernel."""

    def __init__(self, window_ms: float) -> None:
        super().__init__(name="moving_average", config={"window_ms": window_ms})
        self.window_ms = window_ms

    def process(self, audio: np.ndarray, sample_rate: int, **kwargs: object) -> np.ndarray:
        window_length = max(3, int(self.window_ms * sample_rate / 1000.0))
        if window_length % 2 == 0:
            window_length += 1
        kernel = np.ones(window_length, dtype=np.float32) / float(window_length)
        smoothed = signal.convolve(np.asarray(audio, dtype=np.float32), kernel, mode="same")
        return safe_clip(smoothed)
