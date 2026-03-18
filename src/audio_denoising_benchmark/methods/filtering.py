"""Frequency-selective filtering methods."""

from __future__ import annotations

import numpy as np
from scipy import signal

from audio_denoising_benchmark.methods.base import BaseDenoiser
from audio_denoising_benchmark.utils.audio import safe_clip


class NotchHumDenoiser(BaseDenoiser):
    """Apply a bank of notch filters at common mains frequencies and harmonics."""

    def __init__(self, hum_frequencies_hz: list[float], harmonics: int, quality_factor: float) -> None:
        super().__init__(
            name="notch_hum",
            config={
                "hum_frequencies_hz": hum_frequencies_hz,
                "harmonics": harmonics,
                "quality_factor": quality_factor,
            },
        )
        self.hum_frequencies_hz = hum_frequencies_hz
        self.harmonics = harmonics
        self.quality_factor = quality_factor

    def process(self, audio: np.ndarray, sample_rate: int, **kwargs: object) -> np.ndarray:
        filtered = np.asarray(audio, dtype=np.float32).copy()
        nyquist = sample_rate * 0.5
        for base_frequency in self.hum_frequencies_hz:
            for harmonic in range(1, self.harmonics + 1):
                center_frequency = base_frequency * harmonic
                if center_frequency >= nyquist * 0.98:
                    continue
                b, a = signal.iirnotch(center_frequency / nyquist, self.quality_factor)
                filtered = signal.filtfilt(b, a, filtered).astype(np.float32)
        return safe_clip(filtered)
