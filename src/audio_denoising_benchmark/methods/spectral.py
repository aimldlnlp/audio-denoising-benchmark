"""Spectral denoising methods."""

from __future__ import annotations

import numpy as np
from scipy import signal

from audio_denoising_benchmark.methods.base import BaseDenoiser
from audio_denoising_benchmark.utils.audio import istft_transform, safe_clip, stft_transform


def _prepare_spectrum(audio: np.ndarray, frame_length: int, hop_length: int, window: str) -> tuple[np.ndarray, np.ndarray]:
    _, _, spectrum = stft_transform(audio, frame_length, hop_length, window)
    magnitude = np.abs(spectrum)
    return spectrum, magnitude


def _estimate_noise_statistics(power: np.ndarray, noise_percentile: float) -> tuple[np.ndarray, np.ndarray]:
    """Estimate stationary noise statistics from low-energy frames."""

    frame_energy = np.mean(power, axis=0)
    low_frame_count = min(
        power.shape[1],
        max(6, int(np.ceil(power.shape[1] * max(noise_percentile, 0.10)))),
    )
    low_indices = np.argsort(frame_energy)[:low_frame_count]
    noise_power = np.median(power[:, low_indices], axis=1, keepdims=True)
    noise_spread = np.std(power[:, low_indices], axis=1, keepdims=True)

    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float32)
    kernel /= kernel.sum()
    noise_power = signal.convolve(noise_power[:, 0], kernel, mode="same")[:, None]
    noise_spread = signal.convolve(noise_spread[:, 0], kernel, mode="same")[:, None]
    return noise_power.astype(np.float32) + 1e-10, noise_spread.astype(np.float32) + 1e-10


def _smooth_mask(mask: np.ndarray, freq_size: int = 5, time_size: int = 5) -> np.ndarray:
    """Apply gentle two-dimensional smoothing to a spectral mask."""

    freq_kernel = np.ones((freq_size, 1), dtype=np.float32) / float(freq_size)
    time_kernel = np.ones((1, time_size), dtype=np.float32) / float(time_size)
    smoothed = signal.convolve2d(mask, freq_kernel, mode="same", boundary="symm")
    smoothed = signal.convolve2d(smoothed, time_kernel, mode="same", boundary="symm")
    return smoothed.astype(np.float32)


class WienerSpectralDenoiser(BaseDenoiser):
    """Wiener-style spectral filter using a percentile noise estimate."""

    def __init__(self, frame_length: int, hop_length: int, window: str, noise_percentile: float, smoothing: float) -> None:
        super().__init__(
            name="wiener",
            config={
                "frame_length": frame_length,
                "hop_length": hop_length,
                "window": window,
                "noise_percentile": noise_percentile,
                "smoothing": smoothing,
            },
        )
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.window = window
        self.noise_percentile = noise_percentile
        self.smoothing = smoothing

    def process(self, audio: np.ndarray, sample_rate: int, **kwargs: object) -> np.ndarray:
        spectrum, magnitude = _prepare_spectrum(audio, self.frame_length, self.hop_length, self.window)
        power = magnitude**2 + 1e-10
        noise_power, _ = _estimate_noise_statistics(power, self.noise_percentile)
        posteriori_snr = power / noise_power

        gain = np.zeros_like(power, dtype=np.float32)
        previous_gain = np.ones(power.shape[0], dtype=np.float32)
        previous_posterior = posteriori_snr[:, 0].astype(np.float32)
        for frame_index in range(power.shape[1]):
            instantaneous_prior = np.maximum(posteriori_snr[:, frame_index] - 1.0, 0.0).astype(np.float32)
            a_priori_snr = self.smoothing * (previous_gain**2) * previous_posterior + (1.0 - self.smoothing) * instantaneous_prior
            current_gain = a_priori_snr / (1.0 + a_priori_snr)
            gain[:, frame_index] = np.clip(current_gain, 0.12, 1.0)
            previous_gain = gain[:, frame_index]
            previous_posterior = posteriori_snr[:, frame_index].astype(np.float32)

        gain = np.clip(_smooth_mask(gain, freq_size=5, time_size=7), 0.12, 1.0)
        restored = istft_transform(spectrum * gain, self.hop_length, self.window, len(audio))
        return safe_clip(restored)


class SpectralSubtractionDenoiser(BaseDenoiser):
    """Classic spectral subtraction with a conservative floor."""

    def __init__(
        self,
        frame_length: int,
        hop_length: int,
        window: str,
        noise_percentile: float,
        subtraction_factor: float,
        floor_gain: float,
    ) -> None:
        super().__init__(
            name="spectral_subtraction",
            config={
                "frame_length": frame_length,
                "hop_length": hop_length,
                "window": window,
                "noise_percentile": noise_percentile,
                "subtraction_factor": subtraction_factor,
                "floor_gain": floor_gain,
            },
        )
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.window = window
        self.noise_percentile = noise_percentile
        self.subtraction_factor = subtraction_factor
        self.floor_gain = floor_gain

    def process(self, audio: np.ndarray, sample_rate: int, **kwargs: object) -> np.ndarray:
        spectrum, magnitude = _prepare_spectrum(audio, self.frame_length, self.hop_length, self.window)
        power = magnitude**2 + 1e-10
        noise_power, noise_spread = _estimate_noise_statistics(power, self.noise_percentile)
        posteriori_snr = power / noise_power
        adaptive_subtraction = self.subtraction_factor + 0.15 * np.clip(1.5 - np.log10(posteriori_snr + 1e-10), 0.0, 2.0)
        residual_power = np.maximum(
            power - adaptive_subtraction * noise_power - 0.10 * noise_spread,
            self.floor_gain * noise_power,
        )
        gain = np.sqrt(residual_power / power)
        gain = np.clip(_smooth_mask(gain.astype(np.float32), freq_size=5, time_size=5), max(0.10, self.floor_gain), 1.0)
        restored = istft_transform(
            gain * spectrum,
            self.hop_length,
            self.window,
            len(audio),
        )
        return safe_clip(restored)


class SpectralGateDenoiser(BaseDenoiser):
    """Soft spectral gate with temporal smoothing."""

    def __init__(
        self,
        frame_length: int,
        hop_length: int,
        window: str,
        noise_percentile: float,
        threshold_std: float,
        floor_gain: float,
    ) -> None:
        super().__init__(
            name="spectral_gate",
            config={
                "frame_length": frame_length,
                "hop_length": hop_length,
                "window": window,
                "noise_percentile": noise_percentile,
                "threshold_std": threshold_std,
                "floor_gain": floor_gain,
            },
        )
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.window = window
        self.noise_percentile = noise_percentile
        self.threshold_std = threshold_std
        self.floor_gain = floor_gain

    def process(self, audio: np.ndarray, sample_rate: int, **kwargs: object) -> np.ndarray:
        spectrum, magnitude = _prepare_spectrum(audio, self.frame_length, self.hop_length, self.window)
        power = magnitude**2 + 1e-10
        noise_power, noise_spread = _estimate_noise_statistics(power, self.noise_percentile)
        noise_magnitude = np.sqrt(noise_power)
        threshold = noise_magnitude + self.threshold_std * np.sqrt(noise_spread)
        normalized_distance = (magnitude - threshold) / (0.35 * threshold + 1e-10)
        soft_mask = 1.0 / (1.0 + np.exp(-2.4 * normalized_distance))
        soft_mask = self.floor_gain + (1.0 - self.floor_gain) * soft_mask
        soft_mask = signal.medfilt2d(soft_mask, kernel_size=(5, 5)).astype(np.float32)
        soft_mask = np.clip(_smooth_mask(soft_mask, freq_size=5, time_size=7), self.floor_gain, 1.0)
        restored = istft_transform(
            spectrum * soft_mask,
            self.hop_length,
            self.window,
            len(audio),
        )
        return safe_clip(restored)
