"""Method registry and factory."""

from __future__ import annotations

from audio_denoising_benchmark.config import AppConfig
from audio_denoising_benchmark.methods.base import BaseDenoiser
from audio_denoising_benchmark.methods.baselines import MovingAverageDenoiser, PassthroughDenoiser
from audio_denoising_benchmark.methods.filtering import NotchHumDenoiser
from audio_denoising_benchmark.methods.spectral import (
    SpectralGateDenoiser,
    SpectralSubtractionDenoiser,
    WienerSpectralDenoiser,
)


def build_methods(config: AppConfig) -> list[BaseDenoiser]:
    """Instantiate active denoisers from the configuration."""

    stft = config.methods.stft
    available: dict[str, BaseDenoiser] = {
        "passthrough": PassthroughDenoiser(),
        "moving_average": MovingAverageDenoiser(window_ms=float(config.methods.moving_average["window_ms"])),
        "notch_hum": NotchHumDenoiser(
            hum_frequencies_hz=[float(item) for item in config.methods.notch_hum["hum_frequencies_hz"]],
            harmonics=int(config.methods.notch_hum["harmonics"]),
            quality_factor=float(config.methods.notch_hum["quality_factor"]),
        ),
        "wiener": WienerSpectralDenoiser(
            frame_length=int(stft["frame_length"]),
            hop_length=int(stft["hop_length"]),
            window=str(stft["window"]),
            noise_percentile=float(config.methods.wiener["noise_percentile"]),
            smoothing=float(config.methods.wiener["smoothing"]),
        ),
        "spectral_subtraction": SpectralSubtractionDenoiser(
            frame_length=int(stft["frame_length"]),
            hop_length=int(stft["hop_length"]),
            window=str(stft["window"]),
            noise_percentile=float(config.methods.spectral_subtraction["noise_percentile"]),
            subtraction_factor=float(config.methods.spectral_subtraction["subtraction_factor"]),
            floor_gain=float(config.methods.spectral_subtraction["floor_gain"]),
        ),
        "spectral_gate": SpectralGateDenoiser(
            frame_length=int(stft["frame_length"]),
            hop_length=int(stft["hop_length"]),
            window=str(stft["window"]),
            noise_percentile=float(config.methods.spectral_gate["noise_percentile"]),
            threshold_std=float(config.methods.spectral_gate["threshold_std"]),
            floor_gain=float(config.methods.spectral_gate["floor_gain"]),
        ),
    }
    return [available[name] for name in config.methods.active]
