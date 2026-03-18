import numpy as np

from audio_denoising_benchmark.methods.baselines import MovingAverageDenoiser
from audio_denoising_benchmark.methods.filtering import NotchHumDenoiser


def test_moving_average_preserves_shape() -> None:
    sample_rate = 16000
    time_axis = np.arange(sample_rate) / sample_rate
    audio = np.sin(2.0 * np.pi * 220.0 * time_axis).astype(np.float32)
    noisy = audio + 0.05 * np.random.default_rng(4).normal(size=audio.shape).astype(np.float32)

    restored = MovingAverageDenoiser(window_ms=3.0).process(noisy, sample_rate)

    assert restored.shape == noisy.shape
    assert np.isfinite(restored).all()


def test_notch_hum_reduces_hum_energy() -> None:
    sample_rate = 16000
    time_axis = np.arange(sample_rate) / sample_rate
    hum = np.sin(2.0 * np.pi * 60.0 * time_axis).astype(np.float32)

    restored = NotchHumDenoiser(hum_frequencies_hz=[60.0], harmonics=1, quality_factor=30.0).process(hum, sample_rate)

    assert np.std(restored) < np.std(hum)
