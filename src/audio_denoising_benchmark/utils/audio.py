"""Audio utilities used across the benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile


def ensure_mono(audio: np.ndarray) -> np.ndarray:
    """Return a mono floating-point signal."""

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        return audio
    if audio.ndim == 2:
        return audio.mean(axis=1)
    raise ValueError("Audio array must be one- or two-dimensional.")


def peak_normalize(audio: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Normalize signal peak while preserving shape."""

    audio = np.asarray(audio, dtype=np.float32)
    max_value = float(np.max(np.abs(audio))) if audio.size else 0.0
    if max_value < 1e-9:
        return audio
    return np.clip(audio * (peak / max_value), -peak, peak)


def safe_clip(audio: np.ndarray, peak: float = 0.999) -> np.ndarray:
    """Clip the audio to a safe range while preserving scale when possible."""

    audio = np.asarray(audio, dtype=np.float32)
    max_value = float(np.max(np.abs(audio))) if audio.size else 0.0
    if max_value <= peak:
        return audio
    return audio * (peak / max_value)


def rms(audio: np.ndarray) -> float:
    """Return root-mean-square energy."""

    audio = np.asarray(audio, dtype=np.float32)
    return float(np.sqrt(np.mean(np.square(audio)) + 1e-12))


def align_signals(*signals: np.ndarray) -> list[np.ndarray]:
    """Trim all signals to the shortest available length."""

    if not signals:
        return []
    min_length = min(len(np.asarray(signal_item)) for signal_item in signals)
    return [np.asarray(signal_item, dtype=np.float32)[:min_length] for signal_item in signals]


def scale_noise_to_snr(reference: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale a noise signal to achieve a target SNR with respect to the reference."""

    reference, noise = align_signals(reference, noise)
    signal_power = np.mean(np.square(reference)) + 1e-12
    noise_power = np.mean(np.square(noise)) + 1e-12
    target_noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(target_noise_power / noise_power)
    return noise * scale


def stft_transform(
    audio: np.ndarray,
    frame_length: int,
    hop_length: int,
    window: str,
    sample_rate: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Short-time Fourier transform wrapper."""

    frequencies, times, matrix = signal.stft(
        np.asarray(audio, dtype=np.float32),
        fs=1.0 if sample_rate is None else float(sample_rate),
        nperseg=frame_length,
        noverlap=frame_length - hop_length,
        window=window,
        boundary="zeros",
        padded=True,
    )
    return frequencies, times, matrix


def istft_transform(matrix: np.ndarray, hop_length: int, window: str, length: int) -> np.ndarray:
    """Inverse short-time Fourier transform wrapper."""

    _, audio = signal.istft(
        matrix,
        noverlap=matrix.shape[0] * 2 - 2 - hop_length,
        window=window,
        input_onesided=True,
    )
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < length:
        audio = np.pad(audio, (0, length - len(audio)))
    return audio[:length]


def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write PCM WAV audio to disk."""

    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(safe_clip(audio), -1.0, 1.0)
    wavfile.write(file_path, sample_rate, (clipped * 32767.0).astype(np.int16))


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Load audio from disk as mono float32."""

    sample_rate, audio = wavfile.read(Path(path))
    if np.issubdtype(audio.dtype, np.integer):
        max_value = max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
        audio = audio.astype(np.float32) / float(max_value)
    else:
        audio = audio.astype(np.float32)
    return ensure_mono(audio), int(sample_rate)


def frame_signal(audio: np.ndarray, frame_size: int, hop_size: int) -> np.ndarray:
    """Create overlapping frames from a 1D signal."""

    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < frame_size:
        audio = np.pad(audio, (0, frame_size - len(audio)))
    remainder = (len(audio) - frame_size) % hop_size
    if remainder:
        audio = np.pad(audio, (0, hop_size - remainder))
    frame_count = 1 + (len(audio) - frame_size) // hop_size
    shape = (frame_count, frame_size)
    strides = (audio.strides[0] * hop_size, audio.strides[0])
    return np.lib.stride_tricks.as_strided(audio, shape=shape, strides=strides).copy()


def spectral_centroid(audio: np.ndarray, sample_rate: int, frame_length: int = 1024, hop_length: int = 256) -> np.ndarray:
    """Compute the spectral centroid over time."""

    frequencies, _, matrix = stft_transform(audio, frame_length, hop_length, "hann", sample_rate=sample_rate)
    magnitude = np.abs(matrix) + 1e-8
    return np.sum(frequencies[:, None] * magnitude, axis=0) / np.sum(magnitude, axis=0)


def welch_psd(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Estimate power spectral density using Welch averaging."""

    return signal.welch(np.asarray(audio, dtype=np.float32), fs=sample_rate, nperseg=1024)
