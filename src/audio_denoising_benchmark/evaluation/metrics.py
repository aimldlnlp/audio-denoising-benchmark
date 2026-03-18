"""Objective evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np

from audio_denoising_benchmark.config import EvaluationSection
from audio_denoising_benchmark.utils.audio import align_signals, frame_signal, spectral_centroid, stft_transform


def signal_to_noise_ratio(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Compute signal-to-noise ratio in decibels."""

    reference, estimate = align_signals(reference, estimate)
    error = reference - estimate
    reference_power = np.mean(reference**2) + 1e-12
    error_power = np.mean(error**2) + 1e-12
    return float(10.0 * np.log10(reference_power / error_power))


def root_mean_square_error(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Compute root-mean-square error."""

    reference, estimate = align_signals(reference, estimate)
    return float(np.sqrt(np.mean((reference - estimate) ** 2)))


def log_spectral_distance(reference: np.ndarray, estimate: np.ndarray, sample_rate: int) -> float:
    """Compute log-spectral distance over the STFT magnitude."""

    reference, estimate = align_signals(reference, estimate)
    _, _, reference_stft = stft_transform(reference, 1024, 256, "hann")
    _, _, estimate_stft = stft_transform(estimate, 1024, 256, "hann")
    reference_log = np.log10(np.abs(reference_stft) + 1e-8)
    estimate_log = np.log10(np.abs(estimate_stft) + 1e-8)
    return float(np.mean(np.sqrt(np.mean((reference_log - estimate_log) ** 2, axis=0))))


def segmentwise_energy_error(reference: np.ndarray, estimate: np.ndarray, frame_size: int, hop_size: int) -> float:
    """Compute mean absolute frame-wise RMS energy deviation in decibels."""

    reference, estimate = align_signals(reference, estimate)
    reference_frames = frame_signal(reference, frame_size, hop_size)
    estimate_frames = frame_signal(estimate, frame_size, hop_size)
    reference_rms_db = 20.0 * np.log10(np.sqrt(np.mean(reference_frames**2, axis=1)) + 1e-8)
    estimate_rms_db = 20.0 * np.log10(np.sqrt(np.mean(estimate_frames**2, axis=1)) + 1e-8)
    return float(np.mean(np.abs(reference_rms_db - estimate_rms_db)))


def spectral_centroid_shift(reference: np.ndarray, estimate: np.ndarray, sample_rate: int) -> float:
    """Compute mean spectral centroid shift."""

    reference, estimate = align_signals(reference, estimate)
    reference_centroid = spectral_centroid(reference, sample_rate)
    estimate_centroid = spectral_centroid(estimate, sample_rate)
    min_length = min(len(reference_centroid), len(estimate_centroid))
    return float(np.mean(np.abs(reference_centroid[:min_length] - estimate_centroid[:min_length])))


def composite_score(
    reference: np.ndarray,
    degraded: np.ndarray,
    restored: np.ndarray,
    sample_rate: int,
    evaluation_config: EvaluationSection,
) -> dict[str, float]:
    """Calculate the benchmark metric set and composite ranking score."""

    reference, degraded, restored = align_signals(reference, degraded, restored)
    frame_size = max(128, int(sample_rate * evaluation_config.frame_duration_ms / 1000.0))
    hop_size = max(64, frame_size // 2)

    degraded_snr = signal_to_noise_ratio(reference, degraded)
    restored_snr = signal_to_noise_ratio(reference, restored)
    snr_improvement = restored_snr - degraded_snr
    rmse = root_mean_square_error(reference, restored)
    lsd = log_spectral_distance(reference, restored, sample_rate)
    energy_error = segmentwise_energy_error(reference, restored, frame_size=frame_size, hop_size=hop_size)
    centroid_shift_hz = spectral_centroid_shift(reference, restored, sample_rate)

    ranking = evaluation_config.ranking
    snr_term = np.clip((snr_improvement + 3.0) / 18.0, 0.0, 1.0)
    rmse_term = np.clip(1.0 - (rmse / (np.std(reference) + 1e-8)), 0.0, 1.0)
    lsd_term = np.clip(1.0 - (lsd / ranking["lsd_reference"]), 0.0, 1.0)
    energy_term = np.clip(1.0 - (energy_error / ranking["energy_reference_db"]), 0.0, 1.0)
    centroid_term = np.clip(1.0 - (centroid_shift_hz / ranking["centroid_reference_hz"]), 0.0, 1.0)

    score = 100.0 * (
        ranking["snr_improvement_weight"] * snr_term
        + ranking["rmse_weight"] * rmse_term
        + ranking["lsd_weight"] * lsd_term
        + ranking["energy_weight"] * energy_term
        + ranking["centroid_weight"] * centroid_term
    )

    return {
        "snr_db": round(restored_snr, 4),
        "snr_improvement_db": round(snr_improvement, 4),
        "rmse": round(rmse, 6),
        "log_spectral_distance": round(lsd, 6),
        "segmental_energy_error_db": round(energy_error, 6),
        "spectral_centroid_shift_hz": round(centroid_shift_hz, 4),
        "composite_score": round(float(score), 4),
    }


def format_metric_row(base_fields: dict[str, Any], metrics: dict[str, float]) -> dict[str, Any]:
    """Merge metadata and metrics into a single output row."""

    row = dict(base_fields)
    row.update(metrics)
    return row
