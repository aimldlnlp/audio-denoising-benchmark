import numpy as np

from audio_denoising_benchmark.config import EvaluationSection
from audio_denoising_benchmark.evaluation.metrics import composite_score


def test_composite_score_rewards_cleaner_restoration() -> None:
    sample_rate = 16000
    time_axis = np.arange(sample_rate) / sample_rate
    reference = np.sin(2.0 * np.pi * 220.0 * time_axis).astype(np.float32)
    rng = np.random.default_rng(0)
    degraded = reference + 0.1 * rng.normal(size=reference.shape).astype(np.float32)
    restored = reference + 0.03 * rng.normal(size=reference.shape).astype(np.float32)

    evaluation = EvaluationSection(
        frame_duration_ms=64.0,
        ranking={
            "snr_improvement_weight": 0.35,
            "rmse_weight": 0.15,
            "lsd_weight": 0.25,
            "energy_weight": 0.15,
            "centroid_weight": 0.10,
            "lsd_reference": 2.5,
            "energy_reference_db": 6.0,
            "centroid_reference_hz": 1200.0,
        },
    )

    metrics = composite_score(reference, degraded, restored, sample_rate, evaluation)

    assert metrics["snr_improvement_db"] > 0.0
    assert metrics["composite_score"] > 50.0
