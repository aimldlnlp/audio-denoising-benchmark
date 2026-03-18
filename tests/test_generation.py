from pathlib import Path

import numpy as np

from audio_denoising_benchmark.config import load_config
from audio_denoising_benchmark.data.benchmark import _focus_window_from_interference
from audio_denoising_benchmark.pipeline.stages import generate_stage
from audio_denoising_benchmark.utils.audio import load_wav


def test_generate_stage_creates_expected_clip_counts(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config = load_config(repo_root / "configs" / "fast_dev.yaml")
    config.project_root = tmp_path
    config.run.output_root = "outputs/test_generation"

    manifest = generate_stage(config, force=True)

    assert manifest["reference_count"] == 2
    assert manifest["degraded_count"] == 12

    first_clip = manifest["clips"][0]
    audio, sample_rate = load_wav(config.output_dir / first_clip["degraded_path"])
    assert sample_rate == config.dataset.sample_rate
    assert audio.ndim == 1
    assert len(audio) > 0
    assert 0.0 <= float(first_clip["focus_start_seconds"]) <= float(first_clip["duration_seconds"])
    assert 0.25 <= float(first_clip["focus_duration_seconds"]) <= float(first_clip["duration_seconds"])
    assert isinstance(first_clip["focus_strategy"], str)


def test_focus_window_tracks_late_event() -> None:
    sample_rate = 100
    interference = np.zeros(sample_rate * 8, dtype=np.float32)
    interference[sample_rate * 5 : sample_rate * 5 + 12] = 1.0

    focus_start_seconds, focus_duration_seconds, focus_strategy = _focus_window_from_interference(
        interference=interference,
        sample_rate=sample_rate,
        scenario_name="impulsive_clicks",
        window_seconds=2.0,
        smoothing_ms=50.0,
        lead_ratio=0.4,
    )

    assert focus_duration_seconds == 2.0
    assert focus_start_seconds > 3.0
    assert focus_strategy == "event_centered"
