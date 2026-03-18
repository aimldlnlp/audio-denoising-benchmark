from pathlib import Path

from audio_denoising_benchmark.config import load_config


def test_load_fast_dev_config() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config = load_config(repo_root / "configs" / "fast_dev.yaml")

    assert config.run.name == "fast_dev"
    assert config.dataset.sample_rate == 16000
    assert len(config.dataset.scenarios) == 3
    assert "wiener" in config.methods.active
    assert config.export.scroll_window_seconds > 0.0
    assert config.export.scenario_panel_seconds["mixed_field"] >= config.export.panel_seconds
