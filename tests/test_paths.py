from pathlib import Path

from audio_denoising_benchmark.config import load_config
from audio_denoising_benchmark.utils.paths import RunPaths


def test_run_paths_create_directories(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config = load_config(repo_root / "configs" / "fast_dev.yaml")
    config.project_root = tmp_path
    config.run.output_root = "outputs/test_paths"

    paths = RunPaths.from_config(config)
    paths.ensure()

    assert paths.reference_dir.exists()
    assert paths.png_dir.exists()
    assert paths.restored_root.exists()
