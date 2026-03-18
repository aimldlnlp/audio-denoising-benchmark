"""Output path management."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from audio_denoising_benchmark.config import AppConfig


@dataclass(slots=True)
class RunPaths:
    root: Path
    benchmark_root: Path
    reference_dir: Path
    degraded_dir: Path
    metadata_dir: Path
    restored_root: Path
    evaluation_dir: Path
    export_root: Path
    png_dir: Path
    gif_dir: Path
    mp4_dir: Path
    logs_dir: Path
    manifest_path: Path

    @classmethod
    def from_config(cls, config: AppConfig) -> "RunPaths":
        root = config.output_dir
        export_root = root / "exports"
        return cls(
            root=root,
            benchmark_root=root / "benchmark",
            reference_dir=root / "benchmark" / "reference",
            degraded_dir=root / "benchmark" / "degraded",
            metadata_dir=root / "benchmark" / "metadata",
            restored_root=root / "restored",
            evaluation_dir=root / "evaluation",
            export_root=export_root,
            png_dir=export_root / "png",
            gif_dir=export_root / "gif",
            mp4_dir=export_root / "mp4",
            logs_dir=root / "logs",
            manifest_path=root / "manifest.json",
        )

    def ensure(self) -> None:
        for directory in (
            self.root,
            self.benchmark_root,
            self.reference_dir,
            self.degraded_dir,
            self.metadata_dir,
            self.restored_root,
            self.evaluation_dir,
            self.export_root,
            self.png_dir,
            self.gif_dir,
            self.mp4_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def relative_to_root(self, path: Path) -> str:
        return str(path.relative_to(self.root))

    def reference_audio_path(self, reference_id: str) -> Path:
        return self.reference_dir / f"{reference_id}.wav"

    def degraded_audio_path(self, clip_id: str) -> Path:
        return self.degraded_dir / f"{clip_id}.wav"

    def restored_method_dir(self, method_name: str) -> Path:
        return self.restored_root / method_name

    def restored_audio_path(self, method_name: str, clip_id: str) -> Path:
        return self.restored_method_dir(method_name) / f"{clip_id}.wav"

    def benchmark_manifest_json(self) -> Path:
        return self.metadata_dir / "benchmark_manifest.json"

    def benchmark_manifest_csv(self) -> Path:
        return self.metadata_dir / "benchmark_manifest.csv"

    def reference_manifest_json(self) -> Path:
        return self.metadata_dir / "reference_manifest.json"

    def restoration_manifest_json(self) -> Path:
        return self.metadata_dir / "restoration_manifest.json"

    def restoration_manifest_csv(self) -> Path:
        return self.metadata_dir / "restoration_manifest.csv"

    def evaluation_metrics_csv(self) -> Path:
        return self.evaluation_dir / "metrics_detailed.csv"

    def evaluation_metrics_json(self) -> Path:
        return self.evaluation_dir / "metrics_detailed.json"

    def method_summary_csv(self) -> Path:
        return self.evaluation_dir / "summary_by_method.csv"

    def scenario_summary_csv(self) -> Path:
        return self.evaluation_dir / "summary_by_scenario_method.csv"

    def ranking_csv(self) -> Path:
        return self.evaluation_dir / "ranking.csv"

    def best_per_scenario_csv(self) -> Path:
        return self.evaluation_dir / "best_per_scenario.csv"

    def report_json(self) -> Path:
        return self.root / "report.json"

    def report_md(self) -> Path:
        return self.root / "report.md"
