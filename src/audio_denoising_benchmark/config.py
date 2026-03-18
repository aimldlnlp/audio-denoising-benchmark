"""Configuration loading and validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class ScenarioConfig:
    name: str
    tags: list[str]
    severity_snr_db: dict[str, float]


@dataclass(slots=True)
class RunSection:
    name: str
    output_root: str
    seed: int
    cache: bool
    save_wav: bool
    log_level: str


@dataclass(slots=True)
class DatasetSection:
    sample_rate: int
    reference_clips_per_archetype: int
    duration_seconds: tuple[float, float]
    archetypes: list[str]
    scenarios: list[ScenarioConfig]


@dataclass(slots=True)
class MethodSection:
    active: list[str]
    moving_average: dict[str, Any]
    notch_hum: dict[str, Any]
    stft: dict[str, Any]
    wiener: dict[str, Any]
    spectral_subtraction: dict[str, Any]
    spectral_gate: dict[str, Any]


@dataclass(slots=True)
class EvaluationSection:
    frame_duration_ms: float
    ranking: dict[str, float]


@dataclass(slots=True)
class ExportSection:
    representative_cases_per_scenario: int
    failure_case_method_exclude: list[str]
    png_dpi: int
    gif_fps: int
    video_fps: int
    panel_seconds: float
    scenario_panel_seconds: dict[str, float]
    scroll_window_seconds: float
    focus_smoothing_ms: float
    focus_lead_ratio: float
    max_visual_cases: int


@dataclass(slots=True)
class AppConfig:
    run: RunSection
    dataset: DatasetSection
    methods: MethodSection
    evaluation: EvaluationSection
    export: ExportSection
    config_path: Path
    project_root: Path

    @property
    def output_dir(self) -> Path:
        return (self.project_root / self.run.output_root).resolve()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["config_path"] = str(self.config_path)
        data["project_root"] = str(self.project_root)
        data["output_dir"] = str(self.output_dir)
        return data


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Configuration file {path} does not contain a mapping.")
    return payload


def _validate_duration(duration_values: list[float] | tuple[float, float]) -> tuple[float, float]:
    if len(duration_values) != 2:
        raise ValueError("dataset.duration_seconds must contain exactly two values.")
    start, end = float(duration_values[0]), float(duration_values[1])
    if start <= 0 or end <= 0 or end < start:
        raise ValueError("dataset.duration_seconds must define a positive min/max range.")
    return start, end


def _build_scenarios(raw_scenarios: list[dict[str, Any]]) -> list[ScenarioConfig]:
    scenarios: list[ScenarioConfig] = []
    seen_names: set[str] = set()
    for item in raw_scenarios:
        name = str(item["name"])
        if name in seen_names:
            raise ValueError(f"Duplicate scenario name detected: {name}")
        seen_names.add(name)
        severity_map = {str(key): float(value) for key, value in dict(item["severity_snr_db"]).items()}
        if not severity_map:
            raise ValueError(f"Scenario {name} must define severity_snr_db.")
        scenarios.append(
            ScenarioConfig(
                name=name,
                tags=[str(tag) for tag in item.get("tags", [])],
                severity_snr_db=severity_map,
            )
        )
    return scenarios


def load_config(config_path: str | Path) -> AppConfig:
    """Load and validate the benchmark configuration."""

    path = Path(config_path).expanduser().resolve()
    project_root = path.parent.parent if path.parent.name == "configs" else Path.cwd().resolve()
    payload = _read_yaml(path)

    run_raw = payload["run"]
    dataset_raw = payload["dataset"]
    methods_raw = payload["methods"]
    evaluation_raw = payload["evaluation"]
    export_raw = payload["export"]

    config = AppConfig(
        run=RunSection(
            name=str(run_raw["name"]),
            output_root=str(run_raw["output_root"]),
            seed=int(run_raw["seed"]),
            cache=bool(run_raw["cache"]),
            save_wav=bool(run_raw["save_wav"]),
            log_level=str(run_raw["log_level"]).upper(),
        ),
        dataset=DatasetSection(
            sample_rate=int(dataset_raw["sample_rate"]),
            reference_clips_per_archetype=int(dataset_raw["reference_clips_per_archetype"]),
            duration_seconds=_validate_duration(dataset_raw["duration_seconds"]),
            archetypes=[str(item) for item in dataset_raw["archetypes"]],
            scenarios=_build_scenarios(dataset_raw["scenarios"]),
        ),
        methods=MethodSection(
            active=[str(item) for item in methods_raw["active"]],
            moving_average=dict(methods_raw["moving_average"]),
            notch_hum=dict(methods_raw["notch_hum"]),
            stft=dict(methods_raw["stft"]),
            wiener=dict(methods_raw["wiener"]),
            spectral_subtraction=dict(methods_raw["spectral_subtraction"]),
            spectral_gate=dict(methods_raw["spectral_gate"]),
        ),
        evaluation=EvaluationSection(
            frame_duration_ms=float(evaluation_raw["frame_duration_ms"]),
            ranking={str(key): float(value) for key, value in dict(evaluation_raw["ranking"]).items()},
        ),
        export=ExportSection(
            representative_cases_per_scenario=int(export_raw["representative_cases_per_scenario"]),
            failure_case_method_exclude=[str(item) for item in export_raw["failure_case_method_exclude"]],
            png_dpi=int(export_raw["png_dpi"]),
            gif_fps=int(export_raw["gif_fps"]),
            video_fps=int(export_raw["video_fps"]),
            panel_seconds=float(export_raw["panel_seconds"]),
            scenario_panel_seconds={str(key): float(value) for key, value in dict(export_raw.get("scenario_panel_seconds", {})).items()},
            scroll_window_seconds=float(export_raw.get("scroll_window_seconds", min(1.2, float(export_raw["panel_seconds"])))),
            focus_smoothing_ms=float(export_raw.get("focus_smoothing_ms", 80.0)),
            focus_lead_ratio=float(export_raw.get("focus_lead_ratio", 0.35)),
            max_visual_cases=int(export_raw["max_visual_cases"]),
        ),
        config_path=path,
        project_root=project_root,
    )

    if config.dataset.sample_rate <= 0:
        raise ValueError("dataset.sample_rate must be positive.")
    if config.dataset.reference_clips_per_archetype <= 0:
        raise ValueError("dataset.reference_clips_per_archetype must be positive.")
    if not config.dataset.archetypes:
        raise ValueError("dataset.archetypes must not be empty.")
    if not config.methods.active:
        raise ValueError("methods.active must not be empty.")
    if config.export.max_visual_cases <= 0:
        raise ValueError("export.max_visual_cases must be positive.")
    if config.export.panel_seconds <= 0:
        raise ValueError("export.panel_seconds must be positive.")
    if config.export.scroll_window_seconds <= 0:
        raise ValueError("export.scroll_window_seconds must be positive.")
    if config.export.focus_smoothing_ms <= 0:
        raise ValueError("export.focus_smoothing_ms must be positive.")
    if not (0.0 <= config.export.focus_lead_ratio <= 1.0):
        raise ValueError("export.focus_lead_ratio must be between 0 and 1.")

    return config
