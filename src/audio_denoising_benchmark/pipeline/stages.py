"""Benchmark pipeline stages."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tqdm import tqdm

from audio_denoising_benchmark.config import AppConfig
from audio_denoising_benchmark.data.benchmark import generate_benchmark
from audio_denoising_benchmark.evaluation.aggregate import (
    best_per_scenario,
    rank_methods,
    select_failure_case,
    select_visual_cases,
    summarize_by_method,
    summarize_by_scenario_method,
)
from audio_denoising_benchmark.evaluation.metrics import composite_score, format_metric_row
from audio_denoising_benchmark.export.reporting import build_report_markdown, build_report_payload, update_run_manifest
from audio_denoising_benchmark.methods.registry import build_methods
from audio_denoising_benchmark.utils.audio import align_signals, load_wav, save_wav
from audio_denoising_benchmark.utils.io import read_csv, read_json, write_csv, write_json
from audio_denoising_benchmark.utils.logging_utils import configure_logging
from audio_denoising_benchmark.utils.paths import RunPaths


def _load_benchmark_manifest(paths: RunPaths) -> dict[str, Any]:
    return read_json(paths.benchmark_manifest_json())


def _audio_from_relative(paths: RunPaths, relative_path: str) -> tuple[Any, int]:
    return load_wav(paths.root / relative_path)


def _ensure_benchmark(config: AppConfig, force: bool = False) -> dict[str, Any]:
    paths = RunPaths.from_config(config)
    if not paths.benchmark_manifest_json().exists():
        return generate_stage(config, force=force)
    return _load_benchmark_manifest(paths)


def _ensure_restorations(config: AppConfig, force: bool = False) -> list[dict[str, Any]]:
    paths = RunPaths.from_config(config)
    if not paths.restoration_manifest_json().exists():
        return run_stage(config, force=force)
    return read_json(paths.restoration_manifest_json())


def _ensure_evaluation(config: AppConfig, force: bool = False) -> dict[str, Any]:
    paths = RunPaths.from_config(config)
    if not paths.evaluation_metrics_json().exists():
        return evaluate_stage(config, force=force)
    return {"metrics": read_json(paths.evaluation_metrics_json())}


def _clear_directory_files(directory: Path) -> None:
    """Remove previously exported files while keeping the directory structure intact."""

    if not directory.exists():
        return
    for child in directory.iterdir():
        if child.is_file():
            child.unlink()


def _focus_window_from_clip(config: AppConfig, clip_record: dict[str, Any]) -> tuple[float, float]:
    """Return a focus window for export, with backward-compatible defaults."""

    clip_duration = float(clip_record["duration_seconds"])
    default_duration = min(
        clip_duration,
        config.export.scenario_panel_seconds.get(clip_record["scenario"], config.export.panel_seconds),
    )
    start = float(clip_record.get("focus_start_seconds", 0.0))
    duration = float(clip_record.get("focus_duration_seconds", default_duration))
    duration = max(0.25, min(duration, clip_duration))
    start = max(0.0, min(start, max(0.0, clip_duration - duration)))
    return start, duration


def generate_stage(config: AppConfig, force: bool = False) -> dict[str, Any]:
    """Run benchmark curation."""

    paths = RunPaths.from_config(config)
    logger = configure_logging(paths.logs_dir, "generate", config.run.log_level)
    manifest = generate_benchmark(config, paths, logger, force=force)
    update_run_manifest(
        paths,
        config,
        benchmark={
            "reference_count": manifest["reference_count"],
            "degraded_count": manifest["degraded_count"],
            "benchmark_manifest": paths.relative_to_root(paths.benchmark_manifest_json()),
        },
    )
    return manifest


def run_stage(config: AppConfig, force: bool = False) -> list[dict[str, Any]]:
    """Run all active denoising methods."""

    paths = RunPaths.from_config(config)
    paths.ensure()
    logger = configure_logging(paths.logs_dir, "run", config.run.log_level)
    benchmark_manifest = _ensure_benchmark(config, force=force)
    methods = build_methods(config)
    records: list[dict[str, Any]] = []

    progress = tqdm(total=len(benchmark_manifest["clips"]) * len(methods), desc="Run denoisers", leave=False)
    for clip_record in benchmark_manifest["clips"]:
        degraded_audio, sample_rate = _audio_from_relative(paths, clip_record["degraded_path"])
        for method in methods:
            method.fit()
            restored_path = paths.restored_audio_path(method.name, clip_record["clip_id"])
            if not restored_path.parent.exists():
                restored_path.parent.mkdir(parents=True, exist_ok=True)
            if force or not restored_path.exists():
                restored_audio = method.process(degraded_audio, sample_rate, clip_id=clip_record["clip_id"], scenario=clip_record["scenario"])
                save_wav(restored_path, restored_audio, sample_rate)

            records.append(
                {
                    "clip_id": clip_record["clip_id"],
                    "reference_id": clip_record["reference_id"],
                    "method": method.name,
                    "scenario": clip_record["scenario"],
                    "severity": clip_record["severity"],
                    "target_snr_db": clip_record["target_snr_db"],
                    "sample_rate": sample_rate,
                    "restored_path": paths.relative_to_root(restored_path),
                }
            )
            progress.update(1)
    progress.close()

    csv_rows = [dict(record) for record in records]
    write_json(paths.restoration_manifest_json(), records)
    write_csv(paths.restoration_manifest_csv(), csv_rows)
    logger.info("Denoising stage complete for %s restorations.", len(records))
    update_run_manifest(
        paths,
        config,
        restoration={
            "method_count": len(methods),
            "restoration_count": len(records),
            "restoration_manifest": paths.relative_to_root(paths.restoration_manifest_json()),
        },
    )
    return records


def evaluate_stage(config: AppConfig, force: bool = False) -> dict[str, Any]:
    """Compute detailed metrics and aggregated rankings."""

    paths = RunPaths.from_config(config)
    paths.ensure()
    logger = configure_logging(paths.logs_dir, "evaluate", config.run.log_level)
    benchmark_manifest = _ensure_benchmark(config, force=force)
    restoration_records = _ensure_restorations(config, force=force)

    clip_map = {clip["clip_id"]: clip for clip in benchmark_manifest["clips"]}
    metric_rows: list[dict[str, Any]] = []
    audio_cache: dict[str, tuple[Any, int]] = {}

    def cached_audio(relative_path: str) -> tuple[Any, int]:
        if relative_path not in audio_cache:
            audio_cache[relative_path] = _audio_from_relative(paths, relative_path)
        return audio_cache[relative_path]

    progress = tqdm(total=len(restoration_records), desc="Evaluate restorations", leave=False)
    for restoration_record in restoration_records:
        clip_record = clip_map[restoration_record["clip_id"]]
        reference_audio, sample_rate = cached_audio(clip_record["reference_path"])
        degraded_audio, _ = cached_audio(clip_record["degraded_path"])
        restored_audio, _ = cached_audio(restoration_record["restored_path"])
        reference_audio, degraded_audio, restored_audio = align_signals(reference_audio, degraded_audio, restored_audio)
        metrics = composite_score(reference_audio, degraded_audio, restored_audio, sample_rate, config.evaluation)
        row = format_metric_row(
            {
                "clip_id": clip_record["clip_id"],
                "reference_id": clip_record["reference_id"],
                "scenario": clip_record["scenario"],
                "severity": clip_record["severity"],
                "target_snr_db": clip_record["target_snr_db"],
                "duration_seconds": clip_record["duration_seconds"],
                "sample_rate": sample_rate,
                "method": restoration_record["method"],
                "reference_path": clip_record["reference_path"],
                "degraded_path": clip_record["degraded_path"],
                "restored_path": restoration_record["restored_path"],
                "focus_start_seconds": clip_record.get("focus_start_seconds", 0.0),
                "focus_duration_seconds": clip_record.get("focus_duration_seconds", min(float(clip_record["duration_seconds"]), config.export.panel_seconds)),
                "focus_strategy": clip_record.get("focus_strategy", "legacy_default"),
            },
            metrics,
        )
        metric_rows.append(row)
        progress.update(1)
    progress.close()

    summary_by_method = summarize_by_method(metric_rows)
    summary_by_scenario_method = summarize_by_scenario_method(metric_rows)
    ranking_rows = rank_methods(summary_by_method)
    best_scenario_rows = best_per_scenario(summary_by_scenario_method)

    write_json(paths.evaluation_metrics_json(), metric_rows)
    write_csv(paths.evaluation_metrics_csv(), metric_rows)
    write_csv(paths.method_summary_csv(), summary_by_method)
    write_csv(paths.scenario_summary_csv(), summary_by_scenario_method)
    write_csv(paths.ranking_csv(), ranking_rows)
    write_csv(paths.best_per_scenario_csv(), best_scenario_rows)

    report_payload = build_report_payload(config, benchmark_manifest, ranking_rows, best_scenario_rows)
    write_json(paths.report_json(), report_payload)
    paths.report_md().write_text(build_report_markdown(report_payload), encoding="utf-8")

    logger.info("Evaluation stage complete. Top-ranked method: %s", ranking_rows[0]["method"] if ranking_rows else "n/a")
    update_run_manifest(
        paths,
        config,
        evaluation={
            "metrics_rows": len(metric_rows),
            "ranking": paths.relative_to_root(paths.ranking_csv()),
            "report_json": paths.relative_to_root(paths.report_json()),
            "report_md": paths.relative_to_root(paths.report_md()),
        },
    )
    return {
        "metrics": metric_rows,
        "summary_by_method": summary_by_method,
        "summary_by_scenario_method": summary_by_scenario_method,
        "ranking": ranking_rows,
        "best_per_scenario": best_scenario_rows,
    }


def export_stage(config: AppConfig, force: bool = False) -> dict[str, Any]:
    """Generate static plots, GIFs, and MP4 demos."""

    from audio_denoising_benchmark.visualization.animations import (
        create_animated_spectrogram_gif,
        create_scrolling_overlay_gif,
    )
    from audio_denoising_benchmark.visualization.plots import (
        plot_failure_case,
        plot_metric_comparison,
        plot_psd_comparison,
        plot_ranking_summary,
        plot_scenario_heatmap,
        plot_spectrogram_comparison,
        plot_waveform_comparison,
    )
    from audio_denoising_benchmark.visualization.video import create_demo_video

    paths = RunPaths.from_config(config)
    paths.ensure()
    logger = configure_logging(paths.logs_dir, "export", config.run.log_level)
    if force:
        for directory in (paths.png_dir, paths.gif_dir, paths.mp4_dir):
            _clear_directory_files(directory)
    _ensure_evaluation(config, force=force)
    metric_rows = read_json(paths.evaluation_metrics_json())
    summary_by_method = read_csv(paths.method_summary_csv())
    summary_by_scenario_method = read_csv(paths.scenario_summary_csv())
    ranking_rows = read_csv(paths.ranking_csv())
    benchmark_manifest = _load_benchmark_manifest(paths)
    clip_map = {clip["clip_id"]: clip for clip in benchmark_manifest["clips"]}

    export_manifest = {"png": [], "gif": [], "mp4": []}

    plot_metric_comparison(summary_by_method, paths.png_dir / "metric_comparison_by_method.png", config.export.png_dpi)
    export_manifest["png"].append(paths.relative_to_root(paths.png_dir / "metric_comparison_by_method.png"))
    plot_scenario_heatmap(summary_by_scenario_method, paths.png_dir / "scenario_method_heatmap.png", config.export.png_dpi)
    export_manifest["png"].append(paths.relative_to_root(paths.png_dir / "scenario_method_heatmap.png"))
    plot_ranking_summary(ranking_rows, paths.png_dir / "ranking_summary.png", config.export.png_dpi)
    export_manifest["png"].append(paths.relative_to_root(paths.png_dir / "ranking_summary.png"))

    visual_cases = select_visual_cases(
        metric_rows,
        representative_cases_per_scenario=config.export.representative_cases_per_scenario,
        max_visual_cases=config.export.max_visual_cases,
    )
    failure_case = select_failure_case(metric_rows, excluded_methods=config.export.failure_case_method_exclude)

    for case_row in visual_cases:
        clip_record = clip_map[case_row["clip_id"]]
        reference_audio, sample_rate = _audio_from_relative(paths, clip_record["reference_path"])
        degraded_audio, _ = _audio_from_relative(paths, clip_record["degraded_path"])
        restored_audio, _ = _audio_from_relative(paths, case_row["restored_path"])
        reference_audio, degraded_audio, restored_audio = align_signals(reference_audio, degraded_audio, restored_audio)
        focus_start_seconds, focus_duration_seconds = _focus_window_from_clip(config, clip_record)
        base_name = f"{case_row['clip_id']}__{case_row['method']}"

        waveform_path = paths.png_dir / f"waveform_comparison_{base_name}.png"
        spectrogram_path = paths.png_dir / f"spectrogram_comparison_{base_name}.png"
        psd_path = paths.png_dir / f"psd_comparison_{base_name}.png"
        animated_gif_path = paths.gif_dir / f"animated_spectrogram_{base_name}.gif"
        scrolling_gif_path = paths.gif_dir / f"scrolling_overlay_{base_name}.gif"
        demo_video_path = paths.mp4_dir / f"demo_{base_name}.mp4"

        if force or not waveform_path.exists():
            plot_waveform_comparison(reference_audio, degraded_audio, restored_audio, sample_rate, case_row["method"], case_row["scenario"], case_row["clip_id"], waveform_path, config.export.png_dpi)
        if force or not spectrogram_path.exists():
            plot_spectrogram_comparison(reference_audio, degraded_audio, restored_audio, sample_rate, case_row["method"], case_row["scenario"], case_row["clip_id"], spectrogram_path, config.export.png_dpi)
        if force or not psd_path.exists():
            plot_psd_comparison(reference_audio, degraded_audio, restored_audio, sample_rate, case_row["method"], case_row["scenario"], case_row["clip_id"], psd_path, config.export.png_dpi)
        if force or not animated_gif_path.exists():
            create_animated_spectrogram_gif(
                reference_audio,
                degraded_audio,
                restored_audio,
                sample_rate,
                case_row,
                animated_gif_path,
                config.export.gif_fps,
                focus_start_seconds,
                focus_duration_seconds,
            )
        if force or not scrolling_gif_path.exists():
            create_scrolling_overlay_gif(
                reference_audio,
                degraded_audio,
                restored_audio,
                sample_rate,
                case_row,
                scrolling_gif_path,
                config.export.gif_fps,
                focus_start_seconds,
                focus_duration_seconds,
                config.export.scroll_window_seconds,
            )
        if force or not demo_video_path.exists():
            create_demo_video(
                reference_audio,
                degraded_audio,
                restored_audio,
                sample_rate,
                case_row,
                demo_video_path,
                config.export.video_fps,
                focus_start_seconds,
                focus_duration_seconds,
            )

        export_manifest["png"].extend(
            [
                paths.relative_to_root(waveform_path),
                paths.relative_to_root(spectrogram_path),
                paths.relative_to_root(psd_path),
            ]
        )
        export_manifest["gif"].extend(
            [
                paths.relative_to_root(animated_gif_path),
                paths.relative_to_root(scrolling_gif_path),
            ]
        )
        export_manifest["mp4"].append(paths.relative_to_root(demo_video_path))

    failure_clip = clip_map[failure_case["clip_id"]]
    reference_audio, sample_rate = _audio_from_relative(paths, failure_clip["reference_path"])
    degraded_audio, _ = _audio_from_relative(paths, failure_clip["degraded_path"])
    restored_audio, _ = _audio_from_relative(paths, failure_case["restored_path"])
    reference_audio, degraded_audio, restored_audio = align_signals(reference_audio, degraded_audio, restored_audio)
    failure_path = paths.png_dir / f"failure_case_{failure_case['clip_id']}__{failure_case['method']}.png"
    if force or not failure_path.exists():
        plot_failure_case(reference_audio, degraded_audio, restored_audio, sample_rate, failure_case, failure_path, config.export.png_dpi)
    export_manifest["png"].append(paths.relative_to_root(failure_path))

    write_json(paths.export_root / "manifest.json", export_manifest)
    logger.info("Export stage complete: %s PNG, %s GIF, %s MP4 artifacts.", len(export_manifest["png"]), len(export_manifest["gif"]), len(export_manifest["mp4"]))
    update_run_manifest(
        paths,
        config,
        exports={
            "png_count": len(export_manifest["png"]),
            "gif_count": len(export_manifest["gif"]),
            "mp4_count": len(export_manifest["mp4"]),
            "export_manifest": paths.relative_to_root(paths.export_root / "manifest.json"),
        },
    )
    return export_manifest


def full_stage(config: AppConfig, force: bool = False) -> dict[str, Any]:
    """Run the full benchmark pipeline."""

    benchmark = generate_stage(config, force=force)
    restorations = run_stage(config, force=force)
    evaluation = evaluate_stage(config, force=force)
    exports = export_stage(config, force=force)
    return {
        "benchmark": benchmark,
        "restorations": restorations,
        "evaluation": evaluation,
        "exports": exports,
    }
