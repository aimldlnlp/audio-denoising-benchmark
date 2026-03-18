"""Report and manifest export."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from audio_denoising_benchmark.config import AppConfig
from audio_denoising_benchmark.utils.io import read_json, write_json
from audio_denoising_benchmark.utils.paths import RunPaths


def update_run_manifest(paths: RunPaths, config: AppConfig, **sections: Any) -> dict[str, Any]:
    """Merge stage metadata into the top-level run manifest."""

    manifest = {}
    if paths.manifest_path.exists():
        manifest = read_json(paths.manifest_path)
    manifest.setdefault("run_name", config.run.name)
    manifest.setdefault("created_utc", datetime.now(timezone.utc).isoformat())
    manifest["config"] = config.to_dict()
    manifest.update(sections)
    write_json(paths.manifest_path, manifest)
    return manifest


def build_report_payload(
    config: AppConfig,
    benchmark_manifest: dict[str, Any],
    ranking_rows: list[dict[str, Any]],
    best_scenario_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the final machine-readable report."""

    leader = ranking_rows[0] if ranking_rows else {}
    return {
        "title": "Comparative Audio Denoising Benchmark Under Realistic Recording Conditions",
        "run_name": config.run.name,
        "summary": {
            "reference_count": benchmark_manifest["reference_count"],
            "degraded_count": benchmark_manifest["degraded_count"],
            "method_count": len(config.methods.active),
            "top_method": leader.get("method"),
            "top_composite_score": leader.get("composite_score"),
        },
        "ranking": ranking_rows,
        "best_per_scenario": best_scenario_rows,
    }


def build_report_markdown(report_payload: dict[str, Any]) -> str:
    """Render a concise Markdown report."""

    lines = [
        "# Benchmark Report",
        "",
        report_payload["title"],
        "",
        "## Run Summary",
        "",
        f"- Run name: `{report_payload['run_name']}`",
        f"- Reference recordings: {report_payload['summary']['reference_count']}",
        f"- Degraded recordings: {report_payload['summary']['degraded_count']}",
        f"- Methods evaluated: {report_payload['summary']['method_count']}",
        f"- Top-ranked method: `{report_payload['summary']['top_method']}`",
        f"- Top composite score: {report_payload['summary']['top_composite_score']}",
        "",
        "## Method Ranking",
        "",
        "| Rank | Method | Composite Score | SNR Improvement (dB) |",
        "| --- | --- | ---: | ---: |",
    ]
    for row in report_payload["ranking"]:
        lines.append(
            f"| {row['rank']} | {row['method']} | {row['composite_score']} | {row['snr_improvement_db']} |"
        )

    lines.extend(["", "## Best Method Per Scenario", "", "| Scenario | Method | Composite Score |", "| --- | --- | ---: |"])
    for row in report_payload["best_per_scenario"]:
        lines.append(f"| {row['scenario']} | {row['method']} | {row['composite_score']} |")

    lines.extend(
        [
            "",
            "## Interpretation Notes",
            "",
            "- Composite score balances noise suppression and preservation metrics.",
            "- Use scenario-level summaries to understand where specialized methods outperform broad-spectrum approaches.",
            "- Inspect the exported failure-case figure and demo videos for qualitative review.",
        ]
    )
    return "\n".join(lines) + "\n"
