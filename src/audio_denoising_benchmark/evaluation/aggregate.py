"""Aggregation helpers for evaluation outputs."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any


def _mean_group(rows: list[dict[str, Any]], keys: list[str], metric_fields: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)

    outputs: list[dict[str, Any]] = []
    for group_key, group_rows in grouped.items():
        item = {key: value for key, value in zip(keys, group_key, strict=True)}
        for metric_name in metric_fields:
            item[metric_name] = round(mean(float(row[metric_name]) for row in group_rows), 4)
        item["count"] = len(group_rows)
        outputs.append(item)
    return sorted(outputs, key=lambda row: tuple(row[key] for key in keys))


def summarize_by_method(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate metrics by denoising method."""

    metric_fields = [
        "snr_db",
        "snr_improvement_db",
        "rmse",
        "log_spectral_distance",
        "segmental_energy_error_db",
        "spectral_centroid_shift_hz",
        "composite_score",
    ]
    summary = _mean_group(rows, ["method"], metric_fields)
    return sorted(summary, key=lambda item: item["composite_score"], reverse=True)


def summarize_by_scenario_method(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate metrics by scenario and method."""

    metric_fields = [
        "snr_db",
        "snr_improvement_db",
        "rmse",
        "log_spectral_distance",
        "segmental_energy_error_db",
        "spectral_centroid_shift_hz",
        "composite_score",
    ]
    summary = _mean_group(rows, ["scenario", "method"], metric_fields)
    return sorted(summary, key=lambda item: (item["scenario"], -item["composite_score"]))


def rank_methods(summary_by_method: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Create a ranking table from the method summary."""

    ranked = []
    for index, row in enumerate(sorted(summary_by_method, key=lambda item: item["composite_score"], reverse=True), start=1):
        ranked.append({"rank": index, **row})
    return ranked


def best_per_scenario(summary_by_scenario_method: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select the top method for each scenario."""

    best_rows: dict[str, dict[str, Any]] = {}
    for row in summary_by_scenario_method:
        scenario = row["scenario"]
        if scenario not in best_rows or float(row["composite_score"]) > float(best_rows[scenario]["composite_score"]):
            best_rows[scenario] = row
    return sorted(best_rows.values(), key=lambda item: item["scenario"])


def select_visual_cases(
    rows: list[dict[str, Any]],
    representative_cases_per_scenario: int,
    max_visual_cases: int,
) -> list[dict[str, Any]]:
    """Pick high-value cases for detailed plotting."""

    selected: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    scenarios = sorted({row["scenario"] for row in rows})
    for scenario in scenarios:
        scenario_rows = sorted(
            [row for row in rows if row["scenario"] == scenario],
            key=lambda item: float(item["composite_score"]),
            reverse=True,
        )
        count = 0
        for row in scenario_rows:
            key = (row["clip_id"], row["method"])
            if key in seen_pairs:
                continue
            selected.append(row)
            seen_pairs.add(key)
            count += 1
            if count >= representative_cases_per_scenario:
                break
            if len(selected) >= max_visual_cases:
                return selected
        if len(selected) >= max_visual_cases:
            break
    return selected[:max_visual_cases]


def select_failure_case(rows: list[dict[str, Any]], excluded_methods: list[str]) -> dict[str, Any]:
    """Pick a low-performing case for failure analysis."""

    candidates = [row for row in rows if row["method"] not in excluded_methods]
    return min(candidates, key=lambda item: float(item["composite_score"]))
