"""Benchmark curation pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
from tqdm import tqdm

from audio_denoising_benchmark.config import AppConfig, ScenarioConfig
from audio_denoising_benchmark.data.reference import generate_reference_clip
from audio_denoising_benchmark.utils.audio import peak_normalize, save_wav, scale_noise_to_snr, safe_clip
from audio_denoising_benchmark.utils.io import read_json, write_csv, write_json
from audio_denoising_benchmark.utils.paths import RunPaths


def _relative(paths: RunPaths, artifact_path: Path) -> str:
    return paths.relative_to_root(artifact_path)


def _rng_from_seed(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def _colored_background(length: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, size=length).astype(np.float32)
    b, a = signal.butter(2, [60.0 / (sample_rate * 0.5), 5500.0 / (sample_rate * 0.5)], btype="band")
    colored = signal.lfilter(b, a, white).astype(np.float32)
    mod = 0.55 + 0.45 * np.sin(2.0 * np.pi * rng.uniform(0.08, 0.30) * np.arange(length) / sample_rate + rng.uniform(0.0, 2.0 * np.pi))
    rumble = signal.lfilter(*signal.butter(2, 140.0 / (sample_rate * 0.5), btype="low"), rng.normal(0.0, 1.0, size=length)).astype(np.float32)
    return colored * mod.astype(np.float32) + 0.22 * rumble


def _electrical_hum(length: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    time_axis = np.arange(length, dtype=np.float32) / float(sample_rate)
    mains_frequency = float(rng.choice([50.0, 60.0]))
    hum = np.zeros(length, dtype=np.float32)
    for harmonic in range(1, int(rng.integers(4, 7))):
        amplitude = 1.0 / harmonic
        hum += amplitude * np.sin(2.0 * np.pi * mains_frequency * harmonic * time_axis + rng.uniform(0.0, 2.0 * np.pi))
    hum *= (0.75 + 0.25 * np.sin(2.0 * np.pi * rng.uniform(0.15, 0.45) * time_axis + rng.uniform(0.0, 2.0 * np.pi))).astype(np.float32)
    hiss = 0.18 * _colored_background(length, sample_rate, rng)
    return hum + hiss


def _impulsive_clicks(length: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    clicks = np.zeros(length, dtype=np.float32)
    count = int(rng.integers(max(6, length // 12000), max(12, length // 6000) + 1))
    for _ in range(count):
        index = int(rng.integers(0, max(length - 2, 1)))
        pulse_width = min(length - index, int(sample_rate * rng.uniform(0.0015, 0.008)))
        if pulse_width <= 1:
            continue
        polarity = rng.choice([-1.0, 1.0])
        decay = np.exp(-np.linspace(0.0, rng.uniform(5.0, 12.0), pulse_width)).astype(np.float32)
        resonance = np.sin(2.0 * np.pi * rng.uniform(800.0, 3200.0) * np.arange(pulse_width) / sample_rate).astype(np.float32)
        clicks[index : index + pulse_width] += polarity * decay * resonance
    return clicks + 0.08 * _colored_background(length, sample_rate, rng)


def _burst_interference(length: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    bursts = np.zeros(length, dtype=np.float32)
    burst_count = int(rng.integers(3, 7))
    for _ in range(burst_count):
        start = int(rng.integers(0, max(length - sample_rate // 3, 1)))
        burst_length = min(length - start, int(sample_rate * rng.uniform(0.08, 0.35)))
        if burst_length <= 4:
            continue
        burst = _colored_background(burst_length, sample_rate, rng)
        window = signal.windows.tukey(burst_length, alpha=0.65).astype(np.float32)
        bursts[start : start + burst_length] += burst * window
    return bursts


def _mixed_field(length: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    combined = (
        0.7 * _colored_background(length, sample_rate, rng)
        + 0.45 * _electrical_hum(length, sample_rate, rng)
        + 0.35 * _impulsive_clicks(length, sample_rate, rng)
        + 0.55 * _burst_interference(length, sample_rate, rng)
    )
    return combined.astype(np.float32)


SCENARIO_BUILDERS: dict[str, Any] = {
    "broadband_room": _colored_background,
    "electrical_hum": _electrical_hum,
    "impulsive_clicks": _impulsive_clicks,
    "burst_interference": _burst_interference,
    "mixed_field": _mixed_field,
}

STATIONARY_SCENARIOS = {"broadband_room", "electrical_hum"}


def _degrade_reference(reference: np.ndarray, scenario_name: str, target_snr_db: float, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    builder = SCENARIO_BUILDERS[scenario_name]
    interference = builder(len(reference), sample_rate, rng)
    scaled_interference = scale_noise_to_snr(reference, interference, target_snr_db)
    device_b, device_a = signal.butter(1, [85.0 / (sample_rate * 0.5), 5400.0 / (sample_rate * 0.5)], btype="band")
    filtered_reference = signal.filtfilt(device_b, device_a, reference).astype(np.float32)
    degraded = filtered_reference + scaled_interference
    return safe_clip(degraded)


def _panel_seconds_for_scenario(config: AppConfig, scenario_name: str, total_duration_seconds: float) -> float:
    requested = config.export.scenario_panel_seconds.get(scenario_name, config.export.panel_seconds)
    return min(float(total_duration_seconds), float(requested))


def _focus_window_from_interference(
    interference: np.ndarray,
    sample_rate: int,
    scenario_name: str,
    window_seconds: float,
    smoothing_ms: float,
    lead_ratio: float,
) -> tuple[float, float, str]:
    """Locate a representative export window for the degraded recording."""

    total_duration_seconds = len(interference) / float(sample_rate)
    if total_duration_seconds <= window_seconds + 1e-9:
        return 0.0, total_duration_seconds, "full_clip"
    if scenario_name in STATIONARY_SCENARIOS:
        return 0.0, window_seconds, "head_stationary"

    smoothing_samples = max(1, int(sample_rate * smoothing_ms / 1000.0))
    window_samples = max(1, int(window_seconds * sample_rate))
    envelope = signal.convolve(
        np.square(np.asarray(interference, dtype=np.float32)),
        np.ones(smoothing_samples, dtype=np.float32) / float(smoothing_samples),
        mode="same",
    )
    baseline_samples = max(window_samples // 3, smoothing_samples * 8)
    baseline = signal.convolve(
        envelope,
        np.ones(baseline_samples, dtype=np.float32) / float(baseline_samples),
        mode="same",
    )
    novelty = np.clip(envelope - baseline, a_min=0.0, a_max=None)
    salience = novelty + 0.12 * envelope
    if float(np.max(salience)) <= 1e-12:
        rolling_energy = signal.convolve(
            envelope,
            np.ones(window_samples, dtype=np.float32),
            mode="valid",
        )
        peak_index = int(np.argmax(rolling_energy)) + window_samples // 2
        strategy = "energy_window"
    else:
        peak_index = int(np.argmax(salience))
        strategy = "event_centered"

    centered_start = int(round(peak_index - lead_ratio * window_samples))
    start_index = max(0, min(centered_start, len(interference) - window_samples))
    return start_index / float(sample_rate), window_samples / float(sample_rate), strategy


def generate_benchmark(config: AppConfig, paths: RunPaths, logger: Any, force: bool = False) -> dict[str, Any]:
    """Create reference recordings, degraded variants, and metadata manifests."""

    paths.ensure()
    manifest_path = paths.benchmark_manifest_json()
    if config.run.cache and manifest_path.exists() and not force:
        logger.info("Using cached benchmark manifest at %s", manifest_path)
        return read_json(manifest_path)

    rng = _rng_from_seed(config.run.seed)
    reference_records: list[dict[str, Any]] = []
    degraded_records: list[dict[str, Any]] = []
    progress_total = len(config.dataset.archetypes) * config.dataset.reference_clips_per_archetype
    progress = tqdm(total=progress_total, desc="Generate benchmark", leave=False)

    reference_index = 0
    for archetype in config.dataset.archetypes:
        for local_index in range(config.dataset.reference_clips_per_archetype):
            reference_seed = int(rng.integers(0, 2**31 - 1))
            reference_rng = _rng_from_seed(reference_seed)
            duration_seconds = float(reference_rng.uniform(*config.dataset.duration_seconds))
            reference_audio = generate_reference_clip(archetype, duration_seconds, config.dataset.sample_rate, reference_rng)
            reference_id = f"{archetype}_{reference_index:04d}"
            reference_path = paths.reference_audio_path(reference_id)
            if force or not reference_path.exists():
                save_wav(reference_path, reference_audio, config.dataset.sample_rate)

            reference_records.append(
                {
                    "reference_id": reference_id,
                    "archetype": archetype,
                    "duration_seconds": round(duration_seconds, 3),
                    "sample_rate": config.dataset.sample_rate,
                    "tags": [archetype, "reference"],
                    "seed": reference_seed,
                    "reference_path": _relative(paths, reference_path),
                }
            )

            for scenario in config.dataset.scenarios:
                for severity, target_snr_db in scenario.severity_snr_db.items():
                    clip_seed = int(reference_rng.integers(0, 2**31 - 1))
                    clip_rng = _rng_from_seed(clip_seed)
                    interference = SCENARIO_BUILDERS[scenario.name](len(reference_audio), config.dataset.sample_rate, clip_rng)
                    scaled_interference = scale_noise_to_snr(reference_audio, interference, target_snr_db)
                    device_b, device_a = signal.butter(
                        1,
                        [85.0 / (config.dataset.sample_rate * 0.5), 5400.0 / (config.dataset.sample_rate * 0.5)],
                        btype="band",
                    )
                    filtered_reference = signal.filtfilt(device_b, device_a, reference_audio).astype(np.float32)
                    degraded_audio = safe_clip(filtered_reference + scaled_interference)
                    clip_id = f"{reference_id}_{scenario.name}_{severity}"
                    degraded_path = paths.degraded_audio_path(clip_id)
                    if force or not degraded_path.exists():
                        save_wav(degraded_path, degraded_audio, config.dataset.sample_rate)
                    focus_duration_seconds = _panel_seconds_for_scenario(config, scenario.name, duration_seconds)
                    focus_start_seconds, focus_duration_seconds, focus_strategy = _focus_window_from_interference(
                        scaled_interference,
                        config.dataset.sample_rate,
                        scenario.name,
                        focus_duration_seconds,
                        config.export.focus_smoothing_ms,
                        config.export.focus_lead_ratio,
                    )

                    degraded_records.append(
                        {
                            "clip_id": clip_id,
                            "reference_id": reference_id,
                            "archetype": archetype,
                            "scenario": scenario.name,
                            "severity": severity,
                            "target_snr_db": float(target_snr_db),
                            "duration_seconds": round(duration_seconds, 3),
                            "sample_rate": config.dataset.sample_rate,
                            "tags": [archetype, scenario.name, severity, *scenario.tags],
                            "seed": clip_seed,
                            "reference_path": _relative(paths, reference_path),
                            "degraded_path": _relative(paths, degraded_path),
                            "focus_start_seconds": round(focus_start_seconds, 3),
                            "focus_duration_seconds": round(focus_duration_seconds, 3),
                            "focus_strategy": focus_strategy,
                        }
                    )
            reference_index += 1
            progress.update(1)

    progress.close()

    benchmark_manifest = {
        "run_name": config.run.name,
        "sample_rate": config.dataset.sample_rate,
        "reference_count": len(reference_records),
        "degraded_count": len(degraded_records),
        "references": reference_records,
        "clips": degraded_records,
    }

    csv_rows = []
    for item in degraded_records:
        csv_rows.append(
            {
                "clip_id": item["clip_id"],
                "reference_id": item["reference_id"],
                "archetype": item["archetype"],
                "scenario": item["scenario"],
                "severity": item["severity"],
                "target_snr_db": item["target_snr_db"],
                "duration_seconds": item["duration_seconds"],
                "sample_rate": item["sample_rate"],
                "tags": "|".join(item["tags"]),
                "reference_path": item["reference_path"],
                "degraded_path": item["degraded_path"],
                "focus_start_seconds": item["focus_start_seconds"],
                "focus_duration_seconds": item["focus_duration_seconds"],
                "focus_strategy": item["focus_strategy"],
            }
        )

    write_json(paths.reference_manifest_json(), reference_records)
    write_json(paths.benchmark_manifest_json(), benchmark_manifest)
    write_csv(paths.benchmark_manifest_csv(), csv_rows)
    logger.info(
        "Benchmark curation complete: %s reference recordings and %s degraded recordings.",
        len(reference_records),
        len(degraded_records),
    )
    return benchmark_manifest
