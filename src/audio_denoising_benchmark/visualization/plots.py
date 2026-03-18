"""Static plot generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from audio_denoising_benchmark.utils.audio import welch_psd
from audio_denoising_benchmark.visualization.style import COLORS, add_figure_header, apply_style


def _save(fig: plt.Figure, output_path: str | Path, dpi: int) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _spectrogram_db(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    spectrum, frequencies, times, image = plt.specgram(audio, NFFT=1024, Fs=sample_rate, noverlap=768)
    plt.close()
    db = 10.0 * np.log10(spectrum + 1e-8)
    extent = (times.min(), times.max(), frequencies.min(), frequencies.max())
    return db, extent


def plot_waveform_comparison(
    reference: np.ndarray,
    degraded: np.ndarray,
    restored: np.ndarray,
    sample_rate: int,
    method_name: str,
    scenario: str,
    clip_id: str,
    output_path: str | Path,
    dpi: int,
) -> None:
    """Export a waveform comparison panel."""

    apply_style()
    time_axis = np.arange(len(reference)) / float(sample_rate)
    fig, axes = plt.subplots(3, 1, figsize=(12.2, 6.6), sharex=True)
    panels = [
        ("Reference target", reference, COLORS["reference"]),
        ("Before denoising", degraded, COLORS["degraded"]),
        (f"After denoising | {method_name}", restored, COLORS["restored"]),
    ]
    for axis, (title, audio, color) in zip(axes, panels, strict=True):
        axis.plot(time_axis[: len(audio)], audio[: len(time_axis)], color=color, linewidth=0.9)
        axis.set_ylabel("Amplitude")
        axis.set_title(title, loc="left", fontsize=9.2, fontweight="normal")
        axis.grid(True, axis="y")
    axes[-1].set_xlabel("Time (s)")
    add_figure_header(fig, "Waveform Comparison", f"{clip_id} | {scenario} | {method_name}")
    _save(fig, output_path, dpi)


def plot_spectrogram_comparison(
    reference: np.ndarray,
    degraded: np.ndarray,
    restored: np.ndarray,
    sample_rate: int,
    method_name: str,
    scenario: str,
    clip_id: str,
    output_path: str | Path,
    dpi: int,
) -> None:
    """Export a spectrogram comparison panel."""

    apply_style()
    fig, axes = plt.subplots(3, 1, figsize=(12.2, 7.3), sharex=True)
    audios = [
        ("Reference target", reference),
        ("Before denoising", degraded),
        (f"After denoising | {method_name}", restored),
    ]
    for axis, (title, audio) in zip(axes, audios, strict=True):
        axis.specgram(audio, NFFT=1024, Fs=sample_rate, noverlap=768, cmap="cividis")
        axis.set_ylabel("Frequency (Hz)")
        axis.set_title(title, loc="left", fontsize=9.2, fontweight="normal")
        axis.set_ylim(0, min(8000, sample_rate // 2))
        axis.grid(False)
        fig.colorbar(
            plt.cm.ScalarMappable(cmap="cividis"),
            ax=axis,
            location="right",
            fraction=0.02,
            pad=0.01,
            label="Relative power",
        )
    axes[-1].set_xlabel("Time (s)")
    add_figure_header(fig, "Spectrogram Comparison", f"{clip_id} | {scenario} | {method_name}")
    _save(fig, output_path, dpi)


def plot_psd_comparison(
    reference: np.ndarray,
    degraded: np.ndarray,
    restored: np.ndarray,
    sample_rate: int,
    method_name: str,
    scenario: str,
    clip_id: str,
    output_path: str | Path,
    dpi: int,
) -> None:
    """Export a PSD comparison chart."""

    apply_style()
    fig, axis = plt.subplots(figsize=(11.2, 4.8))
    for label, audio, color in (
        ("Reference target", reference, COLORS["reference"]),
        ("Before denoising", degraded, COLORS["degraded"]),
        ("After denoising", restored, COLORS["restored"]),
    ):
        frequencies, power = welch_psd(audio, sample_rate)
        axis.semilogy(frequencies, power + 1e-12, label=label, color=color, linewidth=1.2)
    axis.set_title("Power Spectral Density", loc="left", fontsize=9.0, fontweight="normal")
    axis.set_xlabel("Frequency (Hz)")
    axis.set_ylabel("Power spectral density")
    axis.legend(loc="upper right")
    add_figure_header(fig, "PSD Comparison", f"{clip_id} | {scenario} | {method_name}")
    _save(fig, output_path, dpi)


def plot_metric_comparison(summary_by_method: list[dict[str, Any]], output_path: str | Path, dpi: int) -> None:
    """Export aggregate metric comparison bars."""

    apply_style()
    methods = [row["method"] for row in summary_by_method]
    composite_scores = [float(row["composite_score"]) for row in summary_by_method]
    snr_improvement = [float(row["snr_improvement_db"]) for row in summary_by_method]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    axes[0].bar(methods, composite_scores, color=COLORS["restored"])
    axes[0].set_title("Composite Score by Method", loc="left", fontsize=9.2, fontweight="normal")
    axes[0].set_ylabel("Composite score")
    axes[0].tick_params(axis="x", rotation=25)

    axes[1].bar(methods, snr_improvement, color=COLORS["accent"])
    axes[1].set_title("Average SNR Improvement", loc="left", fontsize=9.2, fontweight="normal")
    axes[1].set_ylabel("SNR improvement (dB)")
    axes[1].tick_params(axis="x", rotation=25)

    add_figure_header(fig, "Method Comparison Summary", "Aggregate benchmark metrics across active denoising methods")
    _save(fig, output_path, dpi)


def plot_scenario_heatmap(summary_by_scenario_method: list[dict[str, Any]], output_path: str | Path, dpi: int) -> None:
    """Export a scenario-by-method heatmap."""

    apply_style()
    scenarios = sorted({row["scenario"] for row in summary_by_scenario_method})
    methods = sorted({row["method"] for row in summary_by_scenario_method})
    matrix = np.zeros((len(scenarios), len(methods)), dtype=np.float32)
    for row in summary_by_scenario_method:
        scenario_index = scenarios.index(row["scenario"])
        method_index = methods.index(row["method"])
        matrix[scenario_index, method_index] = float(row["composite_score"])

    fig, axis = plt.subplots(figsize=(11, 6))
    image = axis.imshow(matrix, aspect="auto", cmap="Blues")
    axis.grid(False)
    axis.set_xticks(range(len(methods)), methods, rotation=25)
    axis.set_yticks(range(len(scenarios)), scenarios)
    axis.set_title("Scenario-by-Method Composite Score Heatmap", loc="left", fontsize=9.0, fontweight="normal")
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(column_index, row_index, f"{matrix[row_index, column_index]:.1f}", ha="center", va="center", color=COLORS["text"], fontsize=8.0, fontweight="normal")
    fig.colorbar(image, ax=axis, fraction=0.03, pad=0.02, label="Composite score")
    add_figure_header(fig, "Scenario-by-Method Heatmap", "Composite score summary across recording conditions")
    _save(fig, output_path, dpi)


def plot_ranking_summary(ranking_rows: list[dict[str, Any]], output_path: str | Path, dpi: int) -> None:
    """Export the final ranking summary."""

    apply_style()
    methods = [row["method"] for row in ranking_rows][::-1]
    scores = [float(row["composite_score"]) for row in ranking_rows][::-1]
    snr_gain = [float(row["snr_improvement_db"]) for row in ranking_rows][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1.1, 1.0]})
    axes[0].barh(methods, scores, color=COLORS["reference"])
    axes[0].set_title("Composite Ranking", loc="left", fontsize=9.2, fontweight="normal")
    axes[0].set_xlabel("Composite score")

    axes[1].plot(snr_gain, methods, marker="o", color=COLORS["degraded"], linewidth=1.3)
    axes[1].set_title("SNR Improvement Profile", loc="left", fontsize=9.2, fontweight="normal")
    axes[1].set_xlabel("SNR improvement (dB)")

    add_figure_header(fig, "Benchmark Ranking Summary", "Composite ranking and average SNR improvement profile")
    _save(fig, output_path, dpi)


def plot_failure_case(
    reference: np.ndarray,
    degraded: np.ndarray,
    restored: np.ndarray,
    sample_rate: int,
    case_row: dict[str, Any],
    output_path: str | Path,
    dpi: int,
) -> None:
    """Export a failure case analysis figure."""

    apply_style()
    time_axis = np.arange(len(reference)) / float(sample_rate)
    fig = plt.figure(figsize=(12.0, 7.0))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.3, wspace=0.22)

    wave_axis = fig.add_subplot(grid[0, :])
    wave_axis.plot(time_axis, reference, label="Reference target", color=COLORS["reference"], linewidth=1.0)
    wave_axis.plot(time_axis, degraded, label="Before denoising", color=COLORS["degraded"], linewidth=0.9, alpha=0.8)
    wave_axis.plot(time_axis, restored, label="After denoising", color=COLORS["restored"], linewidth=1.0, alpha=0.9)
    wave_axis.set_title("Waveform Overlay", loc="left", fontsize=9.2, fontweight="normal")
    wave_axis.set_xlabel("Time (s)")
    wave_axis.set_ylabel("Amplitude")
    wave_axis.legend(loc="upper right")
    wave_axis.grid(True, axis="y")

    spec_axis = fig.add_subplot(grid[1, 0])
    spec_axis.specgram(restored, NFFT=1024, Fs=sample_rate, noverlap=768, cmap="cividis")
    spec_axis.set_title(f"After Denoising Spectrogram | {case_row['method']}", loc="left", fontsize=9.2, fontweight="normal")
    spec_axis.set_xlabel("Time (s)")
    spec_axis.set_ylabel("Frequency (Hz)")
    spec_axis.grid(False)

    text_axis = fig.add_subplot(grid[1, 1])
    text_axis.axis("off")
    metrics_text = "\n".join(
        [
            f"Clip ID: {case_row['clip_id']}",
            f"Scenario: {case_row['scenario']}",
            f"Severity: {case_row['severity']}",
            f"Method: {case_row['method']}",
            f"Composite score: {float(case_row['composite_score']):.2f}",
            f"SNR improvement: {float(case_row['snr_improvement_db']):.2f} dB",
            f"Log-spectral distance: {float(case_row['log_spectral_distance']):.3f}",
            f"Energy error: {float(case_row['segmental_energy_error_db']):.3f} dB",
            f"Centroid shift: {float(case_row['spectral_centroid_shift_hz']):.1f} Hz",
        ]
    )
    text_axis.text(
        0.03,
        0.95,
        "Failure Case Summary\n\n" + metrics_text,
        va="top",
        ha="left",
        fontsize=8.4,
        color=COLORS["text"],
        fontweight="normal",
    )

    add_figure_header(fig, "Failure Case Analysis", f"{case_row['clip_id']} | {case_row['scenario']} | {case_row['method']}")
    _save(fig, output_path, dpi)
