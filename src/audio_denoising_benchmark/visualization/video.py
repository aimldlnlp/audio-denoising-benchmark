"""MP4 demo export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

from audio_denoising_benchmark.visualization.style import COLORS, add_figure_header, apply_style, figure_to_array


def create_demo_video(
    reference: np.ndarray,
    degraded: np.ndarray,
    restored: np.ndarray,
    sample_rate: int,
    case_row: dict[str, Any],
    output_path: str | Path,
    fps: int,
    focus_start_seconds: float,
    focus_duration_seconds: float,
) -> None:
    """Export a professional benchmark demo video."""

    apply_style()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    total_duration = len(reference) / float(sample_rate)
    focus_start_seconds = max(0.0, min(focus_start_seconds, total_duration))
    duration = max(0.25, min(total_duration - focus_start_seconds, focus_duration_seconds))
    frame_count = max(12, int(duration * fps))
    time_points = np.linspace(focus_start_seconds, focus_start_seconds + duration, frame_count)
    time_axis = np.arange(len(reference)) / float(sample_rate)

    with imageio.get_writer(output, fps=fps, codec="libx264", quality=8) as writer:
        for current_time in time_points:
            fig = plt.figure(figsize=(13.44, 7.68))
            mosaic = fig.subplot_mosaic(
                [["wave", "wave", "metrics"], ["ref", "deg", "rest"]],
                gridspec_kw={"width_ratios": [1.0, 1.0, 0.74], "height_ratios": [0.82, 1.10], "wspace": 0.22, "hspace": 0.28},
            )

            mosaic["wave"].plot(time_axis, reference, color=COLORS["reference"], linewidth=0.9, label="Reference target")
            mosaic["wave"].plot(time_axis, degraded, color=COLORS["degraded"], linewidth=0.8, alpha=0.7, label="Before denoising")
            mosaic["wave"].plot(time_axis, restored, color=COLORS["restored"], linewidth=0.9, alpha=0.9, label="After denoising")
            mosaic["wave"].axvline(current_time, color=COLORS["accent"], linewidth=1.4)
            mosaic["wave"].set_title("Synchronized Waveform Overview", loc="left", fontsize=9.0, fontweight="normal")
            mosaic["wave"].set_xlabel("Time (s)")
            mosaic["wave"].set_ylabel("Amplitude")
            mosaic["wave"].legend(loc="upper right")
            mosaic["wave"].grid(True, axis="y")

            for key, title, audio in (
                ("ref", "Reference target", reference),
                ("deg", "Before denoising", degraded),
                ("rest", f"After denoising | {case_row['method']}", restored),
            ):
                axis = mosaic[key]
                axis.specgram(audio, NFFT=1024, Fs=sample_rate, noverlap=768, cmap="cividis")
                axis.axvline(current_time, color=COLORS["accent"], linewidth=1.4)
                axis.set_ylim(0, min(sample_rate // 2, 8000))
                axis.set_title(title, loc="left", fontsize=8.4, fontweight="normal")
                axis.set_xlabel("Time (s)")
                axis.set_ylabel("Frequency (Hz)")
                axis.grid(False)

            metrics_lines = [
                f"Method: {case_row['method']}",
                f"Scenario: {case_row['scenario']}",
                f"Severity: {case_row['severity']}",
                f"Target SNR: {float(case_row['target_snr_db']):.1f} dB",
                f"Composite score: {float(case_row['composite_score']):.2f}",
                f"SNR improvement: {float(case_row['snr_improvement_db']):.2f} dB",
                f"RMSE: {float(case_row['rmse']):.4f}",
                f"Log-spectral distance: {float(case_row['log_spectral_distance']):.3f}",
                f"Energy error: {float(case_row['segmental_energy_error_db']):.3f} dB",
                f"Centroid shift: {float(case_row['spectral_centroid_shift_hz']):.1f} Hz",
            ]
            mosaic["metrics"].axis("off")
            mosaic["metrics"].text(
                0.02,
                0.98,
                "Benchmark Demo\n\n" + "\n".join(metrics_lines),
                va="top",
                ha="left",
                fontsize=7.9,
                color=COLORS["text"],
                fontweight="normal",
            )

            add_figure_header(fig, "Audio Denoising Benchmark Demo", f"{case_row['clip_id']} | {case_row['scenario']} | {case_row['method']}")
            writer.append_data(figure_to_array(fig))
            plt.close(fig)
