"""GIF animation export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

from audio_denoising_benchmark.visualization.style import COLORS, add_figure_header, apply_style, figure_to_array


def _frame_times(
    sample_count: int,
    sample_rate: int,
    fps: int,
    focus_start_seconds: float,
    focus_duration_seconds: float,
) -> np.ndarray:
    total_duration = sample_count / float(sample_rate)
    start = max(0.0, min(focus_start_seconds, total_duration))
    duration = max(0.25, min(total_duration - start, focus_duration_seconds))
    frame_count = max(8, int(np.ceil(duration * fps)))
    return np.linspace(start, start + duration, frame_count)


def create_animated_spectrogram_gif(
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
    """Export an animated spectrogram comparison."""

    apply_style()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    time_points = _frame_times(len(reference), sample_rate, fps, focus_start_seconds, focus_duration_seconds)
    for current_time in time_points:
        fig, axes = plt.subplots(3, 1, figsize=(9.6, 6.5), sharex=True)
        for axis, title, audio in (
            (axes[0], "Reference target", reference),
            (axes[1], "Before denoising", degraded),
            (axes[2], f"After denoising | {case_row['method']}", restored),
        ):
            axis.specgram(audio, NFFT=1024, Fs=sample_rate, noverlap=768, cmap="cividis")
            axis.axvline(current_time, color=COLORS["accent"], linewidth=1.4)
            axis.set_ylabel("Frequency (Hz)")
            axis.set_ylim(0, min(sample_rate // 2, 8000))
            axis.set_title(title, loc="left", fontsize=8.5, fontweight="normal")
            axis.grid(False)
        axes[-1].set_xlabel("Time (s)")
        add_figure_header(fig, "Animated Spectrogram Comparison", f"{case_row['clip_id']} | {case_row['scenario']} | {case_row['method']}")
        frames.append(figure_to_array(fig))
        plt.close(fig)
    imageio.mimsave(output, frames, fps=fps)


def create_scrolling_overlay_gif(
    reference: np.ndarray,
    degraded: np.ndarray,
    restored: np.ndarray,
    sample_rate: int,
    case_row: dict[str, Any],
    output_path: str | Path,
    fps: int,
    focus_start_seconds: float,
    focus_duration_seconds: float,
    scroll_window_seconds: float,
) -> None:
    """Export a scrolling waveform and spectrogram overlay animation."""

    apply_style()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    time_points = _frame_times(len(reference), sample_rate, fps, focus_start_seconds, focus_duration_seconds)
    window_duration = min(scroll_window_seconds, focus_duration_seconds)
    full_time_axis = np.arange(len(reference)) / float(sample_rate)

    for current_time in time_points:
        start_time = max(0.0, current_time - window_duration * 0.5)
        end_time = min(full_time_axis[-1] if len(full_time_axis) else 0.0, start_time + window_duration)
        start_index = int(start_time * sample_rate)
        end_index = max(start_index + 1, int(end_time * sample_rate))
        local_time = full_time_axis[start_index:end_index]

        fig = plt.figure(figsize=(10.0, 6.5))
        grid = fig.add_gridspec(2, 1, height_ratios=[0.9, 1.2], hspace=0.25)
        wave_axis = fig.add_subplot(grid[0, 0])
        wave_axis.plot(local_time, reference[start_index:end_index], color=COLORS["reference"], label="Reference target", linewidth=0.9)
        wave_axis.plot(local_time, degraded[start_index:end_index], color=COLORS["degraded"], label="Before denoising", linewidth=0.9, alpha=0.8)
        wave_axis.plot(local_time, restored[start_index:end_index], color=COLORS["restored"], label="After denoising", linewidth=0.9, alpha=0.9)
        wave_axis.set_xlim(local_time[0], local_time[-1])
        wave_axis.set_ylabel("Amplitude")
        wave_axis.set_title("Scrolling Waveform Window", loc="left", fontsize=8.5, fontweight="normal")
        wave_axis.legend(loc="upper right")
        wave_axis.grid(True, axis="y")

        spec_axis = fig.add_subplot(grid[1, 0])
        spec_axis.specgram(restored, NFFT=1024, Fs=sample_rate, noverlap=768, cmap="cividis")
        spec_axis.axvline(current_time, color=COLORS["accent"], linewidth=1.4)
        spec_axis.set_ylim(0, min(sample_rate // 2, 8000))
        spec_axis.set_xlabel("Time (s)")
        spec_axis.set_ylabel("Frequency (Hz)")
        spec_axis.set_title(f"After Denoising Spectrogram | {case_row['method']}", loc="left", fontsize=8.5, fontweight="normal")
        spec_axis.grid(False)

        add_figure_header(fig, "Scrolling Waveform and Spectrogram Overlay", f"{case_row['clip_id']} | {case_row['scenario']}")
        frames.append(figure_to_array(fig))
        plt.close(fig)
    imageio.mimsave(output, frames, fps=fps)
