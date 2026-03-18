"""Shared plotting style."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "background": "#FFFFFF",
    "panel": "#FFFFFF",
    "grid": "#E2E2E2",
    "text": "#1F1F1F",
    "muted": "#666666",
    "reference": "#20354D",
    "degraded": "#8A7868",
    "restored": "#486E70",
    "accent": "#7A7A7A",
}


def apply_style() -> None:
    """Apply a clean portfolio-style visual theme."""

    plt.rcParams.update(
        {
            "figure.facecolor": COLORS["background"],
            "axes.facecolor": COLORS["panel"],
            "axes.edgecolor": COLORS["grid"],
            "axes.labelcolor": COLORS["text"],
            "axes.titlecolor": COLORS["text"],
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "grid.color": COLORS["grid"],
            "grid.alpha": 0.35,
            "grid.linewidth": 0.5,
            "font.family": "DejaVu Serif",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "regular",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "legend.handlelength": 1.8,
            "xtick.color": COLORS["text"],
            "ytick.color": COLORS["text"],
            "legend.frameon": False,
            "savefig.facecolor": COLORS["background"],
            "savefig.edgecolor": COLORS["background"],
            "figure.titlesize": 10.5,
            "figure.titleweight": "regular",
            "image.cmap": "cividis",
        }
    )


def add_figure_header(fig: plt.Figure, title: str, subtitle: str | None = None) -> None:
    """Apply a paper-like title block to the figure."""

    fig.suptitle(title, fontsize=9.6, x=0.07, y=0.982, ha="left", color=COLORS["text"], fontweight="normal")
    if subtitle:
        fig.text(0.07, 0.952, subtitle, ha="left", va="top", fontsize=7.2, color=COLORS["muted"], fontweight="normal")


def figure_to_array(fig: plt.Figure) -> np.ndarray:
    """Convert a Matplotlib figure to an RGB image array."""

    fig.canvas.draw()
    buffer = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return buffer[:, :, :3].copy()
