"""Figures for the outlier analysis."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from edapipe.plotting import theme
from edapipe.plotting.capture import downsample_points, new_figure
from edapipe.plotting.primitives import format_count_axis, horizontal_bar
from edapipe.stats.outlier_rules import robust_scale

if TYPE_CHECKING:  # pragma: no cover - typing only
    from edapipe.config import PlottingConfig
    from edapipe.core.dataset import Dataset

__all__ = ["plot_mahalanobis", "plot_outlier_boxplots", "plot_outlier_counts"]

logger = logging.getLogger(__name__)


def _cfg(cfg: PlottingConfig | None) -> PlottingConfig:
    from edapipe.config import PlottingConfig

    return cfg or PlottingConfig()


def plot_outlier_counts(
    per_column: pd.DataFrame, cfg: PlottingConfig | None = None, max_bars: int = 25
) -> Figure | None:
    """Bar chart of extreme-value counts per column."""
    cfg = _cfg(cfg)
    if "extreme (robust)" not in per_column:
        return None

    affected = per_column[per_column["extreme (robust)"] > 0]
    if affected.empty:
        return None

    height = 0.3 * min(len(affected), max_bars) + 1.6
    fig, ax = new_figure(cfg.figure_width, height, title="Extreme values by column")
    omitted = horizontal_bar(
        ax,
        [str(c) for c in affected.index],
        affected["extreme (robust)"].to_numpy(),
        max_bars=max_bars,
        color=theme.STATUS["serious"],
        value_format="{:.0f}",
        xlabel="values beyond the 3× IQR fence",
    )
    format_count_axis(ax, "x")
    if omitted:
        ax.set_title(f"Extreme values by column (top {max_bars} of {len(affected)})")
    return fig


def plot_outlier_boxplots(
    dataset: Dataset,
    columns: list[str],
    cfg: PlottingConfig | None = None,
) -> Figure | None:
    """Boxplots of robustly standardised columns, on one shared axis.

    Standardising by median and MAD first is what makes the comparison legible: raw
    columns spanning different orders of magnitude would collapse every box but the
    widest into a flat line.
    """
    cfg = _cfg(cfg)
    if not columns:
        return None

    names, values = dataset.numeric_matrix(columns)
    scaled = robust_scale(values.astype(np.float64))

    series = [scaled[np.isfinite(scaled[:, i]), i] for i in range(scaled.shape[1])]
    keep = [i for i, s in enumerate(series) if len(s) >= 4]
    if not keep:
        return None
    series = [series[i] for i in keep]
    names = [names[i] for i in keep]

    height = max(2.6, 0.42 * len(names) + 1.3)
    fig, ax = new_figure(cfg.figure_width, height, title="Robustly standardised distributions")

    boxes = ax.boxplot(
        series,
        orientation="horizontal",  # `vert=` was deprecated in matplotlib 3.11
        patch_artist=True,
        widths=0.6,
        flierprops={
            "marker": "o",
            "markersize": 3,
            "markerfacecolor": theme.STATUS["critical"],
            "markeredgecolor": "none",
            "alpha": 0.55,
        },
        medianprops={"color": theme.SURFACE, "linewidth": 1.4},
        whiskerprops={"color": theme.AXIS, "linewidth": 1.0},
        capprops={"color": theme.AXIS, "linewidth": 1.0},
    )
    for patch in boxes["boxes"]:
        patch.set_facecolor(theme.CATEGORICAL[0])
        patch.set_edgecolor("none")

    ax.set_yticklabels([str(n)[:28] for n in names], fontsize=8)
    ax.set_xlabel("robust z-score (median-centred, MAD-scaled)")
    ax.grid(axis="x", visible=True)
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=theme.AXIS, linewidth=0.9)
    return fig


def plot_mahalanobis(
    distances: np.ndarray,
    threshold: float,
    cfg: PlottingConfig | None = None,
) -> Figure | None:
    """Mahalanobis distance per record, against the chi-squared cutoff.

    Two panels: distance against record order, which exposes drift or a contaminated
    batch of consecutive records, and a histogram, which shows whether the extremes
    are a smooth tail or a detached cluster.
    """
    cfg = _cfg(cfg)
    finite = np.isfinite(distances)
    if finite.sum() < 5:
        return None

    fig, axes = new_figure(cfg.figure_width, 3.4, ncols=2, width_ratios=[2, 1])
    scatter_ax, hist_ax = axes

    index = np.arange(len(distances))
    (plot_index, plot_distance), n_original = downsample_points(
        index[finite], distances[finite], max_points=cfg.scatter_max_points
    )
    above = np.isfinite(threshold) & (plot_distance > threshold)
    scatter_ax.scatter(
        plot_index[~above], plot_distance[~above], s=8, c=theme.CATEGORICAL[0], alpha=0.5, linewidths=0
    )
    scatter_ax.scatter(
        plot_index[above], plot_distance[above], s=14, c=theme.STATUS["critical"], alpha=0.85, linewidths=0
    )
    scatter_ax.set_xlabel(
        "record" if n_original <= cfg.scatter_max_points else f"record (subsample of {n_original:,})"
    )
    scatter_ax.set_ylabel("Mahalanobis distance")
    scatter_ax.set_title("Distance by record")

    hist_ax.hist(distances[finite], bins=40, color=theme.CATEGORICAL[0], orientation="horizontal")
    hist_ax.set_xlabel("records")
    hist_ax.set_title("Distribution")
    format_count_axis(hist_ax, "x")

    if np.isfinite(threshold):
        for ax in (scatter_ax, hist_ax):
            ax.axhline(threshold, color=theme.STATUS["critical"], linewidth=1.3, linestyle="--")
        scatter_ax.text(
            0.99,
            threshold,
            f" χ² cutoff {threshold:.1f} ",
            transform=scatter_ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=8,
            color=theme.STATUS["critical"],
        )
    return fig
