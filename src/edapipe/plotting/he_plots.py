"""Figures for the H&E tile analyses.

Two of these exist because the mRNA equivalents cannot do the job. The outlier score is
*continuous*, and :func:`~edapipe.plotting.mrna_plots.plot_embedding_scatter` colours by
metadata columns with at most twelve distinct values -- a score with thousands would be
silently dropped and the panel drawn uncoloured. And the spatial heatmap has no mRNA
analogue at all: nothing else in the package plots a value in physical space.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from edapipe.plotting import theme
from edapipe.plotting.capture import downsample_points, new_figure
from edapipe.plotting.primitives import (
    add_colorbar,
    annotated_heatmap,
    empty_axes,
    horizontal_bar,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from edapipe.config import PlottingConfig

__all__ = [
    "plot_cluster_profile",
    "plot_cluster_scatter",
    "plot_empty",
    "plot_method_agreement",
    "plot_norm_by_slide",
    "plot_score_distribution",
    "plot_score_scatter",
    "plot_spatial_score",
]

logger = logging.getLogger(__name__)


def _cfg(cfg: PlottingConfig | None) -> PlottingConfig:
    from edapipe.config import PlottingConfig

    return cfg or PlottingConfig()


def plot_score_distribution(
    scores: np.ndarray, threshold: float = float("nan"), cfg: PlottingConfig | None = None
) -> Figure | None:
    """Histogram of the consensus score beside its sorted curve.

    Both panels answer questions the other cannot. The histogram shows whether the
    outliers are a thin tail or a second population -- a distinct bump usually means a
    whole class of tiles, most often background. The sorted curve shows where the
    distribution turns up, which is where a manual cutoff would naturally go.
    """
    cfg = _cfg(cfg)
    finite = np.asarray(scores, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size < 10:
        return None

    fig, axes = new_figure(cfg.figure_width, cfg.figure_height, ncols=2, title="Outlier score")
    left, right = axes

    left.hist(finite, bins=60, color=theme.CATEGORICAL[0], edgecolor="none")
    left.set_xlabel("consensus outlier score")
    left.set_ylabel("tiles")
    left.set_yscale("log")  # the tail is the point, and it is small by construction

    right.plot(
        np.arange(finite.size), np.sort(finite), color=theme.CATEGORICAL[0], linewidth=1.6
    )
    right.set_xlabel("tiles, least to most outlying")
    right.set_ylabel("consensus outlier score")

    if np.isfinite(threshold):
        # The score is on the x-axis of the histogram and the y-axis of the curve, so
        # the same cutoff needs a different line on each panel.
        left.axvline(threshold, color=theme.STATUS["warning"], linestyle="--", linewidth=1.2)
        right.axhline(threshold, color=theme.STATUS["warning"], linestyle="--", linewidth=1.2)
        right.annotate(
            f"flagged at {threshold:.3f}",
            xy=(0.02, threshold),
            xycoords=("axes fraction", "data"),
            fontsize=7.5,
            color=theme.STATUS["warning"],
            va="bottom",
        )
    return fig


def plot_score_scatter(
    x: np.ndarray,
    y: np.ndarray,
    scores: np.ndarray,
    cfg: PlottingConfig | None = None,
    *,
    xlabel: str = "1",
    ylabel: str = "2",
    title: str = "Tiles coloured by outlier score",
    random_state: int = 0,
) -> Figure | None:
    """Scatter of tiles in a 2-D space, coloured by a continuous score.

    Points are drawn worst-last so the high-scoring minority is not buried under the
    bulk, which is the whole reason to look at this figure.
    """
    cfg = _cfg(cfg)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if x.size < 2 or x.size != y.size or x.size != scores.size:
        return None

    (x, y, scores), original = downsample_points(
        x, y, scores, max_points=cfg.scatter_max_points, random_state=random_state
    )
    order = np.argsort(scores)  # low first, so outliers land on top

    fig, ax = new_figure(cfg.figure_width, cfg.figure_height, title=title)
    points = ax.scatter(
        x[order],
        y[order],
        c=scores[order],
        cmap=theme.SEQUENTIAL,
        s=14,
        alpha=0.85,
        linewidths=0,
        rasterized=True,
    )
    add_colorbar(fig, points, ax, "outlier score")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if original > x.size:
        ax.set_title(f"{title} ({x.size:,} of {original:,} tiles shown)", loc="left")
    return fig


def plot_cluster_scatter(
    x: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
    cfg: PlottingConfig | None = None,
    *,
    xlabel: str = "1",
    ylabel: str = "2",
    title: str = "Tile clusters",
    max_series: int = 8,
    random_state: int = 0,
) -> Figure | None:
    """Scatter of tiles coloured by cluster membership.

    Clusters beyond the palette's distinguishable count fold into "other" rather than
    being given hues nobody can tell apart -- a legend with twenty near-identical
    swatches conveys less than one with eight and an honest remainder.
    """
    cfg = _cfg(cfg)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2 or x.size != y.size or x.size != len(labels):
        return None

    (x, y, coded), original = downsample_points(
        x, y, np.asarray(labels, dtype=float), max_points=cfg.scatter_max_points,
        random_state=random_state,
    )
    series = pd.Series(coded).astype(int)
    # Largest clusters keep their own colour; the tail folds together.
    keep = list(series.value_counts().head(max_series).index)

    fig, ax = new_figure(cfg.figure_width, cfg.figure_height, title=title)
    for position, cluster in enumerate(keep):
        mask = (series == cluster).to_numpy()
        ax.scatter(
            x[mask], y[mask], s=12, alpha=0.8, linewidths=0, rasterized=True,
            color=theme.CATEGORICAL[position % len(theme.CATEGORICAL)],
            label=f"cluster {cluster}",
        )
    remainder = (~series.isin(keep)).to_numpy()
    if remainder.any():
        ax.scatter(
            x[remainder], y[remainder], s=10, alpha=0.55, linewidths=0, rasterized=True,
            color=theme.MUTED, label=f"other ({series[remainder].nunique()} clusters)",
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7, loc="best", markerscale=1.4)
    if original > x.size:
        ax.set_title(f"{title} ({x.size:,} of {original:,} tiles shown)", loc="left")
    return fig


def plot_method_agreement(
    agreement: pd.DataFrame, cfg: PlottingConfig | None = None
) -> Figure | None:
    """Rank-agreement matrix between the ensemble's detectors."""
    cfg = _cfg(cfg)
    if agreement.empty or len(agreement) < 2:
        return None

    size = max(4.0, 0.9 * len(agreement) + 2.2)
    fig, ax = new_figure(size, size * 0.85, title="Detector agreement")
    image = annotated_heatmap(
        ax,
        agreement.to_numpy(dtype=float),
        row_labels=[str(i) for i in agreement.index],
        col_labels=[str(c) for c in agreement.columns],
        cmap=theme.DIVERGING,
        vmin=-1.0,
        vmax=1.0,
        annotate=True,
    )
    add_colorbar(fig, image, ax, "Spearman rho")
    return fig


def plot_spatial_score(
    grids: list[np.ndarray],
    labels: list[str],
    cfg: PlottingConfig | None = None,
    *,
    value_label: str = "outlier score",
) -> Figure | None:
    """Outlier score in slide space, one panel per slide.

    The figure that turns a list of tile IDs into something actionable: a contiguous
    bright patch is a region to mask wholesale, while bright pixels sprinkled evenly are
    individual borderline tiles. Panels share a colour scale so slides are comparable.
    """
    cfg = _cfg(cfg)
    usable = [(g, label) for g, label in zip(grids, labels, strict=True) if g is not None]
    if not usable:
        return None

    finite = np.concatenate([g[np.isfinite(g)].ravel() for g, _ in usable if np.isfinite(g).any()])
    if finite.size == 0:
        return None
    vmin, vmax = float(finite.min()), float(finite.max())

    n = len(usable)
    fig, axes = new_figure(
        min(13.0, 4.0 * n), 4.0, ncols=n, squeeze=False, title="Outlier score in slide space"
    )
    flat = axes.ravel()
    image = None
    for ax, (grid, label) in zip(flat, usable, strict=False):
        image = ax.imshow(
            grid,
            cmap=theme.SEQUENTIAL,
            vmin=vmin,
            vmax=vmax,
            origin="upper",
            interpolation="nearest",
            aspect="equal",
        )
        ax.set_title(str(label), fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in flat[len(usable) :]:
        ax.set_visible(False)
    if image is not None:
        add_colorbar(fig, image, flat[len(usable) - 1], value_label)
    return fig


def plot_cluster_profile(
    profile: pd.DataFrame, cfg: PlottingConfig | None = None, *, max_bars: int = 20
) -> Figure | None:
    """Tile-cluster sizes beside each cluster's mean outlier score.

    Side by side because the interesting cluster is defined by both at once: small and
    high-scoring is an artifact class, large and high-scoring is a cohort-wide problem.
    """
    cfg = _cfg(cfg)
    if profile.empty or "tiles" not in profile or "mean score" not in profile:
        return None

    ordered = profile.sort_values("mean score", ascending=False).head(max_bars)
    fig, axes = new_figure(cfg.figure_width, max(3.0, 0.34 * len(ordered) + 1.6), ncols=2)
    left, right = axes

    labels = [str(i) for i in ordered.index]
    horizontal_bar(left, labels, ordered["tiles"].to_numpy(), value_format="{:,.0f}", xlabel="tiles")
    left.set_title("cluster size", fontsize=9, loc="left")

    horizontal_bar(
        right,
        labels,
        ordered["mean score"].to_numpy(),
        color=theme.CATEGORICAL[1],
        value_format="{:.3f}",
        xlabel="mean outlier score",
    )
    right.set_title("mean outlier score", fontsize=9, loc="left")
    if right.get_yticklabels():
        right.set_yticklabels([])
    return fig


def plot_norm_by_slide(
    norms: pd.Series, slides: pd.Series, cfg: PlottingConfig | None = None, *, max_slides: int = 20
) -> Figure | None:
    """Embedding magnitude per slide.

    Worth a panel of its own because magnitude is the one artifact signal that survives
    every transform: background and whitespace tiles sit at a distinctive norm, and a
    whole slide shifted in norm is a staining or exposure difference.
    """
    cfg = _cfg(cfg)
    if norms.empty or slides.nunique() < 2:
        return None

    order = slides.value_counts().head(max_slides).index
    groups = [norms[slides == s].dropna().to_numpy() for s in order]
    groups = [g for g in groups if g.size]
    if len(groups) < 2:
        return None

    fig, ax = new_figure(cfg.figure_width, max(3.0, 0.3 * len(groups) + 1.8))
    parts = ax.boxplot(groups, vert=False, patch_artist=True, showfliers=False, widths=0.6)
    for patch in parts["boxes"]:
        patch.set_facecolor(theme.CATEGORICAL[0])
        patch.set_alpha(0.75)
        patch.set_linewidth(0)
    for whisker in (*parts["whiskers"], *parts["caps"]):
        whisker.set_color(theme.AXIS)
    for median in parts["medians"]:
        median.set_color(theme.INK)
    ax.set_yticklabels([str(s) for s in order[: len(groups)]], fontsize=8)
    ax.set_xlabel("embedding L2 norm")
    ax.set_title("Tile magnitude by slide", loc="left")
    return fig


def plot_empty(message: str, cfg: PlottingConfig | None = None) -> Figure:
    """A single panel carrying an explanation, for a figure that could not be drawn."""
    cfg = _cfg(cfg)
    fig, ax = new_figure(cfg.figure_width, 2.4)
    empty_axes(ax, message)
    return fig
