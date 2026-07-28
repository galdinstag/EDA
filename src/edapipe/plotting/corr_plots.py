"""Figures for correlation and feature clustering.

Note what is *not* used here: ``seaborn.clustermap``. It forces a pyplot import,
recomputes its own linkage rather than accepting the one already calculated, and
becomes unusable past a few thousand features. The heatmap below reorders by a
supplied leaf order and block-averages when it has to, which works at any width.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.cluster import hierarchy

from edapipe.plotting import theme
from edapipe.plotting.capture import new_figure
from edapipe.plotting.primitives import (
    add_colorbar,
    annotated_heatmap,
    block_average,
    empty_axes,
    horizontal_bar,
    scatter_or_hexbin,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from edapipe.config import PlottingConfig
    from edapipe.core.dataset import Dataset
    from edapipe.stats.clustering import ClusterResult
    from edapipe.stats.corr_blocked import CorrelationResult

__all__ = [
    "plot_association_heatmap",
    "plot_cluster_sizes",
    "plot_correlation_distribution",
    "plot_correlation_heatmap",
    "plot_dendrogram",
    "plot_top_pairs",
]

logger = logging.getLogger(__name__)


def _cfg(cfg: PlottingConfig | None) -> PlottingConfig:
    from edapipe.config import PlottingConfig

    return cfg or PlottingConfig()


def plot_correlation_heatmap(
    result: CorrelationResult,
    cfg: PlottingConfig | None = None,
    *,
    max_features: int = 2000,
    order: np.ndarray | None = None,
) -> tuple[Figure | None, int]:
    """Correlation heatmap, hierarchically ordered and block-averaged if needed.

    Ordering is what makes the figure worth including: in input order a correlation
    matrix is visual noise, and reordered by the dendrogram the block structure --
    groups of mutually redundant variables -- becomes obvious at a glance.

    Uses the diverging colormap fixed symmetric about zero. A sequential map here
    would render ``r = -0.9`` as "low" rather than "strongly negative", which is the
    single most common way to make a correlation heatmap lie.

    Returns
    -------
    fig, averaging_factor:
        The averaging factor is 1 when none was applied, and is stated in the caption
        otherwise.
    """
    cfg = _cfg(cfg)
    matrix = result.matrix
    if matrix is None or matrix.shape[0] < 2:
        return None, 1

    if order is None:
        order = _cluster_order(matrix)
    ordered = matrix[np.ix_(order, order)]

    reduced, factor = block_average(ordered, max_features)
    labels = [result.names[i] for i in order] if factor == 1 else None

    size = min(9.0, max(4.5, 0.26 * min(len(reduced), 40) + 3.0))
    fig, ax = new_figure(size, size, title=f"{result.method.capitalize()} correlation")
    image = annotated_heatmap(
        ax,
        reduced,
        row_labels=labels,
        col_labels=labels,
        cmap=theme.DIVERGING,
        vmin=-1.0,
        vmax=1.0,
        annotate=len(reduced) <= 12,
        max_labels=40,
    )
    add_colorbar(fig, image, ax, result.method)
    return fig, factor


def _cluster_order(matrix: np.ndarray, max_features: int = 4000) -> np.ndarray:
    """Return a hierarchical leaf ordering for a correlation matrix.

    Falls back to input order when the matrix is too wide for a linkage to be worth
    computing, or when SciPy rejects the distances.
    """
    from scipy.spatial.distance import squareform

    n = matrix.shape[0]
    if n > max_features:
        return np.arange(n)
    try:
        distance = 1.0 - np.abs(np.nan_to_num(matrix, nan=0.0))
        distance = (distance + distance.T) / 2.0
        np.fill_diagonal(distance, 0.0)
        linkage = hierarchy.linkage(squareform(np.clip(distance, 0, 1), checks=False), "average")
        return hierarchy.leaves_list(linkage)
    except (ValueError, MemoryError) as error:
        logger.debug("heatmap leaf ordering unavailable: %s", error)
        return np.arange(n)


def plot_correlation_distribution(
    result: CorrelationResult, cfg: PlottingConfig | None = None
) -> Figure | None:
    """Histogram of all pairwise correlation coefficients.

    Shows at a glance whether the variables are broadly independent (a tight spike at
    zero) or heavily redundant (a fat tail), which is the question that determines
    whether dimensionality reduction is worth attempting.
    """
    cfg = _cfg(cfg)

    if result.matrix is not None:
        rows, cols = np.triu_indices_from(result.matrix, k=1)
        values = result.matrix[rows, cols]
        subtitle = "all pairs"
    elif result.pairs is not None and len(result.pairs):
        values = result.pairs["r"]
        subtitle = "retained pairs only"
    else:
        return None

    values = values[np.isfinite(values)]
    if len(values) < 10:
        return None

    fig, ax = new_figure(
        cfg.figure_width, cfg.figure_height, title=f"Correlation coefficients ({subtitle})"
    )
    ax.hist(values, bins=60, color=theme.CATEGORICAL[0])
    ax.set_xlabel(f"{result.method} r")
    ax.set_ylabel("variable pairs")
    ax.set_yscale("log")  # the zero peak is orders of magnitude taller than the tails
    ax.axvline(0, color=theme.AXIS, linewidth=0.9)

    for edge, label in ((0.7, "strong"), (-0.7, None)):
        ax.axvline(edge, color=theme.STATUS["serious"], linewidth=1.1, linestyle="--")
        if label:
            ax.text(
                edge, ax.get_ylim()[1], " |r| ≥ 0.7", fontsize=8,
                color=theme.STATUS["serious"], va="top",
            )
    return fig


def plot_top_pairs(
    dataset: Dataset,
    pairs: list[tuple[str, str, float]],
    cfg: PlottingConfig | None = None,
    *,
    random_state: int = 0,
    ncols: int = 3,
) -> Figure | None:
    """Scatter plots of the strongest correlated pairs.

    A coefficient alone cannot distinguish a genuine linear relationship from one
    manufactured by two extreme points, or from a curved relationship that happens to
    be monotone. The scatter can, which is why the number is never reported without
    it.
    """
    cfg = _cfg(cfg)
    if not pairs:
        return None

    nrows = -(-len(pairs) // ncols)
    ncols = min(ncols, len(pairs))
    fig, axes = new_figure(
        min(12.0, 4.0 * ncols),
        3.0 * nrows,
        nrows=nrows,
        ncols=ncols,
        squeeze=False,
        title="Strongest correlated pairs",
    )
    flat = axes.ravel()

    for ax, (name_a, name_b, r) in zip(flat, pairs, strict=False):
        try:
            _, values = dataset.numeric_matrix([name_a, name_b])
        except KeyError:
            empty_axes(ax, "columns unavailable")
            continue
        note = scatter_or_hexbin(
            ax,
            values[:, 0].astype(np.float64),
            values[:, 1].astype(np.float64),
            max_points=cfg.scatter_max_points,
            random_state=random_state,
        )
        ax.set_xlabel(str(name_a)[:24], fontsize=8)
        ax.set_ylabel(str(name_b)[:24], fontsize=8)
        ax.set_title(f"r = {r:.3f}  ·  {note}", fontsize=8.5)
        ax.tick_params(labelsize=7)

    for ax in flat[len(pairs) :]:
        ax.set_visible(False)
    return fig


def plot_association_heatmap(
    matrix: pd.DataFrame, cfg: PlottingConfig | None = None, max_features: int = 40
) -> Figure | None:
    """Heatmap of mixed-type associations on a sequential [0, 1] scale.

    Sequential rather than diverging, deliberately: these measures are magnitudes
    with no meaningful sign, so a diverging map would invent a midpoint that does not
    exist.
    """
    cfg = _cfg(cfg)
    if len(matrix) < 2:
        return None

    if len(matrix) > max_features:
        strength = matrix.abs().sum(axis=1).sort_values(ascending=False)
        keep = list(strength.index[:max_features])
        matrix = matrix.loc[keep, keep]

    size = min(9.0, max(4.5, 0.28 * len(matrix) + 2.5))
    fig, ax = new_figure(size, size, title="Association across variable types")
    image = annotated_heatmap(
        ax,
        np.nan_to_num(matrix.to_numpy(), nan=0.0),
        row_labels=[str(c) for c in matrix.index],
        col_labels=[str(c) for c in matrix.columns],
        cmap=theme.SEQUENTIAL,
        vmin=0.0,
        vmax=1.0,
        annotate=len(matrix) <= 12,
        max_labels=max_features,
    )
    add_colorbar(fig, image, ax, "association")
    return fig


def plot_dendrogram(
    clusters: ClusterResult, cfg: PlottingConfig | None = None, max_leaves: int = 80
) -> Figure | None:
    """Dendrogram of the feature clustering, with the cut height marked.

    Above ``max_leaves`` the leaf labels are dropped: eighty rotated variable names is
    already a grey smear, and the tree shape is the informative part anyway.
    """
    cfg = _cfg(cfg)
    if clusters.linkage.size == 0:
        return None

    n = len(clusters.names)
    show_labels = n <= max_leaves
    height = max(3.0, min(9.0, 0.16 * n + 2.0)) if show_labels else 4.0

    fig, ax = new_figure(cfg.figure_width, height, title="Feature clustering")
    hierarchy.dendrogram(
        clusters.linkage,
        labels=[str(name)[:26] for name in clusters.names] if show_labels else None,
        no_labels=not show_labels,
        orientation="right" if show_labels else "top",
        color_threshold=clusters.threshold,
        above_threshold_color=theme.AXIS,
        ax=ax,
        leaf_font_size=7,
    )
    axis_setter = ax.axvline if show_labels else ax.axhline
    axis_setter(clusters.threshold, color=theme.STATUS["critical"], linewidth=1.3, linestyle="--")

    label = f"cut at {clusters.threshold:.2f}"
    if np.isfinite(clusters.silhouette):
        label += f" (silhouette {clusters.silhouette:.2f})"
    ax.set_title(f"Feature clustering — {label}")
    ax.grid(visible=False)
    if not show_labels:
        ax.set_xticks([])
    return fig


def plot_cluster_sizes(
    clusters: ClusterResult, cfg: PlottingConfig | None = None
) -> Figure | None:
    """Bar chart of cluster sizes, with each cluster's representative named."""
    cfg = _cfg(cfg)
    sizes = clusters.sizes()
    multi = {cid: size for cid, size in sizes.items() if size > 1}
    if not multi:
        return None

    labels = [
        f"{clusters.representatives.get(cid, cid)} (+{size - 1})" for cid, size in multi.items()
    ]
    height = 0.32 * min(len(labels), 25) + 1.6
    fig, ax = new_figure(cfg.figure_width, height, title="Redundant feature groups")
    horizontal_bar(
        ax,
        labels,
        list(multi.values()),
        max_bars=25,
        color=theme.CATEGORICAL[0],
        value_format="{:.0f}",
        xlabel="variables in group",
    )
    return fig
