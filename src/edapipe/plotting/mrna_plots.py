"""Figures for the mRNA analyses."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from edapipe.plotting import theme
from edapipe.plotting.capture import new_figure
from edapipe.plotting.primitives import (
    add_colorbar,
    annotated_heatmap,
    block_average,
    empty_axes,
    fold_to_other,
    format_count_axis,
    horizontal_bar,
    scatter_or_hexbin,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from edapipe.config import PlottingConfig

__all__ = [
    "plot_detection_rate",
    "plot_eigengene_heatmap",
    "plot_embedding_scatter",
    "plot_housekeeping",
    "plot_hvg",
    "plot_library_sizes",
    "plot_mean_variance",
    "plot_module_sizes",
    "plot_pc_by_covariate",
    "plot_pc_covariate_heatmap",
    "plot_sample_correlation",
    "plot_scree",
    "plot_variance_partition",
]

logger = logging.getLogger(__name__)


def _cfg(cfg: PlottingConfig | None) -> PlottingConfig:
    from edapipe.config import PlottingConfig

    return cfg or PlottingConfig()


# --- Expression QC -----------------------------------------------------------


def plot_library_sizes(
    library: pd.Series, detected: pd.Series, cfg: PlottingConfig | None = None
) -> Figure | None:
    """Library size distribution and its relationship to gene detection.

    Two panels because the pair is diagnostic in a way neither is alone: depth alone
    cannot distinguish a shallow sample from a degraded one, but a sample sitting well
    below the depth-versus-detection trend is degraded regardless of its depth.
    """
    cfg = _cfg(cfg)
    if library.empty:
        return None

    fig, axes = new_figure(cfg.figure_width, 3.4, ncols=2)
    depth_ax, scatter_ax = axes

    depth_ax.hist(library.to_numpy(), bins=min(40, max(8, len(library) // 2)), color=theme.CATEGORICAL[0])
    median = float(library.median())
    depth_ax.axvline(median, color=theme.STATUS["serious"], linewidth=1.4, linestyle="--")
    depth_ax.set_xlabel("library size (total counts)")
    depth_ax.set_ylabel("samples")
    depth_ax.set_title("Sequencing depth")
    format_count_axis(depth_ax, "y")
    depth_ax.text(
        median, depth_ax.get_ylim()[1] * 0.95, f" median {median:,.0f}",
        fontsize=8, color=theme.STATUS["serious"], va="top",
    )

    # Colour by distance below the trend, so degraded samples stand out.
    shallow = library < 0.3 * median if median > 0 else np.zeros(len(library), dtype=bool)
    scatter_ax.scatter(
        library[~shallow], detected[~shallow], s=22, color=theme.CATEGORICAL[0], alpha=0.75, linewidths=0
    )
    if shallow.any():
        scatter_ax.scatter(
            library[shallow], detected[shallow], s=34, color=theme.STATUS["critical"],
            alpha=0.9, linewidths=0, label="under 30% of median depth",
        )
        scatter_ax.legend(fontsize=8, loc="lower right")
    scatter_ax.set_xlabel("library size")
    scatter_ax.set_ylabel("genes detected")
    scatter_ax.set_title("Depth against complexity")
    format_count_axis(scatter_ax, "y")
    return fig


def plot_detection_rate(
    detection_rate: pd.Series, cfg: PlottingConfig | None = None
) -> Figure | None:
    """Histogram of the share of samples in which each gene is detected."""
    cfg = _cfg(cfg)
    if detection_rate.empty:
        return None

    fig, ax = new_figure(cfg.figure_width, cfg.figure_height, title="Gene detection rate")
    ax.hist(detection_rate.to_numpy(), bins=50, color=theme.CATEGORICAL[0])
    ax.set_xlabel("share of samples in which the gene is detected")
    ax.set_ylabel("genes")
    ax.set_yscale("log")  # the never-detected and always-detected spikes dominate
    format_count_axis(ax, "y")
    return fig


def plot_mean_variance(
    trend: pd.DataFrame, cfg: PlottingConfig | None = None, *, is_counts: bool = True
) -> Figure | None:
    """Mean-variance relationship across genes, on log axes.

    The Poisson reference line is the whole point: counts drawn from pure sampling
    noise would sit on it, so vertical distance above it is biological (and technical)
    overdispersion -- the variability that differential expression is trying to model.
    """
    cfg = _cfg(cfg)
    usable = trend[(trend["mean"] > 0) & (trend["variance"] > 0)]
    if len(usable) < 10:
        return None

    fig, ax = new_figure(cfg.figure_width, cfg.figure_height, title="Mean-variance trend")
    note = scatter_or_hexbin(
        ax,
        np.log10(usable["mean"].to_numpy()),
        np.log10(usable["variance"].to_numpy()),
        max_points=cfg.scatter_max_points,
        alpha=0.35,
        size=6,
    )

    if is_counts:
        span = np.array([np.log10(usable["mean"].min()), np.log10(usable["mean"].max())])
        ax.plot(span, span, color=theme.STATUS["critical"], linewidth=1.4, linestyle="--",
                label="Poisson (variance = mean)")
        ax.legend(fontsize=8, loc="upper left")

    ax.set_xlabel("log10 mean expression")
    ax.set_ylabel("log10 variance")
    ax.set_title(f"Mean-variance trend  ·  {note}")
    return fig


# --- Sample QC ----------------------------------------------------------------


def plot_sample_correlation(
    similarity: pd.DataFrame, cfg: PlottingConfig | None = None, max_samples: int = 120
) -> Figure | None:
    """Hierarchically ordered sample-sample correlation heatmap.

    Sequential rather than diverging: normalised expression profiles are almost always
    positively correlated, so the informative range is roughly 0.8 to 1.0. A diverging
    map centred at zero would render that entire range as one shade.
    """
    cfg = _cfg(cfg)
    if len(similarity) < 2:
        return None

    from scipy.cluster import hierarchy
    from scipy.spatial.distance import squareform

    values = np.nan_to_num(similarity.to_numpy(dtype=np.float64), nan=0.0)
    try:
        distance = np.clip(1.0 - values, 0.0, 2.0)
        np.fill_diagonal(distance, 0.0)
        distance = (distance + distance.T) / 2.0
        order = hierarchy.leaves_list(hierarchy.linkage(squareform(distance, checks=False), "average"))
    except (ValueError, MemoryError):
        order = np.arange(len(values))

    ordered = values[np.ix_(order, order)]
    reduced, factor = block_average(ordered, max_samples)
    labels = [str(s) for s in similarity.index[order]] if factor == 1 else None

    size = min(8.5, max(4.0, 0.2 * len(reduced) + 2.5))
    fig, ax = new_figure(size, size, title="Sample-sample correlation")
    # Anchor the low end at the observed minimum so the informative range fills the ramp.
    finite = reduced[np.isfinite(reduced)]
    image = annotated_heatmap(
        ax,
        reduced,
        row_labels=labels,
        col_labels=labels,
        cmap=theme.SEQUENTIAL,
        vmin=float(np.percentile(finite, 1)) if finite.size else 0.0,
        vmax=1.0,
        annotate=False,
        max_labels=60,
    )
    add_colorbar(fig, image, ax, "correlation")
    return fig


def plot_scree(variance_ratio: np.ndarray, cfg: PlottingConfig | None = None) -> Figure | None:
    """Bar chart of variance explained per component, with the cumulative line."""
    cfg = _cfg(cfg)
    if len(variance_ratio) == 0:
        return None

    fig, ax = new_figure(cfg.figure_width, cfg.figure_height, title="Variance explained")
    positions = np.arange(1, len(variance_ratio) + 1)
    ax.bar(positions, 100.0 * variance_ratio, color=theme.CATEGORICAL[0], width=0.68)
    ax.set_xlabel("principal component")
    ax.set_ylabel("variance explained (%)")
    ax.set_xticks(positions)

    # Cumulative share on a twin axis. This is the one place a second y-axis is
    # justified: it is the running total of the same quantity, in the same unit, not
    # an unrelated series sharing a plot.
    cumulative = ax.twinx()
    cumulative.plot(
        positions, 100.0 * np.cumsum(variance_ratio), color=theme.CATEGORICAL[1],
        marker="o", markersize=4, linewidth=1.8,
    )
    cumulative.set_ylabel("cumulative (%)", color=theme.CATEGORICAL[1])
    cumulative.tick_params(axis="y", labelcolor=theme.CATEGORICAL[1])
    cumulative.set_ylim(0, 105)
    cumulative.grid(visible=False)
    return fig


def plot_embedding_scatter(
    coordinates: np.ndarray,
    metadata: pd.DataFrame | None,
    cfg: PlottingConfig | None = None,
    *,
    title: str = "Embedding",
    xlabel: str = "1",
    ylabel: str = "2",
    max_panels: int = 3,
) -> Figure | None:
    """Scatter of samples in an embedding, one panel per metadata column.

    Colouring by metadata is the whole diagnostic: separation that lines up with a
    technical variable is a batch effect, and separation that lines up with the
    biological question is the result. Categorical levels beyond the palette's
    safe count fold into "Other" rather than being given indistinguishable hues.
    """
    cfg = _cfg(cfg)
    if coordinates.shape[0] < 2:
        return None

    columns: list[str] = []
    if metadata is not None and not metadata.empty:
        columns = [
            c for c in metadata.columns if 1 < metadata[c].nunique(dropna=True) <= 12
        ][:max_panels]

    n_panels = max(1, len(columns))
    fig, axes = new_figure(
        min(13.0, 4.3 * n_panels), 3.8, ncols=n_panels, squeeze=False, title=title
    )
    flat = axes.ravel()

    if not columns:
        ax = flat[0]
        ax.scatter(coordinates[:, 0], coordinates[:, 1], s=30, color=theme.CATEGORICAL[0],
                   alpha=0.8, linewidths=0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        return fig

    for ax, column in zip(flat, columns, strict=False):
        series = metadata[column]
        if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) > 6:
            points = ax.scatter(
                coordinates[:, 0], coordinates[:, 1], s=30, c=series.to_numpy(dtype=float),
                cmap=theme.SEQUENTIAL, alpha=0.9, linewidths=0,
            )
            add_colorbar(fig, points, ax, column)
        else:
            folded, levels = fold_to_other(series.astype(str))
            for i, level in enumerate(levels):
                mask = (folded == level).to_numpy()
                ax.scatter(
                    coordinates[mask, 0], coordinates[mask, 1], s=30,
                    color=theme.CATEGORICAL[i % len(theme.CATEGORICAL)],
                    alpha=0.85, linewidths=0, label=str(level)[:18],
                )
            ax.legend(fontsize=7, loc="best", title=column, title_fontsize=7.5)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(column, fontsize=9)

    for ax in flat[len(columns) :]:
        ax.set_visible(False)
    return fig


# --- Gene structure -----------------------------------------------------------


def plot_hvg(
    hvg_table: pd.DataFrame, cfg: PlottingConfig | None = None, *, method: str = "dispersion"
) -> Figure | None:
    """Variability against mean expression, with selected genes highlighted."""
    cfg = _cfg(cfg)
    criterion = "standardised_variance" if method == "variance_stabilizing" else "normalised_dispersion"
    if criterion not in hvg_table or "mean" not in hvg_table:
        return None

    usable = hvg_table[np.isfinite(hvg_table["mean"]) & np.isfinite(hvg_table[criterion])]
    if len(usable) < 10:
        return None

    selected = usable[usable.get("hvg", False)]
    rest = usable[~usable.get("hvg", pd.Series(False, index=usable.index))]

    fig, ax = new_figure(cfg.figure_width, cfg.figure_height, title="Highly variable genes")
    ax.scatter(rest["mean"], rest[criterion], s=5, color=theme.MUTED, alpha=0.3,
               linewidths=0, rasterized=True, label="not selected")
    ax.scatter(selected["mean"], selected[criterion], s=7, color=theme.CATEGORICAL[1],
               alpha=0.75, linewidths=0, rasterized=True, label=f"selected ({len(selected):,})")
    ax.set_xlabel("mean expression")
    ax.set_ylabel(criterion.replace("_", " "))
    ax.legend(fontsize=8, loc="best")
    return fig


def plot_housekeeping(
    housekeeping: pd.DataFrame, normalised: pd.DataFrame, cfg: PlottingConfig | None = None
) -> Figure | None:
    """Housekeeping-gene variability against the whole-transcriptome distribution."""
    cfg = _cfg(cfg)
    if housekeeping.empty or "CV" not in housekeeping:
        return None

    values = normalised.to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.nanmean(values, axis=0)
        all_cv = np.where(mean > 0, np.nanstd(values, axis=0, ddof=1) / np.abs(mean), np.nan)
    all_cv = all_cv[np.isfinite(all_cv)]
    if all_cv.size < 10:
        return None

    fig, ax = new_figure(cfg.figure_width, cfg.figure_height, title="Housekeeping gene stability")
    ax.hist(all_cv, bins=60, color=theme.GRID, label="all genes")

    panel_cv = housekeeping["CV"].dropna().to_numpy()
    for value in panel_cv:
        ax.axvline(value, color=theme.CATEGORICAL[1], linewidth=1.0, alpha=0.75)
    ax.axvline(float(np.median(all_cv)), color=theme.STATUS["critical"], linewidth=1.5,
               linestyle="--", label="median gene")

    # A proxy handle: the per-gene rules above cannot carry a legend entry each.
    ax.plot([], [], color=theme.CATEGORICAL[1], linewidth=1.2,
            label=f"housekeeping genes (n={len(panel_cv)})")
    ax.set_xlabel("coefficient of variation across samples")
    ax.set_ylabel("genes")
    ax.set_xlim(0, float(np.nanpercentile(all_cv, 99)))
    ax.legend(fontsize=8, loc="upper right")
    format_count_axis(ax, "y")
    return fig


def plot_module_sizes(modules: dict, cfg: PlottingConfig | None = None) -> Figure | None:
    """Bar chart of co-expression module sizes."""
    cfg = _cfg(cfg)
    clusters = modules.get("clusters")
    kept = modules.get("kept")
    if clusters is None or not kept:
        return None

    sizes = {cid: size for cid, size in clusters.sizes().items() if cid in kept}
    if not sizes:
        return None

    height = 0.34 * min(len(sizes), 25) + 1.5
    fig, ax = new_figure(cfg.figure_width, height, title="Co-expression modules")
    horizontal_bar(
        ax,
        [f"module_{cid}" for cid in sizes],
        list(sizes.values()),
        max_bars=25,
        color=theme.CATEGORICAL[0],
        value_format="{:.0f}",
        xlabel="genes",
    )
    return fig


def plot_eigengene_heatmap(
    eigengenes: pd.DataFrame, cfg: PlottingConfig | None = None, max_samples: int = 150
) -> Figure | None:
    """Module eigengenes across samples.

    Diverging and symmetric about zero: eigengenes are standardised, so the sign
    carries the meaning -- above or below the cohort average for that module.
    """
    cfg = _cfg(cfg)
    if eigengenes.empty or eigengenes.shape[1] == 0:
        return None

    values = eigengenes.to_numpy(dtype=np.float64).T  # modules as rows
    if values.shape[1] > max_samples:
        index = np.linspace(0, values.shape[1] - 1, max_samples).astype(int)
        values = values[:, index]

    limit = float(np.nanpercentile(np.abs(values), 98)) or 1.0
    height = max(2.6, 0.3 * values.shape[0] + 1.8)
    fig, ax = new_figure(cfg.figure_width, height, title="Module eigengenes")
    image = annotated_heatmap(
        ax,
        values,
        row_labels=[str(c) for c in eigengenes.columns],
        col_labels=None,
        cmap=theme.DIVERGING,
        vmin=-limit,
        vmax=limit,
        annotate=False,
        max_labels=40,
    )
    ax.set_xlabel("samples")
    add_colorbar(fig, image, ax, "eigengene (SD)")
    return fig


# --- Covariates ---------------------------------------------------------------


def plot_pc_covariate_heatmap(
    table: pd.DataFrame, names: list[str], cfg: PlottingConfig | None = None
) -> Figure | None:
    """Heatmap of -log10(q) for every principal component by covariate."""
    cfg = _cfg(cfg)
    if table.empty or "q" not in table:
        return None

    grid = table.pivot_table(index="covariate", columns="score", values="q", aggfunc="min")
    grid = grid.reindex(columns=[n for n in names if n in grid.columns])
    if grid.empty:
        return None

    with np.errstate(divide="ignore"):
        significance = -np.log10(np.clip(grid.to_numpy(dtype=float), 1e-300, 1.0))

    size = max(3.0, 0.34 * len(grid) + 1.8)
    fig, ax = new_figure(cfg.figure_width, size, title="Component-covariate association")
    image = annotated_heatmap(
        ax,
        significance,
        row_labels=[str(c) for c in grid.index],
        col_labels=[str(c) for c in grid.columns],
        cmap=theme.SEQUENTIAL,
        vmin=0.0,
        annotate=significance.shape[0] <= 12 and significance.shape[1] <= 12,
        value_format="{:.1f}",
        max_labels=40,
    )
    add_colorbar(fig, image, ax, "−log10(q)")
    return fig


def plot_variance_partition(
    marginal: pd.DataFrame, cfg: PlottingConfig | None = None
) -> Figure | None:
    """Grouped bars of marginal variance explained, per component and covariate.

    Deliberately *not* stacked. Stacking would imply the shares partition the
    variance, which marginal R-squared values do not -- they overlap wherever
    covariates are confounded, and can exceed 100% in total.
    """
    cfg = _cfg(cfg)
    if marginal.empty:
        return None

    components = list(marginal.index)
    covariates = list(marginal.columns)
    if not covariates:
        return None

    fig, ax = new_figure(cfg.figure_width, cfg.figure_height, title="Marginal variance explained")
    positions = np.arange(len(components))
    width = 0.8 / max(len(covariates), 1)

    for i, covariate in enumerate(covariates):
        values = np.nan_to_num(marginal[covariate].to_numpy(dtype=float))
        ax.bar(
            positions + i * width - 0.4 + width / 2,
            values,
            width=width * 0.9,
            color=theme.CATEGORICAL[i % len(theme.CATEGORICAL)],
            label=str(covariate)[:20],
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(components)
    ax.set_ylabel("variance explained (%)")
    ax.legend(fontsize=7.5, ncols=min(len(covariates), 4), loc="upper right")
    return fig


def plot_pc_by_covariate(
    scores: np.ndarray,
    variance_ratio: np.ndarray,
    metadata: pd.DataFrame,
    table: pd.DataFrame,
    cfg: PlottingConfig | None = None,
) -> Figure | None:
    """Distribution of the most strongly associated component, split by its covariate."""
    cfg = _cfg(cfg)
    if table.empty or "q" not in table or metadata.empty:
        return None

    best = table.sort_values("q").iloc[0]
    component, covariate = str(best["score"]), str(best["covariate"])
    index = int(component.removeprefix("PC")) - 1
    if index >= scores.shape[1] or covariate not in metadata.columns:
        return None

    values = pd.Series(scores[:, index], index=metadata.index)
    series = metadata[covariate]
    share = 100.0 * variance_ratio[index] if index < len(variance_ratio) else float("nan")

    fig, ax = new_figure(
        cfg.figure_width, cfg.figure_height,
        title=f"{component} ({share:.0f}% of variance) by {covariate}",
    )

    if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) > 12:
        note = scatter_or_hexbin(
            ax,
            pd.to_numeric(series, errors="coerce").to_numpy(dtype=float),
            values.to_numpy(dtype=float),
            max_points=cfg.scatter_max_points,
        )
        ax.set_xlabel(covariate)
        ax.set_ylabel(component)
        ax.set_title(f"{component} ({share:.0f}% of variance) by {covariate}  ·  {note}")
        return fig

    groups, labels = [], []
    for level, group in pd.DataFrame({"v": values, "g": series}).dropna().groupby("g", observed=True):
        if len(group) >= 2:
            groups.append(group["v"].to_numpy())
            labels.append(str(level)[:18])
    if not groups:
        empty_axes(ax, "no level has enough samples to plot")
        return fig

    boxes = ax.boxplot(groups, patch_artist=True, widths=0.6, tick_labels=labels,
                       medianprops={"color": theme.SURFACE, "linewidth": 1.4},
                       flierprops={"marker": "o", "markersize": 3, "alpha": 0.5,
                                   "markerfacecolor": theme.MUTED, "markeredgecolor": "none"})
    for i, patch in enumerate(boxes["boxes"]):
        patch.set_facecolor(theme.CATEGORICAL[i % len(theme.CATEGORICAL)])
        patch.set_edgecolor("none")

    # Overlay the individual samples: with small cohorts a boxplot alone can hide
    # that a "group difference" rests on three points.
    rng = np.random.default_rng(0)
    for i, group in enumerate(groups, start=1):
        ax.scatter(rng.normal(i, 0.05, len(group)), group, s=10, color=theme.INK, alpha=0.45, linewidths=0)

    ax.set_ylabel(component)
    ax.set_xlabel(covariate)
    return fig
