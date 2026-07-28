"""Figures for the distribution analysis."""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy import stats

from edapipe.plotting import theme
from edapipe.plotting.capture import new_figure
from edapipe.plotting.primitives import empty_axes, horizontal_bar

if TYPE_CHECKING:  # pragma: no cover - typing only
    from edapipe.config import PlottingConfig
    from edapipe.core.dataset import Dataset
    from edapipe.stats.fitting import ColumnFit

__all__ = [
    "plot_family_census",
    "plot_histogram_grid",
    "plot_qq_grid",
    "plot_skew_kurtosis",
]

logger = logging.getLogger(__name__)


def _cfg(cfg: PlottingConfig | None) -> PlottingConfig:
    from edapipe.config import PlottingConfig

    return cfg or PlottingConfig()


def _grid_shape(n: int, ncols: int = 4) -> tuple[int, int]:
    """Return ``(nrows, ncols)`` for ``n`` panels."""
    ncols = min(ncols, max(n, 1))
    return -(-n // ncols), ncols


def plot_histogram_grid(
    dataset: Dataset,
    columns: list[str],
    fits: dict[str, ColumnFit] | None = None,
    cfg: PlottingConfig | None = None,
    ncols: int = 4,
) -> Figure | None:
    """Histograms with the best-fitting density overlaid.

    The overlay is the point of the figure: it turns "AIC picked gamma" into
    something a reader can judge for themselves. A curve that visibly misses the bars
    means the winning family was merely the least bad of those tried, which is
    exactly the kind of thing a table of AIC values hides.
    """
    cfg = _cfg(cfg)
    if not columns:
        return None

    nrows, ncols = _grid_shape(len(columns), ncols)
    fig, axes = new_figure(
        min(13.0, 3.3 * ncols),
        2.5 * nrows,
        nrows=nrows,
        ncols=ncols,
        squeeze=False,
        title="Distributions with best-fitting family",
    )
    flat = axes.ravel()

    for ax, name in zip(flat, columns, strict=False):
        _, values = dataset.numeric_matrix([name])
        column = values[:, 0]
        present = column[np.isfinite(column)]
        if len(present) < 5:
            empty_axes(ax, f"{name}\ntoo few values")
            continue

        counts, _, _ = ax.hist(
            present,
            bins=_bin_edges(present),
            density=True,
            color=theme.CATEGORICAL[0],
            alpha=0.85,
        )
        _overlay_density(ax, present, (fits or {}).get(name))

        title = str(name)[:30]
        # A single dominant value -- a zero-inflated count, a censored floor -- makes
        # one bar tower over everything else, hiding the rest of the distribution
        # entirely on a linear scale. Switching to log and saying so keeps the shape
        # of the remaining mass readable.
        if counts.size and counts.max() > 0 and (counts.max() / max(counts.sum(), 1e-12)) > 0.4:
            ax.set_yscale("log")
            title += "  (log scale)"

        ax.set_title(title, fontsize=9)
        ax.set_yticks([])
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", visible=False)

    for ax in flat[len(columns) :]:
        ax.set_visible(False)
    return fig


def _bin_edges(values: np.ndarray, max_bins: int = 50) -> np.ndarray | int:
    """Choose histogram bins, aligning them to integers for count data.

    Freedman-Diaconis-style binning on integer data puts bin boundaries partway
    between whole numbers, so some bins capture two integers and their neighbours
    capture one. The result is a comb of alternating tall and short bars that looks
    like structure in the data but is an artefact of the binning.
    """
    integral = np.all(values == np.round(values))
    span = values.max() - values.min()

    if integral and 0 < span <= max_bins:
        # One bin per integer, edges on the half-values so each bar is centred.
        return np.arange(values.min() - 0.5, values.max() + 1.5, 1.0)
    return min(max_bins, max(10, int(np.sqrt(len(values)))))


def _overlay_density(ax, values: np.ndarray, fit: ColumnFit | None) -> None:
    """Draw the fitted density curve on a histogram, if a fit is available."""
    if fit is None or fit.best is None:
        return
    best = fit.best

    grid = np.linspace(values.min(), values.max(), 200)
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            if best.family == "logitnorm":
                mu, sigma = best.params
                interior = (grid > 0) & (grid < 1)
                density = np.zeros_like(grid)
                logits = np.log(grid[interior] / (1 - grid[interior]))
                density[interior] = stats.norm.pdf(logits, mu, sigma) / (
                    grid[interior] * (1 - grid[interior])
                )
            else:
                distribution = getattr(stats, best.family)
                if hasattr(distribution, "pmf"):
                    # Discrete family: a step of point masses, not a smooth curve.
                    support = np.arange(int(values.min()), int(values.max()) + 1)
                    ax.plot(
                        support,
                        distribution.pmf(support, *best.params),
                        color=theme.STATUS["critical"],
                        linewidth=1.6,
                        marker="o",
                        markersize=2.5,
                        label=best.display_name,
                    )
                    ax.legend(fontsize=7, loc="upper right")
                    return
                density = distribution.pdf(grid, *best.params)
    except (ValueError, TypeError, AttributeError) as error:
        logger.debug("density overlay failed for %s: %s", best.family, error)
        return

    if np.all(np.isfinite(density)):
        ax.plot(grid, density, color=theme.STATUS["critical"], linewidth=1.8, label=best.display_name)
        ax.legend(fontsize=7, loc="upper right")


def plot_qq_grid(
    dataset: Dataset,
    columns: list[str],
    cfg: PlottingConfig | None = None,
    ncols: int = 4,
    max_points: int = 3000,
) -> Figure | None:
    """Normal quantile-quantile plots.

    The most direct read on normality there is, and the one that stays informative at
    any sample size -- unlike a p-value, which becomes a foregone conclusion once
    ``n`` is large.
    """
    cfg = _cfg(cfg)
    if not columns:
        return None

    nrows, ncols = _grid_shape(len(columns), ncols)
    fig, axes = new_figure(
        min(13.0, 3.3 * ncols),
        2.5 * nrows,
        nrows=nrows,
        ncols=ncols,
        squeeze=False,
        title="Normal QQ plots",
    )
    flat = axes.ravel()

    for ax, name in zip(flat, columns, strict=False):
        _, values = dataset.numeric_matrix([name])
        present = values[:, 0][np.isfinite(values[:, 0])]
        if len(present) < 8:
            empty_axes(ax, f"{name}\ntoo few values")
            continue

        ordered = np.sort(present)
        if len(ordered) > max_points:
            # Thin by rank, not at random: this preserves the tails, which are the
            # part of a QQ plot that carries the information.
            index = np.linspace(0, len(ordered) - 1, max_points).astype(int)
            ordered = ordered[index]
            positions = (index + 1 - 0.375) / (len(present) + 0.25)
        else:
            positions = (np.arange(1, len(ordered) + 1) - 0.375) / (len(ordered) + 0.25)

        theoretical = stats.norm.ppf(positions)
        ax.scatter(theoretical, ordered, s=5, color=theme.CATEGORICAL[0], alpha=0.6, linewidths=0)

        # Reference line through the first and third quartiles, the standard
        # construction; fitting by least squares would flatter a bad fit.
        q_data = np.percentile(present, [25, 75])
        q_theory = stats.norm.ppf([0.25, 0.75])
        if q_theory[1] != q_theory[0]:
            slope = (q_data[1] - q_data[0]) / (q_theory[1] - q_theory[0])
            intercept = q_data[0] - slope * q_theory[0]
            span = np.array([theoretical.min(), theoretical.max()])
            ax.plot(span, slope * span + intercept, color=theme.STATUS["critical"], linewidth=1.3)

        ax.set_title(str(name)[:30], fontsize=9)
        ax.tick_params(labelsize=7)

    for ax in flat[len(columns) :]:
        ax.set_visible(False)
    return fig


def plot_skew_kurtosis(shape: pd.DataFrame, cfg: PlottingConfig | None = None) -> Figure | None:
    """Scatter of skewness against excess kurtosis, with the "safe" region marked.

    One panel summarising the distributional character of the entire dataset: points
    near the origin are well-behaved, and distance from it is departure from
    normality. Far more scannable than reading a column of numbers.
    """
    cfg = _cfg(cfg)
    if shape.empty or "skew" not in shape:
        return None

    skew = shape["skew"].to_numpy(dtype=float)
    kurtosis = shape["excess kurtosis"].to_numpy(dtype=float)
    finite = np.isfinite(skew) & np.isfinite(kurtosis)
    if finite.sum() < 2:
        return None

    normal = shape["practically normal"].to_numpy(dtype=bool) & finite
    fig, ax = new_figure(
        cfg.figure_width, cfg.figure_height, title="Distributional shape of every variable"
    )

    ax.axhspan(-1, 1, color=theme.CATEGORICAL[2], alpha=0.08, zorder=0)
    ax.axvspan(-0.5, 0.5, color=theme.CATEGORICAL[2], alpha=0.08, zorder=0)
    ax.axhline(0, color=theme.AXIS, linewidth=0.8)
    ax.axvline(0, color=theme.AXIS, linewidth=0.8)

    ax.scatter(
        skew[normal], kurtosis[normal], s=26, color=theme.CATEGORICAL[2],
        alpha=0.8, linewidths=0, label="practically normal",
    )
    other = finite & ~normal
    ax.scatter(
        skew[other], kurtosis[other], s=26, color=theme.CATEGORICAL[1],
        alpha=0.8, linewidths=0, label="departs from normal",
    )

    # Label only the extremes: a name on every point would be an unreadable thicket.
    distance = np.hypot(skew, kurtosis)
    for i in np.argsort(np.where(finite, distance, -np.inf))[::-1][:6]:
        if not finite[i]:
            continue
        ax.annotate(
            str(shape.index[i])[:18],
            (skew[i], kurtosis[i]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=7,
            color=theme.INK_SECONDARY,
        )

    ax.set_xlabel("skewness")
    ax.set_ylabel("excess kurtosis")
    ax.legend(loc="best")
    return fig


def plot_family_census(
    fits: dict[str, ColumnFit], cfg: PlottingConfig | None = None
) -> Figure | None:
    """Bar chart of how many variables each distribution family best describes."""
    cfg = _cfg(cfg)
    families = [fit.best.display_name for fit in fits.values() if fit.best is not None]
    if not families:
        return None

    counts = pd.Series(families).value_counts()
    height = 0.36 * len(counts) + 1.5
    fig, ax = new_figure(cfg.figure_width, height, title="Best-fitting family")
    horizontal_bar(
        ax,
        list(counts.index),
        counts.to_numpy(),
        max_bars=15,
        color=theme.CATEGORICAL[0],
        value_format="{:.0f}",
        xlabel="variables",
    )
    return fig
