"""Figures accompanying the dataset overview.

Each plotter takes the data it needs and returns a :class:`~matplotlib.figure.Figure`,
or ``None`` when there is nothing worth drawing. Returning ``None`` rather than an
empty frame keeps the report free of blank panels, and
:meth:`~edapipe.core.result.AnalysisResult.add_figure` already tolerates it.

These functions are independently callable -- ``plot_missingness_bar(dataset)`` works
fine in a notebook with no pipeline in sight.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.figure import Figure

from edapipe.plotting import theme
from edapipe.plotting.capture import new_figure
from edapipe.plotting.primitives import empty_axes, format_count_axis, horizontal_bar

if TYPE_CHECKING:  # pragma: no cover - typing only
    from edapipe.config import PlottingConfig
    from edapipe.core.dataset import Dataset

__all__ = [
    "plot_missingness_bar",
    "plot_row_completeness",
    "plot_type_composition",
]

logger = logging.getLogger(__name__)

_KIND_DISPLAY: dict[str, str] = {
    "continuous": "Continuous",
    "discrete": "Discrete",
    "binary": "Binary",
    "categorical": "Categorical",
    "datetime": "Datetime",
    "constant": "Constant",
    "id": "Identifier",
    "empty": "Empty",
}


def _cfg(cfg: PlottingConfig | None) -> PlottingConfig:
    """Return ``cfg`` or a default config, so plotters work standalone."""
    from edapipe.config import PlottingConfig

    return cfg or PlottingConfig()


def plot_type_composition(counts: dict[str, int], cfg: PlottingConfig | None = None) -> Figure | None:
    """Bar chart of how many variables fall into each inferred type.

    Parameters
    ----------
    counts:
        Mapping of :class:`~edapipe.core.schema.ColumnKind` value to column count,
        as returned by :meth:`~edapipe.core.schema.DataSchema.counts_by_kind`.
    cfg:
        Plotting config; defaults are used when omitted.
    """
    cfg = _cfg(cfg)
    present = {k: v for k, v in counts.items() if v > 0}
    if not present:
        return None

    labels = [_KIND_DISPLAY.get(k, k) for k in present]
    values = list(present.values())
    # Types that signal a problem wear the reserved status colours; the informative
    # types share one neutral series colour, so the eye goes to the exceptions.
    colors = [
        theme.STATUS["critical"]
        if k == "empty"
        else theme.STATUS["warning"]
        if k in {"constant", "id"}
        else theme.CATEGORICAL[0]
        for k in present
    ]

    fig, ax = new_figure(cfg.figure_width, 0.42 * len(labels) + 1.4, title="Variable types")
    positions = np.arange(len(labels))
    ax.barh(positions, values, color=colors, height=0.7)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("variables")
    ax.grid(axis="x", visible=True)
    ax.grid(axis="y", visible=False)
    format_count_axis(ax, "x")

    span = max(values)
    for pos, value in enumerate(values):
        ax.text(
            value + span * 0.015,
            pos,
            f"{value:,}",
            va="center",
            fontsize=8,
            color=theme.INK_SECONDARY,
        )
    ax.set_xlim(0, span * 1.15)
    return fig


def plot_missingness_bar(
    dataset: Dataset, cfg: PlottingConfig | None = None, max_bars: int = 30
) -> Figure | None:
    """Horizontal bar chart of per-column missingness, least complete first.

    Returns ``None`` when nothing is missing -- an all-zero bar chart is noise, and
    the overview already states the completeness in a KPI card.
    """
    cfg = _cfg(cfg)
    assert dataset.schema is not None
    profiles = [p for p in dataset.schema if p.pct_missing > 0]
    if not profiles:
        return None

    labels = [p.name for p in profiles]
    values = np.array([p.pct_missing for p in profiles])
    # Colour by severity, so "half this column is gone" reads differently from "a
    # couple of rows are gone" without the reader consulting the axis.
    colors = [
        theme.STATUS["critical"]
        if v >= 50
        else theme.STATUS["serious"]
        if v >= 20
        else theme.CATEGORICAL[0]
        for v in values
    ]

    height = 0.32 * min(len(labels), max_bars) + 1.5
    fig, ax = new_figure(cfg.figure_width, height, title="Missing values by column")
    omitted = horizontal_bar(
        ax,
        labels,
        values,
        max_bars=max_bars,
        color=colors,
        value_format="{:.1f}%",
        xlabel="missing (%)",
    )
    ax.set_xlim(0, max(100.0, float(values.max()) * 1.15))
    if omitted:
        ax.set_title(f"Missing values by column (top {max_bars} of {len(labels)})")
    return fig


def plot_row_completeness(dataset: Dataset, cfg: PlottingConfig | None = None) -> Figure | None:
    """Histogram of per-row completeness.

    Distinguishes the two situations a per-column view cannot: missingness spread
    thinly across all records, versus concentrated in a subset of broken ones. The
    first is an imputation problem, the second is a row-filtering problem.
    """
    cfg = _cfg(cfg)
    if dataset.n_cols == 0 or dataset.n_rows == 0:
        return None

    completeness = 100.0 * (1.0 - dataset.frame.isna().mean(axis=1).to_numpy())
    fig, ax = new_figure(cfg.figure_width, cfg.figure_height, title="Row completeness")

    if np.allclose(completeness, 100.0):
        empty_axes(ax, "every row is complete")
        return fig

    ax.hist(completeness, bins=min(50, max(10, dataset.n_rows // 20)), color=theme.CATEGORICAL[0])
    ax.set_xlabel("non-missing values per row (%)")
    ax.set_ylabel("rows")
    format_count_axis(ax, "y")

    median = float(np.median(completeness))
    ax.axvline(median, color=theme.STATUS["serious"], linewidth=1.5, linestyle="--")
    ax.text(
        median,
        ax.get_ylim()[1] * 0.95,
        f" median {median:.1f}%",
        color=theme.STATUS["serious"],
        fontsize=8,
        va="top",
    )
    return fig
