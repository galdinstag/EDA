"""Reusable chart primitives.

These are the building blocks the per-analysis plot modules compose. Centralising
them is what keeps the report visually coherent, and it puts the scale-defences
(block-averaging a heatmap, truncating a bar chart, hexbinning a scatter) in one
place instead of in every plotter.

All of them take an existing ``Axes`` and draw into it, so a caller can compose them
into a grid. Only the higher-level plot modules create figures.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from edapipe.plotting import theme

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd

__all__ = [
    "add_colorbar",
    "annotated_heatmap",
    "block_average",
    "empty_axes",
    "fold_to_other",
    "format_count_axis",
    "horizontal_bar",
    "scatter_or_hexbin",
]

logger = logging.getLogger(__name__)


def empty_axes(ax: Axes, message: str) -> Axes:
    """Blank an axes and centre an explanatory message in it.

    Used when there is genuinely nothing to draw -- no numeric columns, one
    observation, every value missing. Rendering the reason is better than rendering
    an empty frame, and far better than omitting the panel with no explanation.
    """
    ax.clear()
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=ax.transAxes,
        color=theme.MUTED,
        fontsize=9,
        wrap=True,
    )
    ax.set_axis_off()
    return ax


def format_count_axis(ax: Axes, axis: Literal["x", "y"] = "y") -> None:
    """Apply thousands separators to a count axis."""
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_formatter(lambda value, _pos: f"{value:,.0f}")


def horizontal_bar(
    ax: Axes,
    labels: list[str],
    values: np.ndarray | list[float],
    *,
    max_bars: int = 30,
    color: str | list[str] = theme.CATEGORICAL[0],
    value_format: str = "{:.1f}",
    show_values: bool = True,
    xlabel: str = "",
) -> int:
    """Draw a horizontal bar chart, largest at the top, truncated to ``max_bars``.

    Horizontal because these are almost always long, sorted, string-labelled series
    (columns by missingness, features by outlier count) where rotated x tick labels
    would be unreadable.

    Returns
    -------
    int
        Number of bars omitted by truncation, so the caller can say so in the caption.
    """
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)[::-1]
    omitted = max(0, len(order) - max_bars)
    order = order[:max_bars][::-1]  # reversed: barh draws bottom-up

    positions = np.arange(len(order))
    colors = color if isinstance(color, str) else [color[i] for i in order]
    ax.barh(positions, values[order], color=colors, height=0.72)
    ax.set_yticks(positions)
    ax.set_yticklabels([_truncate_label(labels[i]) for i in order])
    # With only one or two bars the axes would otherwise be shorter than the bars are
    # thick, turning the chart into a pair of slabs. Reserve a minimum of four slots.
    ax.set_ylim(-0.7, max(len(order) - 0.3, 3.3))
    ax.grid(axis="x", visible=True)
    ax.grid(axis="y", visible=False)
    if xlabel:
        ax.set_xlabel(xlabel)

    # Direct labels only when there are few enough bars for them to stay legible.
    if show_values and len(order) <= 20:
        span = float(values[order].max()) if len(order) else 1.0
        for pos, index in enumerate(order):
            ax.text(
                values[index] + span * 0.015,
                pos,
                value_format.format(values[index]),
                va="center",
                fontsize=7.5,
                color=theme.INK_SECONDARY,
            )
        ax.set_xlim(0, span * 1.14)
    return omitted


def _truncate_label(label: str, width: int = 28) -> str:
    """Shorten a long tick label from the middle, keeping both ends recognisable."""
    text = str(label)
    if len(text) <= width:
        return text
    keep = (width - 1) // 2
    return f"{text[:keep]}…{text[-keep:]}"


def block_average(matrix: np.ndarray, max_size: int) -> tuple[np.ndarray, int]:
    """Shrink a square matrix to at most ``max_size`` per side by averaging blocks.

    A 30,000-row heatmap has roughly fifteen data points per screen pixel; the
    browser downsamples it anyway, but by point-sampling, which makes isolated
    extreme cells vanish and invents structure that is not there. Averaging first is
    both honest and far cheaper to encode.

    Returns
    -------
    reduced, factor:
        The (possibly unchanged) matrix and the averaging factor applied.
    """
    n = matrix.shape[0]
    if max_size <= 0 or n <= max_size:
        return matrix, 1

    factor = int(np.ceil(n / max_size))
    trimmed = (n // factor) * factor
    if trimmed == 0:
        return matrix, 1
    view = matrix[:trimmed, :trimmed]
    reduced = view.reshape(trimmed // factor, factor, trimmed // factor, factor).mean(axis=(1, 3))
    logger.debug("block-averaged a %dx%d matrix by %dx", n, n, factor)
    return reduced, factor


def annotated_heatmap(
    ax: Axes,
    matrix: np.ndarray,
    *,
    row_labels: list[str] | None = None,
    col_labels: list[str] | None = None,
    cmap: str | object = theme.SEQUENTIAL,
    vmin: float | None = None,
    vmax: float | None = None,
    annotate: bool = False,
    value_format: str = "{:.2f}",
    max_labels: int = 40,
) -> object:
    """Draw a heatmap with labels that appear only when they would be legible.

    Tick labels are suppressed above ``max_labels`` per axis: forty rotated gene
    names is a grey smear that costs pixels and communicates nothing. The caption
    should then say what the axes are.

    Returns
    -------
    The ``AxesImage``, so the caller can attach a colorbar.
    """
    image = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")

    n_rows, n_cols = matrix.shape
    if row_labels is not None and n_rows <= max_labels:
        ax.set_yticks(np.arange(n_rows))
        ax.set_yticklabels([_truncate_label(label, 20) for label in row_labels], fontsize=7)
    else:
        ax.set_yticks([])

    if col_labels is not None and n_cols <= max_labels:
        ax.set_xticks(np.arange(n_cols))
        ax.set_xticklabels(
            [_truncate_label(label, 20) for label in col_labels], rotation=90, fontsize=7
        )
    else:
        ax.set_xticks([])

    ax.grid(visible=False)

    if annotate and n_rows <= 20 and n_cols <= 20:
        for i in range(n_rows):
            for j in range(n_cols):
                value = matrix[i, j]
                if not np.isfinite(value):
                    continue
                ax.text(
                    j,
                    i,
                    value_format.format(value),
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color=_contrasting_ink(image, value),
                )
    return image


def _contrasting_ink(image, value: float) -> str:
    """Pick label ink that stays legible against the cell it sits on.

    Derived from the *actual* rendered colour rather than from whether the value is
    above the midpoint. On a diverging scale those differ badly: a cell at r = 0.05 is
    almost white but sits above the midpoint, so a midpoint rule would put white text
    on it and make the number unreadable.

    Uses the WCAG relative-luminance formula, with its sRGB gamma correction --
    a naive RGB average would call saturated blue "light" and saturated yellow "dark".
    """
    rgba = image.cmap(image.norm(value))
    channels = np.asarray(rgba[:3])
    linear = np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)
    luminance = float(np.dot(linear, (0.2126, 0.7152, 0.0722)))
    return "#ffffff" if luminance < 0.45 else theme.INK


def add_colorbar(fig: Figure, image: object, ax: Axes, label: str = "") -> None:
    """Attach a slim colorbar to ``ax``."""
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)  # type: ignore[arg-type]
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(labelsize=7, length=2, color=theme.MUTED)
    if label:
        colorbar.set_label(label, fontsize=8, color=theme.INK_SECONDARY)


def scatter_or_hexbin(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    *,
    max_points: int,
    color: str = theme.CATEGORICAL[0],
    random_state: int = 0,
    alpha: float = 0.55,
    size: float = 14.0,
) -> str:
    """Plot ``x`` against ``y``, switching to hexbin when the cloud is dense.

    Past a few thousand marks a scatter is a solid blob: overplotting hides the
    density that is the interesting part. Hexbin shows it directly.

    Returns
    -------
    str
        A caption fragment stating which form was drawn and over how many points, so
        the reader is never guessing.
    """
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    n = len(x)
    if n == 0:
        empty_axes(ax, "no finite pairs to plot")
        return "no data"

    if n <= max_points:
        ax.scatter(x, y, s=size, c=color, alpha=alpha, linewidths=0, rasterized=n > 2000)
        return f"{n:,} points"

    ax.hexbin(x, y, gridsize=45, cmap=theme.SEQUENTIAL, mincnt=1, linewidths=0)
    return f"{n:,} points, shown as a density hexbin"


def fold_to_other(
    labels: pd.Series,
    max_series: int = theme.MAX_SAFE_SERIES,
    other_label: str = "Other",
) -> tuple[pd.Series, list[str]]:
    """Collapse all but the ``max_series`` most frequent levels into one bucket.

    The palette guarantees pairwise separability only for its leading slots. Rather
    than invent hues past that point -- which produces pairs indistinguishable to a
    colour-blind reader -- the tail folds into a single neutral "Other".

    Returns
    -------
    folded, levels:
        The recoded series and the ordered level names, ``other_label`` last when
        any folding occurred.
    """
    counts = labels.value_counts()
    if len(counts) <= max_series:
        return labels, [str(level) for level in counts.index]

    keep = [str(level) for level in counts.index[:max_series]]
    folded = labels.astype(str).where(labels.astype(str).isin(keep), other_label)
    logger.debug("folded %d rare levels into %r", len(counts) - max_series, other_label)
    return folded, [*keep, other_label]
