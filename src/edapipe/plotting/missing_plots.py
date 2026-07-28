"""Figures for the missing-value analysis."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from edapipe.plotting import theme
from edapipe.plotting.capture import new_figure
from edapipe.plotting.primitives import add_colorbar, annotated_heatmap

if TYPE_CHECKING:  # pragma: no cover - typing only
    from edapipe.config import PlottingConfig

__all__ = ["plot_cooccurrence_heatmap", "plot_missingness_matrix"]

logger = logging.getLogger(__name__)

_PRESENCE_CMAP = ListedColormap([theme.GRID, theme.CATEGORICAL[0]])
"""Two flat colours: present recedes into the grid tone, missing takes the series hue."""


def _cfg(cfg: PlottingConfig | None) -> PlottingConfig:
    from edapipe.config import PlottingConfig

    return cfg or PlottingConfig()


def plot_missingness_matrix(
    mask_frame: pd.DataFrame,
    cfg: PlottingConfig | None = None,
    *,
    max_rows: int = 2000,
    max_columns: int = 200,
    random_state: int = 0,
) -> tuple[Figure | None, int]:
    """Draw the missing-value map: observations down, variables across.

    This is the one figure that shows *pattern* rather than *rate*. Vertical stripes
    mean a broken column; horizontal stripes mean broken records; a rectangular block
    means a group of variables that failed together for a group of observations --
    three situations that call for three different fixes and that per-column
    percentages cannot distinguish.

    Rows are subsampled above ``max_rows`` because the image is downsampled to screen
    resolution anyway; sampling explicitly (and saying so) beats letting the browser
    do it by point-sampling, which makes sparse marks vanish.

    Returns
    -------
    fig, n_rows_shown:
        The figure (``None`` if nothing is missing) and how many rows it depicts, so
        the caller can state the subsampling in the caption.
    """
    cfg = _cfg(cfg)
    incomplete = [c for c in mask_frame.columns if mask_frame[c].any()]
    if not incomplete:
        return None, 0

    if len(incomplete) > max_columns:
        ranked = mask_frame[incomplete].sum().sort_values(ascending=False)
        incomplete = list(ranked.index[:max_columns])

    subset = mask_frame[incomplete]
    n_shown = len(subset)
    if n_shown > max_rows:
        rng = np.random.default_rng(random_state)
        index = np.sort(rng.choice(n_shown, size=max_rows, replace=False))
        subset = subset.iloc[index]
        n_shown = max_rows

    height = min(7.5, max(2.8, 0.3 * len(incomplete)))
    fig, ax = new_figure(cfg.figure_width, height, title="Missing-value map")
    ax.imshow(
        subset.to_numpy().T.astype(np.int8),
        cmap=_PRESENCE_CMAP,
        aspect="auto",
        interpolation="nearest",
        vmin=0,
        vmax=1,
    )
    ax.set_yticks(np.arange(len(incomplete)))
    ax.set_yticklabels([str(c)[:28] for c in incomplete], fontsize=7)
    ax.set_xlabel("observations")
    ax.set_xticks([])
    ax.grid(visible=False)

    # A two-colour legend rather than a colorbar: the scale is categorical, not
    # continuous, and a gradient bar would imply values in between.
    ax.legend(
        handles=[
            Patch(facecolor=theme.CATEGORICAL[0], label="missing"),
            Patch(facecolor=theme.GRID, label="present"),
        ],
        loc="upper right",
        bbox_to_anchor=(1.0, 1.14),
        ncols=2,
        fontsize=8,
    )
    return fig, n_shown


def plot_cooccurrence_heatmap(
    matrix: pd.DataFrame,
    cfg: PlottingConfig | None = None,
    max_features: int = 40,
) -> Figure | None:
    """Heatmap of the missingness co-occurrence (phi) matrix.

    Uses the diverging map symmetric about zero: phi is signed, and a negative value
    (one column missing exactly when another is present) is as meaningful as a
    positive one and must not be shown as merely "weak".
    """
    cfg = _cfg(cfg)
    if len(matrix) < 2:
        return None

    if len(matrix) > max_features:
        # Rank by how much each column co-varies with the others; a column whose
        # missingness is independent of everything contributes nothing to the picture.
        strength = matrix.abs().sum(axis=1).sort_values(ascending=False)
        keep = list(strength.index[:max_features])
        matrix = matrix.loc[keep, keep]

    size = min(9.0, max(4.0, 0.28 * len(matrix) + 2.0))
    fig, ax = new_figure(size, size, title="Missingness co-occurrence")
    image = annotated_heatmap(
        ax,
        np.nan_to_num(matrix.to_numpy(), nan=0.0),
        row_labels=[str(c) for c in matrix.index],
        col_labels=[str(c) for c in matrix.columns],
        cmap=theme.DIVERGING,
        vmin=-1.0,
        vmax=1.0,
        annotate=len(matrix) <= 12,
        max_labels=max_features,
    )
    add_colorbar(fig, image, ax, "phi")
    return fig
