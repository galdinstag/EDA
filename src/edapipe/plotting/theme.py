"""Shared visual language for every figure in the report.

One theme module means the fifty-odd figures in a report read as one system rather
than fifty independent charts. Everything here is a *parameter*: swap the hex values
for a brand palette and nothing else changes.

Colour is assigned by the job it does, never by taste:

``CATEGORICAL``
    Identity. Assigned in fixed slot order and never cycled -- if a filter drops a
    series, the survivors keep their colours. Past :data:`MAX_SAFE_SERIES` slots the
    remainder folds into "Other" rather than inventing hues.
``SEQUENTIAL``
    Magnitude, one hue light-to-dark. Missingness, expression, ``-log10(q)``.
``DIVERGING``
    Polarity around a meaningful zero, two hues with a neutral grey midpoint. Used
    for correlation and for nothing else -- a diverging map on unsigned data invents
    a midpoint that does not exist.
``STATUS``
    Reserved for finding severity. Never used as a series colour, and always paired
    with a text label so the colour is not carrying the meaning alone.

Figures are static PNGs, so the report ships light mode only. A dark variant would
need its own steps validated against a dark surface; auto-inverting a light palette
is what produces muddy, low-contrast dark charts.
"""

from __future__ import annotations

from typing import Any

from matplotlib.colors import LinearSegmentedColormap

__all__ = [
    "AXIS",
    "CATEGORICAL",
    "DIVERGING",
    "GRID",
    "INK",
    "INK_SECONDARY",
    "MAX_SAFE_SERIES",
    "MUTED",
    "RC_PARAMS",
    "SEQUENTIAL",
    "SEQUENTIAL_COLORS",
    "STATUS",
    "SURFACE",
    "series_colors",
    "status_color",
]

# --- Categorical identity ----------------------------------------------------
CATEGORICAL: tuple[str, ...] = (
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 green
    "#4a3aa7",  # 7 violet
    "#e34948",  # 8 red
)
"""Fixed hue order. The ordering is the colour-blind-safety mechanism, not decoration."""

MAX_SAFE_SERIES = 3
"""Series drawn before folding into "Other".

Scatter and other all-pairs-visible forms require every pair of colours to be
separable, not just adjacent ones. The first three slots clear that bar; the fourth
puts yellow beside orange, which does not.
"""

# --- Magnitude ---------------------------------------------------------------
SEQUENTIAL_COLORS: tuple[str, ...] = (
    "#cde2fb",
    "#9ec5f4",
    "#6da7ec",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
    "#184f95",
    "#0d366b",
)
"""Single-hue blue ramp, light to dark. Lightest step means "near zero"."""

SEQUENTIAL = LinearSegmentedColormap.from_list("edapipe_seq", SEQUENTIAL_COLORS)
"""Continuous magnitude colormap."""

# --- Polarity ----------------------------------------------------------------
DIVERGING = LinearSegmentedColormap.from_list(
    "edapipe_div",
    ["#0d366b", "#256abf", "#6da7ec", "#cde2fb", "#f0efec", "#f8cfcf", "#e88b8a", "#d03b3b", "#7d1f1f"],
)
"""Diverging map for signed quantities: **blue negative, red positive**, through a
neutral grey midpoint.

Correlation only, and always with ``vmin=-1, vmax=1`` so the midpoint lands on zero.
Applied to an unsigned quantity it would invent a polarity the data does not have --
use :data:`SEQUENTIAL` there instead.
"""

# --- Reserved status ---------------------------------------------------------
STATUS: dict[str, str] = {
    "good": "#0ca30c",
    "info": "#2a78d6",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}
"""Severity colours. Deliberately distinct from the categorical slots."""

# --- Chrome and ink ----------------------------------------------------------
SURFACE = "#fcfcfb"
"""Chart background."""
INK = "#0b0b0b"
"""Primary text."""
INK_SECONDARY = "#52514e"
"""Secondary text: captions, annotations."""
MUTED = "#898781"
"""Axis labels and tick text."""
GRID = "#e1e0d9"
"""Hairline gridlines -- present enough to read a value against, recessive enough to ignore."""
AXIS = "#c3c2b7"
"""Baseline and spines."""

FONT_STACK: tuple[str, ...] = ("DejaVu Sans", "system-ui", "Segoe UI", "Helvetica", "sans-serif")
"""Matplotlib ships DejaVu Sans everywhere, so it leads; the rest are for other backends."""

RC_PARAMS: dict[str, Any] = {
    # Surface
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "figure.edgecolor": SURFACE,
    # Text
    "font.family": "sans-serif",
    "font.sans-serif": list(FONT_STACK),
    "font.size": 9,
    "axes.titlesize": 11,
    # DejaVu Sans, matplotlib's bundled default, ships only normal and bold; asking
    # for "medium" logs a findfont warning on every figure and falls back anyway.
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 10,
    "axes.labelsize": 9,
    "axes.labelcolor": INK_SECONDARY,
    "text.color": INK,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.fontsize": 8,
    "figure.titlesize": 12,
    # Recessive chrome: grid you can read against, spines you can ignore
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.alpha": 1.0,
    "axes.axisbelow": True,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    # Thin marks
    "lines.linewidth": 2.0,
    "lines.markersize": 5,
    "patch.linewidth": 0.0,
    "hatch.linewidth": 0.8,
    # Legend: a plain floating key, no competing box
    "legend.frameon": False,
    "legend.handlelength": 1.2,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.2,
    # Output
    "figure.dpi": 100,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
    "image.cmap": "edapipe_seq",
}
"""rcParams applied per-figure by :func:`edapipe.plotting.capture.new_figure`.

Applied per-figure rather than globally: the package must not mutate a caller's
matplotlib state just because they imported it.
"""


def series_colors(n: int) -> list[str]:
    """Return ``n`` categorical colours in fixed slot order.

    Beyond the palette length the sequence repeats, but callers are expected to fold
    the tail into an "Other" series before that happens -- see
    :data:`MAX_SAFE_SERIES`.
    """
    if n <= len(CATEGORICAL):
        return list(CATEGORICAL[:n])
    repeats = -(-n // len(CATEGORICAL))
    return (list(CATEGORICAL) * repeats)[:n]


def status_color(severity: str) -> str:
    """Return the reserved colour for a finding severity."""
    return STATUS.get(severity, STATUS["info"])
