"""Figure creation and encoding.

Two responsibilities, both of which exist to avoid a specific failure mode.

**Never import pyplot.** Figures are built as bare
:class:`matplotlib.figure.Figure` objects with an Agg canvas attached explicitly.
pyplot keeps a global registry of figures, needs a backend chosen at import time,
and leaks memory unless every figure is closed. Constructing figures directly
sidesteps all three, and makes the library safe to use from a thread or a worker
process. A ruff ``banned-api`` rule and a test over the source tree enforce it.

**Budget the bytes.** A self-contained HTML report embeds every figure as base64,
which inflates by a third. Sixty figures at print resolution is a 200 MB file that
no browser opens happily. :func:`encode_figure` steps the DPI down until each figure
fits :attr:`~edapipe.config.PlottingConfig.max_figure_kb`, and
:class:`FigureBudget` stops embedding once the report total is reached -- loudly,
via a finding, never silently.
"""

from __future__ import annotations

import base64
import io
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from edapipe.plotting import theme

if TYPE_CHECKING:  # pragma: no cover - typing only
    from edapipe.config import PlottingConfig

__all__ = [
    "FigureBudget",
    "downsample_points",
    "encode_figure",
    "new_figure",
    "rc_context",
]

logger = logging.getLogger(__name__)

_CMAPS_REGISTERED = False


def _register_colormaps() -> None:
    """Register the package colormaps under stable names, once."""
    global _CMAPS_REGISTERED
    if _CMAPS_REGISTERED:
        return
    for cmap in (theme.SEQUENTIAL, theme.DIVERGING):
        if cmap.name not in mpl.colormaps:
            mpl.colormaps.register(cmap)
    _CMAPS_REGISTERED = True


@contextmanager
def rc_context() -> Iterator[None]:
    """Apply the package rcParams for the enclosed block only.

    Scoped rather than global so importing :mod:`edapipe` never changes how a
    caller's own plots look.
    """
    _register_colormaps()
    with mpl.rc_context(theme.RC_PARAMS):
        yield


def new_figure(
    width: float = 8.0,
    height: float = 4.5,
    *,
    nrows: int = 1,
    ncols: int = 1,
    title: str | None = None,
    **subplot_kwargs: object,
) -> tuple[Figure, object]:
    """Create a themed figure and its axes without touching pyplot.

    Parameters
    ----------
    width, height:
        Figure size in inches.
    nrows, ncols:
        Subplot grid shape. With ``1 x 1`` the second return value is a single
        ``Axes``; otherwise it is the usual NumPy array of axes. Passing
        ``squeeze=False`` always yields an array, including for ``1 x 1``.
    title:
        Applied as an axes title when the grid collapsed to a single ``Axes``, and
        as a figure suptitle whenever an array of axes came back.
    **subplot_kwargs:
        Forwarded to :meth:`matplotlib.figure.Figure.subplots`.

    Returns
    -------
    fig, axes:
        The figure, with an Agg canvas already attached, and its axes.
    """
    _register_colormaps()
    with mpl.rc_context(theme.RC_PARAMS):
        fig = Figure(figsize=(width, height), layout="constrained")
        FigureCanvasAgg(fig)  # attach a canvas so the figure can render standalone
        axes = fig.subplots(nrows, ncols, **subplot_kwargs)  # type: ignore[arg-type]
        if title:
            # Ask the object what it is rather than inferring from the grid shape:
            # ``squeeze=False`` makes even a 1x1 grid return an array, so a
            # shape-based test would call ``set_title`` on an ndarray.
            if isinstance(axes, Axes):
                axes.set_title(title)
            else:
                fig.suptitle(title, ha="left", x=0.01)
    return fig, axes


def encode_figure(
    fig: Figure,
    cfg: PlottingConfig | None = None,
) -> tuple[str, int]:
    """Render ``fig`` to a base64 PNG, stepping DPI down until it fits the budget.

    PNG metadata is suppressed so that the same figure encodes to identical bytes
    across runs -- matplotlib otherwise stamps a creation date and software string,
    which would make byte-comparison tests fail spuriously.

    Parameters
    ----------
    fig:
        The figure to encode.
    cfg:
        Plotting config supplying ``dpi_ladder`` and ``max_figure_kb``.

    Returns
    -------
    encoded, n_bytes:
        Base64 ASCII payload (no data-URI prefix) and the size of the raw PNG. If no
        rung of the ladder fits, the lowest is used and a warning is logged; a
        slightly oversized figure is better than a missing one.
    """
    from edapipe.config import PlottingConfig

    cfg = cfg or PlottingConfig()
    limit = cfg.max_figure_kb * 1024
    payload = b""

    for dpi in cfg.dpi_ladder:
        buffer = io.BytesIO()
        # metadata={"Software": None} strips the date+software chunk -> deterministic.
        fig.savefig(buffer, format="png", dpi=dpi, metadata={"Software": None})
        payload = buffer.getvalue()
        if len(payload) <= limit:
            break
    else:
        logger.warning(
            "figure still %.0f KB at the lowest DPI (%d); budget is %d KB",
            len(payload) / 1024,
            cfg.dpi_ladder[-1],
            cfg.max_figure_kb,
        )

    return base64.b64encode(payload).decode("ascii"), len(payload)


@dataclass
class FigureBudget:
    """Tracks the total embedded-image size of one report.

    Once the budget is spent, further figures are dropped rather than embedded, and
    :attr:`dropped` records how many. The renderer turns a non-zero count into a
    warning finding -- a truncated report that says so is honest; one that silently
    omits figures is not.
    """

    max_total_bytes: int
    used_bytes: int = 0
    dropped: int = 0
    encoded: int = 0
    _dropped_names: list[str] = field(default_factory=list, repr=False)

    @classmethod
    def from_config(cls, cfg: PlottingConfig) -> FigureBudget:
        """Build a budget from the plotting config."""
        return cls(max_total_bytes=cfg.max_total_mb * 1024 * 1024)

    @property
    def remaining_bytes(self) -> int:
        """Bytes still available."""
        return max(0, self.max_total_bytes - self.used_bytes)

    @property
    def used_mb(self) -> float:
        """Megabytes consumed so far."""
        return self.used_bytes / 2**20

    def try_encode(
        self, fig: Figure, cfg: PlottingConfig, name: str = ""
    ) -> str | None:
        """Encode ``fig`` if it fits the remaining budget, else return ``None``."""
        if self.remaining_bytes <= 0:
            self.dropped += 1
            self._dropped_names.append(name)
            return None
        encoded, n_bytes = encode_figure(fig, cfg)
        if n_bytes > self.remaining_bytes:
            self.dropped += 1
            self._dropped_names.append(name)
            logger.warning("figure %r dropped: report image budget exhausted", name)
            return None
        self.used_bytes += n_bytes
        self.encoded += 1
        return encoded

    def summary(self) -> str:
        """Return a one-line description for the report appendix."""
        text = f"{self.encoded} figures, {self.used_mb:.1f} MB embedded"
        if self.dropped:
            text += f"; {self.dropped} dropped after exhausting the {self.max_total_bytes / 2**20:.0f} MB budget"
        return text


def downsample_points(
    *arrays: np.ndarray,
    max_points: int,
    random_state: int = 0,
) -> tuple[tuple[np.ndarray, ...], int]:
    """Randomly subsample parallel arrays down to ``max_points``.

    Scatter plots of a hundred thousand points are slower to render, larger to
    encode, and no more informative than a representative few thousand -- the marks
    saturate long before that. Callers state the subsampling in the figure caption,
    so the reader knows what they are looking at.

    Parameters
    ----------
    *arrays:
        Equal-length arrays subsampled with a shared index, preserving alignment.
    max_points:
        Cap. Non-positive disables subsampling.
    random_state:
        Seed, so a report is reproducible.

    Returns
    -------
    subsampled, n_original:
        The arrays (unchanged when already small enough) and the original length.
    """
    if not arrays:
        return (), 0
    n = len(arrays[0])
    if max_points <= 0 or n <= max_points:
        return arrays, n
    rng = np.random.default_rng(random_state)
    index = np.sort(rng.choice(n, size=max_points, replace=False))
    return tuple(a[index] for a in arrays), n
