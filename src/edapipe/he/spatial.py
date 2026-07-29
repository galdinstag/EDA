"""Where the outlier tiles sit on the slide.

The distinction this section exists to draw is operational, not statistical. A set of
flagged tiles that forms one contiguous patch is a *region* -- a pen stroke, a fold, an
out-of-focus band, a torn edge -- and the right response is to mask that area of the
slide. The same number of flagged tiles sprinkled evenly is a diffuse quality gradient or
per-tile noise, and masking anything would be arbitrary. Two very different conclusions
from an identical tile list, separable only with coordinates.

Moran's I answers it, using the analytic randomisation z-score rather than a permutation
null. That is not only cheaper: it is deterministic by construction, so the byte-identical
report guarantee holds without depending on a permutation seed being threaded correctly.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from edapipe.core.analyzer import BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.result import AnalysisResult

__all__ = ["SpatialAnalyzer", "connected_flagged_regions", "morans_i", "score_grid"]

logger = logging.getLogger(__name__)

_MIN_TILES_FOR_SPATIAL = 30
"""Tiles a slide needs before its spatial layout says anything."""


def morans_i(
    values: np.ndarray, coordinates: np.ndarray, *, n_neighbours: int = 8
) -> tuple[float, float, float]:
    """Return Moran's I of ``values`` over a k-nearest-neighbour graph, with z and p.

    Positive I means neighbouring tiles hold similar values -- spatial clustering.
    Around zero means no spatial pattern. The z-score uses the closed-form randomisation
    variance, so the result is exact rather than sampled and identical on every run.

    Returns ``(nan, nan, nan)`` when there are too few tiles or no variance to explain.
    """
    from scipy import stats as scipy_stats
    from sklearn.neighbors import NearestNeighbors

    values = np.asarray(values, dtype=float)
    n = values.shape[0]
    k = min(n_neighbours, n - 1)
    if n < _MIN_TILES_FOR_SPATIAL or k < 1:
        return np.nan, np.nan, np.nan

    deviation = values - values.mean()
    denominator = float(np.sum(deviation**2))
    if denominator <= 0:
        return np.nan, np.nan, np.nan

    index = NearestNeighbors(n_neighbors=k + 1).fit(coordinates)
    _distances, neighbours = index.kneighbors(coordinates)
    neighbours = neighbours[:, 1:]  # drop self

    # Row-standardised weights: every tile contributes equally regardless of how many
    # neighbours it happens to have, so a tile at the slide edge is not down-weighted.
    weight = 1.0 / k
    numerator = float(np.sum(deviation[:, None] * deviation[neighbours])) * weight
    total_weight = float(n)  # n rows each summing to 1
    moran = (n / total_weight) * (numerator / denominator)

    expected = -1.0 / (n - 1)
    # Randomisation variance for a row-standardised weight matrix.
    s1 = 0.5 * np.sum((weight + weight) ** 2) * n * k
    s2 = np.sum((np.full(n, 1.0) + np.bincount(neighbours.ravel(), minlength=n) * weight) ** 2)
    b2 = n * np.sum(deviation**4) / (denominator**2)
    n_f = float(n)
    variance = (
        n_f * ((n_f**2 - 3 * n_f + 3) * s1 - n_f * s2 + 3 * total_weight**2)
        - b2 * ((n_f**2 - n_f) * s1 - 2 * n_f * s2 + 6 * total_weight**2)
    ) / ((n_f - 1) * (n_f - 2) * (n_f - 3) * total_weight**2) - expected**2
    if not np.isfinite(variance) or variance <= 0:
        return float(moran), np.nan, np.nan

    z = (moran - expected) / np.sqrt(variance)
    p = float(2.0 * scipy_stats.norm.sf(abs(z)))
    return float(moran), float(z), p


def score_grid(
    x: np.ndarray, y: np.ndarray, values: np.ndarray, *, bins: int = 120
) -> np.ndarray | None:
    """Bin tiles onto a lattice, taking the worst score in each cell.

    The maximum rather than the mean: a single bad tile in a cell is what a reader needs
    to see, and averaging it against its neighbours would hide exactly the small isolated
    artifacts this figure is for.
    """
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(values)
    if finite.sum() < 4:
        return None
    x, y, values = x[finite], y[finite], values[finite]

    span_x = np.ptp(x)
    span_y = np.ptp(y)
    if span_x <= 0 or span_y <= 0:
        return None

    # Never bin finer than the tiles themselves. Tiles sit on a lattice, so a grid with
    # more cells than distinct positions leaves empty cells *between* neighbouring
    # tiles -- which breaks the adjacency that the region-connectivity test depends on,
    # and makes one contiguous artifact patch look like a scatter of isolated cells.
    bins = max(2, min(bins, len(np.unique(x)), len(np.unique(y))))

    # Preserve aspect: a slide is not square, and stretching it to a square grid would
    # make a round bubble look like a streak.
    if span_x >= span_y:
        n_x = bins
        n_y = max(2, round(bins * span_y / span_x))
    else:
        n_y = bins
        n_x = max(2, round(bins * span_x / span_y))

    col = np.clip(((x - x.min()) / span_x * (n_x - 1)).round().astype(int), 0, n_x - 1)
    row = np.clip(((y - y.min()) / span_y * (n_y - 1)).round().astype(int), 0, n_y - 1)

    grid = np.full((n_y, n_x), np.nan)
    flat = np.ravel_multi_index((row, col), (n_y, n_x))
    order = np.argsort(values)  # ascending, so the last write per cell is the maximum
    np.put(grid, flat[order], values[order])
    return grid


def connected_flagged_regions(
    x: np.ndarray, y: np.ndarray, flagged: np.ndarray, *, bins: int = 120
) -> tuple[int, int, float]:
    """Count contiguous flagged regions on a slide.

    Returns ``(n_regions, largest_region_cells, share_of_flagged_in_largest)``.
    Four-connectivity, so tiles touching only at a corner are separate regions -- a
    diagonal chain of single tiles is not a pen stroke.
    """
    from scipy import ndimage

    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 4 or not flagged[finite].any():
        return 0, 0, float("nan")

    grid = score_grid(x, y, flagged.astype(float), bins=bins)
    if grid is None:
        return 0, 0, float("nan")

    mask = np.nan_to_num(grid, nan=0.0) > 0.5
    labelled, n_regions = ndimage.label(mask)
    if n_regions == 0:
        return 0, 0, float("nan")
    sizes = np.bincount(labelled.ravel())[1:]
    largest = int(sizes.max())
    return int(n_regions), largest, float(largest / sizes.sum())


class SpatialAnalyzer(BaseAnalyzer):
    """Whether flagged tiles form regions or are scattered."""

    name = "he_spatial"
    title = "Spatial distribution of outliers"
    description = (
        "Where the flagged tiles sit on each slide. Contiguous flagged tiles are a real "
        "artifact region -- a pen mark, a fold, a focus band -- and are best excluded as "
        "an area. Scattered flagged tiles are a diffuse quality gradient or per-tile "
        "noise, where excluding any particular area would be arbitrary."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        cfg = ctx.config.he

        if not cfg.spatial:
            result.add_finding("info", "spatial analysis was disabled (he.spatial is off)")
            return result

        coordinates: pd.DataFrame | None = ctx.get("coordinates")
        if coordinates is None:
            matrix = ctx.get("tile_matrix")
            reason = matrix.coordinate_source if matrix is not None else "no coordinates resolved"
            result.add_finding(
                "info",
                f"the spatial analysis was skipped because {reason}. Tile coordinates let "
                f"a set of flagged tiles be recognised as a region rather than a list -- "
                f"set he.coordinate_columns to name the x and y columns if the metadata "
                f"has them",
            )
            return result

        tile_scores: pd.DataFrame | None = ctx.get("tile_scores")
        if tile_scores is None or "outlier_score" not in tile_scores:
            result.add_finding(
                "warning",
                "no tile outlier score was available, so its spatial distribution could "
                "not be assessed",
            )
            return result

        slides: pd.Series = ctx.get("slides")
        rows, grids, labels = self._per_slide(tile_scores, coordinates, slides, cfg)

        if not rows:
            result.add_finding(
                "info",
                f"no slide has at least {_MIN_TILES_FOR_SPATIAL} tiles with coordinates, "
                f"too few to describe a spatial pattern",
            )
            return result

        table = pd.DataFrame(rows).set_index("slide")
        result.summary = {
            "Slides with coordinates": f"{len(table):,}",
            "Spatially clustered": f"{int((table['p'] < 0.05).sum()):,}",
        }
        result.add_table(
            "spatial_autocorrelation",
            table,
            caption=(
                "Moran's I of the outlier score per slide, with the number of contiguous "
                "flagged regions. Positive I with a large dominant region means a genuine "
                "artifact area to mask; I near zero means scattered tiles."
            ),
            max_rows=40,
        )

        self._emit_findings(result, table)
        result.artifacts["spatial_autocorrelation"] = table
        self._add_figures(result, grids, labels, ctx)
        return result

    def _per_slide(self, tile_scores, coordinates, slides, cfg):
        """Compute Moran's I and region counts per slide, worst slides first."""
        merged = tile_scores.join(coordinates[["x", "y"]], how="left", rsuffix="_coord")
        x_column = "x" if "x" in merged else "x_coord"
        y_column = "y" if "y" in merged else "y_coord"
        merged["_slide"] = slides.reindex(merged.index).to_numpy()

        rows = []
        for slide, block in merged.groupby("_slide", observed=True):
            x = block[x_column].to_numpy(dtype=float)
            y = block[y_column].to_numpy(dtype=float)
            usable = np.isfinite(x) & np.isfinite(y)
            if usable.sum() < _MIN_TILES_FOR_SPATIAL:
                continue
            score = block["outlier_score"].to_numpy(dtype=float)
            flagged = block["flagged"].to_numpy(dtype=bool)
            coords = np.column_stack([x[usable], y[usable]])
            moran, z, p = morans_i(score[usable], coords, n_neighbours=cfg.spatial_neighbours)
            n_regions, largest, share = connected_flagged_regions(
                x[usable], y[usable], flagged[usable], bins=cfg.spatial_grid
            )
            rows.append(
                {
                    "slide": slide,
                    "tiles": int(usable.sum()),
                    "flagged": int(flagged[usable].sum()),
                    "Moran's I": moran,
                    "z": z,
                    "p": p,
                    "flagged regions": n_regions,
                    "largest region (cells)": largest,
                    "in largest region (%)": 100.0 * share if np.isfinite(share) else np.nan,
                }
            )

        rows.sort(key=lambda r: (-r["flagged"], str(r["slide"])))
        chosen = rows[: cfg.spatial_max_slides]
        grids, labels = [], []
        for row in chosen:
            block = merged[merged["_slide"] == row["slide"]]
            grids.append(
                score_grid(
                    block[x_column].to_numpy(dtype=float),
                    block[y_column].to_numpy(dtype=float),
                    block["outlier_score"].to_numpy(dtype=float),
                    bins=cfg.spatial_grid,
                )
            )
            labels.append(str(row["slide"]))
        return rows, grids, labels

    def _emit_findings(self, result, table) -> None:
        clustered = table[(table["p"] < 0.05) & (table["Moran's I"] > 0)]
        if len(clustered):
            worst = clustered.sort_values("Moran's I", ascending=False).iloc[0]
            in_largest = worst["in largest region (%)"]
            moran_value = worst["Moran's I"]
            detail = (
                f", and {in_largest:.0f}% of its flagged tiles fall in a single contiguous "
                f"region of {int(worst['largest region (cells)'])} cells"
                if np.isfinite(in_largest)
                else ""
            )
            result.add_finding(
                "serious" if np.isfinite(in_largest) and in_largest >= 50 else "warning",
                f"outlier scores on slide {worst.name} are spatially clustered "
                f"(Moran's I = {moran_value:.2f}, p = {worst['p']:.2g}){detail}. "
                f"That is the signature of a real artifact area -- a pen mark, a fold, a "
                f"focus band, or a torn edge -- and it should be masked as a region rather "
                f"than tile by tile",
                column=str(worst.name),
            )

        scattered = table[(table["p"] >= 0.05) & (table["flagged"] > 0)]
        if len(scattered):
            result.add_finding(
                "info",
                f"on {len(scattered)} slide(s) the flagged tiles are spatially scattered "
                f"rather than contiguous, which is more consistent with a diffuse quality "
                f"gradient or borderline individual tiles than a localised artifact",
            )

    def _add_figures(self, result, grids, labels, ctx) -> None:
        if not ctx.config.plotting.enabled:
            return
        from edapipe.plotting import he_plots

        result.add_figure(
            "spatial_score",
            he_plots.plot_spatial_score(grids, labels, ctx.config.plotting),
            caption=(
                "Worst outlier score per position, for the slides with the most flagged "
                "tiles. A bright patch is a region to exclude; bright speckle is "
                "individual borderline tiles."
            ),
        )
