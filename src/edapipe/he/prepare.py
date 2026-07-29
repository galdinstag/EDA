"""Shared representation for every later H&E step.

One job: turn the tile matrix into the principal-component scores that all the
downstream analyses consume, and record what that involved.

The reduction is not an optimisation, it is what makes the analysis work. Every
multivariate outlier method degrades in high dimensions and each in a different way:
Mahalanobis needs more tiles than dimensions before its covariance means anything,
neighbour distances lose contrast as dimensions accumulate, and an isolation forest
splitting one axis at a time is close to useless at several hundred. Reducing first
fixes all three at once, and shrinks the working matrix by an order of magnitude.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from edapipe.core.analyzer import BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.result import AnalysisResult
from edapipe.he.tiles import TileMatrix
from edapipe.utils.memory import matrix_bytes, require_bytes
from edapipe.utils.parallel import single_task_blas

__all__ = ["HEPreparation", "mean_impute", "tile_pca"]

logger = logging.getLogger(__name__)

_TSNE_LIMIT = 12_000
"""Tiles past which t-SNE is declined rather than attempted.

Barnes-Hut t-SNE is superlinear and single-threaded; well before a hundred thousand
points it stops being slow and starts being indistinguishable from a hang. UMAP has no
such limit, so this only bites when the umap extra is absent.
"""


def _umap_available() -> bool:
    """Whether ``umap-learn`` can be imported, without paying for the import."""
    from importlib.util import find_spec

    return find_spec("umap") is not None


def mean_impute(values: np.ndarray) -> tuple[np.ndarray, int]:
    """Replace non-finite entries with their column mean.

    Returns the filled array and the number of entries replaced.

    Imputing here rather than leaving it to PCA is deliberate.
    :func:`~edapipe.mrna.qc_samples.compute_pca` substitutes **zero** for missing
    values, which is sound for centred expression data where zero is roughly the mean,
    and wrong for an embedding where zero is a real position in feature space that a
    tile would be moved to. After this function that substitution is a no-op.
    """
    finite = np.isfinite(values)
    n_missing = int(finite.size - finite.sum())
    if n_missing == 0:
        return values, 0

    filled = np.array(values, dtype=np.float64, copy=True)
    with np.errstate(invalid="ignore"):
        centre = np.nanmean(np.where(finite, filled, np.nan), axis=0)
    centre = np.where(np.isfinite(centre), centre, 0.0)
    filled = np.where(finite, filled, centre)
    return filled, n_missing


def tile_pca(
    values: np.ndarray, n_components: int, random_state: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return principal-component scores and their explained-variance ratios."""
    from edapipe.mrna.qc_samples import compute_pca

    with single_task_blas():
        scores, ratio, _ = compute_pca(values, n_components=n_components, random_state=random_state)
    return scores, ratio


def effective_dimensionality(variance: np.ndarray) -> float:
    """Return the participation ratio of an eigenvalue spectrum.

    ``(sum l)^2 / sum l^2`` -- the number of components that would produce the observed
    spread if they all contributed equally. A 768-dimensional embedding with an
    effective dimensionality of 12 is a 12-dimensional object in a wide container, and
    that is worth knowing before reading any distance-based result computed on it.
    """
    finite = variance[np.isfinite(variance) & (variance > 0)]
    if finite.size == 0:
        return float("nan")
    return float(finite.sum() ** 2 / np.square(finite).sum())


class HEPreparation(BaseAnalyzer):
    """How the tile matrix was read, and the representation everything else uses."""

    name = "he_preparation"
    title = "Tile matrix and shared representation"
    description = (
        "How the input was interpreted, and the principal-component space the outlier "
        "detection runs in. Orientation, slide identity, tile coordinates and the "
        "feature transform all change what every later number means, so they are "
        "recorded here rather than left implicit."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        matrix: TileMatrix = ctx.require("tile_matrix")
        cfg = ctx.config.he

        for note in matrix.notes:
            result.note(note)

        names, raw = dataset.numeric_matrix()
        if len(names) < 2:
            result.add_finding(
                "critical",
                f"only {len(names)} usable embedding dimension(s); there is nothing "
                f"multivariate to analyse",
            )
            return result

        n_dropped = matrix.n_features - len(names)
        if n_dropped:
            result.note(
                f"{n_dropped} of {matrix.n_features} embedding dimension(s) are constant "
                f"and were excluded from every analysis"
            )

        ctx.progress(f"profiling {len(names)} embedding dimensions")
        require_bytes(
            2 * matrix_bytes(raw.shape[0], raw.shape[1], np.float64),
            ctx.memory_budget,
            f"lower he.n_components or subsample below {raw.shape[0]:,} tiles",
        )

        filled, n_missing = mean_impute(raw)
        if n_missing:
            result.note(
                f"{n_missing:,} missing feature value(s) were replaced with their "
                f"dimension mean before reduction"
            )

        n_components = max(1, min(cfg.n_components, len(names), matrix.n_tiles - 1))
        if n_components < cfg.n_components:
            result.note(
                f"{n_components} principal components were retained rather than the "
                f"requested {cfg.n_components}: the matrix cannot support more"
            )
        scores, variance = tile_pca(filled, n_components, ctx.random_state)

        cumulative = float(np.nansum(variance))
        effective = effective_dimensionality(variance)
        # Components needed for 90% of variance -- a blunter, more readable summary of
        # the same spectrum than the participation ratio.
        running = np.cumsum(variance)
        for_ninety = int(np.searchsorted(running, 0.9 * max(cumulative, 1e-12)) + 1)

        result.summary = {
            "Tiles": f"{matrix.n_tiles:,}",
            "Dimensions": f"{len(names):,} of {matrix.n_features:,}",
            "Slides": f"{matrix.n_slides:,}" if matrix.has_slides else "not resolved",
            "Coordinates": "yes" if matrix.has_coordinates else "no",
            "Components": f"{n_components:,}",
            "Variance retained": f"{100.0 * cumulative:.1f}%",
            "Effective dimensions": f"{effective:.1f}",
        }

        result.add_table(
            "pca_variance",
            pd.DataFrame(
                {
                    "variance explained (%)": 100.0 * variance,
                    "cumulative (%)": 100.0 * running,
                },
                index=pd.Index([f"PC{i + 1}" for i in range(len(variance))], name="component"),
            ),
            caption=(
                "Variance captured by each retained component. The outlier detection "
                "operates in this space, so a low cumulative share means the detectors "
                "are working from an incomplete picture of the embedding."
            ),
            max_rows=25,
        )

        if matrix.has_slides:
            sizes = matrix.slide_sizes()
            slide_table = pd.DataFrame(
                {
                    "tiles": sizes,
                    "mean tile norm": matrix.tile_norms.groupby(
                        matrix.slide_labels(), observed=True
                    ).mean(),
                },
            ).sort_values("tiles", ascending=False)
            slide_table.index.name = "slide"
            result.add_table(
                "slide_sizes",
                slide_table,
                caption="Tiles contributed by each slide, with mean embedding magnitude.",
                max_rows=40,
            )
            undersized = sizes[sizes < cfg.min_tiles_per_slide]
            if len(undersized):
                result.note(
                    f"{len(undersized)} slide(s) contribute fewer than "
                    f"{cfg.min_tiles_per_slide} tiles and carry little weight in "
                    f"slide-level statistics"
                )

        self._emit_findings(result, matrix, cumulative, effective, len(names), for_ninety)

        embedding, embedding_method = self._embed(scores, matrix.tile_ids, cfg, ctx, result)

        result.artifacts["pca_scores"] = scores
        result.artifacts["pca_variance_ratio"] = variance
        result.artifacts["feature_names"] = names
        result.artifacts["imputed"] = filled
        result.artifacts["tile_norms"] = matrix.tile_norms
        result.artifacts["slides"] = matrix.slide_labels()
        result.artifacts["coordinates"] = matrix.coordinates
        result.artifacts["embedding"] = embedding
        result.artifacts["embedding_method"] = embedding_method
        for key in (
            "pca_scores",
            "pca_variance_ratio",
            "slides",
            "coordinates",
            "tile_norms",
            "embedding",
            "embedding_method",
        ):
            ctx.publish(key, result.artifacts[key])

        self._add_figures(result, variance, ctx)
        return result

    def _embed(
        self,
        scores: np.ndarray,
        tile_ids: pd.Index,
        cfg,
        ctx: RunContext,
        result: AnalysisResult,
    ) -> tuple[pd.DataFrame | None, str]:
        """Build a 2-D layout of the tiles, on a subsample when the cohort is large.

        Computed here, once, and published: the outlier and cluster sections both colour
        the same layout, and recomputing it per section would double the cost of the most
        expensive figure in the report.

        Subsampled rather than capped-and-refused, because the layout is a visual aid --
        a hundred thousand overplotted points would be less readable than ten thousand
        anyway. The sample is seeded, and its size is stated in the report.
        """
        from edapipe.mrna.qc_samples import compute_embedding

        if cfg.embedding == "none":
            return None, "disabled"

        # Barnes-Hut t-SNE at tens of thousands of points runs for tens of minutes, so
        # left alone the *fallback* -- a normal outcome when the umap extra is absent --
        # becomes an apparent hang inside a step whose progress line says nothing. Refuse
        # it upfront and name the fix instead.
        if cfg.embedding != "umap" and len(tile_ids) > _TSNE_LIMIT and not _umap_available():
            result.note(
                f"no 2-D layout was produced: t-SNE is the only embedding available "
                f"(umap-learn is not installed) and {len(tile_ids):,} tiles is far past "
                f"the {_TSNE_LIMIT:,} where it stops finishing in reasonable time. Install "
                f"the umap extra with 'uv sync --extra umap', or lower "
                f"he.embedding_max_tiles"
            )
            return None, "t-SNE declined at this scale"

        index = tile_ids
        block = scores
        if len(index) > cfg.embedding_max_tiles:
            rng = np.random.default_rng(ctx.random_state)
            chosen = np.sort(rng.choice(len(index), size=cfg.embedding_max_tiles, replace=False))
            block, index = scores[chosen], tile_ids[chosen]
            result.note(
                f"the 2-D layout was built from a random sample of "
                f"{cfg.embedding_max_tiles:,} of {len(tile_ids):,} tiles "
                f"(raise he.embedding_max_tiles to widen it); every tile is still scored"
            )

        ctx.progress(f"embedding {len(index):,} tiles in 2-D")
        coordinates, method = compute_embedding(
            block, method=cfg.embedding, random_state=ctx.random_state
        )
        if coordinates is None:
            result.note(f"no 2-D layout was produced: {method}")
            return None, method

        if cfg.embedding == "auto" and method != "UMAP":
            # A reader must never have to guess which algorithm produced a layout, and
            # the two do not mean the same thing.
            result.note(
                f"the 2-D layout used {method} rather than UMAP; install the umap extra "
                f"(uv sync --extra umap) for a layout that scales better"
            )
        else:
            result.note(f"the 2-D layout was produced by {method}")
        return pd.DataFrame(coordinates[:, :2], index=index, columns=["e1", "e2"]), method

    def _emit_findings(
        self,
        result: AnalysisResult,
        matrix: TileMatrix,
        cumulative: float,
        effective: float,
        n_dimensions: int,
        for_ninety: int,
    ) -> None:
        """Report how the input was read and whether the reduction is trustworthy."""
        result.add_finding(
            "info",
            f"slide identity: {matrix.slide_source}. Tile coordinates: "
            f"{matrix.coordinate_source}.",
        )

        if cumulative < 0.5:
            result.add_finding(
                "warning",
                f"the retained components capture only {100.0 * cumulative:.0f}% of the "
                f"embedding's variance, so the outlier scores describe a partial view of "
                f"it; raise he.n_components",
            )
        else:
            result.add_finding(
                "info",
                f"{for_ninety} component(s) carry 90% of the variance and the effective "
                f"dimensionality is {effective:.1f}, against {n_dimensions:,} nominal "
                f"dimensions",
            )

        if np.isfinite(effective) and effective < 3:
            result.add_finding(
                "warning",
                f"the embedding has an effective dimensionality of only {effective:.1f}: "
                f"almost all variation lies along one or two directions, which makes any "
                f"distance-based result fragile",
            )

    def _add_figures(self, result: AnalysisResult, variance: np.ndarray, ctx: RunContext) -> None:
        if not ctx.config.plotting.enabled:
            return
        from edapipe.plotting import mrna_plots

        cfg = ctx.config.plotting
        result.add_figure(
            "pca_scree",
            mrna_plots.plot_scree(variance, cfg),
            caption="Variance explained per component, with the cumulative share.",
        )
