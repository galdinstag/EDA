"""Sample-level quality control.

Where :mod:`~edapipe.mrna.qc_expression` asks whether each sample was *sequenced*
well, this asks whether each sample *belongs*: does it resemble the rest of the
cohort, and does the cohort's overall structure look like biology or like a
processing artefact?

Three views, deliberately overlapping, because each catches what the others miss:

**Sample-sample correlation.** A sample whose median correlation to every other
sample is far below the rest is an outlier no matter what caused it. Spearman by
default -- it is invariant to the residual scale differences normalisation leaves
behind, and to the heavy right tail of expression data.

**PCA.** The dominant axes of variation. Colouring by metadata is the fastest way to
see whether the largest source of variance in the experiment is the biology you care
about or the batch you did not control.

**A non-linear embedding.** UMAP if installed, t-SNE otherwise, with the substitution
stated in the figure title. Useful for spotting clusters PCA's linearity hides --
and interpreted with care, since neither preserves global distances.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from edapipe.core.analyzer import BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.result import AnalysisResult
from edapipe.mrna.expression import ExpressionMatrix
from edapipe.plotting import mrna_plots
from edapipe.stats.outlier_rules import modified_zscore_outliers

__all__ = ["SampleQCAnalyzer", "compute_embedding", "compute_pca"]

logger = logging.getLogger(__name__)


def compute_pca(
    values: np.ndarray, n_components: int = 10, random_state: int = 0
) -> tuple[np.ndarray, np.ndarray, object]:
    """Return PC scores, explained-variance ratios, and the fitted estimator.

    Uses randomized SVD, which is what makes this affordable on a wide matrix: exact
    SVD is ``O(n * p * min(n, p))``, while the randomized variant costs roughly
    ``O(n * p * k)`` for the ``k`` components actually wanted.

    Features are centred but **not** scaled to unit variance. Scaling would give a
    barely-expressed noisy gene the same influence as a strongly regulated one, which
    for expression data throws away exactly the signal PCA is meant to find.
    """
    from sklearn.decomposition import PCA

    n_components = max(1, min(n_components, min(values.shape) - 1))
    estimator = PCA(n_components=n_components, svd_solver="randomized", random_state=random_state)

    filled = np.where(np.isfinite(values), values, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scores = estimator.fit_transform(filled)
    return scores, estimator.explained_variance_ratio_, estimator


def compute_embedding(
    scores: np.ndarray, method: str = "auto", random_state: int = 0
) -> tuple[np.ndarray | None, str]:
    """Return a 2-D embedding of the PC scores, and the method actually used.

    Embeds the PC scores rather than the raw matrix: it is the standard practice, it
    denoises, and it makes the computation tractable. UMAP is preferred when
    installed but is an optional dependency, so the t-SNE fallback is a normal
    outcome and never an error. The returned label goes into the figure title -- a
    reader must never have to guess which algorithm produced a layout.

    Returns
    -------
    embedding, label
        ``(None, reason)`` when no embedding could be produced, e.g. too few samples.
    """
    n_samples = scores.shape[0]
    if method == "none":
        return None, "disabled"
    if n_samples < 10:
        return None, f"only {n_samples} samples, too few for a meaningful embedding"

    if method in {"auto", "umap"}:
        try:
            import umap

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                reducer = umap.UMAP(
                    n_neighbors=min(15, n_samples - 1),
                    min_dist=0.1,
                    random_state=random_state,
                )
                return reducer.fit_transform(scores), "UMAP"
        except ImportError:
            if method == "umap":
                logger.warning("umap-learn is not installed; falling back to t-SNE")
        except (ValueError, RuntimeError) as error:
            logger.warning("UMAP failed (%s); falling back to t-SNE", error)

    from sklearn.manifold import TSNE

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Perplexity must stay below the sample count; the sklearn default of 30
            # raises on small cohorts.
            perplexity = max(5.0, min(30.0, (n_samples - 1) / 3.0))
            reducer = TSNE(
                n_components=2, perplexity=perplexity, random_state=random_state, init="pca"
            )
            return reducer.fit_transform(scores), "t-SNE"
    except (ValueError, RuntimeError) as error:
        logger.warning("t-SNE failed: %s", error)
        return None, f"embedding failed: {error}"


class SampleQCAnalyzer(BaseAnalyzer):
    """Sample similarity, cohort structure, and outlying samples."""

    name = "mrna_sample_qc"
    title = "Sample QC and cohort structure"
    description = (
        "Whether each sample resembles the rest of the cohort, and what the dominant "
        "axes of variation are. If the largest principal component tracks a "
        "processing batch rather than the biological question, that must be dealt "
        "with before anything downstream is trustworthy."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        matrix: ExpressionMatrix | None = ctx.get("expression_matrix")
        normalised: pd.DataFrame | None = ctx.get("normalised")
        if matrix is None or normalised is None:
            result.add_finding("critical", "normalised expression was not available to this step")
            return result

        cfg = ctx.config.mrna
        if normalised.shape[0] < 3:
            result.add_finding("warning", "fewer than three samples, so sample QC was skipped")
            return result

        hvg = ctx.get("hvg_genes")
        basis = normalised[hvg] if hvg else normalised
        if hvg:
            result.note(
                f"PCA and the sample-similarity matrix use the {len(hvg):,} most "
                f"variable genes, the standard practice: including thousands of "
                f"invariant genes adds noise without adding signal"
            )

        similarity = self._sample_similarity(basis, cfg)
        outliers = self._detect_outliers(result, similarity, cfg)
        scores, variance_ratio, estimator = compute_pca(
            basis.to_numpy(dtype=np.float64), cfg.n_pcs, ctx.random_state
        )
        embedding, embedding_label = compute_embedding(scores, cfg.embedding, ctx.random_state)
        if embedding is None:
            result.note(f"no non-linear embedding was produced: {embedding_label}")
        elif embedding_label == "t-SNE" and cfg.embedding == "auto":
            result.note(
                "umap-learn is not installed, so t-SNE was used for the non-linear "
                "embedding; install the 'umap' extra to use UMAP instead"
            )

        result.summary = {
            "Samples": f"{normalised.shape[0]:,}",
            "Genes used": f"{basis.shape[1]:,}",
            "Outlying samples": f"{len(outliers):,}",
            "PC1 variance": f"{100.0 * variance_ratio[0]:.1f}%",
            "PC1-3 variance": f"{100.0 * variance_ratio[:3].sum():.1f}%",
            "Median similarity": f"{np.nanmedian(similarity.to_numpy()[np.triu_indices(len(similarity), 1)]):.3f}",
        }

        self._add_tables(result, similarity, scores, variance_ratio, outliers, cfg)

        result.artifacts["pca_scores"] = scores
        result.artifacts["pca_variance_ratio"] = variance_ratio
        result.artifacts["pca"] = estimator
        result.artifacts["similarity"] = similarity
        result.artifacts["outlier_samples"] = outliers
        result.artifacts["embedding"] = embedding

        self._emit_findings(result, variance_ratio, outliers, normalised)
        self._add_figures(
            result, matrix, similarity, scores, variance_ratio, embedding, embedding_label, ctx
        )
        return result

    # -- Computation ----------------------------------------------------------

    @staticmethod
    def _sample_similarity(normalised: pd.DataFrame, cfg) -> pd.DataFrame:
        """Return the sample-by-sample correlation matrix.

        Reuses the package's own blocked correlation on the transposed matrix, so the
        same memory guarantees apply -- a 2,000-sample cohort is a 2,000 x 2,000
        matrix, which is small, but the code path is shared rather than duplicated.
        """
        from edapipe.stats.corr_blocked import compute_correlation

        names = [str(s) for s in normalised.index]
        # Transpose: samples become the "features" being correlated.
        outcome = compute_correlation(
            names,
            normalised.to_numpy(dtype=np.float32).T,
            method=cfg.sample_corr_method,
            max_features_dense=100_000,
            threshold=0.0,
        )
        matrix = outcome.matrix
        if matrix is None:  # pragma: no cover - dense path is guaranteed at this width
            matrix = np.eye(len(names), dtype=np.float32)
        return pd.DataFrame(matrix, index=normalised.index, columns=normalised.index)

    @staticmethod
    def _detect_outliers(result: AnalysisResult, similarity: pd.DataFrame, cfg) -> list[str]:
        """Flag samples whose median similarity to the cohort is anomalously low.

        A robust score on the median similarity, not a fixed cutoff: what counts as
        low depends on the cohort. A tissue panel legitimately has lower inter-sample
        correlation than a set of technical replicates, and a fixed threshold would
        flag every sample in one and none in the other.
        """
        values = similarity.to_numpy(dtype=np.float64).copy()
        np.fill_diagonal(values, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median_similarity = np.nanmedian(values, axis=1)

        mask = modified_zscore_outliers(median_similarity, cfg.sample_outlier_z)
        if mask.note:
            result.note(f"sample-outlier detection: {mask.note}")

        # One-sided: unusually *similar* to everything is not a quality problem.
        low = mask.mask & (mask.scores < 0 if mask.scores is not None else False)
        return [str(s) for s in similarity.index[low]]

    # -- Output ---------------------------------------------------------------

    def _add_tables(
        self,
        result: AnalysisResult,
        similarity: pd.DataFrame,
        scores: np.ndarray,
        variance_ratio: np.ndarray,
        outliers: list[str],
        cfg,
    ) -> None:
        """Add the sample-similarity summary and the PC variance table."""
        values = similarity.to_numpy(dtype=np.float64).copy()
        np.fill_diagonal(values, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            table = pd.DataFrame(
                {
                    "median similarity": np.nanmedian(values, axis=1),
                    "min similarity": np.nanmin(values, axis=1),
                    "max similarity": np.nanmax(values, axis=1),
                    "PC1": scores[:, 0],
                    "PC2": scores[:, 1] if scores.shape[1] > 1 else np.nan,
                },
                index=similarity.index,
            )
        table["flagged"] = table.index.isin(outliers)
        table.index.name = "sample"
        result.add_table(
            "sample_similarity",
            table.sort_values("median similarity"),
            f"Each sample's {cfg.sample_corr_method} correlation to the rest of the "
            f"cohort, least typical first.",
            max_rows=50,
            highlight="median similarity",
        )

        variance = pd.DataFrame(
            {
                "component": [f"PC{i + 1}" for i in range(len(variance_ratio))],
                "variance explained": 100.0 * variance_ratio,
                "cumulative": 100.0 * np.cumsum(variance_ratio),
            }
        ).set_index("component")
        result.add_table(
            "pca_variance",
            variance,
            "Variance explained by each principal component.",
            max_rows=len(variance),
            highlight="variance explained",
        )

    def _emit_findings(
        self,
        result: AnalysisResult,
        variance_ratio: np.ndarray,
        outliers: list[str],
        normalised: pd.DataFrame,
    ) -> None:
        """Report cohort-structure problems."""
        if outliers:
            result.add_finding(
                "serious",
                f"{len(outliers)} sample(s) correlate poorly with the rest of the "
                f"cohort and should be inspected before analysis: "
                f"{', '.join(outliers[:5])}",
            )

        pc1 = float(variance_ratio[0])
        if pc1 > 0.5:
            result.add_finding(
                "warning",
                f"PC1 alone explains {100.0 * pc1:.0f}% of the variance, so the cohort "
                f"is dominated by a single axis; check the covariate section for what "
                f"it corresponds to before treating it as biology",
            )
        elif pc1 < 0.1 and len(normalised) > 20:
            result.add_finding(
                "info",
                f"no component dominates (PC1 explains only {100.0 * pc1:.0f}%), so "
                f"variation is spread broadly rather than driven by one factor",
            )

    def _add_figures(
        self,
        result: AnalysisResult,
        matrix: ExpressionMatrix,
        similarity: pd.DataFrame,
        scores: np.ndarray,
        variance_ratio: np.ndarray,
        embedding: np.ndarray | None,
        embedding_label: str,
        ctx: RunContext,
    ) -> None:
        """Attach the sample QC figures."""
        if not ctx.config.plotting.enabled:
            return
        cfg = ctx.config.plotting
        metadata = matrix.metadata

        result.add_figure(
            "sample_correlation",
            mrna_plots.plot_sample_correlation(similarity, cfg),
            "Sample-sample correlation, hierarchically ordered. Blocks are groups of "
            "similar samples; a row and column that are uniformly pale is an outlying "
            "sample.",
        )
        result.add_figure(
            "pca_scree",
            mrna_plots.plot_scree(variance_ratio, cfg),
            "Variance explained by each principal component.",
        )
        result.add_figure(
            "pca_scatter",
            mrna_plots.plot_embedding_scatter(
                scores[:, :2],
                metadata,
                cfg,
                title="Principal components",
                xlabel=f"PC1 ({100.0 * variance_ratio[0]:.1f}%)",
                ylabel=f"PC2 ({100.0 * variance_ratio[1]:.1f}%)" if len(variance_ratio) > 1 else "PC2",
            ),
            "Samples in the first two principal components, coloured by metadata "
            "where available. Separation along an axis that tracks a technical "
            "variable is a batch effect.",
        )
        if embedding is not None:
            result.add_figure(
                "embedding",
                mrna_plots.plot_embedding_scatter(
                    embedding,
                    metadata,
                    cfg,
                    title=f"{embedding_label} embedding",
                    xlabel=f"{embedding_label} 1",
                    ylabel=f"{embedding_label} 2",
                ),
                f"Non-linear {embedding_label} embedding of the principal components. "
                f"Useful for spotting clusters, but distances between well-separated "
                f"groups are not meaningful in either UMAP or t-SNE.",
            )
