"""Structure of the embedding's own dimensions.

Answers one question: how much of this several-hundred-dimensional embedding is actually
independent information? It matters for reading the rest of the report. If 768 nominal
dimensions carry the variation of a dozen, then every distance computed on the raw
feature space was dominated by a handful of directions, and reducing before detection --
which is what this mode does -- was not a shortcut but a correction.

Cheap and exact at this scale: a few hundred features means a few-hundred-square
correlation matrix, which is megabytes and sub-second linkage. None of the caps that
govern the tile side apply here.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from edapipe.core.analyzer import BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.result import AnalysisResult
from edapipe.stats.clustering import cluster_features
from edapipe.stats.corr_blocked import compute_correlation

__all__ = ["HEFeatureStructureAnalyzer"]

logger = logging.getLogger(__name__)

_COLUMN_BLOCK = 256
"""Dimensions summarised per pass.

``describe_matrix`` upcasts to float64 and holds three ``(n, p)`` temporaries for the
central moments. At 100,000 tiles that is gigabytes for the whole matrix at once and a
few hundred megabytes a block at a time, for the same answer.
"""


class HEFeatureStructureAnalyzer(BaseAnalyzer):
    """Redundancy and dead weight among the embedding dimensions."""

    name = "he_feature_structure"
    title = "Embedding dimension structure"
    description = (
        "How much independent information the embedding carries. Foundation-model "
        "features are heavily correlated by construction, so the effective "
        "dimensionality is far below the nominal one -- which is why the outlier "
        "detection works in principal-component space rather than on the raw features."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        cfg = ctx.config.he

        names, values = dataset.numeric_matrix()
        if len(names) < 3:
            result.add_finding(
                "info",
                f"only {len(names)} embedding dimension(s), too few to describe any "
                f"redundancy structure",
            )
            return result

        summary = self._describe(names, values, result)
        near_dead = self._near_dead(summary, cfg)

        outcome = compute_correlation(
            names,
            values,
            method="pearson",
            max_features_dense=max(len(names), 1),  # a few hundred features is trivially dense
            threshold=0.0,
            memory_budget=ctx.memory_budget,
        )
        for note in outcome.notes:
            result.note(note)

        if outcome.matrix is None:  # pragma: no cover - only if the dense guard refuses
            result.add_finding(
                "warning",
                "the dimension-by-dimension correlation could not be computed, so "
                "redundancy was not assessed",
            )
            return result

        clusters = cluster_features(
            names,
            outcome.matrix,
            metric=cfg.feature_distance,
            method=ctx.config.correlation.linkage_method,
            threshold=cfg.feature_cluster_threshold,
            auto_threshold=ctx.config.correlation.silhouette_sweep,
        )
        for note in clusters.notes:
            result.note(note)

        self._add_tables(result, summary, clusters, near_dead, cfg)
        self._emit_findings(result, clusters, near_dead, names, outcome)

        result.artifacts["feature_clusters"] = clusters
        result.artifacts["feature_correlation"] = outcome
        result.artifacts["dimension_summary"] = summary
        self._add_figures(result, outcome, clusters, ctx)
        return result

    # -- Computation ----------------------------------------------------------

    def _describe(
        self, names: list[str], values: np.ndarray, result: AnalysisResult
    ) -> pd.DataFrame:
        """Per-dimension moments, computed in column blocks to bound peak memory."""
        from edapipe.stats.moments import describe_matrix
        from edapipe.stats.normality import qq_r_squared

        blocks = []
        for start in range(0, len(names), _COLUMN_BLOCK):
            stop = min(start + _COLUMN_BLOCK, len(names))
            blocks.append(describe_matrix(names[start:stop], values[:, start:stop]))
        summary = pd.concat(blocks) if len(blocks) > 1 else blocks[0]
        if len(blocks) > 1:
            result.note(
                f"per-dimension statistics were computed in {len(blocks)} blocks of "
                f"{_COLUMN_BLOCK} dimensions to bound peak memory; the result is identical"
            )

        # Filliben's R-squared rather than a normality p-value: at tens of thousands of
        # tiles every test rejects on departures far too small to matter, while this
        # stays an effect size.
        summary["qq_r2"] = [qq_r_squared(values[:, i]) for i in range(len(names))]
        return summary

    def _near_dead(self, summary: pd.DataFrame, cfg) -> pd.Index:
        """Dimensions whose variance sits in the bottom quantile *and* is negligible."""
        variance = summary["std"] ** 2
        finite = variance[np.isfinite(variance)]
        if finite.empty:
            return pd.Index([])
        cutoff = float(finite.quantile(cfg.near_dead_variance_quantile))
        # A quantile alone would always name some dimensions, even on a healthy
        # embedding. Requiring the variance to be a negligible share of the median as
        # well keeps this a finding about the data rather than about the quantile.
        negligible = max(cutoff, 1e-6 * float(finite.median()))
        return summary.index[variance <= negligible]

    # -- Output ---------------------------------------------------------------

    def _add_tables(self, result, summary, clusters, near_dead, cfg) -> None:
        groups = {cid: size for cid, size in clusters.sizes().items() if size > 1}
        largest = max(groups.values()) if groups else 0

        result.summary = {
            "Dimensions": f"{len(summary):,}",
            "Near-dead": f"{len(near_dead):,}",
            "Redundancy groups": f"{len(groups):,}",
            "Largest group": f"{largest:,}",
            "Independent representatives": f"{clusters.n_clusters:,}",
        }

        variance = (summary["std"] ** 2).sort_values(ascending=False)
        extremes = pd.concat([variance.head(10), variance.tail(10)])
        result.add_table(
            "dimension_summary",
            summary.loc[extremes.index, ["mean", "std", "skew", "kurtosis", "qq_r2"]],
            caption=(
                "The ten highest- and ten lowest-variance dimensions. A dimension with "
                "near-zero variance carries no information about any tile; one with "
                "extreme kurtosis is dominated by a few tiles, which is often the "
                "artifact signal itself."
            ),
            max_rows=20,
        )

        result.add_table(
            "feature_clusters",
            clusters.to_frame(),
            caption=(
                f"Which redundancy group each dimension belongs to, and that group's "
                f"representative. Distance is {cfg.feature_distance}: embedding "
                f"dimensions carry no sign convention, so r = -0.9 is as redundant as "
                f"r = +0.9."
            ),
            max_rows=60,
        )

        if len(near_dead):
            result.add_table(
                "near_dead_dimensions",
                summary.loc[near_dead, ["mean", "std", "n_missing"]],
                caption="Dimensions with negligible variance across every tile.",
                max_rows=40,
            )

    def _emit_findings(self, result, clusters, near_dead, names, outcome) -> None:
        groups = {cid: size for cid, size in clusters.sizes().items() if size > 1}
        redundant_share = sum(groups.values()) / max(len(names), 1)

        if groups and max(groups.values()) / len(names) > 0.25:
            result.add_finding(
                "warning",
                f"one redundancy group holds {max(groups.values()):,} of {len(names):,} "
                f"dimensions: the embedding is far lower-rank than its width suggests, so "
                f"distances computed on the raw features would be dominated by that one "
                f"direction. Running detection on principal components, as this report "
                f"does, is the correction for it",
            )
        elif redundant_share > 0.3:
            result.add_finding(
                "info",
                f"{100.0 * redundant_share:.0f}% of dimensions fall into a redundancy "
                f"group; {clusters.n_clusters:,} representatives span the same information",
            )

        if len(near_dead):
            result.add_finding(
                "warning" if len(near_dead) > 0.2 * len(names) else "info",
                f"{len(near_dead):,} dimension(s) have negligible variance across every "
                f"tile and contribute nothing to any distance",
            )

        if np.isfinite(clusters.silhouette) and clusters.silhouette < 0.25:
            result.add_finding(
                "info",
                f"the redundancy grouping is weak (silhouette {clusters.silhouette:.2f}): "
                f"correlation is spread smoothly across dimensions rather than forming "
                f"distinct blocks, so the group boundaries are somewhat arbitrary",
            )

    def _add_figures(self, result, outcome, clusters, ctx) -> None:
        if not ctx.config.plotting.enabled:
            return
        from edapipe.plotting import corr_plots

        cfg = ctx.config.plotting
        heatmap, factor = corr_plots.plot_correlation_heatmap(
            outcome, cfg, max_features=2000, order=clusters.order
        )
        result.add_figure(
            "feature_correlation",
            heatmap,
            caption=(
                "Dimension-by-dimension correlation, ordered by the clustering so blocks "
                "of redundant dimensions appear on the diagonal."
                + (f" Block-averaged {factor}x to fit." if factor > 1 else "")
            ),
        )
        result.add_figure(
            "feature_correlation_distribution",
            corr_plots.plot_correlation_distribution(outcome, cfg),
            caption=(
                "All pairwise coefficients. A tight spike at zero means the dimensions are "
                "broadly independent; a fat tail means the embedding is redundant."
            ),
        )
        result.add_figure(
            "feature_dendrogram",
            corr_plots.plot_dendrogram(clusters, cfg),
            caption="Hierarchical clustering of the dimensions, with the cut height marked.",
        )
        result.add_figure(
            "feature_cluster_sizes",
            corr_plots.plot_cluster_sizes(clusters, cfg),
            caption="Redundancy group sizes, each labelled with its representative dimension.",
        )
