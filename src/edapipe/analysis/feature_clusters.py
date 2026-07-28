"""Grouping features by correlation.

The practical payoff of the correlation section: instead of a list of correlated
pairs, a partition of the variables into groups that carry the same information, each
with a nominated representative. That turns "these 400 pairs are correlated" into
"drop these 380 columns and keep these 20", which is a decision you can act on.

Depends on the correlation step's published matrix rather than recomputing it -- at
30,000 features that recomputation would double the cost of the whole run. When the
correlation step used the blocked path there is no matrix to cluster, so this step
falls back to clustering the top-variance subset, and says so.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from edapipe.core.analyzer import BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.result import AnalysisResult
from edapipe.plotting import corr_plots
from edapipe.stats.clustering import ClusterResult, cluster_features
from edapipe.stats.corr_blocked import compute_correlation

__all__ = ["FeatureClusterAnalyzer"]

logger = logging.getLogger(__name__)


class FeatureClusterAnalyzer(BaseAnalyzer):
    """Groups of mutually redundant features, each with a representative."""

    name = "feature_clusters"
    title = "Feature groups and redundancy"
    description = (
        "Variables grouped by how much information they share, using hierarchical "
        "clustering on correlation distance. Each group gets a representative -- the "
        "member most correlated with the rest of its own group -- so a redundant set "
        "can be replaced by one column without much loss."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        cfg = ctx.config.correlation

        names, matrix = self._obtain_matrix(dataset, ctx, result, cfg)
        if matrix is None or len(names) < 3:
            result.add_finding(
                "info", "too few usable numeric variables to cluster"
            )
            return result

        clusters = cluster_features(
            names,
            matrix,
            metric=cfg.distance,
            method=cfg.linkage_method,
            threshold=cfg.cluster_threshold,
            auto_threshold=cfg.silhouette_sweep,
        )
        for note in clusters.notes:
            result.note(note)

        self._add_summary(result, clusters, cfg)
        self._add_tables(result, clusters, matrix)
        self._add_vif(result, dataset, names, cfg)
        self._emit_findings(result, clusters)

        result.artifacts["clusters"] = clusters
        result.artifacts["representatives"] = sorted(set(clusters.representatives.values()))

        self._add_figures(result, clusters, matrix, names, ctx)
        return result

    # -- Input ----------------------------------------------------------------

    def _obtain_matrix(
        self, dataset: Dataset, ctx: RunContext, result: AnalysisResult, cfg
    ) -> tuple[list[str], np.ndarray | None]:
        """Reuse the correlation step's matrix, or build a capped one.

        Clustering is bounded by SciPy's ``linkage``, whose condensed distance array
        is ``p(p-1)/2`` float64 entries and whose runtime is superlinear. That cap is
        lower than the correlation step's, so a wide dataset gets a variance-selected
        subset here even when the full matrix exists.
        """
        published = ctx.get("correlation.matrix")
        published_names = ctx.get("correlation.names")

        if published is not None and published_names is not None:
            names, matrix = list(published_names), published
        else:
            names = dataset.analysable_numeric()
            if len(names) < 3:
                return names, None
            selected = (
                dataset.top_variance_columns(cfg.max_features_linkage, names)
                if len(names) > cfg.max_features_linkage
                else names
            )
            if len(selected) < len(names):
                result.note(
                    f"the correlation step did not materialise a matrix, so one was "
                    f"computed here over the {len(selected):,} highest-variance "
                    f"variables of {len(names):,}"
                )
            _, values = dataset.numeric_matrix(selected)
            outcome = compute_correlation(
                selected,
                values,
                method=cfg.method,
                max_features_dense=cfg.max_features_linkage,
                threshold=0.0,
                memory_budget=ctx.memory_budget,
            )
            names, matrix = outcome.names, outcome.matrix
            if matrix is None:
                return names, None

        if len(names) > cfg.max_features_linkage:
            keep = dataset.top_variance_columns(cfg.max_features_linkage, names)
            index = {name: i for i, name in enumerate(names)}
            positions = [index[name] for name in keep]
            result.note(
                f"clustering used the {len(keep):,} highest-variance variables of "
                f"{len(names):,}. Hierarchical clustering needs a dense p x p "
                f"distance array and runs superlinearly in p, so it is capped "
                f"separately from the correlation itself "
                f"(correlation.max_features_linkage)."
            )
            names = keep
            matrix = matrix[np.ix_(positions, positions)]

        return names, matrix

    # -- Output ---------------------------------------------------------------

    def _add_summary(self, result: AnalysisResult, clusters: ClusterResult, cfg) -> None:
        """Add KPI cards."""
        sizes = clusters.sizes()
        redundant = sum(size - 1 for size in sizes.values() if size > 1)
        result.summary = {
            "Variables clustered": f"{len(clusters.names):,}",
            "Groups": f"{clusters.n_clusters:,}",
            "Multi-member groups": f"{sum(1 for s in sizes.values() if s > 1):,}",
            "Redundant variables": f"{redundant:,}",
            "Cut distance": f"{clusters.threshold:.2f}",
            "Silhouette": f"{clusters.silhouette:.2f}" if np.isfinite(clusters.silhouette) else "n/a",
        }
        metric_label = (
            "1 − |r| (sign-blind: a strong negative correlation counts as redundancy)"
            if clusters.distance_metric == "one_minus_abs"
            else "(1 − r) / 2 (signed: negatively correlated variables stay apart)"
        )
        result.note(f"clustering distance was {metric_label}")

    def _add_tables(
        self, result: AnalysisResult, clusters: ClusterResult, matrix: np.ndarray
    ) -> None:
        """Add the group listing and the feature-to-group mapping."""
        sizes = clusters.sizes()
        rows = []
        for cluster_id, size in sizes.items():
            if size < 2:
                continue
            members = clusters.members(cluster_id)
            representative = clusters.representatives.get(cluster_id, members[0])
            others = [m for m in members if m != representative]
            rows.append(
                {
                    "representative": representative,
                    "size": size,
                    "mean |r| within group": self._within_group_strength(clusters, cluster_id, matrix),
                    "other members": ", ".join(str(m) for m in others[:6])
                    + (" …" if len(others) > 6 else ""),
                }
            )

        if rows:
            table = pd.DataFrame(rows).set_index("representative").sort_values("size", ascending=False)
            result.add_table(
                "feature_groups",
                table,
                "Groups of mutually redundant variables. Keeping only the "
                "representative from each group removes the redundancy with little "
                "information loss.",
                max_rows=40,
                highlight="size",
            )
        else:
            result.add_finding(
                "info",
                "every variable formed its own group: no redundancy was detected at "
                f"a cut distance of {clusters.threshold:.2f}",
            )

        result.add_table(
            "feature_group_map",
            clusters.to_frame(),
            "Which group each variable belongs to, and that group's representative.",
            max_rows=60,
        )

    @staticmethod
    def _within_group_strength(
        clusters: ClusterResult, cluster_id: int, matrix: np.ndarray
    ) -> float:
        """Mean absolute off-diagonal correlation within one cluster."""
        members = np.flatnonzero(clusters.labels == cluster_id)
        if len(members) < 2:
            return float("nan")
        block = np.abs(matrix[np.ix_(members, members)])
        rows, cols = np.triu_indices_from(block, k=1)
        return float(np.nanmean(block[rows, cols]))

    def _add_vif(self, result: AnalysisResult, dataset: Dataset, names: list[str], cfg) -> None:
        """Add variance inflation factors, for narrow datasets only.

        VIF requires regressing each variable on all the others, so it costs ``p``
        least-squares fits of width ``p`` -- fine at 30 variables, absurd at 3,000.
        Above the cap the feature-group table answers the same question more cheaply.
        """
        if len(names) > cfg.vif_max_features:
            result.note(
                f"variance inflation factors were skipped at {len(names):,} variables "
                f"(cap {cfg.vif_max_features}); VIF requires one regression per "
                f"variable against all others. The feature groups above capture the "
                f"same redundancy."
            )
            return

        _, values = dataset.numeric_matrix(names)
        values = values.astype(np.float64)
        complete = np.isfinite(values).all(axis=1)
        if complete.sum() < len(names) + 2:
            result.note("too few complete rows to compute variance inflation factors")
            return

        block = values[complete]
        vifs = []
        for i in range(block.shape[1]):
            target = block[:, i]
            others = np.delete(block, i, axis=1)
            design = np.column_stack([np.ones(len(others)), others])
            try:
                coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
                residual = target - design @ coefficients
                total = float(((target - target.mean()) ** 2).sum())
                r_squared = 1.0 - float((residual**2).sum()) / total if total > 0 else 0.0
                vifs.append(1.0 / (1.0 - r_squared) if r_squared < 1 - 1e-12 else np.inf)
            except np.linalg.LinAlgError:
                vifs.append(np.nan)

        table = pd.DataFrame({"variable": names, "VIF": vifs}).set_index("variable")
        table = table.sort_values("VIF", ascending=False)
        result.add_table(
            "vif",
            table,
            "Variance inflation factors. Above 5 indicates troublesome "
            "multicollinearity, above 10 severe; the variable is then largely "
            "predictable from the others and its regression coefficient will be "
            "unstable.",
            max_rows=40,
            highlight="VIF",
        )

        severe = table[table["VIF"] > 10]
        if not severe.empty:
            result.add_finding(
                "warning",
                f"{len(severe)} variable(s) have a VIF above 10, meaning each is "
                f"almost fully predictable from the others; regression coefficients "
                f"on these will be unstable: {', '.join(str(c) for c in severe.index[:5])}",
            )

    # -- Interpretation -------------------------------------------------------

    def _emit_findings(self, result: AnalysisResult, clusters: ClusterResult) -> None:
        """Report what the grouping means for downstream modelling."""
        sizes = clusters.sizes()
        redundant = sum(size - 1 for size in sizes.values() if size > 1)
        total = len(clusters.names)

        if redundant:
            result.add_finding(
                "warning" if redundant > 0.3 * total else "info",
                f"{redundant} of {total} variables ({100.0 * redundant / total:.0f}%) "
                f"are redundant with another variable in the same group; the "
                f"{clusters.n_clusters} representatives capture the same structure",
            )

        largest = max(sizes.values()) if sizes else 0
        if largest > 0.5 * total and total > 4:
            biggest = max(sizes, key=lambda cid: sizes[cid])
            result.add_finding(
                "warning",
                f"one group contains {largest} of {total} variables, so most of the "
                f"dataset varies together along a single dominant axis "
                f"(representative: {clusters.representatives.get(biggest, '?')})",
            )

        if np.isfinite(clusters.silhouette) and clusters.silhouette < 0.25:
            result.add_finding(
                "info",
                f"the clustering is weak (silhouette {clusters.silhouette:.2f}): the "
                f"variables do not fall into cleanly separated groups, so treat the "
                f"partition as indicative rather than definitive",
            )

    # -- Figures --------------------------------------------------------------

    def _add_figures(
        self,
        result: AnalysisResult,
        clusters: ClusterResult,
        matrix: np.ndarray,
        names: list[str],
        ctx: RunContext,
    ) -> None:
        """Attach the clustering figures."""
        if not ctx.config.plotting.enabled:
            return
        cfg = ctx.config.plotting

        result.add_figure(
            "dendrogram",
            corr_plots.plot_dendrogram(clusters, cfg),
            "Hierarchical clustering of variables by correlation distance. The dashed "
            "line is the cut that defines the groups.",
        )
        result.add_figure(
            "cluster_sizes",
            corr_plots.plot_cluster_sizes(clusters, cfg),
            "Size of each multi-variable group, labelled by its representative.",
        )
