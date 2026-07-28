"""Pairwise correlation between features.

Reports the strongest relationships, the overall distribution of association
strength, and -- when the dataset has categorical variables -- a mixed-type
association matrix that brings them into the same picture.

Everything that would blow up on a wide matrix is bounded and disclosed: the
correlation itself switches to a memory-bounded blocked scan past
:attr:`~edapipe.config.CorrelationConfig.max_features_dense`, the heatmap
block-averages, and the mixed-type matrix (a genuinely quadratic Python loop) is
capped separately. The correlation matrix is published as an artifact for the
feature-clustering step that follows, so the expensive part happens once.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from edapipe.core.analyzer import BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.result import AnalysisResult
from edapipe.plotting import corr_plots
from edapipe.stats.association import association_matrix
from edapipe.stats.corr_blocked import CorrelationResult, compute_correlation

__all__ = ["CorrelationAnalyzer"]

logger = logging.getLogger(__name__)


class CorrelationAnalyzer(BaseAnalyzer):
    """Pairwise association between variables."""

    name = "correlation"
    title = "Correlation structure"
    description = (
        "Pairwise association between variables. Pearson measures linear "
        "association and Spearman monotone association; reporting both exposes "
        "relationships that are strong but curved, which a Pearson-only view would "
        "miss entirely. Where the dataset has categorical variables, a mixed-type "
        "matrix puts all three kinds of pair on one comparable scale."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        cfg = ctx.config.correlation

        names = dataset.analysable_numeric()
        if len(names) < 2:
            result.add_finding(
                "info", "fewer than two usable numeric columns, so no correlations were computed"
            )
            return result

        primary = self._correlate(dataset, names, cfg.method, cfg, ctx, result)
        secondary = None
        if cfg.also_spearman and cfg.method != "spearman":
            secondary = self._correlate(dataset, names, "spearman", cfg, ctx, result, quiet=True)

        self._add_pair_table(result, primary, secondary, cfg)
        self._add_summary(result, primary, cfg)

        mixed = self._mixed_types(dataset, result, cfg)
        self._emit_findings(result, primary, secondary, cfg)

        # Published for the clustering step: recomputing a 30,000-feature matrix
        # would double the most expensive part of the whole run.
        result.artifacts["result"] = primary
        result.artifacts["names"] = primary.names
        if primary.matrix is not None:
            result.artifacts["matrix"] = primary.matrix

        self._add_figures(result, dataset, primary, mixed, ctx)
        return result

    # -- Computation ----------------------------------------------------------

    def _correlate(
        self,
        dataset: Dataset,
        names: list[str],
        method: str,
        cfg,
        ctx: RunContext,
        result: AnalysisResult,
        *,
        quiet: bool = False,
    ) -> CorrelationResult:
        """Run one correlation pass.

        No width cap is applied here: the blocked path in
        :func:`~edapipe.stats.corr_blocked.compute_correlation` handles arbitrary
        width, and the only limit that matters -- the memory budget -- is enforced
        there, where the allocation actually happens.
        """
        _, values = dataset.numeric_matrix(names)
        outcome = compute_correlation(
            names,
            values,
            method=method,
            max_features_dense=cfg.max_features_dense,
            threshold=cfg.corr_threshold,
            top_k=cfg.top_k_neighbours,
            block_memory_mb=cfg.block_memory_mb,
            memory_budget=ctx.memory_budget,
            progress=ctx.progress if ctx.config.runtime.progress else None,
        )
        if not quiet:
            for note in outcome.notes:
                result.note(note)
        return outcome

    # -- Tables ---------------------------------------------------------------

    def _add_pair_table(
        self,
        result: AnalysisResult,
        primary: CorrelationResult,
        secondary: CorrelationResult | None,
        cfg,
    ) -> None:
        """Add the strongest feature pairs."""
        top = primary.top_pairs(cfg.top_pairs)
        if not top:
            result.add_finding(
                "info",
                f"no variable pair reaches |r| >= {cfg.corr_threshold}; the variables "
                f"are largely unrelated to one another",
            )
            return

        rows = [{"variable_a": a, "variable_b": b, primary.method: r} for a, b, r in top]
        table = pd.DataFrame(rows)

        if secondary is not None and secondary.matrix is not None:
            index = {name: i for i, name in enumerate(secondary.names)}
            table[secondary.method] = [
                float(secondary.matrix[index[a], index[b]])
                if a in index and b in index
                else np.nan
                for a, b, _ in top
            ]
            # A large Spearman-minus-Pearson gap is the signature of a monotone but
            # non-linear relationship, which is worth pointing at explicitly.
            table["nonlinearity"] = (table[secondary.method].abs() - table[primary.method].abs()).round(3)

        result.add_table(
            "top_pairs",
            table.set_index("variable_a"),
            f"The {len(top)} strongest variable pairs by |{primary.method}|."
            + (
                " 'nonlinearity' is the excess of |Spearman| over |Pearson|: a "
                "positive value means the relationship is monotone but curved."
                if secondary is not None
                else ""
            ),
            max_rows=cfg.top_pairs,
            highlight=primary.method,
        )

    def _add_summary(self, result: AnalysisResult, primary: CorrelationResult, cfg) -> None:
        """Add KPI cards describing the overall correlation structure."""
        n_pairs = len(primary.pairs) if primary.pairs is not None else 0
        total_possible = primary.n_features * (primary.n_features - 1) // 2
        strongest = (
            float(np.abs(primary.pairs["r"]).max()) if n_pairs else float("nan")
        )

        result.summary = {
            "Variables": f"{primary.n_features:,}",
            "Method": primary.method.capitalize(),
            "Path": primary.path,
            f"Pairs |r| ≥ {cfg.corr_threshold}": f"{n_pairs:,}",
            "Strongest |r|": f"{strongest:.3f}" if np.isfinite(strongest) else "n/a",
            "Possible pairs": f"{total_possible:,}",
        }

    def _mixed_types(self, dataset: Dataset, result: AnalysisResult, cfg) -> pd.DataFrame | None:
        """Compute the mixed-type association matrix, if there is anything to mix."""
        if not cfg.mixed_type_associations:
            return None
        categorical = dataset.categorical_columns
        if not categorical:
            return None

        numeric = dataset.analysable_numeric()
        matrix, notes = association_matrix(
            dataset.frame, numeric, categorical, max_features=cfg.max_features_mixed
        )
        for note in notes:
            result.note(note)

        if matrix.empty or len(matrix) < 2:
            return None

        result.note(
            "the mixed-type matrix combines |Spearman| for numeric pairs, "
            "bias-corrected Cramér's V for categorical pairs, and the correlation "
            "ratio η for mixed pairs. All are magnitudes in [0, 1], so the direction "
            "of numeric relationships is not shown there -- see the pair table above."
        )

        upper = matrix.where(np.triu(np.ones(matrix.shape, dtype=bool), k=1))
        stacked = upper.stack().sort_values(ascending=False)
        if not stacked.empty:
            top = stacked.head(cfg.top_pairs).reset_index()
            top.columns = ["variable_a", "variable_b", "association"]
            result.add_table(
                "mixed_associations",
                top.set_index("variable_a"),
                "Strongest associations across all variable types.",
                max_rows=cfg.top_pairs,
                highlight="association",
            )
        return matrix

    # -- Interpretation -------------------------------------------------------

    def _emit_findings(
        self,
        result: AnalysisResult,
        primary: CorrelationResult,
        secondary: CorrelationResult | None,
        cfg,
    ) -> None:
        """Report correlation facts that affect modelling decisions."""
        pairs = primary.pairs
        if pairs is None or len(pairs) == 0:
            return

        near_duplicates = pairs[np.abs(pairs["r"]) >= 0.95]
        if len(near_duplicates):
            examples = ", ".join(
                f"{primary.names[int(p['i'])]}~{primary.names[int(p['j'])]}"
                for p in near_duplicates[:3]
            )
            result.add_finding(
                "warning",
                f"{len(near_duplicates)} variable pair(s) are near-duplicates "
                f"(|r| ≥ 0.95) and carry essentially the same information; keeping "
                f"both will destabilise any linear model: {examples}",
            )

        strong = pairs[np.abs(pairs["r"]) >= 0.7]
        if len(strong):
            result.add_finding(
                "info",
                f"{len(strong)} variable pair(s) are strongly correlated (|r| ≥ 0.7)",
            )

        if secondary is not None and secondary.matrix is not None and primary.matrix is not None:
            with np.errstate(invalid="ignore"):
                gap = np.abs(secondary.matrix) - np.abs(primary.matrix)
            np.fill_diagonal(gap, 0.0)
            rows, cols = np.triu_indices_from(gap, k=1)
            nonlinear = np.flatnonzero(gap[rows, cols] > 0.2)
            if len(nonlinear):
                examples = ", ".join(
                    f"{primary.names[rows[k]]}~{primary.names[cols[k]]}" for k in nonlinear[:3]
                )
                result.add_finding(
                    "info",
                    f"{len(nonlinear)} pair(s) are far more strongly associated by "
                    f"Spearman than by Pearson, indicating monotone but non-linear "
                    f"relationships that a linear model would understate: {examples}",
                )

        if primary.path == "blocked":
            result.add_finding(
                "info",
                f"with {primary.n_features:,} variables the full correlation matrix "
                f"was not materialised; pairs above |r| = {cfg.corr_threshold} and "
                f"each variable's {cfg.top_k_neighbours} nearest neighbours were "
                f"retained instead",
            )

    # -- Figures --------------------------------------------------------------

    def _add_figures(
        self,
        result: AnalysisResult,
        dataset: Dataset,
        primary: CorrelationResult,
        mixed: pd.DataFrame | None,
        ctx: RunContext,
    ) -> None:
        """Attach the correlation figures."""
        if not ctx.config.plotting.enabled:
            return
        cfg = ctx.config.plotting
        corr_cfg = ctx.config.correlation

        if primary.matrix is not None:
            fig, factor = corr_plots.plot_correlation_heatmap(
                primary, cfg, max_features=corr_cfg.heatmap_max_features
            )
            caption = (
                f"{primary.method.capitalize()} correlation, ordered by hierarchical "
                f"clustering so related variables sit together. Red is positive, blue "
                f"negative, and near-zero values fade to the neutral background."
            )
            if factor > 1:
                caption += (
                    f" Averaged in {factor}x{factor} blocks to fit "
                    f"{corr_cfg.heatmap_max_features:,} rows."
                )
            result.add_figure("correlation_heatmap", fig, caption)

        result.add_figure(
            "correlation_distribution",
            corr_plots.plot_correlation_distribution(primary, cfg),
            "Distribution of pairwise correlation coefficients. A tight peak at zero "
            "means the variables are largely independent; a heavy tail means "
            "substantial redundancy.",
        )

        top = primary.top_pairs(6)
        if top:
            result.add_figure(
                "top_pair_scatter",
                corr_plots.plot_top_pairs(dataset, top, cfg, random_state=ctx.random_state),
                "Scatter plots of the strongest pairs, which is the only way to tell "
                "a genuine linear relationship from one driven by a handful of "
                "extreme points.",
            )

        if mixed is not None:
            result.add_figure(
                "mixed_associations",
                corr_plots.plot_association_heatmap(mixed, cfg),
                "Association strength across all variable types, on a common [0, 1] "
                "scale. Unsigned by construction.",
            )
