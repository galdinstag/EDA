"""Covariate and batch effects.

The section that decides whether the experiment is interpretable. If the dominant
axis of variation in the data tracks the sequencing run rather than the treatment,
that is a confound, and every differential-expression result downstream inherits it.

Two complementary views:

**PC-by-covariate association.** Each principal component tested against each piece
of metadata, FDR-corrected across the whole grid. Finding that PC1 associates with
``batch`` at q = 1e-12 is the single most useful diagnostic an RNA-seq EDA can
produce.

**Variance partition.** How much of each component's variance each covariate accounts
for, reported in two explicitly labelled tiers -- marginal and sequential -- because
the difference between them is precisely the effect of confounding, and collapsing
them into one number is how people talk themselves into believing a confounded design
is clean. See :mod:`edapipe.stats.linear`.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from edapipe.core.analyzer import BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.result import AnalysisResult
from edapipe.mrna.expression import ExpressionMatrix
from edapipe.plotting import mrna_plots
from edapipe.stats.linear import (
    associate_scores_with_covariates,
    marginal_variance_explained,
    sequential_variance_explained,
)
from edapipe.stats.multiple_testing import benjamini_hochberg

__all__ = ["CovariateAnalyzer"]

logger = logging.getLogger(__name__)

_TECHNICAL_HINTS = (
    "batch",
    "run",
    "lane",
    "plate",
    "flowcell",
    "library",
    "rin",
    "date",
    "site",
    "center",
    "centre",
    "extraction",
    "operator",
)
"""Metadata name fragments that usually denote a technical rather than biological
variable. Used only to raise the severity of a finding -- never to filter anything."""


class CovariateAnalyzer(BaseAnalyzer):
    """Association between cohort structure and sample metadata."""

    name = "mrna_covariates"
    title = "Covariate and batch effects"
    description = (
        "What the dominant axes of variation correspond to. A principal component "
        "that tracks a technical variable is a batch effect and must be accounted "
        "for before differential expression; one that tracks the biological question "
        "is the signal you were looking for."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        matrix: ExpressionMatrix | None = ctx.get("expression_matrix")
        scores = ctx.get("mrna_sample_qc.pca_scores")
        variance_ratio = ctx.get("mrna_sample_qc.pca_variance_ratio")

        if matrix is None or scores is None or variance_ratio is None:
            result.add_finding(
                "warning", "principal components were not available, so covariate analysis was skipped"
            )
            return result

        metadata = matrix.metadata
        if metadata is None or metadata.empty:
            result.add_finding(
                "info",
                "no sample metadata was supplied, so batch and covariate effects "
                "could not be assessed. Pass metadata= to enable this section.",
            )
            return result

        cfg = ctx.config.mrna
        usable = self._usable_covariates(metadata, result)
        if usable.empty:
            return result

        names = [f"PC{i + 1}" for i in range(scores.shape[1])]
        table = associate_scores_with_covariates(scores, names, usable)
        if table.empty:
            result.add_finding("info", "no covariate had enough variation to test against")
            return result

        table["q"] = benjamini_hochberg(table["p"].to_numpy())
        result.note(
            f"{len(table)} principal-component-by-covariate tests were run; the "
            f"reported q-values are Benjamini-Hochberg adjusted across all of them, "
            f"so a q below {cfg.covariate_fdr_alpha} means something after accounting "
            f"for the size of the screen"
        )

        significant = table[table["q"] < cfg.covariate_fdr_alpha].sort_values("q")
        self._add_association_tables(result, table, significant, variance_ratio, cfg)
        marginal, sequential, _order = self._variance_partition(result, scores, names, usable, cfg)
        self._emit_findings(result, significant, variance_ratio, cfg)

        result.summary = {
            "Covariates tested": f"{usable.shape[1]:,}",
            "Components tested": f"{len(names):,}",
            "Tests run": f"{len(table):,}",
            "Significant": f"{len(significant):,}",
            "Affected components": f"{significant['score'].nunique():,}",
        }

        result.artifacts["associations"] = table
        result.artifacts["marginal_variance"] = marginal
        result.artifacts["sequential_variance"] = sequential

        self._add_figures(result, table, names, marginal, scores, variance_ratio, usable, ctx)
        return result

    # -- Input ----------------------------------------------------------------

    @staticmethod
    def _usable_covariates(metadata: pd.DataFrame, result: AnalysisResult) -> pd.DataFrame:
        """Drop metadata columns that cannot inform anything.

        A constant covariate has no contrast to test, and one with a distinct value
        per sample (a sample ID that slipped into the metadata) perfectly "explains"
        everything while meaning nothing.
        """
        keep, dropped = [], []
        for column in metadata.columns:
            series = metadata[column]
            n_unique = series.nunique(dropna=True)
            if n_unique < 2:
                dropped.append(f"{column} (constant)")
            elif n_unique == len(series) and not pd.api.types.is_numeric_dtype(series):
                dropped.append(f"{column} (unique per sample, so it is an identifier)")
            else:
                keep.append(column)

        if dropped:
            result.note(f"covariates excluded as untestable: {', '.join(dropped)}")
        if not keep:
            result.add_finding("info", "no metadata column carries testable variation")
        return metadata[keep]

    # -- Output ---------------------------------------------------------------

    def _add_association_tables(
        self,
        result: AnalysisResult,
        table: pd.DataFrame,
        significant: pd.DataFrame,
        variance_ratio: np.ndarray,
        cfg,
    ) -> None:
        """Add the significant associations and the per-covariate summary."""
        if significant.empty:
            result.add_finding(
                "info",
                "no principal component is associated with any measured covariate, "
                "so no batch effect is detectable in the metadata provided",
            )
            return

        display = significant.copy()
        pc_variance = {f"PC{i + 1}": 100.0 * v for i, v in enumerate(variance_ratio)}
        display["PC variance %"] = display["score"].map(pc_variance)
        result.add_table(
            "pc_covariate_associations",
            display.set_index("score").drop(columns=["p"]),
            f"Principal components significantly associated with sample metadata "
            f"(q < {cfg.covariate_fdr_alpha}). 'PC variance %' is how much of the "
            f"total variation that component represents, which is what determines "
            f"whether the association matters in practice.",
            max_rows=40,
        )

        summary = (
            significant.groupby("covariate")
            .agg(
                components=("score", "nunique"),
                strongest_component=("score", "first"),
                best_q=("q", "min"),
                max_effect=("effect_size", "max"),
            )
            .sort_values("best_q")
        )
        result.add_table(
            "covariate_summary",
            summary,
            "Each covariate and how many principal components it is associated with.",
            max_rows=30,
        )

    def _variance_partition(
        self, result: AnalysisResult, scores: np.ndarray, names: list[str], metadata: pd.DataFrame, cfg
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        """Add the two-tier variance partition."""
        top = min(5, len(names))
        marginal = marginal_variance_explained(scores[:, :top], names[:top], metadata)
        result.add_table(
            "variance_marginal",
            marginal.round(1),
            "Tier A — MARGINAL variance explained (%). Each covariate is fitted on "
            "its own, ignoring the others. Because confounded covariates each get "
            "credit for the same variation, these percentages can sum to more than "
            "100; that overlap is itself the evidence of confounding.",
            max_rows=top,
        )

        order = list(cfg.variance_partition_order) or list(metadata.columns)
        order = [c for c in order if c in metadata.columns]
        sequential, used_order = sequential_variance_explained(
            scores[:, :top], names[:top], metadata, order
        )
        if not sequential.empty:
            result.add_table(
                "variance_sequential",
                sequential.round(1),
                "Tier B — SEQUENTIAL variance explained (%). Each term is credited "
                "only with what it adds beyond the terms before it, so the shares are "
                "a true partition. The split between correlated terms depends on the "
                f"entry order, which here was: {' → '.join(used_order)}. Set "
                f"mrna.variance_partition_order to change it.",
                max_rows=top,
            )
        return marginal, sequential, used_order

    # -- Interpretation -------------------------------------------------------

    def _emit_findings(
        self, result: AnalysisResult, significant: pd.DataFrame, variance_ratio: np.ndarray, cfg
    ) -> None:
        """Report confounding in terms of what it means for the analysis."""
        if significant.empty:
            return

        for _, row in significant.iterrows():
            component = str(row["score"])
            index = int(component.removeprefix("PC")) - 1
            share = 100.0 * variance_ratio[index] if index < len(variance_ratio) else 0.0
            covariate = str(row["covariate"])
            technical = any(hint in covariate.lower() for hint in _TECHNICAL_HINTS)

            # Only the leading components matter practically: PC8 tracking batch at
            # 0.5% of variance is a curiosity, PC1 doing so is a broken experiment.
            if share < 5.0:
                continue

            if technical:
                result.add_finding(
                    "serious",
                    f"{component} accounts for {share:.0f}% of the total variance and "
                    f"is associated with {covariate!r} (q = {row['q']:.2g}), which "
                    f"looks technical rather than biological. This is a batch effect: "
                    f"include {covariate!r} as a covariate in downstream models, or "
                    f"correct for it, before interpreting any differential expression.",
                    column=covariate,
                )
            else:
                result.add_finding(
                    "info",
                    f"{component} accounts for {share:.0f}% of the total variance and "
                    f"tracks {covariate!r} (q = {row['q']:.2g})",
                    column=covariate,
                )

        leading = significant[significant["score"] == "PC1"]
        if leading.empty and len(variance_ratio) and variance_ratio[0] > 0.3:
            result.add_finding(
                "warning",
                f"PC1 accounts for {100.0 * variance_ratio[0]:.0f}% of the variance "
                f"but is not explained by any supplied covariate, so the dominant "
                f"source of variation in this cohort is unmeasured",
            )

    # -- Figures --------------------------------------------------------------

    def _add_figures(
        self,
        result: AnalysisResult,
        table: pd.DataFrame,
        names: list[str],
        marginal: pd.DataFrame,
        scores: np.ndarray,
        variance_ratio: np.ndarray,
        metadata: pd.DataFrame,
        ctx: RunContext,
    ) -> None:
        """Attach the covariate figures."""
        if not ctx.config.plotting.enabled:
            return
        cfg = ctx.config.plotting

        result.add_figure(
            "pc_covariate_heatmap",
            mrna_plots.plot_pc_covariate_heatmap(table, names, cfg),
            "Association between each principal component and each covariate, as "
            "−log10(q). Darker means more strongly associated; the dashed contour is "
            "the significance threshold.",
        )
        result.add_figure(
            "variance_partition",
            mrna_plots.plot_variance_partition(marginal, cfg),
            "Marginal variance explained per covariate for the leading components. "
            "Bars may total more than 100% where covariates are confounded — that "
            "overlap is the point of the figure.",
        )
        result.add_figure(
            "pc_by_covariate",
            mrna_plots.plot_pc_by_covariate(scores, variance_ratio, metadata, table, cfg),
            "The most strongly associated principal component, broken down by its "
            "covariate.",
        )
