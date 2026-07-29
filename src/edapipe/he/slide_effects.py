"""Slide-level structure: whether the embedding is describing tissue or processing.

This section decides how much the rest of the report is worth. If the dominant axis of
variation across tiles is *which slide they came from*, then the embedding is largely
recording staining, scanner and handling differences, and a pooled outlier score is
ranking slides rather than finding artifacts. The remedy is already computed -- the
within-slide score column -- but only a reader who knows to use it will.

The machinery is the same as the mRNA covariate section, applied to tiles instead of
samples: every principal component tested against every covariate with FDR control, and
a two-tier variance partition. What differs is one guard. Slide count is unbounded here
in a way sample-level batch labels are not, and a few hundred slides one-hot encoded
makes the sequential design unusably wide, so above a threshold a correlation ratio
replaces it.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from edapipe.core.analyzer import BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.result import AnalysisResult
from edapipe.stats.association import correlation_ratio
from edapipe.stats.linear import (
    associate_scores_with_covariates,
    marginal_variance_explained,
    sequential_variance_explained,
)
from edapipe.stats.multiple_testing import benjamini_hochberg
from edapipe.stats.outlier_multivariate import mahalanobis_distances
from edapipe.stats.outlier_rules import modified_zscore_outliers

__all__ = ["SlideEffectAnalyzer"]

logger = logging.getLogger(__name__)

_MIN_SLIDES_FOR_OUTLIER_TEST = 5
"""Slides needed before one can be called unusual relative to the others.

With four slides the "cohort" a slide is being compared against is three slides, and
whichever is furthest out will look like an outlier whatever the data.
"""


class SlideEffectAnalyzer(BaseAnalyzer):
    """Whether slide identity, not tissue, drives the embedding."""

    name = "he_slide_effects"
    title = "Slide effects and batch structure"
    description = (
        "Every principal component tested against slide identity and any other tile "
        "covariate, FDR-corrected, plus a two-tier variance partition. This is the "
        "section that says whether the tile scores describe tissue or processing: if "
        "slide explains most of the leading component, the pooled outlier score is "
        "ranking slides and the within-slide column is the one to use."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        cfg = ctx.config.he

        scores = ctx.get("pca_scores")
        if scores is None:
            result.add_finding(
                "warning",
                "the principal-component representation was unavailable, so slide effects "
                "were not assessed",
            )
            return result

        slides: pd.Series = ctx.get("slides")
        index = dataset.frame.index
        covariates = self._build_covariates(dataset, slides, index)

        if covariates.shape[1] == 0:
            result.add_finding(
                "info",
                "no slide identifier or tile covariate was available, so no batch "
                "structure could be assessed (set he.slide_column, or supply metadata)",
            )
            return result

        n_components = min(ctx.config.he.n_components, scores.shape[1], 10)
        names = [f"PC{i + 1}" for i in range(n_components)]
        block = scores[:, :n_components]

        associations = self._associate(block, names, covariates, result)
        self._variance(block, names, covariates, result, cfg)
        self._slide_summary(result, slides, ctx, cfg)
        self._slide_outliers(result, scores, slides, ctx, cfg)
        self._emit_findings(result, associations, slides, ctx)

        result.artifacts["pc_associations"] = associations
        self._add_figures(result, block, names, covariates, associations, ctx)
        return result

    # -- Inputs ---------------------------------------------------------------

    def _build_covariates(self, dataset, slides: pd.Series, index) -> pd.DataFrame:
        """Assemble slide identity plus any usable tile metadata."""
        frame = pd.DataFrame(index=index)
        if slides is not None and slides.unique().size > 1:
            frame["slide"] = slides.reindex(index).to_numpy()

        metadata = dataset.metadata
        if metadata is None:
            return frame

        slide_values = frame.get("slide")
        for column in metadata.columns:
            series = metadata[column]
            n_levels = series.nunique(dropna=True)
            # Skip constants and per-tile identifiers: neither can be associated with
            # anything, and an identifier one-hots into thousands of columns.
            if n_levels < 2 or n_levels >= len(index):
                continue
            if column in frame:
                continue
            # Skip the column the slide ID was taken from. Comparing values rather than
            # names because the column may be called anything; testing it twice would
            # double-count slide identity in the FDR grid and report it as an
            # independent covariate on top of itself.
            if slide_values is not None and series.astype(str).equals(
                slide_values.astype(str).rename(column)
            ):
                continue
            frame[column] = series.to_numpy()
        return frame

    # -- Analyses -------------------------------------------------------------

    def _associate(self, block, names, covariates, result) -> pd.DataFrame:
        """Test every component against every covariate, FDR-corrected."""
        table = associate_scores_with_covariates(block, names, covariates)
        if table.empty:
            result.note("no covariate was testable against the principal components")
            return table

        table["q"] = benjamini_hochberg(table["p"].to_numpy())
        table = table.sort_values("q")
        result.add_table(
            "pc_associations",
            table,
            caption=(
                "Each component against each covariate. Only q-values are reported: this "
                "is a grid of tests, so uncorrected p-values would be misleading by "
                "construction."
            ),
            max_rows=40,
        )
        return table

    def _variance(self, block, names, covariates, result, cfg) -> None:
        """The two-tier variance partition, or its cheap substitute for many slides."""
        n_slides = covariates["slide"].nunique() if "slide" in covariates else 0
        if n_slides > cfg.max_slide_levels:
            # One-hot encoding hundreds of slides makes the design wider than it is
            # tall. The correlation ratio measures the same between-group share in O(n).
            shares = {
                name: 100.0 * correlation_ratio(covariates["slide"], pd.Series(block[:, i])) ** 2
                for i, name in enumerate(names)
            }
            result.add_table(
                "slide_variance_share",
                pd.DataFrame(
                    {"variance explained by slide (%)": pd.Series(shares)},
                ).rename_axis("component"),
                caption=(
                    "Share of each component's variance lying between slides rather than "
                    "within them, from a correlation ratio."
                ),
                max_rows=20,
            )
            result.note(
                f"{n_slides} slides exceed he.max_slide_levels={cfg.max_slide_levels}, so "
                f"the regression-based variance partition was replaced by a correlation "
                f"ratio, which measures the same between-slide share without a "
                f"{n_slides}-column design matrix"
            )
            return

        marginal = marginal_variance_explained(block, names, covariates)
        if not marginal.empty:
            result.add_table(
                "variance_marginal",
                marginal,
                caption=(
                    "MARGINAL variance explained (%), one covariate at a time. These do "
                    "not partition the variance and can sum past 100%: that overlap is "
                    "exactly what confounding looks like."
                ),
                max_rows=20,
            )

        sequential, order = sequential_variance_explained(block, names, covariates)
        if not sequential.empty:
            result.add_table(
                "variance_sequential",
                sequential,
                caption=(
                    f"SEQUENTIAL (Type-I) variance explained (%), a true partition that "
                    f"sums to at most 100% but depends on term order. Order used: "
                    f"{', '.join(order)}."
                ),
                max_rows=20,
            )

    def _slide_summary(self, result, slides, ctx, cfg) -> None:
        """Per-slide tile counts, scores and flag rates."""
        if slides is None or slides.unique().size < 2:
            return
        tile_scores: pd.DataFrame | None = ctx.get("tile_scores")
        table = pd.DataFrame({"tiles": slides.value_counts()})
        if tile_scores is not None and "outlier_score" in tile_scores:
            grouped = tile_scores.groupby("slide", observed=True)
            table["median score"] = grouped["outlier_score"].median()
            table["flagged (%)"] = 100.0 * grouped["flagged"].mean()
        norms = ctx.get("tile_norms")
        if norms is not None:
            table["mean norm"] = norms.groupby(slides, observed=True).mean()
        table.index.name = "slide"

        undersized = int((table["tiles"] < cfg.min_tiles_per_slide).sum())
        if undersized:
            result.note(
                f"{undersized} slide(s) contribute fewer than {cfg.min_tiles_per_slide} "
                f"tiles; their per-slide statistics rest on very little data"
            )
        result.add_table(
            "slide_summary",
            table.sort_values("tiles", ascending=False),
            caption="Per-slide tile counts, outlier scores and embedding magnitude.",
            max_rows=40,
        )

    def _slide_outliers(self, result, scores, slides, ctx, cfg) -> None:
        """Find whole slides that sit apart from the cohort."""
        if slides is None or slides.nunique() < _MIN_SLIDES_FOR_OUTLIER_TEST:
            if slides is not None and slides.unique().size > 1:
                result.note(
                    f"the slide-level outlier test needs at least "
                    f"{_MIN_SLIDES_FOR_OUTLIER_TEST} slides and there are "
                    f"{slides.nunique()}; with fewer, whichever slide is furthest out "
                    f"looks unusual whatever the data"
                )
            return

        frame = pd.DataFrame(scores, index=slides.index)
        centroids = frame.groupby(slides, observed=True).mean()
        # A slide is one observation here, so the dimensionality has to come down
        # further still: a covariance over 50 components needs more than 50 slides.
        usable = min(centroids.shape[1], max(2, centroids.shape[0] // 3))
        distances, _cutoff = mahalanobis_distances(
            centroids.iloc[:, :usable].to_numpy(dtype=np.float64), alpha=cfg.mahalanobis_alpha
        )
        if distances is None:
            return

        mask = modified_zscore_outliers(distances, 3.0)
        flagged = (
            mask.mask & (mask.scores > 0) if mask.scores is not None else np.zeros(len(distances), bool)
        )
        table = pd.DataFrame(
            {"distance from cohort centre": distances, "unusual": flagged},
            index=centroids.index,
        ).sort_values("distance from cohort centre", ascending=False)
        table.index.name = "slide"
        result.add_table(
            "slide_outliers",
            table,
            caption=(
                f"Each slide's mean position, as a distance from the cohort centre over "
                f"{usable} components. A slide flagged here differs as a whole -- staining, "
                f"scanner or fixation -- rather than containing bad tiles."
            ),
            max_rows=40,
        )
        result.artifacts["slide_outliers"] = table
        if flagged.any():
            named = ", ".join(str(s) for s in table.index[table["unusual"]][:5])
            result.add_finding(
                "serious",
                f"{int(flagged.sum())} slide(s) sit apart from the cohort as a whole "
                f"({named}). Their tiles are not individually defective; the slide "
                f"differs, so a pooled comparison across slides will be biased by it",
                column=str(table.index[table["unusual"]][0]),
            )

    # -- Findings -------------------------------------------------------------

    def _emit_findings(self, result, associations, slides, ctx) -> None:
        if associations.empty:
            return

        alpha = ctx.config.he.covariate_fdr_alpha
        significant = associations[associations["q"] < alpha]
        result.summary = {
            "Slides": f"{slides.nunique():,}" if slides is not None else "1",
            "Covariates tested": f"{associations['covariate'].nunique():,}",
            "Associations (q<0.05)": f"{len(significant):,}",
        }

        slide_rows = associations[associations["covariate"] == "slide"]
        leading = slide_rows[slide_rows["score"] == "PC1"]
        if not leading.empty and float(leading["q"].iloc[0]) < 0.01:
            effect = float(leading["effect_size"].iloc[0])
            result.add_finding(
                "serious",
                f"PC1 is associated with slide identity (q = {float(leading['q'].iloc[0]):.2g}, "
                f"effect size {effect:.2f}): the strongest axis of variation across tiles is "
                f"which slide they came from, not what tissue they show. The pooled "
                f"outlier score therefore partly ranks slides -- use the "
                f"'outlier_score_within_slide' column instead, and normalise stain or "
                f"scanner differences before comparing tiles across slides",
                column="slide",
            )
        elif not slide_rows.empty and slide_rows["q"].min() >= alpha:
            result.add_finding(
                "info",
                "no principal component is associated with slide identity, so the "
                "embedding is not dominated by between-slide processing differences and "
                "the pooled outlier score is comparable across slides",
            )

        other = significant[significant["covariate"] != "slide"]
        if len(other):
            worst = other.iloc[0]
            result.add_finding(
                "info",
                f"{other['covariate'].nunique()} non-slide covariate(s) are associated "
                f"with a component, strongest {worst['covariate']} on {worst['score']} "
                f"(q = {worst['q']:.2g})",
                column=str(worst["covariate"]),
            )

    def _add_figures(self, result, block, names, covariates, associations, ctx) -> None:
        if not ctx.config.plotting.enabled:
            return
        from edapipe.plotting import mrna_plots

        cfg = ctx.config.plotting
        if not associations.empty:
            result.add_figure(
                "pc_covariate_heatmap",
                mrna_plots.plot_pc_covariate_heatmap(associations, names, cfg),
                caption=(
                    "Strength of association between each component and each covariate, as "
                    "-log10(q). A bright 'slide' column means processing, not biology."
                ),
            )
        variance = ctx.get("pca_variance_ratio")
        if variance is not None and not associations.empty:
            result.add_figure(
                "pc_by_covariate",
                mrna_plots.plot_pc_by_covariate(block, variance, covariates, associations, cfg),
                caption="The most strongly associated component plotted against its covariate.",
            )
