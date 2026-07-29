"""Outlier tiles: the section this mode exists for.

Finds the tiles worth excluding before anything downstream is trained on them, and
gives each one a continuous score so the cutoff stays the analyst's decision rather
than this module's.

The score is a consensus across several multivariate methods -- see
:mod:`edapipe.he.scores` for what each contributes and why no single one suffices. Two
choices here are worth stating up front because they shape how the output should be
read:

**Nothing is flagged by fraction.** A tile is flagged only when several methods
independently place it in their own robust upper tail, so a clean cohort can report no
outliers at all. Any rule that flags a fixed share would report the same 1% whether the
slides were pristine or ruined.

**The full score table leaves the pipeline.** Every tile gets a row, not just the worst
few, because the point of the score is to filter a dataset with it. The report shows a
ranked head; :meth:`~edapipe.core.pipeline.PipelineResult.save_scores` writes all of it.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from edapipe.core.analyzer import BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.result import AnalysisResult
from edapipe.he.scores import compute_ensemble, within_group_percentile
from edapipe.utils.parallel import resolve_n_jobs

__all__ = ["TileOutlierAnalyzer"]

logger = logging.getLogger(__name__)

_ARTIFACT_VOCABULARY = (
    "out-of-focus blur, pen or ink marks, background with no tissue, tissue folds, "
    "bubbles, or scanner banding"
)


class TileOutlierAnalyzer(BaseAnalyzer):
    """Tiles that are unusual as *combinations* of embedding features."""

    name = "he_tile_outliers"
    title = "Outlier tiles and artifact detection"
    description = (
        "A continuous outlier score per tile, combining several multivariate detectors "
        "that fail in different ways. An artifact tile is rarely extreme in any single "
        "embedding dimension -- it is an implausible position in the embedding as a "
        "whole -- so no per-dimension rule can find one. A tile is flagged only when "
        "several methods independently agree, which means a clean cohort can report "
        "nothing rather than a fixed share of its tiles."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        cfg = ctx.config.he

        scores = ctx.get("pca_scores")
        if scores is None:
            result.add_finding(
                "critical",
                "the shared principal-component representation was unavailable, so no "
                "tile could be scored; see the preparation section for why",
            )
            return result

        slides: pd.Series = ctx.get("slides")
        coordinates: pd.DataFrame | None = ctx.get("coordinates")
        tile_norms: pd.Series = ctx.get("tile_norms")
        index = dataset.frame.index

        # The generic multivariate cap does not reach this section, and a reader who
        # knows the package should not have to wonder whether it did.
        result.note(
            f"detection ran on {scores.shape[1]} principal components of the whole "
            f"embedding, not on a variance-selected subset of dimensions, so "
            f"outliers.multivariate_max_features does not apply here"
        )

        ensemble = compute_ensemble(
            scores,
            index,
            methods=tuple(cfg.methods),
            n_neighbors=cfg.n_neighbors,
            knn_metric=cfg.knn_metric,
            max_reference=cfg.knn_max_reference_tiles,
            isolation_n_estimators=cfg.isolation_n_estimators,
            isolation_contamination=cfg.isolation_contamination,
            mahalanobis_alpha=cfg.mahalanobis_alpha,
            extreme_modified_z=cfg.extreme_modified_z,
            min_methods=cfg.min_methods_agreeing,
            max_flagged_fraction=cfg.flag_max_fraction,
            random_state=ctx.random_state,
            n_jobs=resolve_n_jobs(ctx.config.runtime.n_jobs),
        )
        for note in ensemble.notes:
            result.note(note)

        if not ensemble.methods:
            result.add_finding(
                "critical",
                "no outlier method could be computed, so no tile score was produced; "
                "the reasons are listed in the method notes above",
            )
            return result

        frame = self._assemble(ensemble, slides, coordinates, tile_norms, cfg)
        self._add_tables(result, frame, ensemble, slides, cfg)
        self._emit_findings(result, frame, ensemble, slides, cfg)

        result.artifacts["tile_scores"] = frame
        result.artifacts["flagged_tiles"] = ensemble.flagged_tiles
        result.artifacts["mahalanobis_threshold"] = ensemble.mahalanobis_cutoff
        result.artifacts["method_columns"] = list(ensemble.methods)
        if ensemble.neighbour_indices is not None:
            result.artifacts["knn_graph"] = (
                ensemble.neighbour_indices,
                ensemble.neighbour_distances,
            )
        ctx.publish("tile_scores", frame)
        if "knn_graph" in result.artifacts:
            ctx.publish("knn_graph", result.artifacts["knn_graph"])

        self._add_figures(result, frame, ensemble, scores, ctx)
        return result

    # -- Assembly -------------------------------------------------------------

    def _assemble(
        self,
        ensemble,
        slides: pd.Series,
        coordinates: pd.DataFrame | None,
        tile_norms: pd.Series,
        cfg,
    ) -> pd.DataFrame:
        """Build the exported per-tile frame, context columns first."""
        frame = pd.DataFrame(index=ensemble.frame.index)
        frame.index.name = ensemble.frame.index.name or "tile_id"

        frame["slide"] = slides.reindex(frame.index).to_numpy()
        if coordinates is not None:
            frame["x"] = coordinates["x"].reindex(frame.index).to_numpy()
            frame["y"] = coordinates["y"].reindex(frame.index).to_numpy()
        frame["tile_norm"] = tile_norms.reindex(frame.index).to_numpy()

        frame = frame.join(ensemble.frame)

        if cfg.per_slide_scores and slides.unique().size > 1:
            # Ranked inside its own slide, so a slide with unusual staining cannot push
            # every one of its tiles to the top of a pooled ranking.
            frame["outlier_score_within_slide"] = within_group_percentile(
                frame["outlier_score"], frame["slide"]
            )
        return frame

    def _add_tables(self, result: AnalysisResult, frame, ensemble, slides, cfg) -> None:
        n_flagged = int(frame["flagged"].sum())
        share = n_flagged / max(len(frame), 1)
        result.summary = {
            "Tiles scored": f"{len(frame):,}",
            "Methods combined": f"{len(ensemble.methods)}",
            "Flagged tiles": f"{n_flagged:,}",
            "Flagged share": f"{100.0 * share:.2f}%",
            "Median score": f"{frame['outlier_score'].median():.3f}",
        }

        worst = frame.sort_values("outlier_score", ascending=False).head(cfg.top_tiles)
        result.add_table(
            "worst_tiles",
            worst,
            caption=(
                f"The {len(worst)} tiles with the highest consensus score, worst first. "
                f"'driven_by' names the method that ranked each highest, which is the "
                f"quickest read on what kind of artifact it might be. The complete table "
                f"for every tile is exported separately, not truncated to this."
            ),
            max_rows=cfg.top_tiles,
        )

        agreement = ensemble.agreement()
        if not agreement.empty:
            result.add_table(
                "method_agreement",
                agreement,
                caption=(
                    "Spearman correlation between the methods' percentile ranks. Read this "
                    "before trusting the consensus: values near 1 throughout mean the "
                    "methods are one method with extra runtime, while values near 0 mean "
                    "they disagree about what is anomalous and the flag list is a "
                    "shortlist rather than a conclusion."
                ),
            )

        if slides.unique().size > 1:
            grouped = frame.groupby("slide", observed=True)
            by_slide = pd.DataFrame(
                {
                    "tiles": grouped.size(),
                    "flagged": grouped["flagged"].sum().astype(int),
                    "flagged (%)": 100.0 * grouped["flagged"].mean(),
                    "median score": grouped["outlier_score"].median(),
                }
            ).sort_values("flagged (%)", ascending=False)
            by_slide.index.name = "slide"
            result.add_table(
                "flagged_by_slide",
                by_slide,
                caption=(
                    "Flag rate per slide. One slide holding most of the flagged tiles is a "
                    "slide-level problem -- staining, focus, or handling -- rather than "
                    "scattered tile-level artifacts."
                ),
                max_rows=40,
            )

    # -- Findings -------------------------------------------------------------

    def _emit_findings(self, result: AnalysisResult, frame, ensemble, slides, cfg) -> None:
        n_flagged = int(frame["flagged"].sum())
        share = n_flagged / max(len(frame), 1)

        if n_flagged == 0:
            result.add_finding(
                "info",
                "no tile was called extreme by the required number of methods, so no "
                "artifacts were detected. The flag rule is robust rather than a fixed "
                "share, so this is a real result and not an empty quota",
            )
        else:
            worst = frame.sort_values("outlier_score", ascending=False).head(5)
            drivers = frame.loc[frame["flagged"], "driven_by"].value_counts()
            result.add_finding(
                "serious" if share > 0.02 else "warning",
                f"{n_flagged:,} tile(s) ({100.0 * share:.2f}%) were flagged as outliers, "
                f"most often by {drivers.index[0]}. Worst: "
                f"{', '.join(str(t) for t in worst.index)}. Inspect these for "
                f"{_ARTIFACT_VOCABULARY}",
            )

        if share > 0.20:
            result.add_finding(
                "serious",
                f"{100.0 * share:.0f}% of tiles were flagged. At that scale this is not a "
                f"set of stray artifacts but a property of the cohort -- a tiling that "
                f"included background, or a systematic acquisition problem -- and it "
                f"should be resolved upstream rather than filtered here",
            )

        agreement = ensemble.agreement()
        if len(agreement) >= 2:
            off_diagonal = agreement.to_numpy()[~np.eye(len(agreement), dtype=bool)]
            typical = float(np.nanmedian(np.abs(off_diagonal)))
            if typical < 0.3:
                result.add_finding(
                    "warning",
                    f"the detectors agree only weakly (median pairwise |rho| = "
                    f"{typical:.2f}), so they are ranking different tiles as anomalous. "
                    f"Treat the flag list as a shortlist to review, not a conclusion",
                )
            elif typical > 0.95:
                result.add_finding(
                    "info",
                    f"the detectors agree almost perfectly (median pairwise |rho| = "
                    f"{typical:.2f}), so the consensus is effectively one method; the "
                    f"ensemble is costing runtime without adding a view",
                )

        if slides.unique().size > 1 and n_flagged:
            rates = frame.groupby("slide", observed=True)["flagged"].mean()
            median_rate = float(rates.median())
            if median_rate > 0:
                excessive = rates[rates > 3 * median_rate]
                if len(excessive):
                    result.add_finding(
                        "warning",
                        f"{len(excessive)} slide(s) have a flag rate more than three times "
                        f"the cohort median ({', '.join(f'{s}: {100 * r:.1f}%' for s, r in excessive.head(3).items())}). "
                        f"Check the slide-effects section: a whole-slide difference can "
                        f"raise every one of its tiles, in which case the within-slide "
                        f"score column is the one to trust",
                        column=str(excessive.index[0]),
                    )

    # -- Figures --------------------------------------------------------------

    def _add_figures(self, result: AnalysisResult, frame, ensemble, scores, ctx) -> None:
        if not ctx.config.plotting.enabled:
            return
        from edapipe.plotting import he_plots, outlier_plots

        cfg = ctx.config.plotting
        flagged = frame["flagged"].to_numpy()
        threshold = (
            float(frame.loc[flagged, "outlier_score"].min()) if flagged.any() else float("nan")
        )

        result.add_figure(
            "score_distribution",
            he_plots.plot_score_distribution(
                frame["outlier_score"].to_numpy(), threshold, cfg
            ),
            caption=(
                "Consensus score across all tiles, with the lowest flagged score marked. "
                "A long thin right tail is the signature of a few genuine artifacts; a "
                "second mode is the signature of a whole class of them, most often "
                "background."
            ),
        )

        result.add_figure(
            "score_pca_scatter",
            he_plots.plot_score_scatter(
                scores[:, 0],
                scores[:, 1] if scores.shape[1] > 1 else np.zeros(len(scores)),
                frame["outlier_score"].to_numpy(),
                cfg,
                xlabel="PC1",
                ylabel="PC2",
                title="Tiles in principal-component space, coloured by outlier score",
                random_state=ctx.random_state,
            ),
            caption=(
                "High-scoring tiles forming their own region are a coherent artifact "
                "class; high-scoring tiles scattered through the main cloud are "
                "borderline individual tiles."
            ),
        )

        # The non-linear layout separates distinct artifact classes that the two leading
        # components can leave overlapping, so it is worth both figures when available.
        embedding = ctx.get("embedding")
        if embedding is not None:
            method = ctx.get("embedding_method") or "embedding"
            shared = embedding.index.intersection(frame.index)
            result.add_figure(
                "score_embedding_scatter",
                he_plots.plot_score_scatter(
                    embedding.loc[shared, "e1"].to_numpy(),
                    embedding.loc[shared, "e2"].to_numpy(),
                    frame.loc[shared, "outlier_score"].to_numpy(),
                    cfg,
                    xlabel=f"{method} 1",
                    ylabel=f"{method} 2",
                    title=f"Tiles in {method} space, coloured by outlier score",
                    random_state=ctx.random_state,
                ),
                caption=(
                    f"The same tiles laid out by {method}, which separates distinct groups "
                    f"more readably than the leading two components. A compact "
                    f"high-scoring island is an artifact class; scattered high scores are "
                    f"individual borderline tiles."
                ),
            )

        if "mahalanobis" in ensemble.methods:
            result.add_figure(
                "mahalanobis",
                outlier_plots.plot_mahalanobis(
                    frame["mahalanobis"].to_numpy(), ensemble.mahalanobis_cutoff, cfg
                ),
                caption=(
                    "Mahalanobis distance against tile order, and its distribution. Tiles "
                    "are usually written in raster order, so a drift or a step in the left "
                    "panel is spatial rather than incidental. The dashed line is a "
                    "chi-squared reference, not the flag rule: embeddings are not "
                    "multivariate normal and it over-flags."
                ),
            )

        agreement = ensemble.agreement()
        if len(agreement) >= 2:
            result.add_figure(
                "method_agreement",
                he_plots.plot_method_agreement(agreement, cfg),
                caption="Rank agreement between detectors. Low values mean the ensemble is doing real work.",
            )
