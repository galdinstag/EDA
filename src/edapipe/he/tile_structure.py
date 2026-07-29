"""Tile clusters and neighbourhoods: what kinds of tile the cohort contains.

The outlier section ranks tiles individually. This one groups them, which answers a
question ranking cannot: *is there a whole class of bad tiles?* A small cluster with a
high mean outlier score drawn almost entirely from one slide is a slide-specific artifact
class -- background, a pen stroke, a focus band -- and is dealt with as a class rather
than tile by tile.

Two deliberate constraints:

**Tiles are partitioned by mini-batch k-means, never hierarchical linkage.** The
condensed distance array that :func:`~edapipe.stats.clustering.cluster_features` needs is
quadratic in the number of items: fine for a few hundred embedding dimensions, and
roughly ten gigabytes at fifty thousand tiles, before the superlinear linkage cost.

**Tile-by-tile correlation is off by default.** The neighbour graph the outlier score
already built answers "which tiles resemble which" more cheaply, more interpretably, and
without a subsample. When it is switched on, see :meth:`_tile_correlation` for the two
guards that keep it from becoming a thirty-gigabyte allocation.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from edapipe.core.analyzer import BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.result import AnalysisResult
from edapipe.utils.memory import matrix_bytes

__all__ = ["TileStructureAnalyzer"]

logger = logging.getLogger(__name__)


class TileStructureAnalyzer(BaseAnalyzer):
    """Groups of similar tiles, and how typical each tile's neighbourhood is."""

    name = "he_tile_structure"
    title = "Tile clusters and neighbourhood"
    description = (
        "Tiles grouped by their embedding, so a whole class of bad tiles can be seen as "
        "a class. A small cluster with a high mean outlier score, concentrated on one "
        "slide, is an artifact type rather than a tissue type -- and is excluded as a "
        "block rather than tile by tile."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        cfg = ctx.config.he

        scores = ctx.get("pca_scores")
        if scores is None:
            result.add_finding(
                "warning",
                "the principal-component representation was unavailable, so tiles could "
                "not be grouped",
            )
            return result

        tile_scores: pd.DataFrame | None = ctx.get("tile_scores")
        slides: pd.Series = ctx.get("slides")
        index = dataset.frame.index

        if len(index) < 50:
            result.add_finding(
                "info",
                f"only {len(index)} tiles, too few to partition into meaningful groups",
            )
            return result

        labels = self._cluster(scores, cfg, ctx, result)
        if labels is None:
            return result

        profile = self._profile(labels, index, tile_scores, slides, ctx)
        self._add_tables(result, profile, labels, cfg)
        self._neighbourhood(result, ctx, index, tile_scores)

        if cfg.tile_corr:
            self._tile_correlation(result, dataset, ctx, cfg)
        else:
            result.note(
                "the explicit tile-by-tile correlation matrix was not computed "
                "(he.tile_corr is off): the neighbour graph built for the outlier score "
                "already reports which tiles resemble which, without needing a subsample"
            )

        self._emit_findings(result, profile, slides)

        result.artifacts["tile_clusters"] = pd.Series(labels, index=index, name="cluster")
        result.artifacts["cluster_profile"] = profile
        self._add_figures(result, profile, pd.Series(labels, index=index), ctx)
        return result

    # -- Clustering -----------------------------------------------------------

    def _cluster(self, scores, cfg, ctx, result) -> np.ndarray | None:
        """Partition tiles with mini-batch k-means on the component scores."""
        from sklearn.cluster import MiniBatchKMeans

        k = max(2, min(cfg.n_tile_clusters, scores.shape[0] // 10))
        if k < cfg.n_tile_clusters:
            result.note(
                f"{k} tile clusters were used rather than the requested "
                f"{cfg.n_tile_clusters}: there are too few tiles to support more"
            )
        try:
            model = MiniBatchKMeans(
                n_clusters=k,
                random_state=ctx.random_state,
                n_init=3,
                batch_size=1024,
            )
            labels = model.fit_predict(scores)
        except ValueError as error:  # pragma: no cover - defensive
            result.add_finding("warning", f"tile clustering failed: {error}")
            return None

        result.note(
            f"tiles were partitioned by mini-batch k-means into {k} groups, not by "
            f"hierarchical linkage: at {scores.shape[0]:,} tiles the condensed distance "
            f"array alone would need "
            f"{matrix_bytes(scores.shape[0], scores.shape[0], np.float64) / 2**30:.1f} GiB"
        )
        return labels

    def _profile(self, labels, index, tile_scores, slides, ctx) -> pd.DataFrame:
        """One row per cluster: size, outlier score, slide concentration."""
        frame = pd.DataFrame({"cluster": labels}, index=index)
        frame["slide"] = slides.reindex(index).to_numpy()
        if tile_scores is not None and "outlier_score" in tile_scores:
            frame["score"] = tile_scores["outlier_score"].reindex(index).to_numpy()
            frame["flagged"] = tile_scores["flagged"].reindex(index).to_numpy()
        norms = ctx.get("tile_norms")
        if norms is not None:
            frame["norm"] = norms.reindex(index).to_numpy()

        grouped = frame.groupby("cluster", observed=True)
        profile = pd.DataFrame({"tiles": grouped.size()})
        if "score" in frame:
            profile["mean score"] = grouped["score"].mean()
            profile["flagged (%)"] = 100.0 * grouped["flagged"].mean()
        if "norm" in frame:
            profile["mean norm"] = grouped["norm"].mean()

        # Slide concentration: a cluster drawn from one slide is a processing artifact
        # far more often than a tissue type, which appears on every slide.
        dominant = grouped["slide"].agg(lambda s: s.value_counts().index[0])
        purity = grouped["slide"].agg(lambda s: s.value_counts().iloc[0] / len(s))
        profile["dominant slide"] = dominant
        profile["slide purity (%)"] = 100.0 * purity
        profile.index.name = "cluster"
        return profile

    # -- Neighbourhood --------------------------------------------------------

    def _neighbourhood(self, result, ctx, index, tile_scores) -> None:
        """Summarise each tile's distance to its nearest neighbours."""
        graph = ctx.get("knn_graph")
        if graph is None:
            result.note(
                "no neighbour graph was published by the outlier step, so the "
                "neighbourhood summary was skipped"
            )
            return
        _indices, distances = graph
        if distances is None:
            return

        mean_distance = distances.mean(axis=1)
        nearest = distances[:, 0]
        table = pd.DataFrame(
            {
                "nearest neighbour distance": nearest,
                "mean neighbour distance": mean_distance,
            },
            index=index,
        )
        if tile_scores is not None and "outlier_score" in tile_scores:
            table["outlier score"] = tile_scores["outlier_score"].reindex(index).to_numpy()

        result.add_table(
            "neighbour_summary",
            table.sort_values("mean neighbour distance", ascending=False).head(25),
            caption=(
                "The 25 tiles furthest from their own neighbours. A tile whose nearest "
                "neighbours are all distant resembles nothing else in the cohort, which "
                "is an outlier signal independent of the consensus score."
            ),
            max_rows=25,
        )

    def _tile_correlation(self, result, dataset, ctx, cfg) -> None:
        """Explicit tile-by-tile correlation, with both guards that make it survivable.

        Two separate hazards, and each needs its own guard:

        *The matrix.* A dense ``(n_tiles, n_tiles)`` correlation is quadratic, and
        extracting its upper triangle allocates two more index arrays of the same length
        again -- tens of gigabytes at fifty thousand tiles. ``max_features_dense=0``
        forces the blocked path, which never materialises it.

        *The pair list.* The blocked path is only bounded if the threshold is high: it
        keeps every pair above it, so a low floor rebuilds the whole matrix as a list of
        pairs, block by block. Tiles from one slide are mutually highly correlated, so
        the floor has to be near 1.
        """
        from edapipe.stats.corr_blocked import compute_correlation

        index = dataset.frame.index
        subset = index
        if len(index) > cfg.tile_corr_max_tiles:
            rng = np.random.default_rng(ctx.random_state)
            chosen = np.sort(rng.choice(len(index), size=cfg.tile_corr_max_tiles, replace=False))
            subset = index[chosen]
            result.note(
                f"the tile-by-tile correlation used a random sample of "
                f"{len(subset):,} of {len(index):,} tiles "
                f"(raise he.tile_corr_max_tiles to widen it)"
            )

        values = dataset.frame.loc[subset].to_numpy(dtype=np.float32).T
        outcome = compute_correlation(
            [str(t) for t in subset],
            values,
            method=ctx.config.mrna.sample_corr_method,
            max_features_dense=0,
            threshold=cfg.tile_corr_threshold,
            top_k=cfg.tile_corr_top_k,
            block_memory_mb=ctx.config.correlation.block_memory_mb,
            memory_budget=ctx.memory_budget,
            progress=ctx.progress,
        )
        result.note(
            f"tile-by-tile correlation used the {outcome.path} path with a |r| floor of "
            f"{cfg.tile_corr_threshold:g}; the full matrix was never materialised, and "
            f"each tile's {cfg.tile_corr_top_k} strongest neighbours were kept regardless "
            f"of the floor"
        )

        if outcome.neighbour_r is not None:
            best = np.nanmax(np.abs(outcome.neighbour_r), axis=1)
            result.add_table(
                "tile_correlation_neighbours",
                pd.DataFrame(
                    {"strongest neighbour |r|": best},
                    index=pd.Index(outcome.names, name="tile_id"),
                )
                .sort_values("strongest neighbour |r|")
                .head(25),
                caption=(
                    "Tiles whose most similar neighbour is least similar: the tiles that "
                    "resemble the rest of the cohort least."
                ),
                max_rows=25,
            )
        result.artifacts["tile_correlation"] = outcome

    # -- Output ---------------------------------------------------------------

    def _add_tables(self, result, profile, labels, cfg) -> None:
        result.summary = {
            "Tile clusters": f"{profile.shape[0]:,}",
            "Largest cluster": f"{int(profile['tiles'].max()):,}",
            "Smallest cluster": f"{int(profile['tiles'].min()):,}",
        }
        if "mean score" in profile:
            worst = profile["mean score"].idxmax()
            result.summary["Most outlying cluster"] = f"{worst} ({profile.loc[worst, 'tiles']:,} tiles)"

        sort_by = "mean score" if "mean score" in profile else "tiles"
        result.add_table(
            "tile_clusters",
            profile.sort_values(sort_by, ascending=False),
            caption=(
                "Tile groups, most outlying first. Read size, mean score and slide purity "
                "together: a small high-scoring group drawn almost entirely from one slide "
                "is an artifact class to exclude wholesale, while a large high-scoring "
                "group is a cohort-wide problem to fix upstream."
            ),
            max_rows=40,
        )

    def _emit_findings(self, result, profile, slides) -> None:
        if "mean score" not in profile:
            result.add_finding(
                "info",
                f"tiles were grouped into {profile.shape[0]} clusters, but no outlier "
                f"score was available to characterise them",
            )
            return

        median_score = float(profile["mean score"].median())
        suspicious = profile[
            (profile["slide purity (%)"] >= 90.0) & (profile["mean score"] > median_score)
        ]
        if len(suspicious) and slides.unique().size > 1:
            worst = suspicious["mean score"].idxmax()
            row = suspicious.loc[worst]
            result.add_finding(
                "serious",
                f"cluster {worst} is {row['slide purity (%)']:.0f}% from slide "
                f"{row['dominant slide']} and sits above the median outlier score "
                f"({row['mean score']:.3f}) across {int(row['tiles']):,} tiles. A group "
                f"that appears on one slide only is a slide-specific artifact class, not "
                f"a tissue class -- consider excluding it as a block",
                column=str(row["dominant slide"]),
            )
        else:
            result.add_finding(
                "info",
                f"tiles formed {profile.shape[0]} groups, none of which is both "
                f"slide-specific and unusually outlying; the groups look like tissue "
                f"types rather than artifact classes",
            )

    def _add_figures(self, result, profile, labels, ctx) -> None:
        if not ctx.config.plotting.enabled:
            return
        from edapipe.plotting import he_plots

        cfg = ctx.config.plotting
        result.add_figure(
            "cluster_profile",
            he_plots.plot_cluster_profile(profile, cfg),
            caption="Cluster sizes beside their mean outlier score.",
        )

        embedding = ctx.get("embedding")
        if embedding is not None:
            method = ctx.get("embedding_method") or "embedding"
            shared = embedding.index.intersection(labels.index)
            result.add_figure(
                "cluster_embedding",
                he_plots.plot_cluster_scatter(
                    embedding.loc[shared, "e1"].to_numpy(),
                    embedding.loc[shared, "e2"].to_numpy(),
                    labels.loc[shared].to_numpy(),
                    cfg,
                    xlabel=f"{method} 1",
                    ylabel=f"{method} 2",
                    title=f"Tile clusters in {method} space",
                    random_state=ctx.random_state,
                ),
                caption=(
                    "The same layout as the outlier-score figure, coloured by cluster "
                    "instead. Compare the two: a cluster that lights up in both is an "
                    "artifact class rather than a tissue type."
                ),
            )
        norms = ctx.get("tile_norms")
        slides = ctx.get("slides")
        if norms is not None and slides is not None:
            result.add_figure(
                "norm_by_slide",
                he_plots.plot_norm_by_slide(norms, slides, cfg),
                caption=(
                    "Embedding magnitude per slide. A slide offset from the rest differs "
                    "in staining or exposure, which shifts every one of its tiles."
                ),
            )
