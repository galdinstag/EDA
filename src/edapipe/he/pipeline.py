"""The H&E entry point.

Mirrors :class:`~edapipe.mrna.pipeline.MRNAReport`, minus one piece of machinery it
does not need: the mRNA path swaps the active dataset between steps because its QC must
see raw counts while later steps see normalised values. There is no equivalent split
here -- every H&E step reads the same tile matrix -- so the loop stays simple.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd

from edapipe.config import EDAConfig
from edapipe.core.analyzer import Analyzer, RunContext
from edapipe.core.pipeline import Pipeline, PipelineResult
from edapipe.he.tiles import TileMatrix

__all__ = ["HEReport", "he_steps"]

logger = logging.getLogger(__name__)

HOISTED_ARTIFACTS: tuple[str, ...] = (
    "pca_scores",
    "pca_variance_ratio",
    "slides",
    "coordinates",
    "tile_norms",
    "tile_scores",
    "knn_graph",
)
"""Artifacts republished under their bare names for the steps that follow.

The pipeline already namespaces every artifact as ``"<step>.<name>"``. These are the
cross-step ones, listed here rather than inline so adding a step that produces a shared
artifact is an edit to a named constant.
"""


def he_steps() -> list[Analyzer]:
    """Return the H&E analysis steps in report order.

    The outlier section comes second, straight after preparation: it is the answer the
    mode exists to produce, and everything after it is context for reading it.
    """
    from edapipe.he.feature_structure import HEFeatureStructureAnalyzer
    from edapipe.he.prepare import HEPreparation
    from edapipe.he.slide_effects import SlideEffectAnalyzer
    from edapipe.he.spatial import SpatialAnalyzer
    from edapipe.he.tile_outliers import TileOutlierAnalyzer
    from edapipe.he.tile_structure import TileStructureAnalyzer

    return [
        HEPreparation(),
        TileOutlierAnalyzer(),
        TileStructureAnalyzer(),
        SpatialAnalyzer(),
        SlideEffectAnalyzer(),
        HEFeatureStructureAnalyzer(),
    ]


class HEReport:
    """Analyse an H&E tile-embedding matrix and render a report.

    Parameters
    ----------
    features:
        ``n_tiles x n_features``. Rows are tiles.
    metadata:
        Per-tile annotations indexed by tile ID: slide, coordinates, covariates.
    config:
        An :class:`~edapipe.config.EDAConfig` or a plain nested dict.
    slide_column, coordinate_columns:
        Override the corresponding auto-detection. Equivalent to setting
        ``he.slide_column`` / ``he.coordinate_columns``.
    include_generic:
        Also run the six generic analyzers over the feature matrix. Off by default
        because they are the expensive ones and say little about an embedding: per-column
        distribution fitting across hundreds of latent dimensions is not a useful output.

    Examples
    --------
    >>> report = HEReport(features, metadata=tiles).run()   # doctest: +SKIP
    >>> report.save("he.html")                              # doctest: +SKIP
    >>> report.save_scores("tile_scores.csv")               # doctest: +SKIP
    """

    def __init__(
        self,
        features: pd.DataFrame,
        metadata: pd.DataFrame | None = None,
        *,
        config: EDAConfig | dict[str, Any] | None = None,
        slide_column: str | None = None,
        coordinate_columns: tuple[str, ...] | None = None,
        name: str = "tiles",
        include_generic: bool = False,
    ) -> None:
        self.config = config if isinstance(config, EDAConfig) else EDAConfig.from_dict(config)
        cfg = self.config.he

        self.matrix = TileMatrix(
            features,
            metadata=metadata,
            slide_column=slide_column or cfg.slide_column,
            coordinate_columns=tuple(coordinate_columns or cfg.coordinate_columns),
            parse_ids=cfg.parse_ids,
            duplicate_tiles=cfg.duplicate_tiles,
            feature_transform=cfg.feature_transform,
        )
        self.dataset = self.matrix.to_dataset(name=name, schema_config=self.config.schema)

        steps = he_steps()
        if include_generic:
            from edapipe.core.pipeline import default_steps

            # Generic steps last: by then the H&E sections have already said whether the
            # data is worth the runtime.
            steps = [*steps, *default_steps()]

        self.pipeline = Pipeline(steps=steps, config=self.config)

    def run(self) -> PipelineResult:
        """Execute the H&E pipeline and return its results."""
        ctx = RunContext(config=self.config)
        ctx.publish("tile_matrix", self.matrix)
        return self._run_with_context(ctx)

    def _run_with_context(self, ctx: RunContext) -> PipelineResult:
        """Run the steps against a pre-seeded context.

        ``Pipeline.run`` builds its own empty context, which would discard the tile
        matrix seeded above, so the loop is repeated here.
        """
        started = time.perf_counter()
        outcome = PipelineResult(dataset=self.dataset, config=self.config, context=ctx)

        logger.info(
            "analysing %r: %d tiles x %d features, %d step(s)",
            self.dataset.name,
            self.matrix.n_tiles,
            self.matrix.n_features,
            len(self.pipeline.steps),
        )

        for step in self.pipeline.steps:
            missing = [k for k in getattr(step, "requires", ()) if k not in ctx.artifacts]
            if missing:
                outcome.results.append(Pipeline._skipped_result(step, missing))
                continue
            result = self.pipeline._run_step(step, self.dataset, ctx)
            outcome.results.append(result)
            for key in HOISTED_ARTIFACTS:
                if key in result.artifacts:
                    ctx.publish(key, result.artifacts[key])

        outcome.total_duration_s = time.perf_counter() - started
        logger.info(
            "finished in %.1fs; %d finding(s), %d step(s) failed",
            outcome.total_duration_s,
            len(outcome.findings),
            len(outcome.failed_steps),
        )
        return outcome

    def __repr__(self) -> str:
        return f"HEReport({self.matrix!r}, {len(self.pipeline.steps)} steps)"
