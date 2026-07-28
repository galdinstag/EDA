"""The mRNA entry point.

Wires the mRNA-specific analyses on top of the generic pipeline::

    MRNAReport(counts, metadata=meta).run().save("mrna_report.html")

Order matters here and is enforced by the artifact dependencies each step declares:

1. **Expression QC** -- depth, detection, sparsity, mean-variance. Runs on *raw*
   counts, because library size and the overdispersion trend are exactly the things
   normalisation removes.
2. **Gene structure** -- HVG selection, housekeeping stability, co-expression
   modules. Needs normalised values, and produces the HVG list.
3. **Sample QC** -- similarity, PCA, embedding. Uses the HVG list from step 2.
4. **Covariates** -- PC-by-metadata association. Needs the PCA from step 3.

Normalisation happens once, before any of them, in :class:`MRNAPreparation`.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from edapipe.config import EDAConfig
from edapipe.core.analyzer import Analyzer, BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.pipeline import Pipeline, PipelineResult
from edapipe.core.result import AnalysisResult
from edapipe.mrna.covariates import CovariateAnalyzer
from edapipe.mrna.expression import ExpressionMatrix
from edapipe.mrna.gene_structure import GeneStructureAnalyzer
from edapipe.mrna.normalize import filter_low_expression, normalize
from edapipe.mrna.qc_expression import ExpressionQCAnalyzer
from edapipe.mrna.qc_samples import SampleQCAnalyzer

__all__ = ["MRNAPreparation", "MRNAReport", "mrna_steps"]

logger = logging.getLogger(__name__)


class MRNAPreparation(BaseAnalyzer):
    """Filters and normalises the matrix, publishing the results for later steps.

    A pipeline step rather than a constructor detail so that what it did -- how many
    genes were dropped, which normalisation was actually applied and why -- appears in
    the report as a section a reader can audit, rather than happening invisibly.
    """

    name = "mrna_preparation"
    title = "Filtering and normalisation"
    description = (
        "Removing genes too sparsely detected to inform anything, and putting samples "
        "on a comparable scale. Every analysis after this point depends on these two "
        "steps, so what they did is recorded here rather than left implicit."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        matrix: ExpressionMatrix = ctx.require("expression_matrix")
        cfg = ctx.config.mrna

        # How the input was read comes first. Orientation, duplicate-gene collapsing and
        # metadata transposition all change what every later number means, so a reader
        # who disagrees with one of those calls needs to see it here rather than infer
        # it from a gene count that does not match their file.
        result.note(
            f"the matrix was read as {matrix.orientation.replace('_', ' ')} "
            f"({matrix.orientation_reason})"
        )
        for note in matrix.notes:
            result.note(note)

        if matrix.is_counts:
            filtered, stats = filter_low_expression(matrix.counts, cfg.min_count, cfg.min_samples)
            result.note(
                f"genes were required to reach a count of {cfg.min_count:g} in at "
                f"least {cfg.min_samples} sample(s). A gene detected in only one or "
                f"two samples cannot support any across-sample analysis and only adds "
                f"to the multiple-testing burden."
            )
        else:
            filtered, stats = matrix.counts, {
                "n_genes_in": matrix.n_genes,
                "n_genes_kept": matrix.n_genes,
                "n_genes_dropped": 0,
                "n_genes_all_zero": 0,
            }
            result.note(
                "the values are already normalised, so neither the expression filter "
                "nor a further normalisation was applied"
            )

        if matrix.is_counts:
            normalised, notes = normalize(
                filtered,
                cfg.normalization,
                gene_lengths=matrix.gene_lengths,
                prior_count=cfg.prior_count,
            )
            for note in notes:
                result.note(note)
        else:
            normalised = filtered

        result.summary = {
            "Genes in": f"{stats['n_genes_in']:,}",
            "Genes retained": f"{stats['n_genes_kept']:,}",
            "Genes dropped": f"{stats['n_genes_dropped']:,}",
            "Never detected": f"{stats['n_genes_all_zero']:,}",
            "Normalisation": cfg.normalization if matrix.is_counts else "none (pre-normalised)",
            "Samples": f"{normalised.shape[0]:,}",
        }

        if stats["n_genes_kept"] == 0:
            result.add_finding(
                "critical",
                "the expression filter removed every gene; lower mrna.min_count or "
                "mrna.min_samples",
            )
            return result

        dropped_share = stats["n_genes_dropped"] / max(stats["n_genes_in"], 1)
        if dropped_share > 0.7:
            result.add_finding(
                "warning",
                f"the filter removed {100.0 * dropped_share:.0f}% of genes; either the "
                f"tissue expresses a narrow set of genes or the matrix includes many "
                f"unexpressed annotations",
            )
        result.add_finding(
            "info",
            f"{stats['n_genes_kept']:,} of {stats['n_genes_in']:,} genes passed the "
            f"detection filter and were carried into every later analysis",
        )

        if matrix.n_genes_collapsed:
            result.add_finding(
                "info",
                f"{matrix.n_genes_collapsed:,} gene label(s) were measured by more than "
                f"one row and were combined by {matrix.duplicate_aggregation} before "
                f"analysis; per-gene values are therefore across-probe "
                f"{matrix.duplicate_aggregation}s, not single measurements",
            )

        # Published for the downstream steps, which declare these as requirements.
        result.artifacts["normalised"] = normalised
        result.artifacts["filter_stats"] = stats
        ctx.publish("normalised", normalised)
        return result


def mrna_steps() -> list[Analyzer]:
    """Return the mRNA analyzers in dependency order."""
    return [
        MRNAPreparation(),
        ExpressionQCAnalyzer(),
        GeneStructureAnalyzer(),
        SampleQCAnalyzer(),
        CovariateAnalyzer(),
    ]


class MRNAReport:
    """One-line entry point for an mRNA expression report.

    Parameters
    ----------
    counts:
        Expression matrix in either orientation. Raw counts are expected; already
        normalised values are detected and passed through unchanged.
    metadata:
        Per-sample annotations indexed by sample. Optional, but the covariate and
        batch-effect section needs it -- and that is usually the most valuable part
        of the report.
    gene_lengths:
        Gene lengths in bases, for TPM. Without them the pipeline falls back to CPM
        and says so.
    config:
        An :class:`~edapipe.config.EDAConfig` or a nested dict of overrides.
    orientation:
        ``"auto"``, ``"samples_x_genes"``, or ``"genes_x_samples"``. ``"auto"`` infers
        it and raises on genuine ambiguity rather than guessing.
    include_generic:
        Also run the generic analyses (missingness, distributions, correlation) over
        the normalised matrix. Off by default: on a 20,000-gene matrix those add
        substantial runtime, and the mRNA-specific sections answer the same questions
        in the vocabulary of the domain.

    Examples
    --------
    >>> MRNAReport(counts, metadata=meta).run().save("mrna.html")   # doctest: +SKIP
    """

    def __init__(
        self,
        counts: pd.DataFrame,
        metadata: pd.DataFrame | None = None,
        *,
        gene_lengths: pd.Series | None = None,
        config: EDAConfig | dict[str, Any] | None = None,
        orientation: str | None = None,
        name: str = "expression",
        include_generic: bool = False,
    ) -> None:
        self.config = config if isinstance(config, EDAConfig) else EDAConfig.from_dict(config)
        resolved = orientation or self.config.mrna.orientation

        self.matrix = ExpressionMatrix(
            counts,
            orientation=resolved,  # type: ignore[arg-type]
            metadata=metadata,
            gene_lengths=gene_lengths,
            duplicate_genes=self.config.mrna.duplicate_genes,
        )
        self.dataset = self.matrix.to_dataset(name=name, schema_config=self.config.schema)

        steps = mrna_steps()
        if include_generic:
            from edapipe.core.pipeline import default_steps

            # Generic steps last: they are the expensive ones, and by then the mRNA
            # sections have already told the reader whether the data is worth it.
            steps = [*steps, *default_steps()]

        self.pipeline = Pipeline(steps=steps, config=self.config)

    def run(self) -> PipelineResult:
        """Execute the mRNA pipeline and return its results."""
        outcome_context = RunContext(config=self.config)
        outcome_context.publish("expression_matrix", self.matrix)

        # Pipeline.run builds its own context, so seed the artifacts it will thread
        # forward by handing it a pre-populated one.
        result = self._run_with_context(outcome_context)
        return result

    def _run_with_context(self, ctx: RunContext) -> PipelineResult:
        """Run the pipeline against a pre-seeded context."""
        import time

        outcome = PipelineResult(dataset=self.dataset, config=self.config, context=ctx)
        started = time.perf_counter()

        logger.info(
            "analysing %r: %d samples x %d genes, %d step(s)",
            self.dataset.name,
            self.matrix.n_samples,
            self.matrix.n_genes,
            len(self.pipeline.steps),
        )

        for step in self.pipeline.steps:
            missing = [key for key in getattr(step, "requires", ()) if key not in ctx.artifacts]
            if missing:
                outcome.results.append(Pipeline._skipped_result(step, missing))
                continue

            # Analyses after preparation see the normalised matrix, not raw counts.
            # Expression QC is the exception: library size and the overdispersion
            # trend are precisely what normalisation removes.
            active = self.dataset
            normalised = ctx.get("normalised")
            if normalised is not None and step.name not in {
                "mrna_preparation",
                "mrna_expression_qc",
            }:
                active = Dataset(
                    frame=normalised,
                    name=self.dataset.name,
                    metadata=self.matrix.metadata,
                    schema_config=self.config.schema,
                    assume_numeric=True,
                )

            result = self.pipeline._run_step(step, active, ctx)
            outcome.results.append(result)

            # Hoist the artifacts other steps look up by bare name.
            for key in ("normalised", "hvg_genes"):
                if key in result.artifacts:
                    ctx.publish(key, result.artifacts[key])

        outcome.total_duration_s = time.perf_counter() - started
        logger.info(
            "finished in %.1fs; %d finding(s)%s",
            outcome.total_duration_s,
            len(outcome.findings),
            f", {len(outcome.failed_steps)} step(s) failed" if outcome.failed_steps else "",
        )
        return outcome

    def __repr__(self) -> str:
        return f"MRNAReport({self.matrix!r}, steps={len(self.pipeline.steps)})"
