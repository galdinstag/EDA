"""Expression-level quality control.

The first thing to check on any RNA-seq matrix, before any biology: is the *assay*
sound? Four questions, in order of how often they turn up a problem.

**Depth.** Library size per sample. A sample sequenced at a fifth of the cohort
median has a fifth the statistical power and a systematically inflated dropout rate.

**Complexity.** Genes detected per sample. Read against depth, this separates two
different failures: low depth with proportionally low detection is just a shallow
sample, but *normal* depth with low detection means reads piled into a few
transcripts -- degradation, rRNA carry-over, or a globin-dominated blood sample.

**Sparsity.** The zero fraction, per gene and overall. Bulk RNA-seq is typically
20-60% zeros; far above that suggests over-filtering upstream or single-cell data
mistakenly analysed as bulk.

**The mean-variance trend.** Count data is overdispersed -- variance grows faster
than the mean -- which is why methods assuming constant variance fail on it and why
the log transform exists. Plotting the trend shows whether the transform actually
stabilised it.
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

__all__ = ["ExpressionQCAnalyzer", "mean_variance_trend"]

logger = logging.getLogger(__name__)


def mean_variance_trend(values: np.ndarray) -> pd.DataFrame:
    """Return per-gene mean, variance, and dispersion.

    Dispersion here is the negative-binomial ``phi`` from the method of moments:
    ``(variance - mean) / mean^2``. Under a Poisson model variance equals the mean and
    ``phi`` is zero, so ``phi > 0`` measures exactly the biological variability *in
    excess of* counting noise -- which is the quantity that matters for both
    differential expression and highly-variable-gene selection.

    Parameters
    ----------
    values:
        Samples x genes.

    Returns
    -------
    pandas.DataFrame
        Indexed by gene position, with ``mean``, ``variance``, ``dispersion``, and
        ``cv2`` (squared coefficient of variation).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.nanmean(values, axis=0)
        variance = np.nanvar(values, axis=0, ddof=1)
        safe_mean = np.where(mean > 0, mean, np.nan)
        dispersion = (variance - mean) / safe_mean**2
        cv2 = variance / safe_mean**2

    return pd.DataFrame({"mean": mean, "variance": variance, "dispersion": dispersion, "cv2": cv2})


class ExpressionQCAnalyzer(BaseAnalyzer):
    """Sequencing depth, gene detection, sparsity, and the mean-variance trend."""

    name = "mrna_expression_qc"
    title = "Expression QC"
    description = (
        "Assay-level quality: sequencing depth, how many genes each sample detects, "
        "how sparse the matrix is, and how variance scales with expression. These "
        "are the checks that decide whether the biology downstream is worth "
        "interpreting at all."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        matrix: ExpressionMatrix | None = ctx.get("expression_matrix")
        if matrix is None:
            result.add_finding("critical", "no expression matrix was provided to this step")
            return result

        cfg = ctx.config.mrna
        for note in matrix.notes:
            result.note(note)
        result.note(
            f"the matrix was read as {matrix.orientation.replace('_', ' ')} "
            f"({matrix.orientation_reason})"
        )

        library = matrix.library_sizes()
        detected = matrix.detected_genes(cfg.min_count)
        detection_rate = matrix.gene_detection_rate(cfg.min_count)
        zero_fraction = float(np.mean(matrix.values == 0))

        result.summary = {
            "Samples": f"{matrix.n_samples:,}",
            "Genes": f"{matrix.n_genes:,}",
            "Median depth": f"{library.median():,.0f}",
            "Median genes detected": f"{detected.median():,.0f}",
            "Zero fraction": f"{100.0 * zero_fraction:.1f}%",
            "Data type": "raw counts" if matrix.is_counts else "pre-normalised",
        }

        self._add_sample_table(result, library, detected, matrix)
        self._add_gene_tables(result, matrix, detection_rate)
        trend = self._add_trend(result, matrix, ctx)
        self._emit_findings(result, matrix, library, detected, detection_rate, zero_fraction, cfg)

        result.artifacts["library_sizes"] = library
        result.artifacts["detected_genes"] = detected
        result.artifacts["detection_rate"] = detection_rate
        result.artifacts["mean_variance"] = trend

        self._add_figures(result, matrix, library, detected, trend, ctx)
        return result

    # -- Tables ---------------------------------------------------------------

    def _add_sample_table(
        self,
        result: AnalysisResult,
        library: pd.Series,
        detected: pd.Series,
        matrix: ExpressionMatrix,
    ) -> None:
        """Add the per-sample depth and complexity table."""
        median_depth = float(library.median())
        table = pd.DataFrame(
            {
                "library size": library,
                "depth vs median": library / median_depth if median_depth else np.nan,
                "genes detected": detected,
                "detection rate": detected / matrix.n_genes,
                "zero fraction": np.mean(matrix.values == 0, axis=1),
            }
        )
        table.index.name = "sample"
        result.add_table(
            "sample_depth",
            table.sort_values("library size"),
            "Sequencing depth and gene detection per sample, shallowest first. "
            "'depth vs median' below ~0.3 indicates a sample with materially less "
            "statistical power than the rest of the cohort.",
            max_rows=50,
            highlight="library size",
        )

    def _add_gene_tables(
        self, result: AnalysisResult, matrix: ExpressionMatrix, detection_rate: pd.Series
    ) -> None:
        """Add the top-expressed genes and the detection-rate distribution."""
        totals = pd.Series(np.nansum(matrix.values, axis=0), index=matrix.gene_names)
        grand_total = float(totals.sum())
        if grand_total <= 0:
            return

        top = totals.sort_values(ascending=False).head(25)
        table = pd.DataFrame(
            {
                "total counts": top,
                "share of library": 100.0 * top / grand_total,
                "detection rate": detection_rate.reindex(top.index),
            }
        )
        table.index.name = "gene"
        result.add_table(
            "top_expressed_genes",
            table,
            "The most highly expressed genes and their share of all reads. A handful "
            "of genes taking a large share of the library -- mitochondrial, "
            "ribosomal, haemoglobin -- leaves proportionally fewer reads for "
            "everything else and compresses the dynamic range.",
            max_rows=25,
            highlight="share of library",
        )

        top10_share = 100.0 * float(top.head(10).sum()) / grand_total
        result.artifacts["top10_share"] = top10_share

    def _add_trend(
        self, result: AnalysisResult, matrix: ExpressionMatrix, ctx: RunContext
    ) -> pd.DataFrame:
        """Compute the mean-variance trend and describe it."""
        trend = mean_variance_trend(matrix.values)
        trend.index = matrix.gene_names
        trend.index.name = "gene"

        expressed = trend[trend["mean"] > 0]
        if not expressed.empty and matrix.is_counts:
            overdispersed = float((expressed["variance"] > expressed["mean"]).mean())
            result.note(
                f"{100.0 * overdispersed:.0f}% of expressed genes have variance above "
                f"their mean, i.e. are overdispersed relative to Poisson counting "
                f"noise. This is expected for bulk RNA-seq and is why negative-binomial "
                f"models, rather than Poisson ones, are used for differential expression."
            )
        return trend

    # -- Interpretation -------------------------------------------------------

    def _emit_findings(
        self,
        result: AnalysisResult,
        matrix: ExpressionMatrix,
        library: pd.Series,
        detected: pd.Series,
        detection_rate: pd.Series,
        zero_fraction: float,
        cfg,
    ) -> None:
        """Report the assay-level problems worth acting on."""
        median_depth = float(library.median())
        if median_depth > 0:
            shallow = library[library < 0.3 * median_depth]
            if len(shallow):
                result.add_finding(
                    "serious",
                    f"{len(shallow)} sample(s) have under 30% of the median "
                    f"sequencing depth and are substantially underpowered: "
                    f"{', '.join(str(s) for s in shallow.index[:5])}",
                )

        median_detected = float(detected.median())
        if median_detected > 0:
            # Normal depth but low detection is the informative combination: reads
            # concentrated in few transcripts rather than simply too few reads.
            low_complexity = detected[
                (detected < 0.6 * median_detected) & (library >= 0.6 * median_depth)
            ]
            if len(low_complexity):
                result.add_finding(
                    "serious",
                    f"{len(low_complexity)} sample(s) detect far fewer genes than the "
                    f"cohort median despite adequate depth, which points to RNA "
                    f"degradation or a dominant contaminant rather than shallow "
                    f"sequencing: {', '.join(str(s) for s in low_complexity.index[:5])}",
                )

        if zero_fraction > 0.8:
            result.add_finding(
                "warning",
                f"{100.0 * zero_fraction:.0f}% of the matrix is zero, which is high "
                f"for bulk RNA-seq; check that this is not single-cell data being "
                f"analysed as bulk",
            )

        never_detected = int((detection_rate == 0).sum())
        if never_detected:
            result.add_finding(
                "info",
                f"{never_detected:,} gene(s) are not detected in any sample and carry "
                f"no information; they are removed by the expression filter",
            )

        rarely = int(((detection_rate > 0) & (detection_rate < 0.1)).sum())
        if rarely:
            result.add_finding(
                "info",
                f"{rarely:,} gene(s) are detected in fewer than 10% of samples; these "
                f"contribute mostly noise and inflate the multiple-testing burden",
            )

        top10_share = result.artifacts.get("top10_share", 0.0)
        if top10_share > 30:
            result.add_finding(
                "warning",
                f"the ten most expressed genes account for {top10_share:.0f}% of all "
                f"reads, compressing the dynamic range available to everything else",
            )

        if not matrix.is_counts:
            result.add_finding(
                "info",
                "the values do not look like raw counts (they are non-integral or "
                "negative), so they are treated as already normalised and are not "
                "normalised again",
            )

    # -- Figures --------------------------------------------------------------

    def _add_figures(
        self,
        result: AnalysisResult,
        matrix: ExpressionMatrix,
        library: pd.Series,
        detected: pd.Series,
        trend: pd.DataFrame,
        ctx: RunContext,
    ) -> None:
        """Attach the expression QC figures."""
        if not ctx.config.plotting.enabled:
            return
        cfg = ctx.config.plotting

        result.add_figure(
            "library_sizes",
            mrna_plots.plot_library_sizes(library, detected, cfg),
            "Sequencing depth per sample and its relationship to gene detection. "
            "Points below the trend detect fewer genes than their depth predicts, "
            "which is the signature of a degraded or contaminated sample.",
        )
        result.add_figure(
            "detection_rate",
            mrna_plots.plot_detection_rate(matrix.gene_detection_rate(ctx.config.mrna.min_count), cfg),
            "Share of samples in which each gene is detected. The typical bimodal "
            "shape separates genes expressed in this tissue from those that are not.",
        )
        result.add_figure(
            "mean_variance",
            mrna_plots.plot_mean_variance(trend, cfg, is_counts=bool(matrix.is_counts)),
            "Mean-variance relationship across genes. The dashed line is the Poisson "
            "expectation (variance = mean); genes above it are overdispersed, which "
            "for bulk RNA-seq is the normal and expected state.",
        )
