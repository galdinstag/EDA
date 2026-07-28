"""The expression matrix and its orientation problem.

Bulk RNA-seq matrices arrive in both layouts and rarely say which. Salmon, featureCounts
and most public GEO series emit **genes x samples**; scanpy, sklearn and most tabular
tooling expect **samples x genes**. Guessing wrong does not raise an error -- it
produces a report full of plausible numbers describing nothing.

:class:`ExpressionMatrix` therefore resolves orientation from evidence, in priority
order, and **raises rather than guesses** when the evidence is absent. The resolved
orientation is stated in the report header, so a reader can catch a wrong call.

Internally everything is canonicalised to **samples x genes**, which is the generic
"rows are observations, columns are variables" contract the rest of the package is
built on. That way the mRNA layer adds analyses rather than teaching every existing
analysis about a second layout.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from edapipe.core.errors import SchemaError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from edapipe.config import SchemaConfig
    from edapipe.core.dataset import Dataset

__all__ = ["ExpressionMatrix", "Orientation", "detect_orientation", "load_housekeeping_genes"]

logger = logging.getLogger(__name__)

Orientation = Literal["samples_x_genes", "genes_x_samples"]

_STRICT_GENE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^ENS[A-Z]*G\d{6,}(\.\d+)?$", re.IGNORECASE),  # Ensembl gene
    re.compile(r"^ENS[A-Z]*T\d{6,}(\.\d+)?$", re.IGNORECASE),  # Ensembl transcript
    re.compile(r"^[NX][MR]_\d+(\.\d+)?$"),  # RefSeq transcript
)
"""Accession formats that only ever denote genes. Matching these is decisive."""

_LOOSE_GENE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # HGNC-style symbol: TP53, ACTB, BRCA1, HLA-DRB1. At least two leading letters is
    # the load-bearing part -- a one-letter prefix would also match sample labels like
    # "S001" or "P12", and then both axes score as gene-like and the rule decides
    # nothing.
    re.compile(r"^[A-Z]{2,}[A-Z0-9]{0,8}(-[A-Z0-9]+)?$"),
)
"""Symbol conventions that usually denote genes but can collide with sample labels."""

_GENE_ID_PATTERNS: tuple[re.Pattern[str], ...] = (*_STRICT_GENE_PATTERNS, *_LOOSE_GENE_PATTERNS)
"""All gene-identifier patterns, strict first."""

_SAMPLE_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(GSM|SRR|ERR|DRR)\d+$", re.IGNORECASE),  # GEO / SRA accessions
    re.compile(r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", re.IGNORECASE),  # TCGA barcodes
)
"""Patterns that mark an axis as sample identifiers."""


def _match_fraction(
    labels: pd.Index, patterns: tuple[re.Pattern[str], ...], sample_size: int = 200
) -> float:
    """Return the share of a label sample matching any of ``patterns``."""
    values = [str(v) for v in labels[:sample_size]]
    if not values:
        return 0.0
    return sum(any(p.match(v) for p in patterns) for v in values) / len(values)


def _gene_like_fraction(labels: pd.Index, sample_size: int = 200) -> float:
    """Return the share of a label sample matching any gene-identifier pattern."""
    return _match_fraction(labels, _GENE_ID_PATTERNS, sample_size)


def _sample_like_fraction(labels: pd.Index, sample_size: int = 200) -> float:
    """Return the share of a label sample matching a sample-identifier pattern."""
    return _match_fraction(labels, _SAMPLE_ID_PATTERNS, sample_size)


def detect_orientation(
    frame: pd.DataFrame,
    *,
    housekeeping: set[str] | None = None,
    metadata_index: pd.Index | None = None,
) -> tuple[Orientation, str]:
    """Infer whether ``frame`` is samples x genes or genes x samples.

    Evidence is weighed in priority order, strongest first, and the *reason* is
    returned alongside the answer so the report can show its working:

    1. **Metadata overlap.** If a sample-metadata index matches one axis, that axis is
       the samples. This is decisive and needs no heuristics.
    2. **Identifier patterns.** Ensembl/RefSeq/HGNC-shaped labels mark the gene axis;
       GEO/SRA/TCGA accessions mark the sample axis.
    3. **Housekeeping overlap.** An axis containing many known housekeeping genes is
       the gene axis.
    4. **Shape.** Experiments have far more genes than samples. A last resort, and
       wrong for a large cohort profiled on a small panel.

    Raises
    ------
    SchemaError
        When no rule fires, including the square-matrix case where even shape says
        nothing. Passing ``orientation=`` explicitly is the fix, and the message says
        so.
    """
    rows, cols = frame.index, frame.columns
    n_rows, n_cols = frame.shape

    # 1. Metadata overlap -- decisive when available.
    if metadata_index is not None and len(metadata_index):
        row_overlap = len(rows.intersection(metadata_index)) / max(n_rows, 1)
        col_overlap = len(cols.intersection(metadata_index)) / max(n_cols, 1)
        if row_overlap >= 0.5 and row_overlap > col_overlap:
            return "samples_x_genes", f"{row_overlap:.0%} of row labels match the sample metadata"
        if col_overlap >= 0.5 and col_overlap > row_overlap:
            return "genes_x_samples", f"{col_overlap:.0%} of column labels match the sample metadata"

    # 2a. Unambiguous accessions (Ensembl, RefSeq). These formats denote nothing but
    #     genes, so one axis matching them settles the question by itself -- no need
    #     to reason about what the other axis looks like.
    row_strict = _match_fraction(rows, _STRICT_GENE_PATTERNS)
    col_strict = _match_fraction(cols, _STRICT_GENE_PATTERNS)
    if row_strict >= 0.7 and row_strict > col_strict:
        return "genes_x_samples", f"{row_strict:.0%} of row labels are gene accessions"
    if col_strict >= 0.7 and col_strict > row_strict:
        return "samples_x_genes", f"{col_strict:.0%} of column labels are gene accessions"

    # 2b. Looser conventions, which need corroboration from the opposite axis because
    #     a gene-symbol pattern can also match a short sample label.
    row_genes, col_genes = _gene_like_fraction(rows), _gene_like_fraction(cols)
    row_samples, col_samples = _sample_like_fraction(rows), _sample_like_fraction(cols)

    if col_samples >= 0.6 and row_genes >= 0.5:
        return "genes_x_samples", "rows look like gene IDs and columns like sample accessions"
    if row_samples >= 0.6 and col_genes >= 0.5:
        return "samples_x_genes", "rows look like sample accessions and columns like gene IDs"
    if row_genes >= 0.7 and col_genes < 0.3:
        return "genes_x_samples", f"{row_genes:.0%} of row labels look like gene identifiers"
    if col_genes >= 0.7 and row_genes < 0.3:
        return "samples_x_genes", f"{col_genes:.0%} of column labels look like gene identifiers"

    # 3. Housekeeping-gene overlap.
    if housekeeping:
        upper_rows = {str(v).upper() for v in rows[:5000]}
        upper_cols = {str(v).upper() for v in cols[:5000]}
        row_hits = len(upper_rows & housekeeping)
        col_hits = len(upper_cols & housekeeping)
        if row_hits >= 5 and row_hits > 2 * col_hits:
            return "genes_x_samples", f"{row_hits} known housekeeping genes appear in the row labels"
        if col_hits >= 5 and col_hits > 2 * row_hits:
            return "samples_x_genes", f"{col_hits} known housekeeping genes appear in the column labels"

    # 4. Shape -- weakest evidence, and only when the asymmetry is stark.
    if n_rows >= 5 * n_cols:
        return "genes_x_samples", f"shape {n_rows:,}x{n_cols:,}: far more rows than columns"
    if n_cols >= 5 * n_rows:
        return "samples_x_genes", f"shape {n_rows:,}x{n_cols:,}: far more columns than rows"

    raise SchemaError(
        f"cannot determine whether this {n_rows:,}x{n_cols:,} matrix is samples x genes "
        f"or genes x samples: the axis labels match no known gene or sample identifier "
        f"convention, and the shape is not lopsided enough to decide. Guessing here "
        f"would produce a plausible-looking but meaningless report, so pass "
        f"orientation='samples_x_genes' or orientation='genes_x_samples' explicitly."
    )


def load_housekeeping_genes() -> set[str]:
    """Return the bundled housekeeping-gene panel, upper-cased.

    A small, widely-used set of genes expected to be stably expressed across tissues
    and conditions. They serve two purposes here: disambiguating matrix orientation,
    and acting as a negative control -- if the supposedly stable genes vary wildly
    across your samples, something upstream (normalisation, degradation, batch) has
    gone wrong.
    """
    from importlib import resources

    try:
        text = (resources.files("edapipe.mrna") / "data" / "housekeeping.tsv").read_text()
    except (FileNotFoundError, ModuleNotFoundError):  # pragma: no cover - packaging guard
        logger.warning("bundled housekeeping gene list not found")
        return set()

    genes = set()
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            genes.add(line.split("\t")[0].upper())
    return genes


@dataclass
class ExpressionMatrix:
    """An RNA-seq expression matrix, canonicalised to samples x genes.

    Parameters
    ----------
    data:
        The matrix, in either orientation.
    orientation:
        ``"auto"`` to infer (raising on genuine ambiguity), or an explicit layout.
    metadata:
        Per-sample annotations, indexed by sample.
    gene_lengths:
        Gene lengths in bases, indexed by gene. Required for TPM; without it the
        pipeline falls back to CPM and says so.
    is_counts:
        Whether the values are raw counts. Inferred from integrality when omitted --
        already-normalised input must not be normalised again.

    Attributes
    ----------
    counts:
        The canonical samples x genes frame.
    orientation_reason:
        Why the orientation was chosen, shown in the report.

    Examples
    --------
    >>> matrix = ExpressionMatrix(counts, metadata=meta)      # doctest: +SKIP
    >>> matrix.shape                                          # doctest: +SKIP
    (60, 800)
    """

    data: pd.DataFrame
    orientation: Orientation | Literal["auto"] = "auto"
    metadata: pd.DataFrame | None = None
    gene_lengths: pd.Series | None = None
    is_counts: bool | None = None

    counts: pd.DataFrame = field(init=False)
    orientation_reason: str = field(init=False, default="")
    notes: list[str] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.data, pd.DataFrame):
            raise TypeError(f"ExpressionMatrix needs a DataFrame, got {type(self.data).__name__}")
        if self.data.empty:
            raise SchemaError("the expression matrix is empty")

        housekeeping = load_housekeeping_genes()
        if self.orientation == "auto":
            resolved, reason = detect_orientation(
                self.data,
                housekeeping=housekeeping,
                metadata_index=self.metadata.index if self.metadata is not None else None,
            )
        else:
            resolved, reason = self.orientation, "specified by the caller"

        self.orientation = resolved
        self.orientation_reason = reason
        # Canonicalise: everything downstream sees samples as rows.
        self.counts = self.data.T if resolved == "genes_x_samples" else self.data
        logger.info(
            "expression matrix read as %s (%s): %d samples x %d genes",
            resolved,
            reason,
            *self.counts.shape,
        )

        self._coerce_numeric()
        if self.is_counts is None:
            self.is_counts = self._looks_like_counts()
        self._align_metadata()

    # -- Construction helpers -------------------------------------------------

    def _coerce_numeric(self) -> None:
        """Force the matrix to a float32 numeric frame.

        Expression matrices read from TSV frequently carry an accidental object dtype
        because one row held a header fragment or an ``NA`` string. Coercing here,
        once, keeps every downstream reduction on a fast path.
        """
        non_numeric = [c for c in self.counts.columns if not pd.api.types.is_numeric_dtype(self.counts[c])]
        if non_numeric:
            self.notes.append(
                f"{len(non_numeric)} gene column(s) were not numeric and were coerced; "
                f"unparseable entries became missing"
            )
            self.counts = self.counts.apply(pd.to_numeric, errors="coerce")
        if not (self.counts.dtypes == np.float32).all():
            self.counts = self.counts.astype(np.float32)

    def _looks_like_counts(self) -> bool:
        """Guess whether the values are raw counts rather than a transformed measure.

        Raw counts are non-negative integers spanning several orders of magnitude.
        Anything with fractional values or negatives has already been normalised,
        logged, or scaled -- and re-normalising it would be wrong.
        """
        sample = self.counts.to_numpy()[: min(200, len(self.counts))]
        finite = sample[np.isfinite(sample)]
        if finite.size == 0:
            return False
        if (finite < 0).any():
            return False
        integral = bool(np.all(finite == np.round(finite)))
        if not integral:
            return False
        return bool(finite.max() > 50)

    def _align_metadata(self) -> None:
        """Reindex metadata onto the sample axis, warning about partial coverage."""
        if self.metadata is None:
            return
        shared = self.counts.index.intersection(self.metadata.index)
        if len(shared) == 0:
            self.notes.append(
                "no sample metadata rows matched the expression matrix sample labels, "
                "so covariate analysis was skipped"
            )
            self.metadata = None
            return
        if len(shared) < len(self.counts):
            self.notes.append(
                f"metadata covers {len(shared)} of {len(self.counts)} samples; the "
                f"remainder are treated as missing in covariate tests"
            )
        self.metadata = self.metadata.reindex(self.counts.index)

    # -- Shape ----------------------------------------------------------------

    @property
    def n_samples(self) -> int:
        """Number of samples."""
        return self.counts.shape[0]

    @property
    def n_genes(self) -> int:
        """Number of genes."""
        return self.counts.shape[1]

    @property
    def shape(self) -> tuple[int, int]:
        """``(samples, genes)``."""
        return self.counts.shape

    @property
    def sample_names(self) -> pd.Index:
        """Sample labels."""
        return self.counts.index

    @property
    def gene_names(self) -> pd.Index:
        """Gene labels."""
        return self.counts.columns

    @cached_property
    def values(self) -> np.ndarray:
        """The ``(samples, genes)`` matrix as float32."""
        return self.counts.to_numpy(dtype=np.float32, copy=False)

    # -- Derived --------------------------------------------------------------

    def library_sizes(self) -> pd.Series:
        """Total counts per sample -- the sequencing depth."""
        return pd.Series(np.nansum(self.values, axis=1), index=self.sample_names, name="library_size")

    def detected_genes(self, min_count: float = 1.0) -> pd.Series:
        """Number of genes reaching ``min_count`` in each sample.

        Together with library size this is the first thing to look at: a sample with
        normal depth but few detected genes has its reads concentrated in a handful
        of transcripts, which usually means degradation or rRNA contamination.
        """
        return pd.Series(
            np.nansum(self.values >= min_count, axis=1), index=self.sample_names, name="detected_genes"
        )

    def gene_detection_rate(self, min_count: float = 1.0) -> pd.Series:
        """Share of samples in which each gene is detected."""
        return pd.Series(
            np.nanmean(self.values >= min_count, axis=0), index=self.gene_names, name="detection_rate"
        )

    def housekeeping_present(self) -> list[str]:
        """Return the bundled housekeeping genes that appear in this matrix."""
        panel = load_housekeeping_genes()
        upper = {str(g).upper(): g for g in self.gene_names}
        return [upper[g] for g in panel if g in upper]

    def subset_genes(self, genes: list[str]) -> ExpressionMatrix:
        """Return a new matrix restricted to ``genes``, preserving metadata."""
        subset = ExpressionMatrix.__new__(ExpressionMatrix)
        subset.data = self.data
        subset.orientation = self.orientation
        subset.orientation_reason = self.orientation_reason
        subset.metadata = self.metadata
        subset.gene_lengths = self.gene_lengths
        subset.is_counts = self.is_counts
        subset.counts = self.counts[genes]
        subset.notes = list(self.notes)
        return subset

    def to_dataset(self, name: str = "expression", schema_config: SchemaConfig | None = None) -> Dataset:
        """Wrap the canonical matrix as a generic :class:`~edapipe.core.dataset.Dataset`.

        Passes ``assume_numeric=True``, which skips the per-column dtype probing that
        schema inference would otherwise do. On a 30,000-gene matrix that probing is
        pure waste -- the matrix is numeric by construction -- and it costs minutes.
        """
        from edapipe.core.dataset import Dataset

        return Dataset(
            frame=self.counts,
            name=name,
            metadata=self.metadata,
            schema_config=schema_config,
            assume_numeric=True,
        )

    def __repr__(self) -> str:
        kind = "counts" if self.is_counts else "normalised values"
        return (
            f"ExpressionMatrix({self.n_samples:,} samples x {self.n_genes:,} genes, "
            f"{kind}, read as {self.orientation})"
        )
