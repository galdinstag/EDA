"""Expression filtering and normalisation.

Raw counts are not comparable across samples: a sample sequenced twice as deeply has
roughly twice the counts for every gene, entirely independently of biology. Every
downstream analysis in the mRNA layer depends on removing that, so it happens once,
here.

``CPM``
    Counts per million. Divides out sequencing depth. Sufficient whenever genes are
    only ever compared *across samples*, which is the case for every analysis here.
``TPM``
    Transcripts per million. Divides out gene length as well, making genes comparable
    *within* a sample too. Requires a gene-length table; without one the pipeline
    falls back to CPM and says so rather than silently producing something mislabelled.
``log1p``
    Stabilises variance. Expression is roughly log-normal with a mean-variance
    coupling, so on the raw scale a handful of highly expressed genes dominate every
    distance, correlation, and principal component. ``log1p`` is used rather than
    ``log`` because zeros are ubiquitous and legitimate.

Filtering comes first: genes detected in almost no sample contribute noise to every
subsequent step and inflate the multiple-testing burden for nothing.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

__all__ = ["cpm", "filter_low_expression", "log_transform", "normalize", "tpm"]

logger = logging.getLogger(__name__)


def filter_low_expression(
    counts: pd.DataFrame, min_count: float = 1.0, min_samples: int = 3
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop genes not reaching ``min_count`` in at least ``min_samples`` samples.

    The ``min_samples`` requirement matters more than the count threshold: a gene with
    500 reads in one sample and zero everywhere else is far more likely a mapping
    artefact than biology, and no across-sample analysis can use it.

    Parameters
    ----------
    counts:
        Samples x genes.
    min_count:
        Count a gene must reach to be considered detected in a sample.
    min_samples:
        Number of samples in which it must be detected.

    Returns
    -------
    filtered, stats
        The retained genes, and counts of what was dropped and why.
    """
    values = counts.to_numpy()
    detected_in = np.nansum(values >= min_count, axis=0)
    keep = detected_in >= min_samples

    all_zero = int(np.sum(np.nansum(values, axis=0) == 0))
    stats = {
        "n_genes_in": counts.shape[1],
        "n_genes_kept": int(keep.sum()),
        "n_genes_dropped": int((~keep).sum()),
        "n_genes_all_zero": all_zero,
    }
    logger.info(
        "expression filter kept %d of %d genes (%d were zero in every sample)",
        stats["n_genes_kept"],
        stats["n_genes_in"],
        all_zero,
    )
    return counts.loc[:, keep], stats


def cpm(counts: pd.DataFrame) -> pd.DataFrame:
    """Return counts per million, normalising away sequencing depth.

    A sample whose library is empty would divide by zero; those rows are left as zero
    rather than NaN, so they stay visible as a sample-QC problem instead of silently
    poisoning every correlation they touch.
    """
    values = counts.to_numpy(dtype=np.float64)
    library = np.nansum(values, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = np.where(library > 0, values / library * 1e6, 0.0)
    return pd.DataFrame(scaled.astype(np.float32), index=counts.index, columns=counts.columns)


def tpm(counts: pd.DataFrame, gene_lengths: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    """Return transcripts per million, normalising away depth *and* gene length.

    The order matters and is a classic error: TPM divides by gene length **first**,
    then rescales each sample to a million. Rescaling first gives RPKM/FPKM, whose
    per-sample totals differ, making cross-sample comparison invalid.

    Genes with no length entry cannot be converted and are dropped, which is reported.

    Returns
    -------
    values, notes
    """
    notes: list[str] = []
    lengths = gene_lengths.reindex(counts.columns)
    usable = lengths.notna() & (lengths > 0)

    if not usable.any():
        raise ValueError("no usable gene lengths, so TPM cannot be computed")
    if (~usable).any():
        notes.append(
            f"{int((~usable).sum())} gene(s) had no usable length and were dropped "
            f"from the TPM calculation"
        )

    subset = counts.loc[:, usable.to_numpy()]
    kilobases = lengths[usable].to_numpy(dtype=np.float64) / 1000.0

    rate = subset.to_numpy(dtype=np.float64) / kilobases[None, :]
    total = np.nansum(rate, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = np.where(total > 0, rate / total * 1e6, 0.0)

    return (
        pd.DataFrame(scaled.astype(np.float32), index=subset.index, columns=subset.columns),
        notes,
    )


def log_transform(values: pd.DataFrame, prior_count: float = 1.0) -> pd.DataFrame:
    """Return ``log2(x + prior_count)``.

    Base 2 because a unit step is then a fold-change doubling, which is how expression
    differences are conventionally discussed. The pseudocount keeps zeros finite;
    zeros are the majority of many expression matrices, so dropping them is not an
    option.
    """
    array = values.to_numpy(dtype=np.float32)
    with np.errstate(invalid="ignore"):
        transformed = np.log2(np.maximum(array, 0.0) + prior_count)
    return pd.DataFrame(transformed, index=values.index, columns=values.columns)


def normalize(
    counts: pd.DataFrame,
    method: str = "log1p_cpm",
    *,
    gene_lengths: pd.Series | None = None,
    prior_count: float = 1.0,
) -> tuple[pd.DataFrame, list[str]]:
    """Apply the requested normalisation, degrading gracefully and audibly.

    Parameters
    ----------
    counts:
        Samples x genes raw counts.
    method:
        One of ``cpm``, ``tpm``, ``log1p_cpm``, ``log1p_tpm``, ``none``.
    gene_lengths:
        Required by the TPM methods. Absent, they fall back to CPM with a note --
        never silently, because a matrix labelled TPM that is really CPM is a
        reproducibility problem.
    prior_count:
        Pseudocount for the log transform.

    Returns
    -------
    normalised, notes
    """
    notes: list[str] = []

    if method == "none":
        return counts, ["no normalisation was applied"]

    wants_tpm = method in {"tpm", "log1p_tpm"}
    if wants_tpm and gene_lengths is None:
        notes.append(
            "TPM was requested but no gene lengths were supplied, so counts per "
            "million were used instead. CPM removes sequencing-depth differences but "
            "not gene-length differences, so expression is comparable across samples "
            "but not between genes within a sample."
        )
        method = "log1p_cpm" if method == "log1p_tpm" else "cpm"
        wants_tpm = False

    if wants_tpm:
        assert gene_lengths is not None
        scaled, tpm_notes = tpm(counts, gene_lengths)
        notes.extend(tpm_notes)
    else:
        scaled = cpm(counts)

    if method.startswith("log1p"):
        scaled = log_transform(scaled, prior_count=prior_count)
        notes.append(
            f"values are log2(x + {prior_count:g}) transformed, which stabilises the "
            f"variance so that a few highly expressed genes do not dominate every "
            f"distance and principal component"
        )

    return scaled, notes
