"""Highly variable gene selection.

Most genes in an expression matrix do not vary meaningfully across samples. Selecting
the ones that do is not merely an optimisation: it is what makes PCA, clustering, and
embeddings reflect biology rather than the counting noise of twenty thousand
uninformative genes.

The difficulty is that raw variance is useless for this. Expression variance scales
with expression *level*, so ranking genes by variance just ranks them by mean and
returns the ribosomal genes every time. Both methods here correct for that, in
different ways:

``dispersion``
    Bin genes by mean expression, then z-score dispersion **within each bin**. A gene
    competes only against genes expressed at a comparable level. This is the
    Seurat-v1 / scanpy ``cell_ranger`` approach -- simple, robust, and easy to explain.
``variance_stabilizing``
    Fit the mean-variance trend with a lowess-style regression, then rank genes by
    variance relative to what the trend predicts for their mean. Seurat v3's method.
    Smoother than binning, and it does not inherit an arbitrary bin count.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

__all__ = ["dispersion_hvg", "select_hvg", "variance_stabilizing_hvg"]

logger = logging.getLogger(__name__)


def dispersion_hvg(values: np.ndarray, genes: pd.Index, n_bins: int = 20) -> pd.DataFrame:
    """Rank genes by dispersion, standardised within mean-expression bins.

    Bins are quantile-based rather than equal-width: expression means span orders of
    magnitude, so equal-width bins would put almost every gene in the first one.

    Parameters
    ----------
    values:
        Samples x genes, normalised (log scale is fine and typical).
    genes:
        Gene names.
    n_bins:
        Expression bins. More bins control for level more tightly but leave fewer
        genes per bin to estimate the within-bin spread from.

    Returns
    -------
    pandas.DataFrame
        Indexed by gene, with ``mean``, ``dispersion``, ``bin``, and
        ``normalised_dispersion`` -- the last being the selection criterion.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.nanmean(values, axis=0)
        variance = np.nanvar(values, axis=0, ddof=1)
        dispersion = np.where(mean > 0, variance / mean, np.nan)

    table = pd.DataFrame({"mean": mean, "dispersion": dispersion}, index=genes)

    # Rank-based binning tolerates the many ties that zero-inflated data produces,
    # where plain quantile cuts collapse to duplicate edges.
    ranks = pd.Series(mean, index=genes).rank(method="first")
    table["bin"] = pd.cut(ranks, bins=min(n_bins, max(2, len(genes) // 20)), labels=False)

    grouped = table.groupby("bin", observed=True)["dispersion"]
    bin_mean = grouped.transform("mean")
    bin_std = grouped.transform("std")

    with np.errstate(divide="ignore", invalid="ignore"):
        # A bin whose genes all share one dispersion has no spread to standardise by;
        # zero is the honest answer there, not infinity.
        table["normalised_dispersion"] = np.where(
            bin_std > 0, (table["dispersion"] - bin_mean) / bin_std, 0.0
        )
    return table


def variance_stabilizing_hvg(values: np.ndarray, genes: pd.Index, span: float = 0.3) -> pd.DataFrame:
    """Rank genes by variance in excess of the fitted mean-variance trend.

    Fits ``log10(variance)`` against ``log10(mean)`` with a lowess smoother, then
    scores each gene by how far its variance exceeds the prediction. Because the trend
    is fitted rather than binned, neighbouring genes are compared smoothly instead of
    falling either side of an arbitrary bin edge.

    Parameters
    ----------
    values:
        Samples x genes, normalised.
    genes:
        Gene names.
    span:
        Lowess smoothing fraction. Larger is smoother.

    Returns
    -------
    pandas.DataFrame
        Indexed by gene, with ``mean``, ``variance``, ``expected_variance``, and
        ``standardised_variance`` -- the last being the selection criterion.
    """
    from statsmodels.nonparametric.smoothers_lowess import lowess

    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.nanmean(values, axis=0)
        variance = np.nanvar(values, axis=0, ddof=1)

    table = pd.DataFrame({"mean": mean, "variance": variance}, index=genes)
    usable = (mean > 0) & (variance > 0) & np.isfinite(mean) & np.isfinite(variance)

    table["expected_variance"] = np.nan
    table["standardised_variance"] = 0.0
    if usable.sum() < 10:
        logger.warning("too few expressed genes to fit a mean-variance trend")
        return table

    log_mean = np.log10(mean[usable])
    log_variance = np.log10(variance[usable])
    order = np.argsort(log_mean)

    fitted = lowess(
        log_variance[order], log_mean[order], frac=span, return_sorted=False, it=1
    )
    expected = np.empty(int(usable.sum()))
    expected[order] = fitted

    table.loc[usable, "expected_variance"] = 10**expected
    # Excess variance on the log scale: how many orders of magnitude above the trend.
    table.loc[usable, "standardised_variance"] = log_variance - expected
    return table


def select_hvg(
    values: np.ndarray,
    genes: pd.Index,
    n_top: int = 2000,
    method: str = "dispersion",
) -> tuple[list[str], pd.DataFrame]:
    """Select the ``n_top`` most variable genes.

    Parameters
    ----------
    values:
        Samples x genes, normalised.
    genes:
        Gene names.
    n_top:
        How many to select. Values at or above the gene count return everything.
    method:
        ``"dispersion"`` or ``"variance_stabilizing"``; see the module docstring.

    Returns
    -------
    selected, table
        The chosen gene names in the matrix's original order (so downstream slicing
        stays cheap and heatmaps stay interpretable), and the full scoring table with
        an ``hvg`` flag.
    """
    if method == "variance_stabilizing":
        table = variance_stabilizing_hvg(values, genes)
        criterion = "standardised_variance"
    elif method == "dispersion":
        table = dispersion_hvg(values, genes)
        criterion = "normalised_dispersion"
    else:
        raise ValueError(f"unknown HVG method {method!r}")

    n_top = min(n_top, len(genes))
    ranked = table[criterion].fillna(-np.inf).sort_values(ascending=False)
    chosen = set(ranked.index[:n_top])

    table["hvg"] = table.index.isin(chosen)
    table["rank"] = table[criterion].rank(ascending=False, method="first")

    selected = [str(g) for g in genes if g in chosen]
    logger.info("selected %d highly variable genes of %d by %s", len(selected), len(genes), method)
    return selected, table
