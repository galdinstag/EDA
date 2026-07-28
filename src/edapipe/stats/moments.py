"""Vectorised descriptive statistics.

Tier 1 of the distribution analysis, and the source of the numeric summary table in
the overview. Everything here runs on every column, always, because it is cheap:
one pass of NumPy reductions over the numeric block rather than a Python loop.

The expensive tier -- maximum-likelihood family fitting -- lives in
:mod:`edapipe.stats.fitting` and is deliberately capped.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

__all__ = [
    "coefficient_of_variation",
    "describe_matrix",
    "nan_moments",
    "quantile_table",
]

logger = logging.getLogger(__name__)


def nan_moments(values: np.ndarray) -> dict[str, np.ndarray]:
    """Return per-column mean, std, skewness, and excess kurtosis, ignoring NaN.

    Computed from central moments directly rather than via :mod:`scipy.stats`, which
    would need a Python loop or a masked array over thousands of columns.

    Conventions match pandas and ``scipy.stats(bias=False)`` exactly, which matters
    because these numbers are compared against those libraries constantly:

    * sample standard deviation, ``ddof=1``;
    * **bias-corrected** skewness (the Fisher-Pearson G1) and kurtosis (G2), not the
      raw population moments -- the two differ by several percent at moderate ``n``;
    * Fisher kurtosis, so a normal distribution scores 0 rather than 3.

    Parameters
    ----------
    values:
        ``(n, p)`` array. NaN marks missing.

    Returns
    -------
    dict
        ``n``, ``mean``, ``std``, ``skew``, ``kurtosis`` -- each a length-``p`` array.
        Columns with too few observations for a given moment yield NaN rather than a
        misleading number: the corrected skewness needs 3 points, kurtosis 4.
    """
    mask = ~np.isnan(values)
    n = mask.sum(axis=0).astype(np.float64)

    with np.errstate(invalid="ignore", divide="ignore"):
        total = np.nansum(values, axis=0)
        mean = np.where(n > 0, total / np.maximum(n, 1), np.nan)

        centred = np.where(mask, values - mean, 0.0)
        sum_sq = np.sum(centred**2, axis=0)
        m2 = sum_sq / np.maximum(n, 1)
        m3 = np.sum(centred**3, axis=0) / np.maximum(n, 1)
        m4 = np.sum(centred**4, axis=0) / np.maximum(n, 1)

        variance = np.where(n > 1, sum_sq / np.maximum(n - 1, 1), np.nan)
        std = np.sqrt(variance)

        # A zero-variance column has no defined shape; NaN is the honest answer.
        safe_m2 = np.where(m2 > 0, m2, np.nan)

        # Biased (population) estimates, then the standard small-sample corrections.
        g1 = m3 / safe_m2**1.5
        g2 = m4 / safe_m2**2 - 3.0

        with np.errstate(invalid="ignore", divide="ignore"):
            skew = np.where(n >= 3, g1 * np.sqrt(n * (n - 1)) / np.maximum(n - 2, 1), np.nan)
            kurtosis = np.where(
                n >= 4,
                ((n + 1) * g2 + 6) * (n - 1) / np.maximum((n - 2) * (n - 3), 1),
                np.nan,
            )

    return {"n": n, "mean": mean, "std": std, "skew": skew, "kurtosis": kurtosis}


def quantile_table(values: np.ndarray, quantiles: tuple[float, ...]) -> np.ndarray:
    """Return ``(len(quantiles), p)`` NaN-aware quantiles for a numeric block.

    ``np.nanquantile`` warns loudly on all-NaN columns and returns NaN, which is what
    we want; the warning is suppressed because an empty column is an expected, and
    separately reported, condition rather than a surprise.
    """
    if values.shape[1] == 0:
        return np.empty((len(quantiles), 0))
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanquantile(values, quantiles, axis=0)


def coefficient_of_variation(mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Return ``std / |mean|``, or NaN where the mean is zero.

    Scale-free dispersion, which is what makes a housekeeping-gene stability check
    or a cross-feature comparison meaningful. Undefined at a zero mean, and
    misleading for data spanning zero -- callers restrict it to positive columns.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.where(np.abs(mean) > 0, std / np.abs(mean), np.nan)
    return cv


DEFAULT_QUANTILES: tuple[float, ...] = (0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0)
"""Quantiles reported by :func:`describe_matrix`.

The 1st and 99th percentiles sit alongside the min and max deliberately: comparing
them is the quickest read on whether a column's extremes are a smooth tail or a
couple of detached points.
"""


def describe_matrix(
    names: list[str],
    values: np.ndarray,
    *,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> pd.DataFrame:
    """Return a per-column descriptive summary of a numeric block.

    Parameters
    ----------
    names:
        Column names, aligned with the columns of ``values``.
    values:
        ``(n, p)`` array with NaN for missing.
    quantiles:
        Quantiles to include, in ``[0, 1]``.

    Returns
    -------
    pandas.DataFrame
        Indexed by column name, with counts, moments, quantiles, IQR, coefficient of
        variation, and range.

    Examples
    --------
    >>> import numpy as np
    >>> table = describe_matrix(["a"], np.arange(10, dtype=float).reshape(-1, 1))
    >>> round(float(table.loc["a", "mean"]), 2)
    4.5
    """
    if values.shape[1] == 0:
        return pd.DataFrame(index=pd.Index([], name="column"))

    moments = nan_moments(values.astype(np.float64, copy=False))
    quantile_values = quantile_table(values, quantiles)

    table = pd.DataFrame(
        {
            "n": moments["n"].astype(np.int64),
            "n_missing": values.shape[0] - moments["n"].astype(np.int64),
            "mean": moments["mean"],
            "std": moments["std"],
            "skew": moments["skew"],
            "kurtosis": moments["kurtosis"],
        },
        index=pd.Index(names, name="column"),
    )

    for i, q in enumerate(quantiles):
        label = {0.0: "min", 0.5: "median", 1.0: "max"}.get(q, f"p{q * 100:g}")
        table[label] = quantile_values[i]

    if "p25" in table and "p75" in table:
        table["iqr"] = table["p75"] - table["p25"]
    if "min" in table and "max" in table:
        table["range"] = table["max"] - table["min"]
    table["cv"] = coefficient_of_variation(moments["mean"], moments["std"])

    return table
