"""Association measures for mixed-type variable pairs.

Pearson and Spearman only speak to numeric pairs. A dataset with categorical columns
has three kinds of pair, each needing its own measure, and the useful thing is to put
all three on one comparable ``[0, 1]`` scale so a single matrix can be read across:

===================  ==================  ====================================
Pair                 Measure             Interpretation
===================  ==================  ====================================
numeric x numeric    ``|Spearman rho|``   monotone association strength
categorical x cat.   Cramer's V           chi-squared, normalised by table size
categorical x num.   correlation ratio η  share of variance between groups
===================  ==================  ====================================

All three are magnitudes, not signed. That is a real loss of information for the
numeric pairs -- which is why the dedicated correlation section reports signed
coefficients, and this matrix exists only to bring categorical variables into the
picture at all.

Cramer's V is bias-corrected (Bergsma), because the uncorrected statistic grows with
table size and would make a high-cardinality column look associated with everything.

Everything here is a Python-level double loop, so it is quadratic in a way the numeric
path is not. It is capped accordingly.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["association_matrix", "correlation_ratio", "cramers_v"]

logger = logging.getLogger(__name__)


def cramers_v(x: pd.Series, y: pd.Series, *, bias_correction: bool = True) -> float:
    """Return Cramer's V between two categorical series.

    A chi-squared statistic rescaled to ``[0, 1]``, where 0 is independence and 1 is
    perfect determination.

    The Bergsma bias correction matters more than it sounds: the uncorrected V grows
    with the number of table cells, so an ID-like column with hundreds of levels would
    score high against everything purely as an artefact. With the correction, that
    inflation is removed and a genuinely independent pair scores near zero.

    Returns NaN when the pair has too few complete observations or either variable is
    constant, since V is undefined there.
    """
    paired = pd.concat([x, y], axis=1).dropna()
    if len(paired) < 10:
        return float("nan")

    table = pd.crosstab(paired.iloc[:, 0], paired.iloc[:, 1]).to_numpy()
    if min(table.shape) < 2:
        return float("nan")

    n = table.sum()
    if n == 0:
        return float("nan")

    try:
        chi2 = stats.chi2_contingency(table, correction=False)[0]
    except ValueError:
        return float("nan")

    phi2 = chi2 / n
    rows, cols = table.shape

    if not bias_correction:
        return float(np.sqrt(phi2 / (min(rows, cols) - 1)))

    # Bergsma (2013): subtract the expected value of phi2 under independence, then
    # shrink the table dimensions correspondingly.
    phi2_corrected = max(0.0, phi2 - (cols - 1) * (rows - 1) / (n - 1))
    rows_corrected = rows - (rows - 1) ** 2 / (n - 1)
    cols_corrected = cols - (cols - 1) ** 2 / (n - 1)
    denominator = min(rows_corrected - 1, cols_corrected - 1)
    if denominator <= 0:
        return float("nan")
    return float(np.sqrt(phi2_corrected / denominator))


def correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    """Return the correlation ratio (eta) between a categorical and a numeric series.

    The square root of the share of the numeric variable's total variance that lies
    *between* category means rather than within them -- the same quantity as the
    R-squared of a one-way ANOVA, on a ``[0, 1]`` scale directly comparable to a
    correlation magnitude.

    Returns NaN when there are fewer than two usable groups or the numeric variable is
    constant.
    """
    paired = pd.concat([categories, values], axis=1).dropna()
    if len(paired) < 10:
        return float("nan")

    labels = paired.iloc[:, 0]
    numbers = pd.to_numeric(paired.iloc[:, 1], errors="coerce")
    paired = pd.DataFrame({"g": labels, "v": numbers}).dropna()
    if paired["g"].nunique() < 2:
        return float("nan")

    grand_mean = paired["v"].mean()
    total_ss = float(((paired["v"] - grand_mean) ** 2).sum())
    if total_ss == 0:
        return float("nan")

    grouped = paired.groupby("g", observed=True)["v"]
    between_ss = float((grouped.count() * (grouped.mean() - grand_mean) ** 2).sum())
    return float(np.sqrt(max(0.0, between_ss) / total_ss))


def association_matrix(
    frame: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
    *,
    max_features: int = 100,
) -> tuple[pd.DataFrame, list[str]]:
    """Build a comparable association matrix across mixed variable types.

    Parameters
    ----------
    frame:
        Source data.
    numeric_columns, categorical_columns:
        Column names by type, from the inferred schema.
    max_features:
        Total column cap. This routine is a Python double loop with a ``crosstab`` or
        ``groupby`` per pair, so it is genuinely quadratic; the cap keeps it from
        dominating the run.

    Returns
    -------
    matrix, notes:
        A symmetric ``[0, 1]`` matrix indexed by column name, and any disclosures.
    """
    notes: list[str] = []
    columns = list(numeric_columns) + list(categorical_columns)

    if len(columns) > max_features:
        # Keep the balance between types rather than truncating one away entirely.
        keep_numeric = numeric_columns[: max(1, max_features * len(numeric_columns) // len(columns))]
        keep_categorical = categorical_columns[: max_features - len(keep_numeric)]
        notes.append(
            f"the mixed-type association matrix covers {len(keep_numeric)} numeric "
            f"and {len(keep_categorical)} categorical columns of "
            f"{len(numeric_columns)} and {len(categorical_columns)}; it is quadratic "
            f"in the column count (raise correlation.max_features_mixed to widen it)"
        )
        numeric_columns, categorical_columns = keep_numeric, keep_categorical
        columns = list(numeric_columns) + list(categorical_columns)

    numeric_set = set(numeric_columns)
    size = len(columns)
    values = np.full((size, size), np.nan)
    np.fill_diagonal(values, 1.0)

    for i in range(size):
        for j in range(i + 1, size):
            a, b = columns[i], columns[j]
            a_numeric, b_numeric = a in numeric_set, b in numeric_set

            if a_numeric and b_numeric:
                pair = frame[[a, b]].apply(pd.to_numeric, errors="coerce").dropna()
                if len(pair) < 10:
                    continue
                with np.errstate(all="ignore"):
                    rho = stats.spearmanr(pair[a], pair[b]).statistic
                score = abs(float(rho)) if np.isfinite(rho) else np.nan
            elif not a_numeric and not b_numeric:
                score = cramers_v(frame[a], frame[b])
            elif a_numeric:
                score = correlation_ratio(frame[b], frame[a])
            else:
                score = correlation_ratio(frame[a], frame[b])

            values[i, j] = values[j, i] = score

    matrix = pd.DataFrame(values, index=columns, columns=columns)
    return matrix, notes
