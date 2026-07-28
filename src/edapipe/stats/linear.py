"""Association of continuous scores with sample covariates, and variance partition.

Used to answer the question that decides whether an RNA-seq experiment is
interpretable: **what do the dominant axes of variation actually correspond to?** If
PC1 tracks the sequencing batch rather than the treatment, the experiment is
confounded and no amount of downstream analysis fixes it.

Each score-covariate pair gets the test appropriate to the covariate's type -- Kruskal
for categorical, Spearman for continuous -- and every p-value is FDR-corrected across
the whole grid, because a 10-PC by 8-covariate screen is 80 tests and raw p-values
there mean nothing.

The variance partition is reported in two explicitly labelled tiers, because the
single-number version is the most commonly misread output in this whole area:

**Tier A -- marginal.** How much variance each covariate explains *on its own*.
Confounded covariates each claim the same variance, so the shares routinely sum well
past 100%. That is not a bug; it is what confounding looks like.

**Tier B -- sequential.** Type-I sums of squares from a QR decomposition. Shares sum
to at most 100%, but the split between correlated terms depends entirely on the order
they enter. Order-dependent, and labelled as such.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "associate_scores_with_covariates",
    "marginal_variance_explained",
    "sequential_variance_explained",
]

logger = logging.getLogger(__name__)

_MIN_GROUP_SIZE = 3
"""Minimum observations per level for a categorical covariate to be testable."""


def _is_categorical(series: pd.Series, max_levels: int = 20) -> bool:
    """Decide whether a metadata column should be treated as categorical."""
    if not pd.api.types.is_numeric_dtype(series):
        return True
    return int(series.nunique(dropna=True)) <= min(max_levels, max(2, len(series) // 5))


def associate_scores_with_covariates(
    scores: np.ndarray,
    score_names: list[str],
    metadata: pd.DataFrame,
    *,
    max_levels: int = 20,
) -> pd.DataFrame:
    """Test every score against every covariate with a type-appropriate test.

    Categorical covariates use the Kruskal-Wallis test and continuous ones use
    Spearman correlation. Both are rank-based, deliberately: PC scores are not
    normally distributed and are frequently dominated by a few extreme samples, which
    is exactly the situation where ANOVA and Pearson mislead.

    An effect size accompanies every p-value -- ``eta^2`` for Kruskal, ``rho`` for
    Spearman -- because at large sample sizes significance says little about magnitude.

    Parameters
    ----------
    scores:
        ``(n_samples, n_scores)`` array, e.g. PC scores or module eigengenes.
    score_names:
        Column labels for ``scores``.
    metadata:
        Per-sample covariates, indexed compatibly.
    max_levels:
        Above this many distinct values a numeric covariate is treated as continuous.

    Returns
    -------
    pandas.DataFrame
        One row per testable pair, with ``score``, ``covariate``, ``type``, ``test``,
        ``effect_size``, ``p``, and ``n``. Callers add the FDR-corrected ``q``.
    """
    records: list[dict[str, object]] = []

    for column in metadata.columns:
        covariate = metadata[column]
        if covariate.notna().sum() < 2 * _MIN_GROUP_SIZE:
            continue

        categorical = _is_categorical(covariate, max_levels)
        for index, name in enumerate(score_names):
            score = pd.Series(scores[:, index], index=metadata.index)
            paired = pd.DataFrame({"score": score, "covariate": covariate}).dropna()
            if len(paired) < 2 * _MIN_GROUP_SIZE:
                continue

            outcome = (
                _kruskal(paired) if categorical else _spearman(paired)
            )
            if outcome is None:
                continue
            test, effect, p_value = outcome

            records.append(
                {
                    "score": name,
                    "covariate": column,
                    "type": "categorical" if categorical else "continuous",
                    "test": test,
                    "effect_size": effect,
                    "p": p_value,
                    "n": len(paired),
                }
            )

    return pd.DataFrame(records)


def _kruskal(paired: pd.DataFrame) -> tuple[str, float, float] | None:
    """Kruskal-Wallis across covariate levels, with an eta-squared effect size."""
    groups = [
        group["score"].to_numpy()
        for _, group in paired.groupby("covariate", observed=True)
        if len(group) >= _MIN_GROUP_SIZE
    ]
    if len(groups) < 2:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            statistic, p_value = stats.kruskal(*groups)
    except ValueError:
        return None

    # eta^2 for the H statistic (Tomczak & Tomczak): the share of rank variance
    # attributable to group membership, on the same 0-1 scale as an R-squared.
    n = sum(len(g) for g in groups)
    k = len(groups)
    eta_squared = (statistic - k + 1) / (n - k) if n > k else np.nan
    return "kruskal", float(np.clip(eta_squared, 0.0, 1.0)), float(p_value)


def _spearman(paired: pd.DataFrame) -> tuple[str, float, float] | None:
    """Spearman correlation between a score and a continuous covariate."""
    values = pd.to_numeric(paired["covariate"], errors="coerce")
    usable = values.notna()
    if usable.sum() < 2 * _MIN_GROUP_SIZE:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            outcome = stats.spearmanr(paired["score"][usable], values[usable])
    except ValueError:
        return None
    if not np.isfinite(outcome.statistic):
        return None
    return "spearman", float(outcome.statistic), float(outcome.pvalue)


def _design_matrix(metadata: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, list[int]]:
    """Build a design matrix, one-hot encoding categoricals with a dropped reference.

    Returns the matrix (without an intercept column) and the number of columns each
    term contributed, which the sequential partition needs to attribute sums of
    squares back to terms.
    """
    blocks: list[np.ndarray] = []
    widths: list[int] = []

    for column in columns:
        series = metadata[column]
        if _is_categorical(series):
            dummies = pd.get_dummies(series, drop_first=True, dummy_na=False)
            block = dummies.to_numpy(dtype=np.float64)
        else:
            numeric = pd.to_numeric(series, errors="coerce")
            block = numeric.fillna(numeric.median()).to_numpy(dtype=np.float64).reshape(-1, 1)
        if block.shape[1] == 0:
            widths.append(0)
            continue
        blocks.append(block)
        widths.append(block.shape[1])

    if not blocks:
        return np.empty((len(metadata), 0)), widths
    return np.column_stack(blocks), widths


def marginal_variance_explained(
    scores: np.ndarray, score_names: list[str], metadata: pd.DataFrame
) -> pd.DataFrame:
    """Tier A: variance each covariate explains on its own.

    One univariate regression per covariate, ignoring all the others. Interpretable
    and easy to compute, but **the shares do not partition the variance**: two
    correlated covariates each get credit for the same variation, so the column can
    sum to well over 100%. That is a property of confounded designs, not an error, and
    the report labels it as marginal for exactly this reason.

    Returns
    -------
    pandas.DataFrame
        Scores as rows, covariates as columns, values as percentages.
    """
    rows: dict[str, dict[str, float]] = {}

    for index, name in enumerate(score_names):
        target = scores[:, index].astype(np.float64)
        total = float(((target - target.mean()) ** 2).sum())
        entry: dict[str, float] = {}

        for column in metadata.columns:
            design, _ = _design_matrix(metadata, [column])
            if design.shape[1] == 0 or total <= 0:
                entry[column] = np.nan
                continue
            entry[column] = 100.0 * _r_squared(design, target, total)
        rows[name] = entry

    return pd.DataFrame(rows).T


def sequential_variance_explained(
    scores: np.ndarray,
    score_names: list[str],
    metadata: pd.DataFrame,
    order: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Tier B: Type-I (sequential) variance partition.

    Each term is credited only with the variance it explains *beyond* the terms
    already entered, so the shares are a genuine partition summing to at most 100%.
    The cost is that the split between correlated terms depends entirely on the entry
    order -- swap two confounded covariates and their shares swap too.

    Returns
    -------
    table, order
        Percentages with a ``residual`` column, and the term order actually used, so
        the report can state it.
    """
    columns = [c for c in (order or list(metadata.columns)) if c in metadata.columns]
    if not columns:
        return pd.DataFrame(), []

    rows: dict[str, dict[str, float]] = {}
    for index, name in enumerate(score_names):
        target = scores[:, index].astype(np.float64)
        total = float(((target - target.mean()) ** 2).sum())
        entry: dict[str, float] = {}
        previous = 0.0

        for position in range(1, len(columns) + 1):
            design, _ = _design_matrix(metadata, columns[:position])
            cumulative = _r_squared(design, target, total) if design.shape[1] and total > 0 else 0.0
            # Cumulative R-squared is non-decreasing in exact arithmetic; clamp the
            # increment so floating-point noise cannot produce a negative share.
            entry[columns[position - 1]] = 100.0 * max(0.0, cumulative - previous)
            previous = cumulative

        entry["residual"] = 100.0 * max(0.0, 1.0 - previous)
        rows[name] = entry

    return pd.DataFrame(rows).T, columns


def _r_squared(design: np.ndarray, target: np.ndarray, total_ss: float) -> float:
    """Return the R-squared of ``target`` on ``design`` plus an intercept."""
    if total_ss <= 0:
        return 0.0
    augmented = np.column_stack([np.ones(len(design)), design])
    try:
        coefficients, *_ = np.linalg.lstsq(augmented, target, rcond=None)
    except np.linalg.LinAlgError:
        return 0.0
    residual = target - augmented @ coefficients
    return float(np.clip(1.0 - float((residual**2).sum()) / total_ss, 0.0, 1.0))
