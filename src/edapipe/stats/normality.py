"""Normality diagnostics.

Tier 1 of the distribution analysis: cheap, vectorised, and run on every column.

The framing here is deliberately **effect-size first**. Every normality test is a
test of the null "these data are exactly normal", which is false for essentially all
real data. With 30,000 observations, a skew of 0.05 rejects at any conventional
alpha -- so a report built on p-values would flag every column as non-normal and tell
the reader nothing. What actually matters is whether a column is *normal enough* for
the method you intend to use, which is a question about magnitudes.

So we lead with skewness, excess kurtosis, and the QQ-plot R-squared, derive a
"practically normal" flag from thresholds on those, and report the formal tests
alongside as supporting detail with their sample-size caveat stated.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
from scipy import stats

__all__ = ["NormalityResult", "normality_tests", "qq_r_squared"]

logger = logging.getLogger(__name__)


class NormalityResult(dict):
    """Normality diagnostics for one column, as a plain dict subclass.

    A dict rather than a dataclass because these rows go straight into a DataFrame,
    and the field set differs by sample size (Shapiro-Wilk is omitted above
    :attr:`~edapipe.config.DistributionConfig.shapiro_max_n`).
    """


def qq_r_squared(values: np.ndarray) -> float:
    """Return the R-squared of the normal quantile-quantile plot.

    The squared correlation between the sorted data and the normal quantiles they
    would occupy if the data were normal -- the Filliben statistic. It is the
    numerical version of "does the QQ plot look straight", which is how a
    statistician actually judges normality, and unlike a p-value it does not become
    uninformative as ``n`` grows.

    Parameters
    ----------
    values:
        One column's finite values. Fewer than 8 points yields NaN, since the
        statistic is meaningless there.

    Returns
    -------
    float
        R-squared in ``[0, 1]``; 1 is a perfectly straight QQ plot.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> round(qq_r_squared(rng.normal(size=2000)), 2) >= 0.99
    True
    >>> round(qq_r_squared(rng.exponential(size=2000)), 2) < 0.95
    True
    """
    present = values[np.isfinite(values)]
    n = len(present)
    if n < 8:
        return float("nan")

    ordered = np.sort(present)
    # Blom plotting positions: the standard choice for a normal probability plot.
    plotting_positions = (np.arange(1, n + 1) - 0.375) / (n + 0.25)
    theoretical = stats.norm.ppf(plotting_positions)

    if np.std(ordered) == 0:
        return float("nan")
    correlation = np.corrcoef(ordered, theoretical)[0, 1]
    return float(correlation**2)


def normality_tests(
    values: np.ndarray,
    *,
    shapiro_max_n: int = 5000,
    skew_threshold: float = 0.5,
    kurtosis_threshold: float = 1.0,
    qq_r2_threshold: float = 0.98,
    random_state: int = 0,
) -> NormalityResult:
    """Assess how close one column is to normal, effect sizes first.

    Parameters
    ----------
    values:
        The column's values; non-finite entries are dropped.
    shapiro_max_n:
        Shapiro-Wilk is computed only below this sample size. Above it the test is
        both unreliable (SciPy warns that the p-value is approximate past 5,000) and
        pointless, since it rejects on trivial departures.
    skew_threshold, kurtosis_threshold, qq_r2_threshold:
        Thresholds defining the practical-normality flag.
    random_state:
        Seed for the subsample Shapiro-Wilk uses on large columns.

    Returns
    -------
    NormalityResult
        ``n``, ``skew``, ``excess_kurtosis``, ``qq_r2``, ``practically_normal``, and
        whichever formal tests were applicable.

    Notes
    -----
    ``practically_normal`` is a *heuristic summary*, not a test result. It means the
    column is close enough to normal that methods assuming normality are unlikely to
    be misled -- not that the data were drawn from a normal distribution.
    """
    present = values[np.isfinite(values)]
    n = len(present)
    outcome = NormalityResult(n=n)

    if n < 8 or np.std(present) == 0:
        outcome.update(
            skew=np.nan,
            excess_kurtosis=np.nan,
            qq_r2=np.nan,
            practically_normal=False,
            note="too few distinct observations to assess",
        )
        return outcome

    skew = float(stats.skew(present, bias=False))
    excess_kurtosis = float(stats.kurtosis(present, fisher=True, bias=False))
    r_squared = qq_r_squared(present)

    outcome.update(skew=skew, excess_kurtosis=excess_kurtosis, qq_r2=r_squared)

    # --- Formal tests, reported as supporting detail -------------------------
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if n <= shapiro_max_n:
            try:
                statistic, p_value = stats.shapiro(present)
                outcome["shapiro_p"] = float(p_value)
                outcome["shapiro_w"] = float(statistic)
            except ValueError:
                pass
        else:
            # Shapiro on a fixed-size random subsample keeps the test usable at scale;
            # the subsample size is stated so nobody mistakes it for the full column.
            rng = np.random.default_rng(random_state)
            sample = rng.choice(present, size=shapiro_max_n, replace=False)
            try:
                _, p_value = stats.shapiro(sample)
                outcome["shapiro_p"] = float(p_value)
                outcome["shapiro_n"] = shapiro_max_n
            except ValueError:
                pass

        if n >= 20:
            try:
                # D'Agostino-Pearson combines the skew and kurtosis tests; it scales
                # to any n, unlike Shapiro.
                _, p_value = stats.normaltest(present)
                outcome["dagostino_p"] = float(p_value)
            except ValueError:
                pass

        try:
            anderson = stats.anderson(present, dist="norm")
            outcome["anderson_stat"] = float(anderson.statistic)
            # Anderson-Darling has no p-value, only critical values; report the
            # tightest significance level at which the null still stands.
            exceeded = anderson.statistic > anderson.critical_values
            outcome["anderson_reject_at"] = (
                float(anderson.significance_level[exceeded][-1]) if exceeded.any() else np.nan
            )
        except (ValueError, AttributeError):
            pass

    outcome["practically_normal"] = bool(
        abs(skew) < skew_threshold
        and abs(excess_kurtosis) < kurtosis_threshold
        and np.isfinite(r_squared)
        and r_squared > qq_r2_threshold
    )
    return outcome
