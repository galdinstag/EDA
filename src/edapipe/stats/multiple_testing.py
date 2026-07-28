"""Multiple-testing correction.

Several analyses here run tests by the thousand -- every column's missingness
against every other column, every principal component against every covariate, every
gene module against every trait. At those counts, raw p-values are meaningless: a
screen of 5,000 tests at alpha=0.05 yields 250 "significant" results from pure noise.

Every such screen in this package therefore reports Benjamini-Hochberg q-values and
never raw p-values, and the report says so in the section notes.
"""

from __future__ import annotations

import numpy as np

__all__ = ["benjamini_hochberg"]


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted p-values (q-values).

    Controls the false discovery rate: the expected share of *rejections* that are
    false, rather than the probability of any false rejection at all. That is the
    right target for a screen whose purpose is to nominate candidates for a closer
    look, which is what every use in this package is.

    NaN inputs -- tests that could not be run -- propagate as NaN and are excluded
    from the ranking, so a skipped test never inflates the correction for the others.

    Parameters
    ----------
    p_values:
        Raw p-values, possibly containing NaN.

    Returns
    -------
    numpy.ndarray
        Adjusted values in ``[0, 1]``, aligned with the input and clipped at 1.

    Examples
    --------
    >>> import numpy as np
    >>> np.round(benjamini_hochberg(np.array([0.001, 0.008, 0.039, 0.041, 0.9])), 4)
    array([0.005 , 0.02  , 0.0512, 0.0512, 0.9   ])
    """
    p_values = np.asarray(p_values, dtype=float)
    result = np.full(p_values.shape, np.nan)

    valid = np.isfinite(p_values)
    n = int(valid.sum())
    if n == 0:
        return result

    values = p_values[valid]
    order = np.argsort(values)
    ranked = values[order]

    # q_i = min over j >= i of (n / j) * p_j, enforced by a reverse cumulative minimum
    # so the adjusted sequence is monotone in the original p-value ordering.
    scaled = ranked * n / np.arange(1, n + 1)
    monotone = np.minimum.accumulate(scaled[::-1])[::-1]

    adjusted = np.empty(n)
    adjusted[order] = np.clip(monotone, 0.0, 1.0)
    result[valid] = adjusted
    return result
