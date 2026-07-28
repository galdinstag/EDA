"""Univariate outlier rules.

Four rules, because they disagree in informative ways and no single one is right for
every column:

``z``
    Distance from the mean in standard deviations. Familiar, and *not robust*: a few
    extreme values inflate the standard deviation enough to hide themselves. Kept
    mainly as a baseline to compare the others against.
``modified_z``
    Iglewicz-Hoaglin: distance from the *median* in median-absolute-deviations,
    scaled so the statistic matches z under normality. Robust by construction --
    this is the rule to trust when the two disagree.
``iqr``
    Tukey fences at 1.5x and 3x the interquartile range. Distribution-free and the
    basis of the boxplot, so it is the rule that matches what a reader sees.
``percentile``
    Purely descriptive tail membership; makes no claim that a point is anomalous.

Each returns a boolean mask plus the thresholds used, so the report can state
*why* a value was flagged rather than only that it was.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

__all__ = [
    "OutlierMask",
    "iqr_outliers",
    "modified_zscore_outliers",
    "percentile_outliers",
    "robust_scale",
    "zscore_outliers",
]

logger = logging.getLogger(__name__)

_MAD_TO_SIGMA = 0.6744897501960817
"""Phi^-1(0.75). Scaling the MAD by this makes it a consistent estimator of sigma
under normality, which is what puts the modified z-score on the same scale as z."""

_MEANAD_TO_SIGMA = 1.2533141373155001
"""sqrt(pi/2). Converts a mean absolute deviation into a sigma estimate, used as the
fallback when the MAD is exactly zero."""


@dataclass(slots=True)
class OutlierMask:
    """Result of applying one outlier rule to one column.

    Attributes
    ----------
    mask:
        Boolean array, ``True`` where the value is flagged. NaN positions are always
        ``False`` -- a missing value is a missingness problem, not an outlier.
    lower, upper:
        The thresholds applied, in the column's own units, for reporting. NaN when
        the rule is one-sided or could not be computed.
    scores:
        The per-value statistic (z, modified z, or fence distance), so the report can
        rank flagged points by how extreme they are.
    method:
        Rule name.
    note:
        Set when the rule degraded or was skipped, e.g. a zero MAD fallback.
    """

    mask: np.ndarray
    lower: float = np.nan
    upper: float = np.nan
    scores: np.ndarray | None = None
    method: str = ""
    note: str = ""

    @property
    def n_flagged(self) -> int:
        """Number of values flagged."""
        return int(self.mask.sum())


def zscore_outliers(values: np.ndarray, threshold: float = 4.0) -> OutlierMask:
    """Flag values more than ``threshold`` standard deviations from the mean.

    Not robust, and deliberately reported alongside the robust rule so the
    disagreement is visible: when ``z`` flags nothing but ``modified_z`` flags a
    dozen points, the standard deviation has been inflated by the very outliers it
    was supposed to detect.
    """
    finite = np.isfinite(values)
    mask = np.zeros(values.shape, dtype=bool)
    scores = np.full(values.shape, np.nan)

    if finite.sum() < 3:
        return OutlierMask(mask, method="z", note="fewer than 3 observations")

    present = values[finite]
    mean = float(present.mean())
    std = float(present.std(ddof=1))
    if not np.isfinite(std) or std == 0:
        return OutlierMask(mask, method="z", note="zero variance")

    scores[finite] = (present - mean) / std
    mask[finite] = np.abs(scores[finite]) > threshold
    return OutlierMask(
        mask,
        lower=mean - threshold * std,
        upper=mean + threshold * std,
        scores=scores,
        method="z",
    )


def modified_zscore_outliers(values: np.ndarray, threshold: float = 3.5) -> OutlierMask:
    """Flag values by the median-absolute-deviation z-score.

    The MAD is zero whenever more than half the values are identical -- which is
    routine in zero-inflated count data. Dividing by it would make every non-modal
    value infinitely extreme, so the rule falls back to a mean-absolute-deviation
    scale estimate, and skips the column entirely if that is degenerate too. Both
    outcomes are recorded in :attr:`OutlierMask.note` and surface in the report.
    """
    finite = np.isfinite(values)
    mask = np.zeros(values.shape, dtype=bool)
    scores = np.full(values.shape, np.nan)

    if finite.sum() < 3:
        return OutlierMask(mask, method="modified_z", note="fewer than 3 observations")

    present = values[finite]
    median = float(np.median(present))
    mad = float(np.median(np.abs(present - median)))

    note = ""
    if mad > 0:
        scale = mad / _MAD_TO_SIGMA
    else:
        mean_ad = float(np.mean(np.abs(present - median)))
        if mean_ad > 0:
            scale = mean_ad * _MEANAD_TO_SIGMA
            note = (
                "the median absolute deviation is zero (over half the values are "
                "identical), so a mean-absolute-deviation scale was used instead"
            )
        else:
            return OutlierMask(
                mask,
                method="modified_z",
                note="all values are identical, so no dispersion scale exists",
            )

    scores[finite] = (present - median) / scale
    mask[finite] = np.abs(scores[finite]) > threshold
    return OutlierMask(
        mask,
        lower=median - threshold * scale,
        upper=median + threshold * scale,
        scores=scores,
        method="modified_z",
        note=note,
    )


def iqr_outliers(values: np.ndarray, multiplier: float = 1.5) -> OutlierMask:
    """Flag values outside the Tukey fences at ``multiplier`` x IQR.

    Distribution-free, and the rule a boxplot draws, so what it flags is exactly what
    a reader sees as a dot beyond the whisker.
    """
    finite = np.isfinite(values)
    mask = np.zeros(values.shape, dtype=bool)

    if finite.sum() < 4:
        return OutlierMask(mask, method=f"iqr_{multiplier:g}", note="fewer than 4 observations")

    present = values[finite]
    q1, q3 = np.percentile(present, [25, 75])
    iqr = q3 - q1
    if iqr == 0:
        return OutlierMask(
            mask,
            method=f"iqr_{multiplier:g}",
            note="the interquartile range is zero, so no fences could be placed",
        )

    lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
    mask[finite] = (present < lower) | (present > upper)

    # Distance beyond the nearer fence, in IQRs: a scale-free "how far out" measure.
    scores = np.full(values.shape, np.nan)
    scores[finite] = np.maximum(lower - present, present - upper) / iqr
    return OutlierMask(mask, lower=lower, upper=upper, scores=scores, method=f"iqr_{multiplier:g}")


def percentile_outliers(values: np.ndarray, lower_pct: float = 0.1, upper_pct: float = 99.9) -> OutlierMask:
    """Flag values in the extreme tails by rank.

    Purely descriptive: this always flags roughly the same *fraction* of any column,
    whatever its shape, so it says "these are the most extreme values" and never
    "these are anomalous".
    """
    finite = np.isfinite(values)
    mask = np.zeros(values.shape, dtype=bool)
    if finite.sum() < 10:
        return OutlierMask(mask, method="percentile", note="fewer than 10 observations")

    present = values[finite]
    lower, upper = np.percentile(present, [lower_pct, upper_pct])
    mask[finite] = (present < lower) | (present > upper)
    return OutlierMask(mask, lower=float(lower), upper=float(upper), method="percentile")


def robust_scale(values: np.ndarray) -> np.ndarray:
    """Centre by the median and scale by the MAD, column-wise.

    Used before multivariate detection so that a single wildly-scaled feature cannot
    dominate the distance metric. Columns with no usable dispersion are returned
    centred but unscaled rather than divided by zero.
    """
    median = np.nanmedian(values, axis=0)
    mad = np.nanmedian(np.abs(values - median), axis=0)
    scale = mad / _MAD_TO_SIGMA

    # Fall back to the standard deviation, then to 1, so the output is always finite.
    fallback = np.nanstd(values, axis=0)
    scale = np.where(scale > 0, scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    return (values - median) / scale
