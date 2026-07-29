"""Multivariate outlier scores: unusual *combinations* rather than unusual values.

A person 150 cm tall is ordinary and weighing 140 kg is ordinary; both together is
not. No per-column rule can see that, which is what these functions are for.

Every function here returns a **continuous** score plus, where one exists, the cutoff
that goes with it -- and returns ``None`` rather than raising when the input cannot
support the method. That convention matters: these run inside analyzers that must
degrade to "this view was unavailable, and here is why" rather than losing the whole
section, and it mirrors :class:`~edapipe.stats.outlier_rules.OutlierMask`, whose
``scores`` is ``None`` on its degenerate branches for the same reason.

Two notes on scaling, because both bite at the sizes this package targets:

* **Dimensionality.** All four methods degrade in high dimensions, in different ways.
  Mahalanobis needs a covariance estimate; distance-based methods lose contrast as
  dimensions accumulate; axis-parallel isolation splits one dimension at a time and
  is close to useless at several hundred. Running them on a modest number of principal
  components rather than the raw feature space is usually the right call, and it is
  what the H&E mode does.
* **Threads.** ``n_jobs`` is a parameter and not a constant. An isolation forest
  scoring 50,000 rows single-threaded takes minutes.
"""

from __future__ import annotations

import logging
import warnings
from typing import Literal

import numpy as np
from scipy import stats

__all__ = [
    "centroid_distances",
    "isolation_scores",
    "knn_distances",
    "lof_scores",
    "mahalanobis_distances",
]

logger = logging.getLogger(__name__)


def mahalanobis_distances(
    values: np.ndarray, *, alpha: float = 0.001
) -> tuple[np.ndarray | None, float]:
    """Return Mahalanobis distances and the chi-squared cutoff.

    Uses a Ledoit-Wolf shrunk covariance: the empirical covariance is singular
    whenever features outnumber observations (and badly conditioned well before
    that), which makes its inverse meaningless. Shrinkage keeps the estimate
    invertible without needing the caller to choose a regularisation constant.

    Parameters
    ----------
    values:
        ``(n, p)`` array, already imputed -- NaN propagates through the covariance.
    alpha:
        Chi-squared tail probability defining the cutoff.

    Returns
    -------
    distances, cutoff
        ``(None, nan)`` when the covariance could not be estimated.

    Notes
    -----
    The cutoff assumes multivariate normality. For data that is not remotely normal
    -- a deep-learning embedding, say -- treat it as a drawn reference line rather
    than a decision rule, and derive the decision from the score's own distribution.
    """
    from sklearn.covariance import LedoitWolf

    _n, p = values.shape
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimator = LedoitWolf(assume_centered=False).fit(values)
        distances = np.sqrt(np.maximum(estimator.mahalanobis(values), 0.0))
    except (ValueError, np.linalg.LinAlgError) as error:
        logger.warning("Mahalanobis distance unavailable: %s", error)
        return None, np.nan

    # Under multivariate normality the squared distance is chi-squared with p
    # degrees of freedom, which is where the cutoff comes from.
    cutoff = float(np.sqrt(stats.chi2.ppf(1.0 - alpha, df=p)))
    return distances, cutoff


def centroid_distances(values: np.ndarray) -> np.ndarray | None:
    """Return each row's Euclidean distance from the coordinate-wise median.

    The crude counterpart to :func:`mahalanobis_distances`, and worth having precisely
    *because* it is crude. Mahalanobis normalises by the covariance, so a large tight
    group of anomalies sharing one direction inflates the variance along that direction
    and then gets divided by it -- the group masks itself, and the further it sits from
    everything else the stronger the masking. A plain distance cannot do that.

    The centre is the median rather than the mean for the same reason: the anomalies
    should not get to move the origin toward themselves.

    Returns ``None`` only for empty input; there is nothing here that can fail.
    """
    if values.shape[0] == 0 or values.shape[1] == 0:
        return None
    centre = np.nanmedian(values, axis=0)
    centre = np.where(np.isfinite(centre), centre, 0.0)
    deviation = np.nan_to_num(values - centre, nan=0.0, posinf=0.0, neginf=0.0)
    return np.sqrt(np.einsum("ij,ij->i", deviation, deviation))


def isolation_scores(
    values: np.ndarray,
    *,
    contamination: float | Literal["auto"] = "auto",
    random_state: int = 0,
    n_estimators: int = 200,
    n_jobs: int = 1,
) -> np.ndarray | None:
    """Return isolation-forest decision scores, or ``None`` if unavailable.

    Sign convention is sklearn's: **negative is the anomalous side**. Callers wanting
    "larger means more outlying" must negate.

    Fitting is cheap at any ``n`` because each tree sees at most 256 rows; it is
    scoring every row against every tree that costs, which is why ``n_jobs`` is
    exposed rather than fixed.
    """
    from sklearn.ensemble import IsolationForest

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forest = IsolationForest(
                contamination=contamination,
                random_state=random_state,
                n_estimators=n_estimators,
                n_jobs=n_jobs,
            ).fit(values)
        return forest.decision_function(values)
    except ValueError as error:
        logger.warning("isolation forest unavailable: %s", error)
        return None


def knn_distances(
    values: np.ndarray,
    *,
    n_neighbors: int = 20,
    metric: str = "euclidean",
    reference: np.ndarray | None = None,
    n_jobs: int = 1,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Return each row's mean distance to its ``n_neighbors`` nearest neighbours.

    A row sitting far from everything is outlying in a way that needs no distributional
    assumption at all -- which is the complement to Mahalanobis, whose whole notion of
    distance comes from an assumed elliptical shape.

    ``algorithm="brute"`` is deliberate. KD-trees and ball-trees degrade above roughly
    twenty dimensions and would be *slower* than brute force in the regime this is used
    in, while brute force routes through BLAS and sklearn chunks the pairwise distance
    computation so peak memory stays bounded.

    Parameters
    ----------
    reference:
        Fit the neighbour index on these rows instead of ``values``, while still
        querying every row of ``values``. Bounds the cost on very large inputs at the
        price of estimating the neighbourhood from a subsample.

    Returns
    -------
    mean_distance, indices, distances
        ``mean_distance`` is ``(n,)``; ``indices`` and ``distances`` are ``(n, k)``
        with the self-match removed, so callers can reuse the graph rather than
        recomputing it. ``(None, None, None)`` when there are too few rows.
    """
    from sklearn.neighbors import NearestNeighbors

    n_rows = values.shape[0]
    fit_on = values if reference is None else reference
    # Ask for one extra neighbour: when querying the same rows the index was fitted
    # on, the nearest match is the row itself.
    self_matched = reference is None
    k = min(n_neighbors, fit_on.shape[0] - (1 if self_matched else 0))
    if k < 1 or n_rows < 2:
        return None, None, None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            index = NearestNeighbors(
                n_neighbors=k + (1 if self_matched else 0),
                metric=metric,
                algorithm="brute",
                n_jobs=n_jobs,
            ).fit(fit_on)
            distances, indices = index.kneighbors(values)
    except ValueError as error:
        logger.warning("nearest-neighbour search unavailable: %s", error)
        return None, None, None

    if self_matched:
        distances, indices = distances[:, 1:], indices[:, 1:]
    return distances.mean(axis=1), indices, distances


def lof_scores(
    values: np.ndarray,
    *,
    n_neighbors: int = 20,
    metric: str = "euclidean",
    n_jobs: int = 1,
) -> np.ndarray | None:
    """Return local outlier factors, oriented so **larger means more outlying**.

    LOF compares a row's local density with its neighbours' rather than with the whole
    dataset, which is what lets it flag a *small cluster* of anomalies. Global methods
    systematically miss those: forty near-identical artifact rows look like a
    legitimate minor mode to anything measuring distance from the overall centre.

    sklearn's ``negative_outlier_factor_`` is negated here, so the returned value is
    the familiar LOF where ~1 is typical and above 1 is locally sparse.
    """
    from sklearn.neighbors import LocalOutlierFactor

    n_rows = values.shape[0]
    k = min(n_neighbors, n_rows - 1)
    if k < 2:
        return None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # TODO: this refits a neighbour search that knn_distances has usually
            # already done, roughly doubling the cost of the most expensive step.
            # Deriving LOF from a cached (indices, distances) graph would remove it.
            estimator = LocalOutlierFactor(
                n_neighbors=k, metric=metric, novelty=False, n_jobs=n_jobs
            )
            estimator.fit(values)
        return -estimator.negative_outlier_factor_
    except ValueError as error:
        logger.warning("local outlier factor unavailable: %s", error)
        return None
