"""The tile outlier ensemble: five views combined into one continuous score.

Artifact tiles are not extreme in any single embedding dimension. A blurred tile, a
pen mark, a fold -- each is an unusual *position* in the embedding, ordinary along
every axis taken alone. So every method here is multivariate, and each fails in a
different way, which is the whole reason for combining them:

================ ========================================================
Method           What it sees, and what it misses
================ ========================================================
Distance from    Plain Euclidean distance from the median. Crude, and
centre           valuable for it: no covariance to be masked by, so it is
                 the method that catches a large dense clump of
                 background tiles. Blind to anything near the centre.
Mahalanobis      Distance from the centre, correlation-aware. Sharper than
                 the above on scattered anomalies, but a tight group
                 sharing one direction inflates the variance along that
                 direction and then hides behind it.
k-NN distance    Distance to the nearest neighbours, assumption-free. A
                 tile far from *everything* is outlying, full stop. Misses
                 anomalies that arrive in company.
LOF              Local density against neighbours' density. Catches a
                 *small* isolated group, where the global methods see a
                 legitimate minor mode. Fails once the group is larger
                 than ``n_neighbors``, since then a member's neighbours
                 are all equally dense.
Isolation        Random axis-parallel splits. Structurally unlike the
forest           other four, so it fails independently of them, which is
                 what earns it a place even where it is the weakest.
================ ========================================================

Measured on the synthetic fixture, no single method finds every planted artifact class
and no class is missed by all of them -- which is the property the ensemble is built on
rather than an assumption it makes. The pairwise agreement table in the report is there
so this can be checked on real data: methods agreeing almost perfectly are one method
with extra runtime.

**Combination.** Each method's raw scores are replaced by their percentile rank, then
averaged. Ranks make incommensurable scales comparable without assuming anything about
their distributions. The mean is *not* re-ranked afterwards: that would flatten it back
to uniform and discard exactly the information worth keeping, since a tile at the
99.9th percentile on every method is meaningfully worse than one that is extreme on two
and mid-pack on the rest.

**Flagging** requires agreement: a tile is flagged when at least ``min_methods``
independently call it extreme, where each method's cutoff is a one-sided MAD-based
modified z-score on its own raw scores.

Three alternatives were rejected, each for making the answer independent of the data.
Cutting the *consensus* at a fixed quantile would make "the worst 1% of tiles are
outliers" true by construction, on a clean slide as much as a ruined one. Cutting each
*method* at a fixed percentile has the same flaw and a second one: it caps how many
tiles can possibly be flagged, and artifact coverage on a real slide runs from a few
percent to a third, most of it background. And each method's own built-in cutoff is
unusable because the isolation forest's and LOF's both derive from a ``contamination``
parameter, so they flag a preset fraction whatever they are shown.

A robust cutoff has none of those problems: it follows the shape of each method's score
distribution, returns nothing when that distribution is tight, and scales up when it is
not. Agreement across methods then does the rest, and a clean slide can legitimately
report zero flagged tiles -- which is an answer this has to be able to give.

A caveat on the input, since it dominates everything above: these methods want the
embedding *untransformed*. L2-normalising each tile first -- superficially attractive,
since it turns Euclidean distance into cosine -- projects every tile onto the unit
sphere and so makes distance-from-centre constant by construction. On the synthetic
fixture that alone drops recall from 0.96 to 0.34. Use ``knn_metric="cosine"`` to get
scale-free neighbours instead; it leaves the global methods their magnitude.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from edapipe.stats.outlier_multivariate import (
    centroid_distances,
    isolation_scores,
    knn_distances,
    lof_scores,
    mahalanobis_distances,
)

__all__ = ["METHODS", "EnsembleScores", "compute_ensemble", "percentile_rank"]

logger = logging.getLogger(__name__)

METHODS: tuple[str, ...] = ("centroid", "mahalanobis", "knn", "lof", "isolation")
"""Every method the ensemble knows how to run."""

_LABELS: dict[str, str] = {
    "centroid": "distance from centre",
    "mahalanobis": "Mahalanobis distance",
    "knn": "k-NN distance",
    "lof": "local outlier factor",
    "isolation": "isolation forest",
}


@dataclass
class EnsembleScores:
    """Per-tile ensemble output.

    Attributes
    ----------
    frame:
        One row per tile: each method's raw score and percentile, the consensus
        ``outlier_score``, ``n_methods_extreme``, ``driven_by``, and ``flagged``.
    methods:
        Methods that actually contributed, in ensemble order.
    skipped:
        Method name to the reason it did not contribute.
    mahalanobis_cutoff:
        The chi-squared reference distance, or NaN. A drawn reference only -- see
        :func:`~edapipe.stats.outlier_multivariate.mahalanobis_distances`.
    neighbour_indices, neighbour_distances:
        The ``(n, k)`` neighbour graph, retained so later analyses reuse it rather than
        recomputing the most expensive step in the module.
    notes:
        Disclosures for the report.
    """

    frame: pd.DataFrame
    methods: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    mahalanobis_cutoff: float = np.nan
    neighbour_indices: np.ndarray | None = None
    neighbour_distances: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def n_flagged(self) -> int:
        """Tiles meeting the agreement rule."""
        return int(self.frame["flagged"].sum()) if "flagged" in self.frame else 0

    @property
    def flagged_tiles(self) -> list[str]:
        """Flagged tile labels, worst first."""
        if "flagged" not in self.frame:
            return []
        hits = self.frame[self.frame["flagged"]].sort_values("outlier_score", ascending=False)
        return [str(t) for t in hits.index]

    def agreement(self) -> pd.DataFrame:
        """Pairwise Spearman correlation between the contributing methods' percentiles.

        Worth reading before trusting the ensemble: if all four agree almost perfectly
        they are one method with extra runtime, and if none agree the flag list is a
        shortlist rather than a finding.
        """
        columns = [f"{m}_pct" for m in self.methods if f"{m}_pct" in self.frame]
        if len(columns) < 2:
            return pd.DataFrame()
        matrix = self.frame[columns].corr(method="spearman")
        labels = [_LABELS.get(c.removesuffix("_pct"), c) for c in columns]
        return matrix.set_axis(labels, axis=0).set_axis(labels, axis=1)


def percentile_rank(values: np.ndarray) -> np.ndarray:
    """Return the percentile rank of each value, in ``(0, 1]``.

    Ties share a percentile, which matters for the isolation forest -- its scores are
    heavily tied, and breaking those ties arbitrarily would invent an ordering the
    method never expressed.

    Non-finite entries rank lowest rather than highest. NumPy and SciPy both sort NaN
    to the end, which would silently make an unscoreable tile the most outlying one.
    """
    from scipy.stats import rankdata

    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    ranks = np.zeros(values.shape[0], dtype=float)
    if not finite.any():
        return ranks
    ranks[finite] = rankdata(values[finite], method="average") / finite.sum()
    return ranks


def _extreme_mask(values: np.ndarray, threshold: float) -> np.ndarray:
    """Flag values in the upper tail by a MAD-based modified z-score.

    One-sided: for every method here a *low* score means typical, so only the high side
    is interesting. Falls back to a percentile when the MAD degenerates -- which happens
    when more than half the tiles share a score, and returning nothing there would hide
    a real problem behind a division by zero.
    """
    from edapipe.stats.outlier_rules import modified_zscore_outliers

    mask = modified_zscore_outliers(values, threshold)
    if mask.scores is not None:
        return mask.mask & (mask.scores > 0)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros(values.shape[0], dtype=bool)
    return values > np.nanquantile(values[finite], 0.99)


def compute_ensemble(
    values: np.ndarray,
    index: pd.Index,
    *,
    methods: tuple[str, ...] = METHODS,
    n_neighbors: int = 20,
    knn_metric: str = "cosine",
    max_reference: int = 200_000,
    isolation_n_estimators: int = 200,
    isolation_contamination: float | str = "auto",
    mahalanobis_alpha: float = 0.001,
    extreme_modified_z: float = 3.5,
    min_methods: int = 2,
    max_flagged_fraction: float = 0.10,
    random_state: int = 0,
    n_jobs: int = 1,
) -> EnsembleScores:
    """Score every row of ``values`` by the ensemble.

    ``values`` should already be a compact representation -- principal components, not
    a raw several-hundred-dimensional embedding. Every method here degrades in high
    dimensions, and the caller is expected to have reduced first.

    Parameters
    ----------
    values:
        ``(n, k)`` array, finite. Callers impute before this point.
    index:
        Tile labels for the returned frame.
    methods:
        Which methods to run. Unknown names are recorded in ``skipped`` and ignored.
    min_methods:
        Methods that must agree before a tile is flagged. Clamped to the number that
        ran, so requesting agreement from four methods when two are available does not
        silently flag nothing.
    max_flagged_fraction:
        Ceiling on the flagged share. Above it only the worst are kept, and the
        truncation is recorded in ``notes``.

    Returns
    -------
    EnsembleScores
        With an empty ``methods`` list when nothing could be computed, in which case
        the caller should report the failure rather than a score of zero.
    """
    n_rows = values.shape[0]
    frame = pd.DataFrame(index=index)
    outcome = EnsembleScores(frame=frame)

    unknown = [m for m in methods if m not in METHODS]
    for name in unknown:
        outcome.skipped[name] = f"not a known method (valid: {', '.join(METHODS)})"
    requested = [m for m in METHODS if m in methods]  # canonical order, deduplicated

    raw: dict[str, np.ndarray] = {}

    if "centroid" in requested:
        distances = centroid_distances(values)
        if distances is None:
            outcome.skipped["centroid"] = "the matrix is empty"
        else:
            raw["centroid"] = distances

    if "mahalanobis" in requested:
        if n_rows <= values.shape[1] + 2:
            outcome.skipped["mahalanobis"] = (
                f"only {n_rows} tiles for {values.shape[1]} components, too few for a "
                f"covariance estimate"
            )
        else:
            distances, cutoff = mahalanobis_distances(
                values.astype(np.float64), alpha=mahalanobis_alpha
            )
            if distances is None:
                outcome.skipped["mahalanobis"] = "the covariance estimate failed"
            else:
                raw["mahalanobis"] = distances
                outcome.mahalanobis_cutoff = cutoff

    if {"knn", "lof"} & set(requested):
        reference = None
        if n_rows > max_reference:
            rng = np.random.default_rng(random_state)
            chosen = rng.choice(n_rows, size=max_reference, replace=False)
            reference = values[np.sort(chosen)]
            outcome.notes.append(
                f"the neighbour index was fitted on a random sample of {max_reference:,} of "
                f"{n_rows:,} tiles, while every tile was still scored against it "
                f"(raise he.knn_max_reference_tiles to use them all)"
            )

        if "knn" in requested:
            mean_distance, indices, distances = knn_distances(
                values,
                n_neighbors=n_neighbors,
                metric=knn_metric,
                reference=reference,
                n_jobs=n_jobs,
            )
            if mean_distance is None:
                outcome.skipped["knn"] = f"too few tiles for a {n_neighbors}-neighbour search"
            else:
                raw["knn"] = mean_distance
                outcome.neighbour_indices = indices
                outcome.neighbour_distances = distances

        if "lof" in requested:
            factors = lof_scores(values, n_neighbors=n_neighbors, metric=knn_metric, n_jobs=n_jobs)
            if factors is None:
                outcome.skipped["lof"] = f"too few tiles for a {n_neighbors}-neighbour search"
            else:
                raw["lof"] = factors

    if "isolation" in requested:
        scores = isolation_scores(
            values,
            contamination=isolation_contamination,
            random_state=random_state,
            n_estimators=isolation_n_estimators,
            n_jobs=n_jobs,
        )
        if scores is None:
            outcome.skipped["isolation"] = "the forest could not be fitted"
        else:
            # sklearn's convention is negative-is-anomalous; flip so every method in
            # this module means "larger is more outlying".
            raw["isolation"] = -scores

    # A method returning one value for every tile ranks everything at the same
    # percentile: it contributes nothing and only dilutes the mean.
    for name in list(raw):
        finite = raw[name][np.isfinite(raw[name])]
        if finite.size == 0 or np.ptp(finite) == 0:
            outcome.skipped[name] = "the score was constant across all tiles"
            del raw[name]

    if not raw:
        outcome.notes.append("no outlier method could be computed, so no score was produced")
        return outcome

    outcome.methods = [m for m in METHODS if m in raw]
    percentiles = {}
    for name in outcome.methods:
        frame[name] = raw[name]
        percentiles[name] = percentile_rank(raw[name])
        frame[f"{name}_pct"] = percentiles[name]

    stacked = np.column_stack([percentiles[m] for m in outcome.methods])
    frame["outlier_score"] = stacked.mean(axis=1)
    frame["outlier_rank"] = (
        pd.Series(frame["outlier_score"], index=index).rank(ascending=False, method="first").astype(int)
    )

    extreme = np.column_stack(
        [_extreme_mask(raw[m], extreme_modified_z) for m in outcome.methods]
    )
    frame["n_methods_extreme"] = extreme.sum(axis=1).astype(int)
    frame["driven_by"] = [outcome.methods[i] for i in stacked.argmax(axis=1)]

    required = max(1, min(min_methods, len(outcome.methods)))
    if required != min_methods:
        outcome.notes.append(
            f"agreement of {min_methods} methods was requested but only "
            f"{len(outcome.methods)} ran, so {required} was required instead"
        )
    flagged = frame["n_methods_extreme"] >= required

    ceiling = int(np.floor(max_flagged_fraction * n_rows))
    if flagged.sum() > ceiling:
        # A degenerate embedding can put a large share of tiles above the cutoff on
        # several methods at once. Keeping the worst is more useful than condemning
        # half the slide, but it must not happen quietly.
        keep = frame["outlier_score"].nlargest(ceiling).index
        outcome.notes.append(
            f"{int(flagged.sum()):,} tiles met the agreement rule, more than the "
            f"{100 * max_flagged_fraction:.0f}% ceiling; only the {ceiling:,} with the "
            f"highest consensus score were flagged (raise he.flag_max_fraction to widen this)"
        )
        flagged = pd.Series(False, index=index)
        flagged.loc[keep] = True
    frame["flagged"] = flagged.to_numpy() if isinstance(flagged, pd.Series) else flagged

    outcome.notes.append(
        f"the consensus score is the mean percentile rank across {len(outcome.methods)} "
        f"method(s) ({', '.join(_LABELS[m] for m in outcome.methods)}); a tile is flagged "
        f"when at least {required} of them place it beyond a modified z-score of "
        f"{extreme_modified_z:g} on their own scores. That cutoff is robust rather than a "
        f"fixed share, so a clean cohort can legitimately return no flagged tiles"
    )
    for name, reason in outcome.skipped.items():
        outcome.notes.append(f"{_LABELS.get(name, name)} was not included: {reason}")

    logger.info(
        "tile ensemble over %d method(s): %d of %d tiles flagged",
        len(outcome.methods),
        int(frame["flagged"].sum()),
        n_rows,
    )
    return outcome


def within_group_percentile(scores: pd.Series, groups: pd.Series) -> pd.Series:
    """Return each value's percentile rank *inside its own group*.

    For tiles this is the score to trust when slides differ in staining or scanner:
    a pooled ranking would put most of one slide's tiles at the top and call a
    processing difference an artifact.
    """
    return scores.groupby(groups, observed=True).rank(pct=True, method="average")
