"""Hierarchical clustering of features by correlation.

Grouping features that carry the same information is what turns a wall of pairwise
coefficients into something actionable: instead of "these 400 pairs are correlated",
you get "these are eight groups of near-duplicates, and here is one representative
from each".

**The distance metric is a modelling choice, not a detail.** Two are offered:

``one_minus_abs`` -- ``1 - |r|``
    For redundancy and multicollinearity, which is the usual EDA question. A pair at
    ``r = -0.95`` carries essentially the same information as one at ``+0.95``, so
    both should cluster together.

``one_minus_r`` -- ``(1 - r) / 2``
    Signed. For co-expression modules, where a gene and its repressor are
    biologically distinct entities that should *not* be merged.

The generic pipeline defaults to the first and the mRNA module pipeline to the
second, deliberately.

Scale is bounded here by SciPy, not by RAM: ``linkage`` builds a condensed float64
distance array of ``p(p-1)/2`` entries and runs in ``O(p^2)`` to ``O(p^3)``. At 8,000
features that is 256 MB and a few seconds; at 30,000 it is 3.6 GB and minutes. Hence
the feature cap, which is always disclosed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

__all__ = [
    "ClusterResult",
    "cluster_features",
    "correlation_distance",
    "select_representatives",
    "suggest_threshold",
]

logger = logging.getLogger(__name__)


@dataclass
class ClusterResult:
    """Feature clusters derived from a correlation matrix.

    Attributes
    ----------
    names:
        Feature names, in input order.
    labels:
        Cluster id per feature, 1-based as SciPy returns them.
    linkage:
        The linkage matrix, retained for the dendrogram.
    order:
        Leaf ordering from the dendrogram. Reordering a heatmap by this is what makes
        the block structure visible.
    representatives:
        One representative feature per cluster -- the medoid, i.e. the member most
        correlated with the rest of its own cluster.
    threshold:
        Cophenetic distance at which the tree was cut.
    silhouette:
        Silhouette score at that cut, or NaN when it could not be computed.
    distance_metric:
        Which metric was used, since it changes the interpretation.
    notes:
        Disclosures about capping or degradation.
    """

    names: list[str]
    labels: np.ndarray
    linkage: np.ndarray
    order: np.ndarray
    representatives: dict[int, str] = field(default_factory=dict)
    threshold: float = 0.0
    silhouette: float = float("nan")
    distance_metric: str = "one_minus_abs"
    notes: list[str] = field(default_factory=list)

    @property
    def n_clusters(self) -> int:
        """Number of clusters found."""
        return len(np.unique(self.labels))

    def members(self, cluster_id: int) -> list[str]:
        """Return the feature names in one cluster."""
        return [self.names[i] for i in np.flatnonzero(self.labels == cluster_id)]

    def sizes(self) -> dict[int, int]:
        """Return cluster sizes, largest first."""
        ids, counts = np.unique(self.labels, return_counts=True)
        order = np.argsort(counts)[::-1]
        return {int(ids[i]): int(counts[i]) for i in order}

    def to_frame(self):
        """Return a tidy ``feature -> cluster`` mapping."""
        import pandas as pd

        return pd.DataFrame(
            {
                "feature": self.names,
                "cluster": self.labels,
                "representative": [self.representatives.get(int(c), "") for c in self.labels],
            }
        ).set_index("feature")


def correlation_distance(matrix: np.ndarray, metric: str = "one_minus_abs") -> np.ndarray:
    """Convert a correlation matrix into a distance matrix.

    Parameters
    ----------
    matrix:
        Square correlation matrix.
    metric:
        ``"one_minus_abs"`` for ``1 - |r|`` (sign-blind, for redundancy) or
        ``"one_minus_r"`` for ``(1 - r) / 2`` (signed, for co-expression modules).

    Returns
    -------
    numpy.ndarray
        Distances in ``[0, 1]``, exactly symmetric with a zero diagonal -- SciPy's
        ``squareform`` rejects a matrix that is even slightly asymmetric from
        floating-point error, so both are enforced here rather than hoped for.
    """
    if metric == "one_minus_abs":
        distance = 1.0 - np.abs(matrix)
    elif metric == "one_minus_r":
        distance = (1.0 - matrix) / 2.0
    else:
        raise ValueError(f"unknown distance metric {metric!r}")

    # A constant feature has undefined correlations; treat it as maximally distant
    # from everything rather than letting NaN propagate through the linkage.
    distance = np.nan_to_num(distance, nan=1.0, posinf=1.0, neginf=0.0)
    distance = np.clip(distance, 0.0, 1.0)
    distance = (distance + distance.T) / 2.0
    np.fill_diagonal(distance, 0.0)
    return distance


MAX_MEANINGFUL_DISTANCE = 0.6
"""Loosest cut the automatic sweep may choose.

A distance of 0.6 corresponds to ``|r| = 0.4`` under ``one_minus_abs``. Beyond that,
"in the same group" no longer implies "carries the same information", and the sweep
would happily merge variables correlated at 0.1 whenever that happened to maximise
the silhouette -- producing a table that calls two unrelated variables redundant.
Silhouette measures separation, not strength, so it needs this bound to stay
interpretable for a redundancy analysis.
"""


def suggest_threshold(
    linkage_matrix: np.ndarray,
    distance: np.ndarray,
    candidates: np.ndarray | None = None,
) -> tuple[float, float]:
    """Pick a cut height by sweeping candidates and scoring each with silhouette.

    Silhouette compares within-cluster to nearest-other-cluster distance, so it is
    computed on the same distance matrix the tree was built from -- consistent by
    construction, unlike scoring in a Euclidean feature space the clustering never saw.

    The sweep is bounded above by :data:`MAX_MEANINGFUL_DISTANCE`; see that constant
    for why an unbounded sweep produces nonsense groups. Degenerate cuts (one
    cluster, or every feature its own) are excluded: silhouette is undefined for the
    first and trivially maximal for the second.

    Returns
    -------
    threshold, score
        The best cut height and its silhouette. Falls back to ``(0.4, nan)`` when no
        candidate produces a usable partition.
    """
    from sklearn.metrics import silhouette_score

    n = distance.shape[0]
    if candidates is None:
        candidates = np.linspace(0.05, MAX_MEANINGFUL_DISTANCE, 12)

    best_threshold, best_score = 0.4, float("-inf")
    for threshold in candidates:
        labels = hierarchy.fcluster(linkage_matrix, t=float(threshold), criterion="distance")
        n_clusters = len(np.unique(labels))
        if n_clusters < 2 or n_clusters >= n:
            continue
        try:
            score = float(silhouette_score(distance, labels, metric="precomputed"))
        except ValueError:
            continue
        if score > best_score:
            best_threshold, best_score = float(threshold), score

    if not np.isfinite(best_score):
        return 0.4, float("nan")
    return best_threshold, best_score


def cluster_features(
    names: list[str],
    matrix: np.ndarray,
    *,
    metric: str = "one_minus_abs",
    method: str = "average",
    threshold: float = 0.4,
    auto_threshold: bool = True,
    max_silhouette_features: int = 2_000,
) -> ClusterResult:
    """Cluster features hierarchically by correlation distance.

    Parameters
    ----------
    names:
        Feature names, aligned with ``matrix``.
    matrix:
        Square correlation matrix.
    metric:
        Distance metric; see :func:`correlation_distance`.
    method:
        SciPy linkage method. ``"average"`` (UPGMA) is the default because it is the
        only common choice that is well-defined for a non-Euclidean precomputed
        distance -- Ward's method assumes Euclidean geometry and produces
        meaningless merge heights on ``1 - |r|``.
    threshold:
        Cophenetic distance to cut at, used when ``auto_threshold`` is off or the
        sweep fails.
    auto_threshold:
        Sweep candidate heights and choose by silhouette.
    max_silhouette_features:
        Above this width the sweep is skipped -- silhouette is ``O(p^2)`` per
        candidate height, and seventeen of those gets expensive.

    Returns
    -------
    ClusterResult
    """
    p = len(names)
    result_notes: list[str] = []

    if p < 3:
        labels = np.arange(1, p + 1)
        return ClusterResult(
            names=list(names),
            labels=labels,
            linkage=np.empty((0, 4)),
            order=np.arange(p),
            representatives={int(c): names[i] for i, c in enumerate(labels)},
            threshold=threshold,
            distance_metric=metric,
            notes=["too few features to cluster"],
        )

    distance = correlation_distance(matrix, metric)
    condensed = squareform(distance, checks=False)
    linkage_matrix = hierarchy.linkage(condensed, method=method)

    silhouette = float("nan")
    if auto_threshold:
        if p <= max_silhouette_features:
            threshold, silhouette = suggest_threshold(linkage_matrix, distance)
        else:
            result_notes.append(
                f"the silhouette sweep was skipped at {p:,} features (cap "
                f"{max_silhouette_features:,}); the configured cut height of "
                f"{threshold} was used instead"
            )

    labels = hierarchy.fcluster(linkage_matrix, t=float(threshold), criterion="distance")
    order = hierarchy.leaves_list(hierarchy.optimal_leaf_ordering(linkage_matrix, condensed)) \
        if p <= 1_000 else hierarchy.leaves_list(linkage_matrix)
    if p > 1_000:
        result_notes.append(
            "leaf ordering used the raw dendrogram order; optimal leaf ordering is "
            "O(p^3) and is skipped above 1,000 features"
        )

    representatives = select_representatives(names, matrix, labels)

    logger.debug(
        "clustered %d features into %d group(s) at distance %.3f (silhouette %.3f)",
        p,
        len(np.unique(labels)),
        threshold,
        silhouette,
    )
    return ClusterResult(
        names=list(names),
        labels=labels,
        linkage=linkage_matrix,
        order=order,
        representatives=representatives,
        threshold=float(threshold),
        silhouette=silhouette,
        distance_metric=metric,
        notes=result_notes,
    )


def select_representatives(
    names: list[str], matrix: np.ndarray, labels: np.ndarray
) -> dict[int, str]:
    """Pick one representative feature per cluster: the medoid.

    The medoid is the member with the highest mean absolute correlation to the rest
    of its own cluster -- the feature that best stands in for the group. Preferable to
    picking the first member alphabetically (arbitrary) or the highest-variance one
    (which may be an outlier rather than a typical member).

    Returns
    -------
    dict
        Cluster id to representative feature name.
    """
    representatives: dict[int, str] = {}
    for cluster_id in np.unique(labels):
        members = np.flatnonzero(labels == cluster_id)
        if len(members) == 1:
            representatives[int(cluster_id)] = names[int(members[0])]
            continue
        block = np.abs(matrix[np.ix_(members, members)])
        # Exclude the unit diagonal, which would otherwise favour nothing in
        # particular but inflate every score equally.
        np.fill_diagonal(block, 0.0)
        centrality = np.nanmean(block, axis=1)
        representatives[int(cluster_id)] = names[int(members[int(np.nanargmax(centrality))])]
    return representatives
