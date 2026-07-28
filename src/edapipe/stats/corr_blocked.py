"""Correlation at scale.

The whole problem is that the correlation matrix is quadratic in the number of
features. At 30,000 genes a dense float32 matrix is 3.6 GB -- affordable on a server,
fatal on a laptop -- and at 100,000 features it is 40 GB and affordable nowhere.

So there are two paths, chosen by width and always disclosed in the report:

**Dense** (``p <= max_features_dense``). Standardise once, then one
``Z.T @ Z`` matmul. BLAS does the work at close to peak FLOPs. The allocation is
checked against the real memory budget *before* it is attempted, so the failure mode
is a clear exception naming the config knob rather than the OOM killer.

**Blocked top-k** (wider than that). The matrix is computed one column-block at a
time and never materialised: each block is reduced immediately to the pairs above a
threshold plus a per-feature top-k neighbour list. Peak memory is
``O(n * block + p * k)`` instead of ``O(p^2)``, which is what makes 100,000 features
tractable. Both paths agree exactly on the pairs they both report.

Two NumPy traps are worth naming, because both cost more memory than the result:

* ``scipy.stats.rankdata(X, axis=0)`` allocates a **float64** copy of the whole
  matrix. On 2,000 x 30,000 that is 480 MB for an intermediate. Ranking happens in
  column blocks into a preallocated float32 buffer instead.
* Standardising via ``(X - X.mean(0)) / X.std(0)`` creates two full temporaries.
  It is done in place here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from edapipe.utils.memory import matrix_bytes, require_bytes
from edapipe.utils.parallel import single_task_blas

__all__ = [
    "CorrelationResult",
    "blocked_top_pairs",
    "compute_correlation",
    "correlation_matrix",
    "rank_transform",
    "standardize",
]

logger = logging.getLogger(__name__)


@dataclass
class CorrelationResult:
    """Outcome of a correlation computation, whichever path produced it.

    Attributes
    ----------
    names:
        Feature names, aligned with ``matrix`` when it is present.
    matrix:
        The full ``(p, p)`` matrix, or ``None`` on the blocked path where it was
        deliberately never materialised.
    pairs:
        Feature-pair correlations above the threshold, as a structured array with
        fields ``i``, ``j``, ``r``. Always populated, on both paths, which is what
        lets the two be compared.
    method:
        ``"pearson"`` or ``"spearman"``.
    path:
        ``"dense"`` or ``"blocked"``, recorded so the report can state it.
    n_observations:
        Rows used, after dropping any that were entirely missing.
    neighbour_index, neighbour_r:
        ``(p, top_k)`` nearest-neighbour indices and coefficients. Populated only on
        the blocked path, where they stand in for the matrix that was never built.
    notes:
        Disclosures about capping, subsetting, or degradation.
    """

    names: list[str]
    matrix: np.ndarray | None = None
    pairs: np.ndarray | None = None
    method: str = "pearson"
    path: str = "dense"
    n_observations: int = 0
    neighbour_index: np.ndarray | None = None
    neighbour_r: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def n_features(self) -> int:
        """Number of features correlated."""
        return len(self.names)

    def top_pairs(self, limit: int = 30) -> list[tuple[str, str, float]]:
        """Return the ``limit`` strongest pairs as ``(name_a, name_b, r)``."""
        if self.pairs is None or len(self.pairs) == 0:
            return []
        order = np.argsort(np.abs(self.pairs["r"]))[::-1][:limit]
        return [
            (self.names[int(self.pairs["i"][k])], self.names[int(self.pairs["j"][k])], float(self.pairs["r"][k]))
            for k in order
        ]


PAIR_DTYPE = np.dtype([("i", np.int32), ("j", np.int32), ("r", np.float32)])
"""Structured dtype for a correlated pair: two feature indices and a coefficient."""


def standardize(values: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Centre and scale each column to zero mean and unit norm, NaN-aware.

    Scaling to unit *norm* rather than unit variance means the correlation matrix is
    exactly ``Z.T @ Z``, with no trailing division -- one less pass over a matrix that
    may be gigabytes.

    Missing values are mean-imputed before scaling. That is the pragmatic choice for a
    correlation scan: pairwise-complete correlation would require a separate
    observation count for every pair, turning one matmul into a quadratic loop, and
    listwise deletion can empty a wide matrix entirely. Mean imputation biases
    coefficients toward zero, which is disclosed in the report -- a conservative bias
    is the right one for a screen.

    Parameters
    ----------
    values:
        ``(n, p)`` array; NaN marks missing.
    out:
        Optional preallocated float32 buffer to write into, avoiding an allocation.

    Returns
    -------
    numpy.ndarray
        ``(n, p)`` float32. Zero-variance columns become all-zero, so their
        correlations come out as 0 rather than NaN and never poison a linkage.
    """
    result = np.array(values, dtype=np.float32, copy=True) if out is None else out
    if out is not None and out is not values:
        np.copyto(result, values, casting="unsafe")

    missing = np.isnan(result)
    if missing.any():
        # Column means over present values only, then imputed in place.
        with np.errstate(invalid="ignore"):
            counts = (~missing).sum(axis=0)
            sums = np.where(missing, 0.0, result).sum(axis=0)
            means = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
        np.copyto(result, np.broadcast_to(means, result.shape), where=missing)
    else:
        means = result.mean(axis=0)

    result -= means
    norms = np.sqrt(np.einsum("ij,ij->j", result, result))
    # A zero-norm column is constant: leave it at zero so its correlations are 0.
    np.divide(result, np.where(norms > 0, norms, 1.0), out=result)
    return result


def rank_transform(values: np.ndarray, block_cols: int = 2048) -> np.ndarray:
    """Rank each column, in blocks, into a float32 array.

    Spearman's coefficient is Pearson's applied to ranks, so this is the only extra
    step the Spearman path needs. Done in blocks specifically to avoid
    ``rankdata(X, axis=0)`` over the whole matrix, which allocates a float64 copy of
    it -- 480 MB of intermediate on a 2,000 x 30,000 input.

    NaN entries keep their NaN so :func:`standardize` can impute them afterwards.
    Passing them to ``rankdata`` would assign them the *highest* ranks, silently
    converting every missing value into an extreme observation.
    """
    n_rows, n_cols = values.shape
    ranked = np.empty((n_rows, n_cols), dtype=np.float32)

    for start in range(0, n_cols, block_cols):
        stop = min(start + block_cols, n_cols)
        chunk = np.asarray(values[:, start:stop], dtype=np.float64)
        missing = np.isnan(chunk)

        if not missing.any():
            ranked[:, start:stop] = stats.rankdata(chunk, axis=0).astype(np.float32)
            continue

        # Ranking has to go column by column here, because each column has its own
        # set of present rows and the vectorised call cannot express that.
        for j in range(chunk.shape[1]):
            present = ~missing[:, j]
            column = np.full(n_rows, np.nan, dtype=np.float32)
            if present.any():
                column[present] = stats.rankdata(chunk[present, j]).astype(np.float32)
            ranked[:, start + j] = column
    return ranked


def _block_width(n_features: int, block_memory_mb: int) -> int:
    """Choose a column-block width whose working set fits ``block_memory_mb``.

    The slab produced per block is ``(p, width)`` -- every feature against the block
    -- so the width must be derived from ``p``, the *feature* count, not from the
    observation count. Sizing it by rows instead is how you ask for a block as wide
    as the whole matrix and get an OOM kill.

    The factor of two accounts for the slab and its absolute-value companion, both
    of which are live at the same time.
    """
    bytes_per_column = max(n_features * 4 * 2, 1)
    width = max(1, (block_memory_mb * 1024 * 1024) // bytes_per_column)
    return int(min(width, n_features))


def correlation_matrix(
    standardized: np.ndarray,
    *,
    memory_budget: int | None = None,
    remedy: str = "lower correlation.max_features_dense",
) -> np.ndarray:
    """Return the dense correlation matrix of an already-standardised array.

    Uses the full BLAS thread pool and no process fan-out -- a single large matmul is
    already parallel, and forking around it only causes oversubscription.

    Raises
    ------
    MemoryBudgetExceeded
        If the ``(p, p)`` result would not fit ``memory_budget``. Checked *before*
        allocating, which is the whole point: an exception naming the config knob is
        recoverable, an OOM kill is not.
    """
    p = standardized.shape[1]
    required = matrix_bytes(p, p, np.float32)
    if memory_budget is not None:
        require_bytes(required, memory_budget, remedy)

    logger.debug("dense correlation: %d features, %.2f GiB", p, required / 2**30)
    with single_task_blas():
        return standardized.T @ standardized


def blocked_top_pairs(
    standardized: np.ndarray,
    *,
    threshold: float,
    top_k: int,
    block_cols: int,
    progress=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scan the correlation matrix in blocks, keeping only what matters.

    Never allocates ``(p, p)``. For each block of columns it computes that block's
    correlations against *all* features -- an ``(p, block)`` slab -- extracts the
    pairs above ``threshold`` and each feature's ``top_k`` strongest neighbours, then
    discards the slab.

    Peak memory is ``O(n * p + p * block)``: the standardised data plus one slab.

    Parameters
    ----------
    standardized:
        ``(n, p)`` array from :func:`standardize`.
    threshold:
        Minimum ``|r|`` for a pair to be retained.
    top_k:
        Neighbours kept per feature regardless of the threshold, so a feature whose
        strongest partner is weak still gets one.
    block_cols:
        Columns per block.
    progress:
        Optional callable receiving a progress message per block.

    Returns
    -------
    pairs, neighbour_index, neighbour_r:
        Retained pairs as a :data:`PAIR_DTYPE` array, and the ``(p, top_k)``
        neighbour index and coefficient arrays.
    """
    _n_rows, p = standardized.shape
    top_k = max(1, min(top_k, p - 1))

    neighbour_index = np.full((p, top_k), -1, dtype=np.int32)
    neighbour_r = np.zeros((p, top_k), dtype=np.float32)
    collected: list[np.ndarray] = []
    n_blocks = -(-p // block_cols)

    with single_task_blas():
        for block_id, start in enumerate(range(0, p, block_cols)):
            stop = min(start + block_cols, p)
            # (p, width): every feature against this block of features.
            slab = standardized.T @ standardized[:, start:stop]

            # Zero the self-correlations so a feature is never its own neighbour.
            local = np.arange(start, stop)
            slab[local, np.arange(stop - start)] = 0.0

            magnitude = np.abs(slab)

            # Per-feature top-k, merged with what previous blocks found. Vectorised
            # across the whole block: a Python loop over columns here would run
            # p times in total, which at 30,000 features dominates the matmul.
            k = min(top_k, magnitude.shape[0])
            candidate_index = np.argpartition(magnitude, -k, axis=0)[-k:].astype(np.int32)
            candidate_r = np.take_along_axis(slab, candidate_index, axis=0)

            merged_index = np.concatenate(
                [neighbour_index[start:stop].T, candidate_index], axis=0
            )
            merged_r = np.concatenate([neighbour_r[start:stop].T, candidate_r], axis=0)
            keep = np.argsort(-np.abs(merged_r), axis=0)[:top_k]
            neighbour_index[start:stop] = np.take_along_axis(merged_index, keep, axis=0).T
            neighbour_r[start:stop] = np.take_along_axis(merged_r, keep, axis=0).T

            # Upper triangle only, to avoid emitting each pair twice.
            rows, cols = np.nonzero(magnitude >= threshold)
            absolute_cols = cols + start
            upper = rows < absolute_cols
            if upper.any():
                block_pairs = np.empty(int(upper.sum()), dtype=PAIR_DTYPE)
                block_pairs["i"] = rows[upper]
                block_pairs["j"] = absolute_cols[upper]
                block_pairs["r"] = slab[rows[upper], cols[upper]]
                collected.append(block_pairs)

            if progress is not None:
                progress(f"correlation block {block_id + 1}/{n_blocks} ({stop:,}/{p:,} features)")

            del slab, magnitude

    pairs = (
        np.concatenate(collected)
        if collected
        else np.empty(0, dtype=PAIR_DTYPE)
    )
    return pairs, neighbour_index, neighbour_r


def _dense_pairs(matrix: np.ndarray, threshold: float) -> np.ndarray:
    """Extract above-threshold upper-triangle pairs from a dense matrix."""
    rows, cols = np.triu_indices_from(matrix, k=1)
    r = matrix[rows, cols]
    keep = np.isfinite(r) & (np.abs(r) >= threshold)
    pairs = np.empty(int(keep.sum()), dtype=PAIR_DTYPE)
    pairs["i"] = rows[keep]
    pairs["j"] = cols[keep]
    pairs["r"] = r[keep]
    return pairs


def compute_correlation(
    names: list[str],
    values: np.ndarray,
    *,
    method: str = "pearson",
    max_features_dense: int = 30_000,
    threshold: float = 0.5,
    top_k: int = 20,
    block_memory_mb: int = 512,
    memory_budget: int | None = None,
    progress=None,
) -> CorrelationResult:
    """Correlate every feature pair, choosing the dense or blocked path by width.

    This is the entry point the analyzers use. Path selection, memory checking, and
    the resulting disclosures all happen here so no caller has to reason about them.

    Parameters
    ----------
    names:
        Feature names.
    values:
        ``(n, p)`` array; NaN marks missing.
    method:
        ``"pearson"`` or ``"spearman"``.
    max_features_dense:
        Above this width the matrix is never materialised.
    threshold:
        ``|r|`` floor for a pair to be reported on the blocked path.
    top_k:
        Neighbours retained per feature on the blocked path.
    block_memory_mb:
        Working-set target per block.
    memory_budget:
        Bytes a single allocation may claim; from
        :attr:`~edapipe.core.analyzer.RunContext.memory_budget`.
    progress:
        Optional per-block progress callback.

    Returns
    -------
    CorrelationResult
    """
    n_rows, p = values.shape
    result = CorrelationResult(names=list(names), method=method, n_observations=n_rows)

    if p < 2:
        result.notes.append("fewer than two features, so no correlations were computed")
        result.pairs = np.empty(0, dtype=PAIR_DTYPE)
        return result

    prepared = rank_transform(values) if method == "spearman" else values
    standardized = standardize(prepared)

    n_missing = int(np.isnan(values).sum())
    if n_missing:
        result.notes.append(
            f"{n_missing:,} missing value(s) were mean-imputed before correlating; "
            f"this biases the affected coefficients toward zero, which is the "
            f"conservative direction for a screen"
        )

    # Decide the path: honour the configured cap, but also fall back to the blocked
    # path when the dense matrix simply will not fit, rather than raising.
    dense_bytes = matrix_bytes(p, p, np.float32)
    fits_budget = memory_budget is None or dense_bytes <= memory_budget
    use_dense = p <= max_features_dense and fits_budget

    if p > max_features_dense:
        result.notes.append(
            f"{p:,} features exceeds correlation.max_features_dense "
            f"({max_features_dense:,}), so the full matrix was never materialised; "
            f"pairs with |r| >= {threshold} and each feature's {top_k} strongest "
            f"neighbours were retained instead"
        )
    elif not fits_budget:
        result.notes.append(
            f"the dense {p:,}x{p:,} matrix would need "
            f"{dense_bytes / 2**30:.1f} GiB, above the available budget of "
            f"{(memory_budget or 0) / 2**30:.1f} GiB, so the memory-bounded blocked "
            f"path was used instead"
        )

    if use_dense:
        matrix = correlation_matrix(
            standardized,
            memory_budget=memory_budget,
            remedy=f"lower correlation.max_features_dense below {p}",
        )
        np.fill_diagonal(matrix, 1.0)
        result.matrix = matrix
        result.pairs = _dense_pairs(matrix, threshold)
        result.path = "dense"
    else:
        block_cols = _block_width(p, block_memory_mb)
        pairs, neighbour_index, neighbour_r = blocked_top_pairs(
            standardized,
            threshold=threshold,
            top_k=top_k,
            block_cols=block_cols,
            progress=progress,
        )
        result.pairs = pairs
        result.path = "blocked"
        result.neighbour_index = neighbour_index
        result.neighbour_r = neighbour_r
        result.notes.append(f"scanned in blocks of {block_cols:,} features")

    logger.info(
        "%s correlation over %d features via the %s path: %d pair(s) above %.2f",
        method,
        p,
        result.path,
        len(result.pairs) if result.pairs is not None else 0,
        threshold,
    )
    return result
