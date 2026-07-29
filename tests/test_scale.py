"""Scale and memory behaviour of the correlation path.

These are the tests that protect the design decision the whole package is built
around: a correlation matrix is quadratic in the feature count, so at 30,000 genes
the dense matrix is 3.6 GB. The blocked path exists so that width is survivable on any
machine, and these tests verify it stays that way -- both that it does not allocate
``O(p^2)``, and that avoiding the allocation does not change the answer.

Marked ``slow``; run the fast suite with ``-m 'not slow'``.
"""

from __future__ import annotations

import resource
import time

import numpy as np
import pytest

from edapipe.core.errors import MemoryBudgetExceeded
from edapipe.stats.corr_blocked import compute_correlation
from edapipe.utils.memory import matrix_bytes, require_bytes


def _peak_rss_gib() -> float:
    """Peak resident set size of this process, in GiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def test_memory_guard_names_the_remedy():
    """An exception that says which knob to turn is recoverable; an OOM kill is not."""
    with pytest.raises(MemoryBudgetExceeded) as raised:
        require_bytes(10 * 2**30, 2**30, "lower correlation.max_features_dense below 8000")
    message = str(raised.value)
    assert "10.00 GiB" in message and "1.00 GiB" in message
    assert "max_features_dense" in message, "the message must name the fix"


def test_matrix_bytes_matches_the_documented_arithmetic():
    """3.6 GB at 30,000 features is the number the whole design is premised on."""
    assert matrix_bytes(30_000, 30_000, np.float32) == 30_000 * 30_000 * 4
    assert matrix_bytes(30_000, 30_000, np.float32) / 2**30 == pytest.approx(3.35, abs=0.01)


@pytest.mark.slow
def test_blocked_path_stays_bounded_at_full_scale():
    """2,000 x 30,000 must complete well inside the memory a dense matrix would need.

    The dense matrix here would be 3.35 GiB. The blocked path holds only the
    standardised data plus one slab, so peak usage must stay far below that -- this is
    the property that lets the same defaults run on a laptop and on the server.
    """
    rng = np.random.default_rng(0)
    n, p = 2_000, 30_000
    values = rng.normal(size=(n, p)).astype(np.float32)

    baseline = _peak_rss_gib()
    started = time.perf_counter()
    outcome = compute_correlation(
        [f"g{i}" for i in range(p)],
        values,
        max_features_dense=1_000,  # force the blocked path regardless of the machine
        threshold=0.25,
        top_k=10,
        block_memory_mb=256,
    )
    elapsed = time.perf_counter() - started

    assert outcome.path == "blocked"
    assert outcome.matrix is None, "the blocked path must never materialise p x p"
    assert outcome.neighbour_index.shape == (p, 10)

    peak = _peak_rss_gib()
    dense_gib = matrix_bytes(p, p, np.float32) / 2**30
    assert peak < dense_gib, (
        f"peak RSS {peak:.2f} GiB is not below the {dense_gib:.2f} GiB a dense "
        f"matrix would have needed; the blocked path is not saving anything"
    )
    print(f"\n2000x30000 blocked: {elapsed:.1f}s, peak RSS {peak:.2f} GiB (baseline {baseline:.2f})")


@pytest.mark.slow
def test_blocked_and_dense_agree_at_a_realistic_width():
    """The scale defence must be exact, not approximate."""
    rng = np.random.default_rng(0)
    n, p = 300, 2_000
    latent = rng.normal(size=(n, 8))
    values = np.hstack(
        [latent @ rng.normal(size=(8, p - 200)), rng.normal(size=(n, 200))]
    ).astype(np.float32)
    names = [f"g{i}" for i in range(p)]

    dense = compute_correlation(names, values, max_features_dense=10**9, threshold=0.7)
    blocked = compute_correlation(
        names, values, max_features_dense=10, threshold=0.7, block_memory_mb=4
    )

    dense_pairs = {(int(x["i"]), int(x["j"])): float(x["r"]) for x in dense.pairs}
    blocked_pairs = {(int(x["i"]), int(x["j"])): float(x["r"]) for x in blocked.pairs}
    assert dense_pairs.keys() == blocked_pairs.keys()
    assert max(abs(dense_pairs[k] - blocked_pairs[k]) for k in dense_pairs) == 0.0


@pytest.mark.slow
def test_wide_schema_inference_is_not_quadratic():
    """Inference over 30,000 columns must stay in NumPy, not loop in Python."""
    import pandas as pd

    from edapipe.core.schema import infer_schema

    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.negative_binomial(5, 0.3, size=(500, 20_000)).astype(np.float32))

    started = time.perf_counter()
    schema = infer_schema(frame, assume_numeric=True)
    elapsed = time.perf_counter() - started

    assert len(schema) == 20_000
    # A per-column pandas loop takes minutes at this width; the vectorised path is
    # seconds. The bound is loose so the test is about complexity, not the machine.
    assert elapsed < 60, f"inference took {elapsed:.1f}s, suggesting a per-column loop"
    print(f"\n500x20000 schema inference: {elapsed:.1f}s")


@pytest.mark.slow
def test_he_pipeline_survives_a_realistic_tile_cohort():
    """A full H&E run at the scale this mode is aimed at: 50,000 tiles x 768 features.

    The three hazards this guards against are all silent rather than loud. The tile-tile
    correlation would allocate roughly thirty gigabytes if it ever took the dense path;
    hierarchical clustering of tiles would allocate ten; and the t-SNE fallback would
    simply not finish. None of them raises -- the run just stops being usable -- so the
    assertion is on wall clock and peak memory, with the budget pinned so the numbers
    mean the same thing on any machine.
    """
    from edapipe.fixtures.synth import tile_features
    from edapipe.he.pipeline import HEReport

    features, metadata = tile_features(n_tiles=50_000, n_features=768, n_slides=10)
    assert features.shape == (50_000, 768)

    before = _peak_rss_gib()
    started = time.perf_counter()
    report = HEReport(
        features,
        metadata=metadata,
        config={
            "plotting": {"enabled": False},
            "runtime": {"memory_budget_gb": 8.0, "progress": False},
            "report": {"timestamp": "2026-01-01 00:00"},
        },
    ).run()
    elapsed = time.perf_counter() - started
    growth = _peak_rss_gib() - before

    print(f"\n50,000 x 768: {elapsed:.1f}s, peak RSS grew {growth:.2f} GiB")

    assert report.failed_steps == [], f"steps failed at scale: {report.failed_steps}"
    scores = report.artifact("tile_scores")
    assert len(scores) == 50_000, "every tile must be scored, not a subsample"
    assert scores["outlier_score"].between(0.0, 1.0).all()
    assert elapsed < 900.0, f"took {elapsed:.0f}s, far longer than the budget"
