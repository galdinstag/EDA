"""Parallelism helpers.

There are two kinds of parallel work in this package and they want opposite thread
settings:

* **Column-wise fan-out** (fitting a dozen distributions to each of 500 columns).
  Many small independent tasks -- give them processes, and clamp BLAS to a couple of
  threads per worker. Without the clamp, 8 workers x 8 BLAS threads oversubscribe an
  8-core box 8:1 and the phase runs several times slower than it should.

* **One big matmul** (the correlation matrix). A single task that BLAS parallelises
  internally -- give it *all* the threads and do not fork at all.

:func:`worker_pool` and :func:`single_task_blas` make that distinction explicit at
each call site rather than leaving it to ambient environment variables.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any, TypeVar

from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

__all__ = ["map_parallel", "resolve_n_jobs", "single_task_blas", "worker_pool"]

logger = logging.getLogger(__name__)

_T = TypeVar("_T")
_R = TypeVar("_R")


def resolve_n_jobs(n_jobs: int) -> int:
    """Translate a joblib-style ``n_jobs`` into a concrete positive worker count."""
    cpus = os.cpu_count() or 1
    if n_jobs == 0:
        raise ValueError("n_jobs must be non-zero; use -1 for all cores")
    return cpus + 1 + n_jobs if n_jobs < 0 else min(n_jobs, cpus)


@contextmanager
def single_task_blas() -> Iterator[None]:
    """Give the enclosed block every BLAS thread on the machine.

    Use around a single large linear-algebra call (the blocked correlation matmul,
    randomized SVD) that should *not* be forked across processes.
    """
    with threadpool_limits(limits=None):
        yield


@contextmanager
def worker_pool(n_jobs: int) -> Iterator[int]:
    """Clamp BLAS threads for a process fan-out and yield the resolved worker count.

    Each worker gets ``max(1, cores // workers)`` BLAS threads, so the product never
    exceeds the core count.
    """
    workers = resolve_n_jobs(n_jobs)
    cpus = os.cpu_count() or 1
    per_worker = max(1, cpus // max(workers, 1))
    logger.debug("fanning out over %d workers with %d BLAS thread(s) each", workers, per_worker)
    with threadpool_limits(limits=per_worker):
        yield workers


def map_parallel(
    func: Callable[[_T], _R],
    items: Iterable[_T],
    n_jobs: int = -1,
    *,
    threshold: int = 8,
    **joblib_kwargs: Any,
) -> list[_R]:
    """Map ``func`` over ``items``, in parallel only when that is worth the overhead.

    Below ``threshold`` items the work runs inline: spawning processes to fit four
    distributions costs more than it saves, and a serial path is far easier to debug
    when something raises.

    Parameters
    ----------
    func:
        Callable applied to each item. Must be picklable when running in parallel.
    items:
        Input sequence; materialised so its length can be checked.
    n_jobs:
        joblib-style worker count. ``1`` also forces the inline path.
    threshold:
        Minimum number of items before parallelism is used.
    **joblib_kwargs:
        Forwarded to :class:`joblib.Parallel`.

    Returns
    -------
    list
        Results in input order.
    """
    materialised = list(items)
    if len(materialised) < threshold or n_jobs == 1:
        return [func(item) for item in materialised]

    with worker_pool(n_jobs) as workers:
        return Parallel(n_jobs=workers, **joblib_kwargs)(
            delayed(func)(item) for item in materialised
        )
