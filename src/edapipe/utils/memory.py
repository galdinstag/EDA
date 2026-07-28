"""Memory budgeting.

Large correlation matrices are the one place in this package where a careless
allocation turns into an OOM kill rather than an exception. Every such allocation is
preceded by :func:`require_bytes`, which fails fast with a message naming the
configuration knob that would make the operation fit.

The budget is read from ``/proc/meminfo``'s ``MemAvailable`` (which accounts for
reclaimable page cache, unlike ``MemFree``) so the same defaults behave sensibly on a
laptop and on a 64 GB server. :class:`~edapipe.config.RuntimeConfig` can override it.
"""

from __future__ import annotations

import logging

import numpy as np

from edapipe.core.errors import MemoryBudgetExceeded

__all__ = [
    "available_bytes",
    "budget_bytes",
    "fits_in_budget",
    "matrix_bytes",
    "require_bytes",
]

logger = logging.getLogger(__name__)

_FALLBACK_AVAILABLE_GB = 4.0
"""Assumed availability when ``/proc/meminfo`` cannot be read (e.g. on macOS)."""


def available_bytes() -> int:
    """Return memory currently available to this process, in bytes.

    Reads ``MemAvailable`` from ``/proc/meminfo``. If that is unavailable -- a
    non-Linux platform, or a restricted container -- falls back to a deliberately
    modest constant so the guard errs toward refusing rather than OOM-killing.
    """
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        logger.debug("could not read /proc/meminfo; assuming %.1f GiB", _FALLBACK_AVAILABLE_GB)
    return int(_FALLBACK_AVAILABLE_GB * 2**30)


def budget_bytes(memory_budget_gb: float | None = None, safety_factor: float = 0.6) -> int:
    """Return the byte budget a single allocation may claim.

    Parameters
    ----------
    memory_budget_gb:
        Explicit cap. When ``None``, ``safety_factor`` of :func:`available_bytes` is
        used, leaving headroom for the transient copies NumPy and SciPy make
        internally.
    safety_factor:
        Fraction of available memory to offer. Ignored when ``memory_budget_gb`` is
        given, since an explicit budget is already a deliberate number.
    """
    if memory_budget_gb is not None:
        return int(memory_budget_gb * 2**30)
    return int(available_bytes() * safety_factor)


def matrix_bytes(n_rows: int, n_cols: int, dtype: np.dtype | type = np.float32) -> int:
    """Return the size of a dense ``n_rows`` x ``n_cols`` array of ``dtype``."""
    return int(n_rows) * int(n_cols) * np.dtype(dtype).itemsize


def fits_in_budget(required: int, budget: int) -> bool:
    """Return whether ``required`` bytes fit within ``budget`` bytes."""
    return required <= budget


def require_bytes(required: int, budget: int, remedy: str) -> None:
    """Raise :class:`MemoryBudgetExceeded` unless ``required`` fits in ``budget``.

    Parameters
    ----------
    required:
        Size of the allocation about to be attempted.
    budget:
        Result of :func:`budget_bytes`.
    remedy:
        Actionable instruction for the caller, e.g.
        ``"lower correlation.max_features_dense below 8000"``. This ends up verbatim
        in the exception message, so write it as advice, not as a description.

    Raises
    ------
    MemoryBudgetExceeded
        When the allocation would exceed the budget.
    """
    if not fits_in_budget(required, budget):
        raise MemoryBudgetExceeded(required, budget, remedy)
    logger.debug("allocation of %.2f GiB fits budget of %.2f GiB", required / 2**30, budget / 2**30)
