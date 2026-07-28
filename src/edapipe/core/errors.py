"""Exception hierarchy for :mod:`edapipe`.

Every exception raised deliberately by the package derives from :class:`EDAError`,
so callers can catch the whole family with one ``except`` clause while still being
able to discriminate on the specific failure.

The guiding principle is that an error message should tell the caller *what to do
next*, not merely what went wrong -- see :class:`MemoryBudgetExceeded`, which names
the exact configuration knob to turn.
"""

from __future__ import annotations

__all__ = [
    "AnalysisError",
    "ConfigError",
    "EDAError",
    "MemoryBudgetExceeded",
    "SchemaError",
]


class EDAError(Exception):
    """Base class for all errors raised by :mod:`edapipe`."""


class ConfigError(EDAError):
    """Raised when a configuration value is missing, unknown, or out of range."""


class SchemaError(EDAError):
    """Raised when the shape or semantics of the input data cannot be resolved.

    The canonical case is an mRNA matrix whose orientation (genes x samples versus
    samples x genes) is genuinely ambiguous. Guessing there produces a report that
    looks plausible and is meaningless, so we raise instead.
    """


class MemoryBudgetExceeded(EDAError):
    """Raised *before* an allocation that would not fit in the memory budget.

    Parameters
    ----------
    required_bytes:
        Size of the allocation that was about to be attempted.
    available_bytes:
        Budget the allocation was checked against.
    remedy:
        Human-readable instruction naming the configuration change that would make
        the operation fit, e.g. ``"lower correlation.max_features_dense to 8000"``.
    """

    def __init__(self, required_bytes: int, available_bytes: int, remedy: str) -> None:
        self.required_bytes = required_bytes
        self.available_bytes = available_bytes
        self.remedy = remedy
        super().__init__(
            f"operation needs {required_bytes / 2**30:.2f} GiB but only "
            f"{available_bytes / 2**30:.2f} GiB is budgeted; {remedy}"
        )


class AnalysisError(EDAError):
    """Raised when an individual analysis step fails irrecoverably.

    The pipeline catches these per step and downgrades them to a ``critical``
    finding so that one broken section never costs you the whole report.
    """

    def __init__(self, step: str, message: str) -> None:
        self.step = step
        super().__init__(f"step {step!r} failed: {message}")
