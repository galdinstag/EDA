"""Logging setup.

Library modules only ever call ``logging.getLogger(__name__)``; they never configure
handlers. :func:`configure_logging` exists for the CLI and for interactive use, and
is the one place a handler is attached.
"""

from __future__ import annotations

import logging
import sys

__all__ = ["configure_logging", "get_logger"]

_LOG_FORMAT = "%(asctime)s  %(levelname)-7s  %(name)s  %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def configure_logging(verbose: bool = False, quiet: bool = False) -> None:
    """Attach a stderr handler to the ``edapipe`` logger.

    Idempotent: calling it twice does not duplicate handlers, which matters in
    notebooks where a cell may be re-run.

    Parameters
    ----------
    verbose:
        Emit ``DEBUG`` records, including per-block progress from the correlation
        scan and per-column fit diagnostics.
    quiet:
        Emit only warnings and above. Wins over ``verbose`` if both are set.
    """
    level = logging.WARNING if quiet else logging.DEBUG if verbose else logging.INFO
    root = logging.getLogger("edapipe")
    root.setLevel(level)

    if not any(getattr(h, "_edapipe_handler", False) for h in root.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        handler._edapipe_handler = True  # type: ignore[attr-defined]
        root.addHandler(handler)

    for handler in root.handlers:
        handler.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    """Return the module logger for ``name``."""
    return logging.getLogger(name)
