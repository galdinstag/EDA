"""edapipe -- an exploratory data analysis pipeline.

Point it at a matrix and it produces a single self-contained HTML report covering
data quality, distributional shape, outliers, and correlation structure, with a
figure for every analysis::

    from edapipe import EDAReport

    EDAReport(df).run().save("report.html")

For mRNA expression matrices, :class:`~edapipe.mrna.pipeline.MRNAReport` layers
expression QC, sample QC, gene-level structure, and covariate-effect analysis on top
of the same machinery::

    from edapipe import MRNAReport

    MRNAReport(counts, metadata=meta).run().save("mrna_report.html")

Every analysis is also usable on its own -- the analyzers in
:mod:`edapipe.analysis` and the plotters in :mod:`edapipe.plotting` have no
dependency on the report layer.
"""

from __future__ import annotations

from edapipe.config import (
    ConfigBase,
    CorrelationConfig,
    DistributionConfig,
    EDAConfig,
    HEConfig,
    MissingnessConfig,
    MRNAConfig,
    OutlierConfig,
    PlottingConfig,
    ReportConfig,
    RuntimeConfig,
    SchemaConfig,
)
from edapipe.core.errors import (
    AnalysisError,
    ConfigError,
    EDAError,
    MemoryBudgetExceeded,
    SchemaError,
)
from edapipe.version import __version__

__all__ = [
    "AnalysisError",
    "ConfigBase",
    "ConfigError",
    "CorrelationConfig",
    "DistributionConfig",
    "EDAConfig",
    "EDAError",
    "EDAReport",
    "ExpressionMatrix",
    "HEConfig",
    "MRNAConfig",
    "MRNAReport",
    "MemoryBudgetExceeded",
    "MissingnessConfig",
    "OutlierConfig",
    "PlottingConfig",
    "ReportConfig",
    "RuntimeConfig",
    "SchemaConfig",
    "SchemaError",
    "__version__",
]


def __getattr__(name: str) -> object:
    """Lazily expose the heavy entry points.

    ``EDAReport`` pulls in matplotlib, scipy, and sklearn. Importing them eagerly
    would make ``import edapipe`` cost a second or more, which is annoying in a
    notebook and pointless for someone who only wants :class:`EDAConfig`. PEP 562
    module ``__getattr__`` defers that cost to first use.
    """
    if name == "EDAReport":
        from edapipe.core.pipeline import EDAReport

        return EDAReport
    lazy = {
        "MRNAReport": "edapipe.mrna.pipeline",
        "ExpressionMatrix": "edapipe.mrna.expression",
        "HEReport": "edapipe.he.pipeline",
        "TileMatrix": "edapipe.he.tiles",
    }
    if name in lazy:
        import importlib

        return getattr(importlib.import_module(lazy[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ += ["EDAReport", "ExpressionMatrix", "HEReport", "MRNAReport", "TileMatrix"]
