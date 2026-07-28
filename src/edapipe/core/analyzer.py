"""The analyzer contract and the run context shared across steps.

An analyzer is anything with a ``name``, a ``title``, and a ``run`` method returning
an :class:`~edapipe.core.result.AnalysisResult`. That is the entire extension point:
implement it, register it, and a new section appears in the report.

:class:`Analyzer` is a :class:`~typing.Protocol`, so third-party steps do not have to
inherit from anything. :class:`BaseAnalyzer` is offered as a convenience for the
common case, supplying the boilerplate (config access, timing, result construction).
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from edapipe.core.result import AnalysisResult
from edapipe.utils.memory import budget_bytes

if TYPE_CHECKING:  # pragma: no cover - typing only
    from edapipe.config import EDAConfig
    from edapipe.core.dataset import Dataset

__all__ = ["Analyzer", "BaseAnalyzer", "RunContext"]

logger = logging.getLogger(__name__)


@dataclass
class RunContext:
    """State threaded through a pipeline run.

    Attributes
    ----------
    config:
        The resolved, immutable configuration.
    artifacts:
        Objects published by earlier steps for later ones -- a fitted PCA, a linkage
        matrix, the HVG list. Keyed ``"<step>.<artifact>"`` by convention, so two
        steps publishing ``"pca"`` never collide.
    timings:
        Wall-clock seconds per completed step, for the report appendix.
    """

    config: EDAConfig
    artifacts: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def memory_budget(self) -> int:
        """Bytes a single allocation may claim, per the runtime config."""
        return budget_bytes(
            self.config.runtime.memory_budget_gb,
            self.config.runtime.memory_safety_factor,
        )

    @property
    def random_state(self) -> int:
        """Seed for stochastic routines."""
        return self.config.runtime.random_state

    def publish(self, key: str, value: Any) -> None:
        """Make ``value`` available to later steps under ``key``."""
        self.artifacts[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """Return a previously published artifact."""
        return self.artifacts.get(key, default)

    def require(self, key: str) -> Any:
        """Return a published artifact, raising a clear error when it is absent."""
        if key not in self.artifacts:
            raise KeyError(
                f"artifact {key!r} is missing; the step that produces it either did "
                f"not run or failed. Available: {sorted(self.artifacts)}"
            )
        return self.artifacts[key]

    def progress(self, message: str) -> None:
        """Emit a progress line, if the runtime config asks for them.

        Long steps -- a blocked correlation scan over 30,000 features -- otherwise
        look indistinguishable from a hang.
        """
        if self.config.runtime.progress:
            logger.info(message)


@runtime_checkable
class Analyzer(Protocol):
    """Structural type for a pipeline step.

    Attributes
    ----------
    name:
        Stable identifier, used for step selection, artifact keys, and HTML anchors.
    title:
        Section heading in the report.
    requires:
        Artifact keys this step needs. The pipeline skips the step, with a note,
        when any are absent -- which is what makes a step whose dependency failed
        degrade gracefully instead of raising.
    """

    name: str
    title: str
    requires: tuple[str, ...]

    def run(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        """Analyse ``dataset`` and return the result."""
        ...


class BaseAnalyzer(ABC):
    """Convenience base class implementing the :class:`Analyzer` protocol.

    Subclasses implement :meth:`analyse` and get timing, logging, and result
    construction for free. Returning a partially filled result and letting the base
    class stamp the duration keeps every analyzer's body about the analysis.
    """

    name: str = "analyzer"
    title: str = "Analysis"
    description: str = ""
    requires: tuple[str, ...] = ()

    @abstractmethod
    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        """Perform the analysis. Implemented by subclasses."""

    def new_result(self) -> AnalysisResult:
        """Return an empty result pre-filled with this analyzer's identity."""
        return AnalysisResult(name=self.name, title=self.title, description=self.description)

    def run(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        """Time :meth:`analyse` and record the duration on the result."""
        started = time.perf_counter()
        ctx.progress(f"running step {self.name!r}")
        result = self.analyse(dataset, ctx)
        result.duration_s = time.perf_counter() - started
        ctx.timings[self.name] = result.duration_s
        logger.debug("step %r finished in %.2fs", self.name, result.duration_s)
        return result

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"
