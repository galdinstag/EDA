"""Pipeline execution and the :class:`EDAReport` entry point.

The pipeline runs an ordered list of analyzers over one dataset, threading published
artifacts forward and collecting results. Its main responsibility beyond sequencing
is *containment*: an analyzer that raises produces a failed section carrying the
traceback as a critical finding, and the run continues. A distribution fit that hits
a SciPy edge case should cost you that section, not the whole report.

The public surface is deliberately small::

    EDAReport(df).run().save("report.html")
"""

from __future__ import annotations

import logging
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from edapipe.config import EDAConfig
from edapipe.core.analyzer import Analyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.result import AnalysisResult, Finding

if TYPE_CHECKING:  # pragma: no cover - typing only
    from edapipe.core.schema import DataSchema

__all__ = ["EDAReport", "Pipeline", "PipelineResult", "default_steps"]

logger = logging.getLogger(__name__)


def default_steps() -> list[Analyzer]:
    """Return the standard generic pipeline, in report order.

    Imported lazily so that constructing an :class:`EDAConfig` does not drag in
    SciPy, scikit-learn, and matplotlib.
    """
    from edapipe.analysis.correlation import CorrelationAnalyzer
    from edapipe.analysis.distributions import DistributionAnalyzer
    from edapipe.analysis.feature_clusters import FeatureClusterAnalyzer
    from edapipe.analysis.missingness import MissingnessAnalyzer
    from edapipe.analysis.outliers import OutlierAnalyzer
    from edapipe.analysis.overview import OverviewAnalyzer

    return [
        OverviewAnalyzer(),
        MissingnessAnalyzer(),
        DistributionAnalyzer(),
        OutlierAnalyzer(),
        CorrelationAnalyzer(),
        FeatureClusterAnalyzer(),
    ]


@dataclass
class PipelineResult:
    """Everything a pipeline run produced.

    Attributes
    ----------
    results:
        One :class:`~edapipe.core.result.AnalysisResult` per step that ran, in order.
    dataset:
        The analysed dataset, retained so the report header can describe it.
    config:
        The configuration used, recorded for provenance.
    context:
        The run context, carrying artifacts and per-step timings.
    total_duration_s:
        Wall-clock seconds for the whole run.
    """

    results: list[AnalysisResult] = field(default_factory=list)
    dataset: Dataset | None = None
    config: EDAConfig = field(default_factory=EDAConfig)
    context: RunContext | None = None
    total_duration_s: float = 0.0

    def __getitem__(self, name: str) -> AnalysisResult:
        """Return a step's result by name."""
        for result in self.results:
            if result.name == name:
                return result
        raise KeyError(f"no step named {name!r}; ran: {[r.name for r in self.results]}")

    def __iter__(self):
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    @property
    def findings(self) -> list[Finding]:
        """Every finding from every step, most severe first."""
        collected = [f for result in self.results for f in result.findings]
        return sorted(collected, key=lambda f: f.rank)

    @property
    def failed_steps(self) -> list[str]:
        """Names of steps that raised."""
        return [r.name for r in self.results if r.failed]

    def table(self, step: str, name: str) -> pd.DataFrame:
        """Return one table by step and table name, for programmatic use.

        The report is for reading; this is how you get at the numbers::

            result.table("correlation", "top_pairs")
        """
        for candidate in self[step].tables:
            if candidate.name == name:
                return candidate.df
        available = [t.name for t in self[step].tables]
        raise KeyError(f"step {step!r} has no table {name!r}; available: {available}")

    def artifact(self, key: str, default: Any = None) -> Any:
        """Return a published artifact (a fitted PCA, a linkage matrix)."""
        return self.context.artifacts.get(key, default) if self.context else default

    def to_html(self) -> str:
        """Render the report and return it as an HTML string."""
        from edapipe.report.renderer import render_report

        return render_report(self)

    def save(self, path: str | Path) -> Path:
        """Render the report and write it to ``path``.

        Returns
        -------
        pathlib.Path
            The resolved output path, so calls can be chained or logged.
        """
        from edapipe.report.renderer import render_report

        destination = Path(path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        html = render_report(self)
        destination.write_text(html, encoding="utf-8")
        logger.info("wrote %s (%.1f MB)", destination, len(html.encode()) / 2**20)
        return destination

    def save_scores(
        self,
        path: str | Path,
        *,
        key: str = "tile_scores",
        float_format: str = "%.6g",
    ) -> Path:
        """Write a published per-observation score table to CSV.

        The report is for reading; this is how the numbers leave the pipeline for a
        downstream tool. Deliberately opt-in: an analysis run should not scatter data
        files beside its report unless it was asked to.

        Reads the *artifact* rather than the rendered table on purpose. Report tables
        are truncated for display -- exporting the fifty rows a reader can see, out of
        fifty thousand scored, would be the worst possible failure for a table whose
        whole purpose is filtering a dataset.

        Parameters
        ----------
        path:
            Destination. Parent directories are created.
        key:
            Artifact holding the frame. Looked up bare, then as ``"<step>.<key>"``.
        float_format:
            Six significant figures keeps a 100,000-row table near 15 MB rather than 40,
            and no score here is meaningful past that.

        Returns
        -------
        pathlib.Path
            The resolved output path, so calls can be chained or logged.

        Raises
        ------
        AnalysisError
            When no step published ``key``, naming the artifacts that do exist -- the
            usual cause is a step that failed earlier in the same run.
        """
        from edapipe.core.errors import AnalysisError

        frame = self.artifact(key)
        if frame is None and self.context is not None:
            suffix = f".{key}"
            matches = [k for k in self.context.artifacts if k.endswith(suffix)]
            if len(matches) == 1:
                frame = self.context.artifacts[matches[0]]

        if not isinstance(frame, pd.DataFrame):
            available = sorted(self.context.artifacts) if self.context else []
            raise AnalysisError(
                "export",
                f"no step published a {key!r} table"
                + (f"; available artifacts: {available}" if available else "")
                + (
                    f". Step(s) {self.failed_steps} failed, which is the usual reason"
                    if self.failed_steps
                    else ""
                ),
            )

        destination = Path(path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(destination, float_format=float_format, index=True)
        logger.info(
            "wrote %s (%d rows x %d columns, %.1f MB)",
            destination,
            len(frame),
            frame.shape[1],
            destination.stat().st_size / 2**20,
        )
        return destination

    def summary(self) -> pd.DataFrame:
        """Return a one-row-per-step overview of what ran and what it found."""
        return pd.DataFrame(
            [
                {
                    "step": r.name,
                    "title": r.title,
                    "seconds": round(r.duration_s, 2),
                    "tables": len(r.tables),
                    "figures": len(r.figures),
                    "findings": len(r.findings),
                    "failed": r.failed,
                }
                for r in self.results
            ]
        ).set_index("step")

    def __repr__(self) -> str:
        return (
            f"PipelineResult(steps={len(self.results)}, "
            f"findings={len(self.findings)}, {self.total_duration_s:.1f}s)"
        )


class Pipeline:
    """Runs an ordered list of analyzers over a dataset.

    Parameters
    ----------
    steps:
        Analyzers in execution order. Defaults to :func:`default_steps`.
    config:
        Configuration; ``config.steps``, when set, filters ``steps`` by name.

    Examples
    --------
    >>> from edapipe.analysis.overview import OverviewAnalyzer      # doctest: +SKIP
    >>> Pipeline(steps=[OverviewAnalyzer()]).run(dataset)           # doctest: +SKIP
    """

    def __init__(
        self,
        steps: list[Analyzer] | None = None,
        config: EDAConfig | dict[str, Any] | None = None,
    ) -> None:
        self.config = EDAConfig.from_dict(config) if not isinstance(config, EDAConfig) else config
        self.steps = list(steps) if steps is not None else default_steps()
        if self.config.steps is not None:
            self.steps = self._filter_steps(self.steps, self.config.steps)

    @staticmethod
    def _filter_steps(steps: list[Analyzer], wanted: tuple[str, ...]) -> list[Analyzer]:
        """Keep only the named steps, warning about names that match nothing."""
        available = {step.name for step in steps}
        unknown = set(wanted) - available
        if unknown:
            logger.warning("ignoring unknown step name(s): %s", sorted(unknown))
        return [step for step in steps if step.name in set(wanted)]

    def run(self, dataset: Dataset) -> PipelineResult:
        """Execute every step over ``dataset`` and collect the results.

        Steps whose declared ``requires`` artifacts are absent are skipped with a
        note rather than run against missing inputs. Steps that raise are recorded
        as failed sections carrying the error, and execution continues.
        """
        ctx = RunContext(config=self.config)
        outcome = PipelineResult(dataset=dataset, config=self.config, context=ctx)
        started = time.perf_counter()

        logger.info(
            "analysing %r: %d observations x %d variables, %d step(s)",
            dataset.name,
            dataset.n_rows,
            dataset.n_cols,
            len(self.steps),
        )

        for step in self.steps:
            missing = [key for key in getattr(step, "requires", ()) if key not in ctx.artifacts]
            if missing:
                logger.warning("skipping %r: missing artifact(s) %s", step.name, missing)
                outcome.results.append(self._skipped_result(step, missing))
                continue
            outcome.results.append(self._run_step(step, dataset, ctx))

        outcome.total_duration_s = time.perf_counter() - started
        logger.info(
            "finished in %.1fs; %d finding(s)%s",
            outcome.total_duration_s,
            len(outcome.findings),
            f", {len(outcome.failed_steps)} step(s) failed" if outcome.failed_steps else "",
        )
        return outcome

    def _run_step(self, step: Analyzer, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        """Run one step, converting any exception into a failed section.

        The bare ``except Exception`` is deliberate and is the whole point of this
        method: a NumPy edge case in one analysis must not destroy the other five.
        The traceback is logged in full and surfaced in the report, so nothing is
        swallowed -- it is contained, which is different.
        """
        try:
            result = step.run(dataset, ctx)
        except Exception as error:
            logger.exception("step %r failed", step.name)
            result = AnalysisResult(
                name=step.name,
                title=getattr(step, "title", step.name),
                failed=True,
            )
            result.add_finding(
                "critical",
                f"this analysis failed and its section is incomplete: "
                f"{type(error).__name__}: {error}",
            )
            result.note(traceback.format_exc(limit=6))
            return result

        for key, value in result.artifacts.items():
            ctx.publish(f"{step.name}.{key}", value)
        return result

    @staticmethod
    def _skipped_result(step: Analyzer, missing: list[str]) -> AnalysisResult:
        """Build the placeholder section for a step whose dependencies are absent."""
        result = AnalysisResult(
            name=step.name, title=getattr(step, "title", step.name), failed=True
        )
        result.add_finding(
            "warning",
            f"skipped because a prerequisite analysis did not produce {missing}",
        )
        return result


class EDAReport:
    """The one-line entry point for a generic EDA report.

    Wraps schema inference, pipeline construction, execution, and rendering::

        EDAReport(df).run().save("report.html")

    Parameters
    ----------
    data:
        A DataFrame, or anything :class:`pandas.DataFrame` accepts. Rows are
        observations, columns are variables.
    config:
        An :class:`~edapipe.config.EDAConfig`, or a nested dict of overrides.
    name:
        Dataset label for the report header.
    metadata:
        Optional per-observation annotations, indexed like ``data``.
    steps:
        Override the analyzer list entirely.

    Examples
    --------
    >>> EDAReport(df, config={"plotting": {"enabled": False}}).run()   # doctest: +SKIP
    """

    def __init__(
        self,
        data: pd.DataFrame | Any,
        config: EDAConfig | dict[str, Any] | None = None,
        *,
        name: str | None = None,
        metadata: pd.DataFrame | None = None,
        steps: list[Analyzer] | None = None,
        schema: DataSchema | None = None,
    ) -> None:
        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        self.config = config if isinstance(config, EDAConfig) else EDAConfig.from_dict(config)
        resolved_name = name or self.config.report.dataset_name or "dataset"
        self.dataset = Dataset(
            frame=frame,
            schema=schema,
            name=resolved_name,
            metadata=metadata,
            schema_config=self.config.schema,
        )
        self.pipeline = Pipeline(steps=steps, config=self.config)

    def run(self) -> PipelineResult:
        """Execute the pipeline and return its results."""
        return self.pipeline.run(self.dataset)

    def __repr__(self) -> str:
        return f"EDAReport(dataset={self.dataset!r}, steps={len(self.pipeline.steps)})"
