"""The common result contract shared by every analysis step.

Every analyzer returns an :class:`AnalysisResult`, whatever it computed. That single
contract is what lets the report renderer stay generic: it walks summary cards,
figures, tables, findings, and notes without knowing whether it is rendering a
missing-value audit or a gene co-expression module table.

Adding a new analysis therefore needs no renderer change at all -- implement
:class:`~edapipe.core.analyzer.Analyzer`, return one of these, and the section
appears.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd

if TYPE_CHECKING:  # pragma: no cover - typing only
    from matplotlib.figure import Figure as MPLFigure

__all__ = ["SEVERITY_ORDER", "AnalysisResult", "Figure", "Finding", "Severity", "Table"]

Severity = Literal["info", "warning", "serious", "critical"]

SEVERITY_ORDER: dict[str, int] = {"critical": 0, "serious": 1, "warning": 2, "info": 3}
"""Sort key for findings: most severe first. Matches the status palette in the theme."""


@dataclass(slots=True)
class Table:
    """A tabular artifact destined for the report.

    Attributes
    ----------
    name:
        Stable identifier, unique within its result. Used for the HTML anchor.
    df:
        The data. Kept as a DataFrame rather than pre-rendered HTML so callers can
        use the result programmatically instead of scraping the report.
    caption:
        One line explaining what the reader is looking at.
    max_rows:
        Rows rendered before truncation. The renderer states when it truncates, so a
        table is never silently cut short.
    highlight:
        Optional column name whose magnitude drives a subtle in-cell bar, used to
        make a long sorted table scannable.
    """

    name: str
    df: pd.DataFrame
    caption: str = ""
    max_rows: int = 50
    highlight: str | None = None

    @property
    def truncated(self) -> bool:
        """Whether rendering this table will drop rows."""
        return len(self.df) > self.max_rows


@dataclass(slots=True)
class Figure:
    """A matplotlib figure destined for the report.

    The live :class:`matplotlib.figure.Figure` is held rather than encoded bytes, so
    a caller working in a notebook can adjust it before rendering. Encoding happens
    once, in :mod:`edapipe.plotting.capture`, at report time.
    """

    name: str
    fig: MPLFigure
    caption: str = ""


@dataclass(slots=True)
class Finding:
    """A single "so what" statement produced by an analysis.

    Findings are the interpretive layer over the tables: not *"column ``age`` is 63%
    null"* but *"``age`` is 63% null, which will bias any complete-case analysis"*.
    The report collects them from every step into an executive summary sorted by
    severity, so a reader who opens the file and scrolls nowhere still learns the
    important things.
    """

    severity: Severity
    message: str
    column: str | None = None
    step: str = ""

    @property
    def rank(self) -> int:
        """Sort key placing more severe findings first."""
        return SEVERITY_ORDER.get(self.severity, len(SEVERITY_ORDER))


@dataclass(slots=True)
class AnalysisResult:
    """Everything one analysis step produced.

    Attributes
    ----------
    name:
        Step identifier, matching the analyzer's ``name``. Becomes the HTML anchor.
    title:
        Human-readable section heading.
    description:
        Optional paragraph placed under the heading, explaining the method and any
        caveats a reader needs in order not to over-interpret the numbers.
    summary:
        Small scalar facts rendered as KPI cards, e.g. ``{"Columns": 42}``.
    tables, figures, findings:
        The artifacts, in render order.
    notes:
        Method disclosures -- subsampling, capping, fallbacks. Anything that changed
        what was computed relative to what was asked for belongs here, so the report
        never overstates its own coverage.
    artifacts:
        Objects passed to later steps (a fitted PCA, a linkage matrix). Not
        rendered; not required to be serialisable.
    duration_s:
        Wall-clock seconds, filled in by the pipeline.
    failed:
        Set when the step raised. The section still renders, carrying the error as a
        critical finding, so one broken analysis never costs the whole report.
    """

    name: str
    title: str
    description: str = ""
    summary: dict[str, Any] = field(default_factory=dict)
    tables: list[Table] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    artifacts: dict[str, Any] = field(default_factory=dict)
    duration_s: float = 0.0
    failed: bool = False

    def add_table(
        self,
        name: str,
        df: pd.DataFrame,
        caption: str = "",
        *,
        max_rows: int = 50,
        highlight: str | None = None,
    ) -> Table:
        """Append a table and return it."""
        table = Table(name=name, df=df, caption=caption, max_rows=max_rows, highlight=highlight)
        self.tables.append(table)
        return table

    def add_figure(self, name: str, fig: MPLFigure | None, caption: str = "") -> Figure | None:
        """Append a figure and return it; ``None`` figures are skipped.

        Plotters return ``None`` when there is nothing worth drawing (no numeric
        columns, a single observation). Accepting that here keeps every call site
        free of the same ``if fig is not None`` guard.
        """
        if fig is None:
            return None
        figure = Figure(name=name, fig=fig, caption=caption)
        self.figures.append(figure)
        return figure

    def add_finding(self, severity: Severity, message: str, column: str | None = None) -> Finding:
        """Append a finding attributed to this step and return it."""
        finding = Finding(severity=severity, message=message, column=column, step=self.name)
        self.findings.append(finding)
        return finding

    def note(self, message: str) -> None:
        """Record a method disclosure (subsampling, capping, a fallback taken)."""
        self.notes.append(message)

    def sorted_findings(self) -> list[Finding]:
        """Return findings ordered by descending severity, stably."""
        return sorted(self.findings, key=lambda f: f.rank)

    def close_figures(self) -> None:
        """Release the matplotlib figures once they have been encoded.

        Figures hold a renderer and a pixel buffer; a report with sixty of them can
        pin hundreds of megabytes. The pipeline calls this after rendering.
        """
        for figure in self.figures:
            figure.fig.clf()
        self.figures.clear()
