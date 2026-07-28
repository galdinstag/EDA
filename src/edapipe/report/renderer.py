"""HTML report rendering.

Turns a :class:`~edapipe.core.pipeline.PipelineResult` into one self-contained HTML
file: CSS inlined, figures embedded as base64 data URIs, no external requests. You
can email it, archive it, or open it on a machine with no network.

Security posture: the Jinja environment runs with ``autoescape=True`` and
``StrictUndefined``, tables are escaped by pandas before being marked safe, and every
value that lands in an ``id`` or ``href`` goes through :func:`slugify`. Column names
in real data contain quotes, angle brackets, and occasionally something that looks
like a script tag; none of it should be able to execute in the reader's browser.
"""

from __future__ import annotations

import datetime as _dt
import html
import logging
import re
import sys
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from typing import TYPE_CHECKING, Any

import pandas as pd
from jinja2 import Environment, PackageLoader, StrictUndefined, select_autoescape

from edapipe.core.result import AnalysisResult, Finding, Table
from edapipe.plotting.capture import FigureBudget
from edapipe.version import __version__

if TYPE_CHECKING:  # pragma: no cover - typing only
    from edapipe.core.pipeline import PipelineResult

__all__ = ["RenderedSection", "render_report", "slugify"]

logger = logging.getLogger(__name__)

_SLUG_STRIP = re.compile(r"[^a-z0-9]+")

_REPORTED_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "matplotlib",
    "seaborn",
    "scikit-learn",
    "statsmodels",
)
"""Packages whose versions are recorded in the appendix, for reproducibility."""


def slugify(value: object) -> str:
    """Return a lowercase ASCII slug safe for an HTML ``id`` or fragment link.

    Falls back to a stable placeholder when a name slugifies to nothing at all --
    a column literally named ``"???"`` still needs a usable anchor.
    """
    slug = _SLUG_STRIP.sub("-", str(value).lower()).strip("-")
    return slug or "item"


@dataclass
class RenderedSection:
    """One report section, with its artifacts already converted to HTML."""

    name: str
    anchor: str
    title: str
    description: str
    summary: dict[str, Any]
    tables: list[dict[str, Any]] = field(default_factory=list)
    figures: list[dict[str, str]] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    duration_s: float = 0.0
    failed: bool = False


def _format_frame(df: pd.DataFrame, float_format: str) -> pd.DataFrame:
    """Return a display copy of ``df`` with floats formatted and NaN blanked.

    Formatting here rather than in the template keeps the numeric columns
    right-aligned as strings and avoids pandas' default 6-decimal noise, which makes
    a wide table unreadable.
    """
    display = df.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(
                lambda v: "" if pd.isna(v) else float_format.format(v)
            )
        elif pd.api.types.is_integer_dtype(display[column]):
            display[column] = display[column].map(lambda v: "" if pd.isna(v) else f"{v:,}")
    return display.fillna("")


def _render_table(table: Table, float_format: str, max_rows: int) -> dict[str, Any]:
    """Convert a :class:`~edapipe.core.result.Table` to its template payload."""
    limit = min(table.max_rows, max_rows)
    shown = table.df.head(limit)
    display = _format_frame(shown, float_format)

    # escape=True is the important argument here: it is what stops a column name or
    # a cell value containing markup from becoming markup in the report.
    html_table = display.to_html(
        escape=True,
        border=0,
        classes="data-table",
        na_rep="",
        index=True,
    )

    note = ""
    if len(table.df) > limit:
        note = f"Showing {limit:,} of {len(table.df):,} rows."

    return {
        "name": table.name,
        "anchor": slugify(table.name),
        "caption": table.caption,
        "html": html_table,
        "truncation_note": note,
        "n_rows": len(table.df),
        "n_cols": table.df.shape[1],
    }


def _render_sections(
    results: list[AnalysisResult],
    config,
    budget: FigureBudget,
) -> list[RenderedSection]:
    """Convert every analysis result into a renderable section."""
    sections: list[RenderedSection] = []

    for result in results:
        figures: list[dict[str, str]] = []
        for figure in result.figures:
            encoded = budget.try_encode(figure.fig, config.plotting, figure.name)
            if encoded is None:
                continue
            figures.append(
                {
                    "name": figure.name,
                    "anchor": slugify(f"{result.name}-{figure.name}"),
                    "caption": figure.caption,
                    "data": encoded,
                }
            )

        sections.append(
            RenderedSection(
                name=result.name,
                anchor=slugify(result.name),
                title=result.title,
                description=result.description,
                summary=result.summary,
                tables=[
                    _render_table(t, config.report.float_format, config.report.max_table_rows)
                    for t in result.tables
                ],
                figures=figures,
                findings=result.sorted_findings(),
                notes=result.notes,
                duration_s=result.duration_s,
                failed=result.failed,
            )
        )
        # Figures hold a pixel buffer each; release them as soon as they are encoded.
        result.close_figures()

    return sections


def _package_versions() -> list[dict[str, str]]:
    """Return the versions of the packages the results depend on."""
    rows = [
        {"package": "python", "version": sys.version.split()[0]},
        {"package": "edapipe", "version": __version__},
    ]
    for name in _REPORTED_PACKAGES:
        try:
            rows.append({"package": name, "version": importlib_metadata.version(name)})
        except importlib_metadata.PackageNotFoundError:  # pragma: no cover - optional dep
            continue
    return rows


def _build_environment() -> Environment:
    """Return the Jinja environment used for every report.

    ``StrictUndefined`` turns a template typo into an immediate error instead of a
    silently blank section, which is worth the strictness in a reporting tool.
    """
    env = Environment(
        loader=PackageLoader("edapipe.report", "templates"),
        autoescape=select_autoescape(default_for_string=True, default=True),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["slugify"] = slugify
    env.filters["escape_text"] = lambda v: html.escape(str(v))
    return env


def render_report(outcome: PipelineResult) -> str:
    """Render ``outcome`` to a self-contained HTML document.

    Parameters
    ----------
    outcome:
        A completed :class:`~edapipe.core.pipeline.PipelineResult`.

    Returns
    -------
    str
        The full HTML document.
    """
    config = outcome.config
    dataset = outcome.dataset
    budget = FigureBudget.from_config(config.plotting)

    sections = _render_sections(outcome.results, config, budget)

    findings = outcome.findings
    if budget.dropped:
        findings = [
            Finding(
                severity="warning",
                message=(
                    f"{budget.dropped} figure(s) were omitted after the "
                    f"{config.plotting.max_total_mb} MB image budget was exhausted; "
                    f"raise plotting.max_total_mb to include them"
                ),
                step="report",
            ),
            *findings,
        ]

    timestamp = config.report.timestamp or _dt.datetime.now().strftime("%Y-%m-%d %H:%M")

    context = {
        "title": config.report.title,
        "dataset_name": dataset.name if dataset else "dataset",
        "n_rows": dataset.n_rows if dataset else 0,
        "n_cols": dataset.n_cols if dataset else 0,
        "timestamp": timestamp,
        "version": __version__,
        "config_fingerprint": config.fingerprint(),
        "sections": sections,
        "findings": findings,
        "severity_counts": _severity_counts(findings),
        "total_duration_s": outcome.total_duration_s,
        "figure_summary": budget.summary(),
        "include_appendix": config.report.include_appendix,
        "packages": _package_versions(),
        # Pipeline order, not slowest-first. Sorting by duration would reorder the
        # rows between runs of the same analysis, which is the one thing that stops
        # two reports of the same data from being byte-identical -- and this way the
        # table reads down alongside the report's own sections anyway.
        "timings": [
            (name, seconds)
            for name, seconds in (outcome.context.timings if outcome.context else {}).items()
        ],
        "config_rows": _flatten_config(config.to_dict()),
    }

    html_document = _build_environment().get_template("report.html.j2").render(**context)
    logger.debug(
        "rendered report: %d sections, %s", len(sections), budget.summary()
    )
    return html_document


def _severity_counts(findings: list[Finding]) -> dict[str, int]:
    """Count findings by severity, keeping only the non-zero levels."""
    counts: dict[str, int] = {}
    for finding in findings:
        counts[finding.severity] = counts.get(finding.severity, 0) + 1
    return counts


def _flatten_config(data: dict[str, Any], prefix: str = "") -> list[dict[str, str]]:
    """Flatten the nested config into ``dotted.key`` / value rows for the appendix."""
    rows: list[dict[str, str]] = []
    for key, value in data.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            rows.extend(_flatten_config(value, f"{path}."))
        else:
            rows.append({"key": path, "value": str(value)})
    return rows
