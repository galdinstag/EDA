"""Dataset overview: what is in this table, and is any of it broken?

This is the first section of every report and answers the structural questions
before any statistics are attempted: how many variables of each type there are, how
much is missing, what is duplicated, what is constant, and which columns are already
in bad enough shape that later sections should be read with suspicion.

Everything here is cheap -- it reuses the profiles computed once during schema
inference -- so it runs on every dataset regardless of size.
"""

from __future__ import annotations

import logging

import pandas as pd

from edapipe.core.analyzer import BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.result import AnalysisResult
from edapipe.core.schema import ColumnKind
from edapipe.plotting import overview_plots
from edapipe.stats.moments import describe_matrix

__all__ = ["OverviewAnalyzer"]

logger = logging.getLogger(__name__)

_KIND_LABELS: dict[str, str] = {
    ColumnKind.CONTINUOUS.value: "Continuous",
    ColumnKind.DISCRETE.value: "Discrete",
    ColumnKind.BINARY.value: "Binary",
    ColumnKind.CATEGORICAL.value: "Categorical",
    ColumnKind.DATETIME.value: "Datetime",
    ColumnKind.CONSTANT.value: "Constant",
    ColumnKind.IDENTIFIER.value: "Identifier",
    ColumnKind.EMPTY.value: "Empty",
}
"""Display names for the type-composition table and figure."""


class OverviewAnalyzer(BaseAnalyzer):
    """Structural profile of the dataset: types, completeness, duplication.

    Produces the variable-type census the report opens with, a per-column quality
    table, a numeric descriptive summary, and findings for the structural problems
    worth knowing about before reading anything else.
    """

    name = "overview"
    title = "Dataset overview"
    description = (
        "Structural profile of the input: how many variables of each type, how "
        "complete they are, and which columns carry no usable information. Variable "
        "types are inferred from content rather than storage dtype, so an integer "
        "column holding only 0 and 1 is reported as binary, not as a count."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        schema = dataset.schema
        assert schema is not None
        n_rows, n_cols = dataset.shape

        if n_rows == 0 or n_cols == 0:
            result.add_finding("critical", f"dataset is empty: shape {dataset.shape}")
            return result

        counts = schema.counts_by_kind()
        n_missing_cells = sum(p.n_missing for p in schema)
        total_cells = n_rows * n_cols
        n_duplicate_rows = self._count_duplicate_rows(dataset)
        complete_rows = self._count_complete_rows(dataset)

        result.summary = {
            "Observations": f"{n_rows:,}",
            "Variables": f"{n_cols:,}",
            "Missing cells": f"{100.0 * n_missing_cells / total_cells:.2f}%",
            "Complete rows": f"{100.0 * complete_rows / n_rows:.1f}%",
            "Duplicate rows": f"{n_duplicate_rows:,}",
            "Memory": f"{dataset.memory_usage_mb():.1f} MB",
        }

        self._add_type_census(result, counts)
        self._add_quality_table(result, dataset)
        self._add_numeric_summary(result, dataset)
        self._add_categorical_summary(result, dataset)
        self._emit_findings(result, dataset, n_duplicate_rows, n_missing_cells, total_cells)
        self._add_figures(result, dataset, counts, ctx)

        return result

    # -- Structural counts ----------------------------------------------------

    @staticmethod
    def _count_duplicate_rows(dataset: Dataset) -> int:
        """Count fully duplicated rows, tolerating unhashable cell contents.

        ``duplicated`` hashes each row and raises on unhashable values (a column of
        lists). That is a data-shape problem, not a reason to lose the whole
        overview section, so we report zero and log rather than propagate.
        """
        try:
            return int(dataset.frame.duplicated().sum())
        except TypeError:
            logger.warning("duplicate-row detection skipped: unhashable values present")
            return 0

    @staticmethod
    def _count_complete_rows(dataset: Dataset) -> int:
        """Count rows with no missing values, ignoring entirely empty columns.

        A single all-null column would otherwise make every row "incomplete" and
        reduce this headline number to zero, hiding the real completeness. The empty
        columns get their own, more useful, finding.
        """
        assert dataset.schema is not None
        usable = [p.name for p in dataset.schema if p.kind is not ColumnKind.EMPTY]
        if not usable:
            return 0
        return int((~dataset.frame[usable].isna().any(axis=1)).sum())

    def _add_type_census(self, result: AnalysisResult, counts: dict[str, int]) -> None:
        """Add the "how many variables of each type" table."""
        rows = [
            {"type": _KIND_LABELS[kind], "n_columns": n, "share": f"{100.0 * n / max(sum(counts.values()), 1):.1f}%"}
            for kind, n in counts.items()
            if n > 0
        ]
        census = pd.DataFrame(rows).set_index("type")
        result.add_table(
            "type_census",
            census,
            "Variable types, inferred from content rather than storage dtype.",
            max_rows=len(census),
        )

    def _add_quality_table(self, result: AnalysisResult, dataset: Dataset) -> None:
        """Add the per-column quality table, worst completeness first."""
        assert dataset.schema is not None
        table = dataset.schema.to_frame().sort_values("pct_missing", ascending=False)
        table = table.rename(
            columns={
                "kind": "type",
                "n_unique": "distinct",
                "pct_missing": "missing %",
                "n_zero": "zeros",
                "n_negative": "negatives",
                "n_infinite": "infinities",
                "modal_freq": "modal share",
            }
        )
        result.add_table(
            "column_quality",
            table,
            "Per-column completeness and value composition, least complete first.",
            max_rows=60,
            highlight="missing %",
        )

    def _add_numeric_summary(self, result: AnalysisResult, dataset: Dataset) -> None:
        """Add descriptive statistics for the numeric block."""
        names, values = dataset.numeric_matrix()
        if not names:
            result.note("no numeric columns, so no descriptive summary was produced")
            return
        summary = describe_matrix(names, values)
        result.add_table(
            "numeric_summary",
            summary,
            "Descriptive statistics for numeric variables. Comparing the 1st and "
            "99th percentiles against the min and max is the quickest read on "
            "whether the extremes form a smooth tail or a few detached points.",
            max_rows=60,
        )

    def _add_categorical_summary(self, result: AnalysisResult, dataset: Dataset) -> None:
        """Add level counts and the dominant level for each categorical column."""
        assert dataset.schema is not None
        columns = dataset.categorical_columns
        if not columns:
            return

        rows = []
        for name in columns[:200]:  # a per-column value_counts; bounded deliberately
            series = dataset.frame[name]
            counts = series.value_counts(dropna=True)
            if counts.empty:
                continue
            rows.append(
                {
                    "column": name,
                    "levels": int(series.nunique(dropna=True)),
                    "top level": str(counts.index[0])[:40],
                    "top share": 100.0 * counts.iloc[0] / max(counts.sum(), 1),
                    "missing %": dataset.schema[name].pct_missing,
                }
            )
        if not rows:
            return
        if len(columns) > 200:
            result.note(f"categorical summary covers the first 200 of {len(columns)} columns")

        table = pd.DataFrame(rows).set_index("column").sort_values("top share", ascending=False)
        result.add_table(
            "categorical_summary",
            table,
            "Categorical and binary variables, most imbalanced first.",
            max_rows=40,
            highlight="top share",
        )

    # -- Interpretation -------------------------------------------------------

    def _emit_findings(
        self,
        result: AnalysisResult,
        dataset: Dataset,
        n_duplicate_rows: int,
        n_missing_cells: int,
        total_cells: int,
    ) -> None:
        """Turn the structural facts into statements worth acting on."""
        assert dataset.schema is not None
        schema = dataset.schema
        n_rows = dataset.n_rows

        empty = schema.of_kind(ColumnKind.EMPTY)
        if empty:
            result.add_finding(
                "serious",
                f"{len(empty)} column(s) are entirely missing and carry no information: "
                f"{_names(empty)}",
            )

        constant = schema.of_kind(ColumnKind.CONSTANT)
        if constant:
            result.add_finding(
                "warning",
                f"{len(constant)} column(s) hold a single value and cannot correlate "
                f"or be modelled: {_names(constant)}",
            )

        near_constant = [
            p.name
            for p in schema
            if p.analysable and p.kind is not ColumnKind.CONSTANT and p.modal_freq >= 0.99
        ]
        if near_constant:
            result.add_finding(
                "warning",
                f"{len(near_constant)} column(s) are near-constant (one value covers "
                f"99%+ of rows): {_names(near_constant)}",
            )

        severely_missing = sorted(
            (p for p in schema if p.pct_missing >= 50 and p.kind is not ColumnKind.EMPTY),
            key=lambda p: -p.pct_missing,
        )
        if severely_missing:
            worst = ", ".join(f"{p.name} ({p.pct_missing:.0f}%)" for p in severely_missing[:5])
            result.add_finding(
                "serious",
                f"{len(severely_missing)} column(s) are at least half missing, which "
                f"will bias any complete-case analysis: {worst}"
                + (" …" if len(severely_missing) > 5 else ""),
            )

        if n_duplicate_rows:
            result.add_finding(
                "warning" if n_duplicate_rows < 0.01 * n_rows else "serious",
                f"{n_duplicate_rows:,} duplicated row(s) "
                f"({100.0 * n_duplicate_rows / n_rows:.1f}% of the dataset)",
            )

        infinite = [p.name for p in schema if p.n_infinite > 0]
        if infinite:
            result.add_finding(
                "warning",
                f"{len(infinite)} column(s) contain infinite values, treated as "
                f"missing by every downstream analysis: {_names(infinite)}",
            )

        identifiers = schema.of_kind(ColumnKind.IDENTIFIER)
        if identifiers:
            result.add_finding(
                "info",
                f"{len(identifiers)} column(s) look like identifiers and are excluded "
                f"from statistical analysis: {_names(identifiers)}",
            )

        missing_share = 100.0 * n_missing_cells / total_cells
        if missing_share == 0:
            result.add_finding("info", "no missing values anywhere in the dataset")
        elif missing_share > 20:
            result.add_finding("serious", f"{missing_share:.1f}% of all cells are missing")

        if dataset.n_cols > dataset.n_rows:
            result.add_finding(
                "info",
                f"the dataset is wide ({dataset.n_cols:,} variables against "
                f"{dataset.n_rows:,} observations); correlation and covariance "
                f"estimates will be unstable without regularisation",
            )

    # -- Figures --------------------------------------------------------------

    def _add_figures(
        self,
        result: AnalysisResult,
        dataset: Dataset,
        counts: dict[str, int],
        ctx: RunContext,
    ) -> None:
        """Attach the overview figures."""
        if not ctx.config.plotting.enabled:
            return
        cfg = ctx.config.plotting

        result.add_figure(
            "type_composition",
            overview_plots.plot_type_composition(counts, cfg),
            "Number of variables of each inferred type.",
        )
        result.add_figure(
            "missingness_by_column",
            overview_plots.plot_missingness_bar(dataset, cfg),
            "Percentage of missing values per column, least complete first.",
        )
        result.add_figure(
            "row_completeness",
            overview_plots.plot_row_completeness(dataset, cfg),
            "Distribution of per-row completeness. A spike at 100% with a long left "
            "tail means missingness is concentrated in a few records.",
        )


def _names(columns: list[str], limit: int = 6) -> str:
    """Format a column-name list for a finding message, truncating politely."""
    shown = ", ".join(str(c) for c in columns[:limit])
    return f"{shown} …" if len(columns) > limit else shown
