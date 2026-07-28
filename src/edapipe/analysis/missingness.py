"""Missing-value analysis.

Beyond "how much is missing", this answers the two questions that actually change
what you do about it:

**Does missingness cluster?** If two columns are always missing together, they are
one failure -- a sensor that dropped out, a form page nobody filled in -- and
dropping incomplete rows costs you far fewer records than the per-column rates
suggest. The co-occurrence matrix shows this directly.

**Is it missing at random?** If whether ``lab_value`` is recorded depends on
``region``, then complete-case analysis is biased, not merely wasteful. Testing each
column's missingness indicator against every other column's values is a practical
screen for that, though it can only detect dependence on *observed* data -- genuine
MNAR is untestable from the data alone, and the report says so.

Every p-value here is Benjamini-Hochberg corrected before being reported, because
the screen runs thousands of tests by construction.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

from edapipe.core.analyzer import BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.result import AnalysisResult
from edapipe.core.schema import ColumnKind
from edapipe.plotting import missing_plots
from edapipe.stats.multiple_testing import benjamini_hochberg

__all__ = ["MissingnessAnalyzer", "missingness_cooccurrence"]

logger = logging.getLogger(__name__)


def missingness_cooccurrence(mask: np.ndarray) -> np.ndarray:
    """Return the phi-coefficient matrix of a boolean missingness mask.

    For two binary variables the Pearson correlation *is* the phi coefficient, so
    this is a standardised matmul -- which keeps it fast and lets it reuse the same
    machinery as the numeric correlation path.

    Parameters
    ----------
    mask:
        ``(n, p)`` boolean array; ``True`` marks a missing value.

    Returns
    -------
    numpy.ndarray
        ``(p, p)`` matrix. Columns that are never missing (or always missing) have
        zero variance and no defined coefficient; those entries are NaN.
    """
    values = mask.astype(np.float32)
    centred = values - values.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centred, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        normalised = np.where(norms > 0, centred / norms, np.nan)
        return normalised.T @ normalised


class MissingnessAnalyzer(BaseAnalyzer):
    """Pattern and mechanism of missing data.

    Produces per-column and per-row missingness, the co-occurrence structure between
    columns, and a screen for missingness that depends on other observed variables.
    """

    name = "missingness"
    title = "Missing values"
    description = (
        "Where values are missing, whether they go missing together, and whether "
        "missingness depends on other observed variables. The last of these matters "
        "most: if a column is missing more often for certain values of another "
        "column, dropping incomplete rows biases the result rather than merely "
        "shrinking it."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        cfg = ctx.config.missingness
        assert dataset.schema is not None

        mask_frame = dataset.frame.isna()
        n_rows, n_cols = dataset.shape
        total_cells = max(n_rows * n_cols, 1)
        n_missing_cells = int(mask_frame.to_numpy().sum())

        if n_missing_cells == 0:
            result.summary = {"Missing cells": "0", "Complete rows": "100%"}
            result.add_finding("info", "the dataset has no missing values")
            return result

        incomplete_columns = [c for c in dataset.frame.columns if mask_frame[c].any()]

        # A column that is entirely empty makes every single row "incomplete", which
        # would drown out the real signal. Completeness is therefore reported over
        # the columns that hold at least one value, and the exclusion is disclosed.
        empty_columns = [p.name for p in dataset.schema if p.kind is ColumnKind.EMPTY]
        usable = [c for c in dataset.frame.columns if c not in set(empty_columns)]
        rows_with_missing = int(mask_frame[usable].any(axis=1).sum()) if usable else 0
        if empty_columns:
            result.note(
                f"row completeness excludes {len(empty_columns)} entirely empty "
                f"column(s) ({', '.join(map(str, empty_columns[:5]))}), which would "
                f"otherwise mark every row incomplete"
            )

        result.summary = {
            "Missing cells": f"{100.0 * n_missing_cells / total_cells:.2f}%",
            "Affected columns": f"{len(incomplete_columns):,} of {n_cols:,}",
            "Incomplete rows": f"{100.0 * rows_with_missing / max(n_rows, 1):.1f}%",
            "Worst column": f"{max(dataset.schema, key=lambda p: p.pct_missing).pct_missing:.1f}%",
        }

        self._add_column_table(result, dataset)
        cooccurrence = self._add_cooccurrence(result, mask_frame, incomplete_columns, cfg)
        if cfg.mcar_test:
            self._add_mcar_screen(result, dataset, mask_frame, incomplete_columns, cfg)
        self._emit_findings(result, dataset, mask_frame, rows_with_missing)
        self._add_figures(result, dataset, mask_frame, cooccurrence, ctx)

        return result

    # -- Tables ---------------------------------------------------------------

    def _add_column_table(self, result: AnalysisResult, dataset: Dataset) -> None:
        """Add per-column missing counts, worst first."""
        assert dataset.schema is not None
        rows = [
            {
                "column": p.name,
                "type": p.kind.value,
                "n_missing": p.n_missing,
                "missing %": p.pct_missing,
                "n_present": p.n_present,
            }
            for p in dataset.schema
            if p.n_missing > 0
        ]
        table = pd.DataFrame(rows).set_index("column").sort_values("missing %", ascending=False)
        result.add_table(
            "missing_by_column",
            table,
            "Columns with missing values, least complete first.",
            max_rows=50,
            highlight="missing %",
        )

    def _add_cooccurrence(
        self,
        result: AnalysisResult,
        mask_frame: pd.DataFrame,
        incomplete: list[str],
        cfg,
    ) -> pd.DataFrame | None:
        """Add the missingness co-occurrence matrix and its strongest pairs."""
        if len(incomplete) < 2:
            return None

        selected = incomplete
        if len(incomplete) > cfg.max_columns_cooccurrence:
            # Rank by missing count: the columns with the most gaps are the ones whose
            # co-occurrence structure is worth knowing.
            ranked = mask_frame[incomplete].sum().sort_values(ascending=False)
            selected = list(ranked.index[: cfg.max_columns_cooccurrence])
            result.note(
                f"co-occurrence covers the {len(selected)} columns with the most "
                f"missing values, of {len(incomplete)} incomplete columns "
                f"(raise missingness.max_columns_cooccurrence to include more)"
            )

        phi = missingness_cooccurrence(mask_frame[selected].to_numpy())
        matrix = pd.DataFrame(phi, index=selected, columns=selected)

        pairs = self._top_pairs(matrix)
        if not pairs.empty:
            result.add_table(
                "missingness_pairs",
                pairs,
                "Column pairs whose missingness co-occurs most strongly (phi "
                "coefficient). A value near 1 means the two columns are almost "
                "always missing together, which usually points to one shared cause.",
                max_rows=20,
                highlight="phi",
            )
        result.artifacts["cooccurrence"] = matrix
        return matrix

    @staticmethod
    def _top_pairs(matrix: pd.DataFrame, limit: int = 20, threshold: float = 0.3) -> pd.DataFrame:
        """Return the strongest off-diagonal pairs of a symmetric matrix."""
        values = matrix.to_numpy()
        # Upper triangle only: the matrix is symmetric, so the lower half is a mirror.
        rows, cols = np.triu_indices_from(values, k=1)
        phi = values[rows, cols]
        keep = np.isfinite(phi) & (np.abs(phi) >= threshold)
        if not keep.any():
            return pd.DataFrame(columns=["column_a", "column_b", "phi"])

        rows, cols, phi = rows[keep], cols[keep], phi[keep]
        order = np.argsort(np.abs(phi))[::-1][:limit]
        return pd.DataFrame(
            {
                "column_a": [matrix.index[rows[i]] for i in order],
                "column_b": [matrix.columns[cols[i]] for i in order],
                "phi": phi[order],
            }
        ).set_index("column_a")

    def _add_mcar_screen(
        self,
        result: AnalysisResult,
        dataset: Dataset,
        mask_frame: pd.DataFrame,
        incomplete: list[str],
        cfg,
    ) -> None:
        """Test whether each column's missingness depends on other columns' values.

        For a numeric predictor, compare its distribution between rows where the
        target is missing and rows where it is present (Mann-Whitney U -- no
        normality assumption, and robust to the outliers this data may well have).
        For a categorical predictor, test independence of the level against the
        missingness indicator (chi-squared).

        Rejecting the null means missingness depends on *observed* data: the data are
        not MCAR, and the mechanism is at least partly recoverable by conditioning on
        the predictor. Failing to reject means no such dependence was detected --
        which is not evidence of MCAR, and certainly not evidence against MNAR.
        """
        assert dataset.schema is not None
        predictors = [
            p.name
            for p in dataset.schema
            if p.analysable and p.kind is not ColumnKind.DATETIME
        ]
        if not predictors:
            return

        records: list[dict[str, object]] = []
        for target in incomplete:
            is_missing = mask_frame[target].to_numpy()
            # A column that is entirely missing (or entirely present) has no contrast
            # to test against.
            if is_missing.all() or not is_missing.any():
                continue

            for predictor in predictors:
                if predictor == target:
                    continue
                outcome = self._test_dependence(dataset, predictor, is_missing)
                if outcome is None:
                    continue
                test_name, p_value = outcome
                records.append(
                    {
                        "missing column": target,
                        "predictor": predictor,
                        "test": test_name,
                        "p": p_value,
                    }
                )

        if not records:
            return

        table = pd.DataFrame(records)
        table["q"] = benjamini_hochberg(table["p"].to_numpy())
        significant = table[table["q"] < cfg.fdr_alpha].sort_values("q")

        result.note(
            f"the missing-at-random screen ran {len(table):,} tests; reported "
            f"q-values are Benjamini-Hochberg adjusted across all of them"
        )

        if significant.empty:
            result.add_finding(
                "info",
                "no column's missingness was found to depend on another observed "
                "column (which is not the same as confirming the data are missing "
                "completely at random)",
            )
            return

        result.add_table(
            "mcar_screen",
            significant.set_index("missing column").drop(columns=["p"]),
            f"Columns whose missingness depends on another observed variable "
            f"(BH-adjusted q < {cfg.fdr_alpha}). For these, dropping incomplete rows "
            f"biases the sample rather than merely shrinking it.",
            max_rows=30,
        )

        affected = significant["missing column"].nunique()
        result.add_finding(
            "serious",
            f"missingness in {affected} column(s) depends on other observed "
            f"variables, so the data are not missing completely at random; "
            f"complete-case analysis will be biased",
        )

    @staticmethod
    def _test_dependence(
        dataset: Dataset, predictor: str, is_missing: np.ndarray
    ) -> tuple[str, float] | None:
        """Test one predictor against one missingness indicator.

        Returns ``None`` when the test is not applicable -- too few observations in
        either group, a predictor that is constant within the comparison, or a
        contingency table too sparse for chi-squared to mean anything.
        """
        assert dataset.schema is not None
        profile = dataset.schema[predictor]
        series = dataset.frame[predictor]

        if profile.kind.is_numeric:
            group_missing = pd.to_numeric(series[is_missing], errors="coerce").dropna()
            group_present = pd.to_numeric(series[~is_missing], errors="coerce").dropna()
            if len(group_missing) < 8 or len(group_present) < 8:
                return None
            try:
                # Mann-Whitney: distribution-free, so no normality assumption on data
                # whose shape we have not yet established.
                _, p_value = stats.mannwhitneyu(
                    group_missing, group_present, alternative="two-sided"
                )
            except ValueError:
                return None
            return "mann-whitney", float(p_value)

        if profile.kind in {ColumnKind.CATEGORICAL, ColumnKind.BINARY}:
            table = pd.crosstab(series, is_missing)
            if table.shape[0] < 2 or table.shape[1] < 2 or table.to_numpy().sum() < 20:
                return None
            try:
                _chi2, p_value, _dof, expected = stats.chi2_contingency(table)
            except ValueError:
                return None
            # Chi-squared is unreliable when expected cell counts are tiny.
            if (expected < 5).mean() > 0.2:
                return None
            return "chi-squared", float(p_value)

        return None

    # -- Interpretation -------------------------------------------------------

    def _emit_findings(
        self,
        result: AnalysisResult,
        dataset: Dataset,
        mask_frame: pd.DataFrame,
        rows_with_missing: int,
    ) -> None:
        """Report the practical consequences of the missingness pattern."""
        assert dataset.schema is not None
        n_rows = dataset.n_rows
        complete_share = 100.0 * (n_rows - rows_with_missing) / max(n_rows, 1)

        if complete_share < 50:
            result.add_finding(
                "serious",
                f"only {complete_share:.1f}% of rows are complete; dropping "
                f"incomplete rows would discard most of the dataset",
            )
        elif complete_share < 90:
            result.add_finding(
                "warning",
                f"{100 - complete_share:.1f}% of rows have at least one missing value",
            )

        usable = [p.name for p in dataset.schema if p.kind is not ColumnKind.EMPTY]
        per_row = mask_frame[usable].sum(axis=1) if usable else mask_frame.sum(axis=1)
        badly_broken = int((per_row > 0.5 * max(len(usable), 1)).sum())
        if badly_broken:
            result.add_finding(
                "warning",
                f"{badly_broken:,} row(s) are more than half empty and are probably "
                f"better dropped than imputed",
            )

    # -- Figures --------------------------------------------------------------

    def _add_figures(
        self,
        result: AnalysisResult,
        dataset: Dataset,
        mask_frame: pd.DataFrame,
        cooccurrence: pd.DataFrame | None,
        ctx: RunContext,
    ) -> None:
        """Attach the missingness figures."""
        if not ctx.config.plotting.enabled:
            return
        cfg = ctx.config.plotting
        max_rows = ctx.config.missingness.matrix_max_rows

        fig, shown_rows = missing_plots.plot_missingness_matrix(
            mask_frame, cfg, max_rows=max_rows, random_state=ctx.random_state
        )
        caption = (
            "Missing-value map: each row is an observation, each column a variable, "
            "and a mark means the value is absent. Vertical stripes are broken "
            "columns; horizontal stripes are broken records."
        )
        if shown_rows < len(mask_frame):
            caption += f" Showing a random {shown_rows:,} of {len(mask_frame):,} rows."
        result.add_figure("missingness_matrix", fig, caption)

        if cooccurrence is not None and len(cooccurrence) >= 2:
            result.add_figure(
                "missingness_cooccurrence",
                missing_plots.plot_cooccurrence_heatmap(cooccurrence, cfg),
                "Co-occurrence of missingness between columns (phi coefficient). "
                "Blocks of high values indicate variables that go missing together.",
            )
