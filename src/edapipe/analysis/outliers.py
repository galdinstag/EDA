"""Outlier detection, univariate and multivariate.

Two complementary views, because they find different things.

**Per column**, four rules run side by side (see
:mod:`edapipe.stats.outlier_rules`). Reporting them together is the point: where the
non-robust z-score flags nothing but the MAD-based score flags a dozen values, the
standard deviation has been inflated by the very points it was meant to catch, and
the robust rule is the one to believe.

**Across columns**, Mahalanobis distance and an isolation forest catch records that
are unremarkable in every individual variable but implausible as a combination -- a
person 150 cm tall is ordinary, weighing 140 kg is ordinary, both together is not.
No univariate rule can see that.

The section closes with the specific extreme *records*, ranked, because "column X has
nine outliers" is much less actionable than "rows 12, 88, and 341 are the problem".
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from edapipe.core.analyzer import BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.result import AnalysisResult
from edapipe.plotting import outlier_plots
from edapipe.stats.outlier_rules import (
    iqr_outliers,
    modified_zscore_outliers,
    percentile_outliers,
    zscore_outliers,
)

__all__ = ["OutlierAnalyzer"]

logger = logging.getLogger(__name__)


class OutlierAnalyzer(BaseAnalyzer):
    """Extreme values, per column and per record."""

    name = "outliers"
    title = "Outliers and extreme values"
    description = (
        "Extreme values by four univariate rules and two multivariate ones. The "
        "robust rules (modified z-score, Tukey fences) are the ones to trust when "
        "they disagree with the plain z-score: a handful of extreme values inflates "
        "the standard deviation enough to conceal itself, which is exactly the "
        "situation this section exists to detect."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        cfg = ctx.config.outliers

        names, values = dataset.numeric_matrix()
        if not names:
            result.add_finding("info", "no numeric columns, so no outlier analysis was run")
            return result

        per_column = self._univariate_table(names, values, cfg, result)
        multivariate = (
            self._multivariate(dataset, names, values, cfg, result, ctx)
            if cfg.multivariate and len(names) >= 2
            else None
        )
        extreme_records = self._extreme_records(dataset, names, values, cfg, multivariate)

        total_flagged = int(per_column["extreme (robust)"].sum())
        result.summary = {
            "Columns checked": f"{len(names):,}",
            "Columns affected": f"{int((per_column['extreme (robust)'] > 0).sum()):,}",
            "Extreme values": f"{total_flagged:,}",
            "Extreme records": f"{len(extreme_records):,}" if extreme_records is not None else "n/a",
        }

        result.add_table(
            "outliers_by_column",
            per_column.sort_values("extreme (robust)", ascending=False),
            "Outlier counts per column under each rule. 'z' is the non-robust "
            "standard-score rule; 'modified z' is its median/MAD-based equivalent. A "
            "large gap between the two means the plain z-score is being masked by "
            "the outliers themselves.",
            max_rows=50,
            highlight="extreme (robust)",
        )

        if extreme_records is not None and not extreme_records.empty:
            result.add_table(
                "extreme_records",
                extreme_records,
                "The most extreme individual records, ranked by their largest "
                "absolute robust z-score across all numeric columns.",
                max_rows=cfg.top_records,
                highlight="max |modified z|",
            )

        self._emit_findings(result, per_column, multivariate, dataset)
        self._add_figures(result, dataset, names, values, per_column, multivariate, ctx)
        return result

    # -- Univariate -----------------------------------------------------------

    def _univariate_table(
        self, names: list[str], values: np.ndarray, cfg, result: AnalysisResult
    ) -> pd.DataFrame:
        """Apply every univariate rule to every column and tabulate the counts."""
        rows: list[dict[str, object]] = []
        degraded: list[str] = []
        robust_scores = np.full(values.shape, np.nan)

        for i, name in enumerate(names):
            column = values[:, i].astype(np.float64)
            z = zscore_outliers(column, cfg.z_threshold)
            mz = modified_zscore_outliers(column, cfg.modified_z_threshold)
            mild = iqr_outliers(column, cfg.iqr_multiplier)
            extreme = iqr_outliers(column, cfg.extreme_iqr_multiplier)
            tails = percentile_outliers(column)

            if mz.scores is not None:
                robust_scores[:, i] = mz.scores
            if mz.note:
                degraded.append(f"{name}: {mz.note}")

            n_present = int(np.isfinite(column).sum())
            rows.append(
                {
                    "column": name,
                    "n": n_present,
                    f"z>{cfg.z_threshold:g}": z.n_flagged,
                    f"modified z>{cfg.modified_z_threshold:g}": mz.n_flagged,
                    f"iqr {cfg.iqr_multiplier:g}x": mild.n_flagged,
                    "extreme (robust)": extreme.n_flagged,
                    "tails 0.1/99.9%": tails.n_flagged,
                    "% flagged": 100.0 * extreme.n_flagged / max(n_present, 1),
                    "lower fence": extreme.lower,
                    "upper fence": extreme.upper,
                }
            )

        if degraded:
            shown = "; ".join(degraded[:3])
            result.note(
                f"{len(degraded)} column(s) needed a fallback dispersion estimate "
                f"for the robust rule: {shown}" + (" …" if len(degraded) > 3 else "")
            )

        self._robust_scores = robust_scores  # reused by the extreme-record ranking
        return pd.DataFrame(rows).set_index("column")

    # -- Multivariate ---------------------------------------------------------

    def _multivariate(
        self,
        dataset: Dataset,
        names: list[str],
        values: np.ndarray,
        cfg,
        result: AnalysisResult,
        ctx: RunContext,
    ) -> pd.DataFrame | None:
        """Find records that are unusual as *combinations* of values.

        Mahalanobis distance measures how far a record sits from the centre in units
        that account for the correlation between features -- so it flags a point that
        breaks the joint pattern even when every coordinate is individually ordinary.
        An isolation forest adds a non-parametric second opinion that does not assume
        elliptical structure.
        """
        selected = names
        if len(names) > cfg.multivariate_max_features:
            selected = dataset.top_variance_columns(cfg.multivariate_max_features, names)
            result.note(
                f"multivariate detection used the {len(selected)} highest-variance "
                f"columns of {len(names)} (raise outliers.multivariate_max_features "
                f"to include more)"
            )
        _, block = dataset.numeric_matrix(selected)

        # Median-impute so a single missing value does not discard the whole record;
        # the alternative, listwise deletion, can empty the matrix entirely on data
        # with scattered gaps.
        block = block.astype(np.float64)
        medians = np.nanmedian(block, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        filled = np.where(np.isfinite(block), block, medians)

        complete = np.isfinite(block).all(axis=1)
        if filled.shape[0] <= filled.shape[1] + 1:
            result.note(
                "multivariate detection was skipped: there are too few observations "
                "relative to variables for a covariance estimate to be meaningful"
            )
            return None

        table = pd.DataFrame(index=dataset.frame.index)
        table["complete"] = complete

        mahalanobis, threshold = self._mahalanobis(filled, cfg)
        if mahalanobis is not None:
            table["mahalanobis"] = mahalanobis
            table["mahalanobis outlier"] = mahalanobis > threshold
            result.artifacts["mahalanobis_threshold"] = threshold

        isolation = self._isolation_forest(filled, cfg, ctx)
        if isolation is not None:
            table["isolation score"] = isolation
            # sklearn's convention: negative scores are the anomalous side.
            table["isolation outlier"] = isolation < 0

        return table if table.shape[1] > 1 else None

    @staticmethod
    def _mahalanobis(values: np.ndarray, cfg) -> tuple[np.ndarray | None, float]:
        """Return Mahalanobis distances and the chi-squared cutoff.

        Uses a Ledoit-Wolf shrunk covariance: the empirical covariance is singular
        whenever features outnumber observations (and badly conditioned well before
        that), which makes its inverse meaningless. Shrinkage keeps the estimate
        invertible without needing the caller to choose a regularisation constant.
        """
        from sklearn.covariance import LedoitWolf

        _n, p = values.shape
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                estimator = LedoitWolf(assume_centered=False).fit(values)
            distances = np.sqrt(np.maximum(estimator.mahalanobis(values), 0.0))
        except (ValueError, np.linalg.LinAlgError) as error:
            logger.warning("Mahalanobis distance unavailable: %s", error)
            return None, np.nan

        # Under multivariate normality the squared distance is chi-squared with p
        # degrees of freedom, which is where the cutoff comes from.
        cutoff = float(np.sqrt(stats.chi2.ppf(1.0 - cfg.mahalanobis_alpha, df=p)))
        return distances, cutoff

    @staticmethod
    def _isolation_forest(values: np.ndarray, cfg, ctx: RunContext) -> np.ndarray | None:
        """Return isolation-forest decision scores, or ``None`` if unavailable."""
        from sklearn.ensemble import IsolationForest

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                forest = IsolationForest(
                    contamination=cfg.isolation_contamination,
                    random_state=ctx.random_state,
                    n_estimators=200,
                    n_jobs=1,
                ).fit(values)
            return forest.decision_function(values)
        except ValueError as error:
            logger.warning("isolation forest unavailable: %s", error)
            return None

    # -- Records --------------------------------------------------------------

    def _extreme_records(
        self,
        dataset: Dataset,
        names: list[str],
        values: np.ndarray,
        cfg,
        multivariate: pd.DataFrame | None,
    ) -> pd.DataFrame | None:
        """Rank individual records by how extreme they are, and say why.

        Naming the offending column alongside the score is what makes this table
        actionable: it points at a cell, not just a row.
        """
        scores = getattr(self, "_robust_scores", None)
        if scores is None or scores.size == 0:
            return None

        absolute = np.abs(scores)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows are expected
            worst = np.nanmax(absolute, axis=1)
            worst_column = np.nanargmax(np.nan_to_num(absolute, nan=-1.0), axis=1)

        flagged = np.isfinite(worst) & (worst > cfg.modified_z_threshold)
        if not flagged.any():
            return pd.DataFrame()

        order = np.argsort(np.where(flagged, worst, -np.inf))[::-1][: cfg.top_records]
        order = [i for i in order if flagged[i]]

        table = pd.DataFrame(
            {
                "max |modified z|": worst[order],
                "driven by": [names[worst_column[i]] for i in order],
                "value": [values[i, worst_column[i]] for i in order],
                "n columns flagged": (absolute > cfg.modified_z_threshold).sum(axis=1)[order],
            },
            index=dataset.frame.index[order],
        )
        table.index.name = "row"

        if multivariate is not None and "mahalanobis" in multivariate:
            table["mahalanobis"] = multivariate["mahalanobis"].to_numpy()[order]
        return table

    # -- Interpretation -------------------------------------------------------

    def _emit_findings(
        self,
        result: AnalysisResult,
        per_column: pd.DataFrame,
        multivariate: pd.DataFrame | None,
        dataset: Dataset,
    ) -> None:
        """Turn the counts into statements about what to do."""
        heavily_affected = per_column[per_column["% flagged"] > 5.0]
        if not heavily_affected.empty:
            worst = ", ".join(
                f"{name} ({row['% flagged']:.1f}%)"
                for name, row in heavily_affected.head(5).iterrows()
            )
            result.add_finding(
                "warning",
                f"{len(heavily_affected)} column(s) have more than 5% of values "
                f"beyond the 3x IQR fence, which usually means a heavy-tailed "
                f"distribution rather than data errors: {worst}",
            )

        z_columns = [c for c in per_column.columns if c.startswith("z>")]
        mz_columns = [c for c in per_column.columns if c.startswith("modified z>")]
        if z_columns and mz_columns:
            masked = per_column[
                (per_column[z_columns[0]] == 0) & (per_column[mz_columns[0]] >= 3)
            ]
            if not masked.empty:
                result.add_finding(
                    "serious",
                    f"in {len(masked)} column(s) the plain z-score finds no outliers "
                    f"but the robust score finds several -- the outliers are "
                    f"inflating the standard deviation and hiding themselves: "
                    f"{', '.join(str(c) for c in masked.index[:5])}",
                )

        extreme_total = int(per_column["extreme (robust)"].sum())
        if extreme_total == 0:
            result.add_finding("info", "no values fall beyond the 3x IQR fence in any column")

        if multivariate is not None and "mahalanobis outlier" in multivariate:
            n_joint = int(multivariate["mahalanobis outlier"].sum())
            if n_joint:
                result.add_finding(
                    "warning",
                    f"{n_joint:,} record(s) ({100.0 * n_joint / max(len(multivariate), 1):.1f}%) "
                    f"are multivariate outliers: unusual as combinations of values "
                    f"even where each individual value is unremarkable",
                )

    # -- Figures --------------------------------------------------------------

    def _add_figures(
        self,
        result: AnalysisResult,
        dataset: Dataset,
        names: list[str],
        values: np.ndarray,
        per_column: pd.DataFrame,
        multivariate: pd.DataFrame | None,
        ctx: RunContext,
    ) -> None:
        """Attach the outlier figures."""
        if not ctx.config.plotting.enabled:
            return
        cfg = ctx.config.plotting

        result.add_figure(
            "outlier_counts",
            outlier_plots.plot_outlier_counts(per_column, cfg),
            "Values beyond the 3x IQR fence, per column.",
        )

        ranked = per_column.sort_values("extreme (robust)", ascending=False)
        focus = [str(c) for c in ranked.index[:12] if ranked.loc[c, "extreme (robust)"] > 0]
        if focus:
            result.add_figure(
                "outlier_boxplots",
                outlier_plots.plot_outlier_boxplots(dataset, focus, cfg),
                "Robustly standardised distributions for the most affected columns. "
                "Values are centred on the median and scaled by the MAD, so the "
                "columns are comparable on one axis; dots are beyond the Tukey "
                "whiskers.",
            )

        if multivariate is not None and "mahalanobis" in multivariate:
            result.add_figure(
                "mahalanobis",
                outlier_plots.plot_mahalanobis(
                    multivariate["mahalanobis"].to_numpy(),
                    result.artifacts.get("mahalanobis_threshold", np.nan),
                    cfg,
                ),
                "Mahalanobis distance per record, with the chi-squared cutoff. "
                "Points above the line are unusual combinations of values.",
            )
