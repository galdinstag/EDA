"""Distributional shape of every variable.

Answers "what does this variable's distribution actually look like?" in two tiers,
because the two halves of that question have wildly different costs.

**Tier 1 -- shape diagnostics, every column, always.** Moments, quantiles, the normal
QQ R-squared, and formal normality tests. Vectorised, so it costs the same on twenty
columns as the descriptive summary already did, and runs on thirty thousand without
complaint.

**Tier 2 -- family identification, a capped subset.** Fits every admissible
distribution family by maximum likelihood and ranks them by AIC. This is the part
that answers "is it normal? gamma? beta?" concretely, and it costs roughly a tenth of
a second per column, so it runs on the highest-variance
:attr:`~edapipe.config.DistributionConfig.fit_max_columns` columns and says so.

The tiering is a deliberate judgement, not a shortcut: identifying a distribution
family separately for each of 24,000 genes is not a scientifically useful output, and
the mean-variance trend in the mRNA section answers the question that actually
matters at that scale.
"""

from __future__ import annotations

import functools
import logging

import numpy as np
import pandas as pd

from edapipe.core.analyzer import BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.result import AnalysisResult
from edapipe.plotting import dist_plots
from edapipe.stats.fitting import AIC_TIE, ColumnFit, fit_column
from edapipe.stats.moments import describe_matrix
from edapipe.stats.normality import normality_tests
from edapipe.utils.parallel import map_parallel

__all__ = ["DistributionAnalyzer"]

logger = logging.getLogger(__name__)


class DistributionAnalyzer(BaseAnalyzer):
    """Empirical distribution shape and best-fitting family per variable."""

    name = "distributions"
    title = "Distributions"
    description = (
        "The empirical shape of each numeric variable, and the distribution family "
        "that best describes it. Normality is judged primarily on effect sizes "
        "(skewness, excess kurtosis, and the straightness of the normal QQ plot) "
        "rather than on test p-values: at large sample sizes every normality test "
        "rejects on departures far too small to affect any downstream method."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        cfg = ctx.config.distributions

        names, values = dataset.numeric_matrix()
        if not names:
            result.add_finding("info", "no numeric columns, so no distributions were analysed")
            return result

        shape_table = self._tier1_shape(names, values, cfg, ctx)
        fits = self._tier2_families(dataset, names, cfg, ctx, result) if cfg.fit_families else {}

        if fits:
            shape_table = shape_table.join(self._family_columns(fits), how="left")

        n_normal = int(shape_table["practically normal"].sum())
        result.summary = {
            "Numeric variables": f"{len(names):,}",
            "Practically normal": f"{n_normal:,} ({100.0 * n_normal / len(names):.0f}%)",
            "Families fitted": f"{len(fits):,}" if fits else "0",
            "Median |skew|": f"{shape_table['skew'].abs().median():.2f}",
        }

        result.add_table(
            "distribution_shape",
            shape_table.sort_values("skew", key=lambda s: s.abs(), ascending=False),
            "Distributional shape per variable, most skewed first. "
            "'Practically normal' combines |skew| < "
            f"{cfg.normal_skew_threshold}, |excess kurtosis| < "
            f"{cfg.normal_kurtosis_threshold}, and QQ R² > {cfg.normal_qq_r2_threshold}; "
            "it is a judgement about whether normal-theory methods are safe here, not "
            "a claim that the data are normal.",
            max_rows=60,
            highlight="skew",
        )

        if fits:
            self._add_fit_tables(result, fits, cfg)

        result.artifacts["fits"] = fits
        result.artifacts["shape"] = shape_table

        self._emit_findings(result, shape_table, fits, cfg)
        self._add_figures(result, dataset, names, values, shape_table, fits, ctx)
        return result

    # -- Tier 1 ---------------------------------------------------------------

    def _tier1_shape(
        self, names: list[str], values: np.ndarray, cfg, ctx: RunContext
    ) -> pd.DataFrame:
        """Compute shape diagnostics for every numeric column."""
        described = describe_matrix(names, values)

        rows = []
        for i, name in enumerate(names):
            outcome = normality_tests(
                values[:, i].astype(np.float64),
                shapiro_max_n=cfg.shapiro_max_n,
                skew_threshold=cfg.normal_skew_threshold,
                kurtosis_threshold=cfg.normal_kurtosis_threshold,
                qq_r2_threshold=cfg.normal_qq_r2_threshold,
                random_state=ctx.random_state,
            )
            rows.append({"column": name, **outcome})

        normality = pd.DataFrame(rows).set_index("column")
        table = pd.DataFrame(
            {
                "n": described["n"],
                "mean": described["mean"],
                "std": described["std"],
                "median": described.get("median"),
                "skew": normality["skew"],
                "excess kurtosis": normality["excess_kurtosis"],
                "QQ R²": normality["qq_r2"],
                "practically normal": normality["practically_normal"].astype(bool),
            }
        )
        for source, label in [("shapiro_p", "Shapiro p"), ("dagostino_p", "D'Agostino p")]:
            if source in normality:
                table[label] = normality[source]
        return table

    # -- Tier 2 ---------------------------------------------------------------

    def _tier2_families(
        self, dataset: Dataset, names: list[str], cfg, ctx: RunContext, result: AnalysisResult
    ) -> dict[str, ColumnFit]:
        """Fit distribution families to a capped, variance-ranked subset of columns."""
        assert dataset.schema is not None

        selected = names
        if 0 < cfg.fit_max_columns < len(names):
            selected = dataset.top_variance_columns(cfg.fit_max_columns, names)
            result.note(
                f"distribution families were fitted to the {len(selected):,} "
                f"highest-variance columns of {len(names):,}. Per-column family "
                f"identification is expensive and rarely informative at this width; "
                f"raise distributions.fit_max_columns to widen it."
            )

        _, block = dataset.numeric_matrix(selected)
        profiles = [dataset.schema[name] for name in selected]

        # functools.partial rather than a closure: the worker function must pickle
        # for joblib's process backend.
        worker = functools.partial(
            _fit_one,
            max_rows=cfg.fit_max_rows,
            min_observations=cfg.min_observations,
            bootstrap_gof=cfg.bootstrap_gof,
            bootstrap_samples=cfg.bootstrap_samples,
            random_state=ctx.random_state,
        )
        payload = [
            (
                profile.name,
                block[:, i],
                profile.all_positive,
                profile.in_unit_interval,
                profile.is_integral,
                profile.all_non_negative,
            )
            for i, profile in enumerate(profiles)
        ]

        ctx.progress(f"fitting distribution families to {len(payload):,} column(s)")
        results = map_parallel(worker, payload, n_jobs=ctx.config.runtime.n_jobs, threshold=16)
        return {fit.column: fit for fit in results if fit is not None}

    @staticmethod
    def _family_columns(fits: dict[str, ColumnFit]) -> pd.DataFrame:
        """Summarise each column's winning family as table columns."""
        rows = []
        for name, fit in fits.items():
            best = fit.best
            rows.append(
                {
                    "column": name,
                    "best family": best.display_name if best else "none converged",
                    "ΔAIC": fit.delta_aic if best else np.nan,
                    "ambiguous": fit.is_ambiguous,
                }
            )
        return pd.DataFrame(rows).set_index("column")

    def _add_fit_tables(self, result: AnalysisResult, fits: dict[str, ColumnFit], cfg) -> None:
        """Add the detailed per-column fit table and the family census."""
        rows = []
        for name, fit in fits.items():
            best = fit.best
            if best is None:
                continue
            rows.append(
                {
                    "column": name,
                    "domain": fit.domain,
                    "best family": best.display_name,
                    "parameters": ", ".join(f"{p:.4g}" for p in best.params),
                    "AIC": best.aic,
                    "ΔAIC to next": fit.delta_aic,
                    "KS stat": best.ks_stat,
                    "ks_p_naive": best.ks_p_naive,
                    "AD stat": best.ad_stat,
                    "also fits": ", ".join(fit.tied_with),
                    "n used": fit.n_used,
                }
            )
        if not rows:
            result.add_finding("warning", "no distribution family converged for any column")
            return

        table = pd.DataFrame(rows).set_index("column")
        result.add_table(
            "distribution_fits",
            table.sort_values("ΔAIC to next", ascending=False),
            "Best-fitting family per variable, by AIC. 'ΔAIC to next' is the gap to "
            f"the next distinguishable family: below {AIC_TIE:g} the data do not "
            "separate them, and the 'also fits' column names the alternatives. "
            "Where a simpler family sits within that gap it is preferred, since the "
            "exponential is a gamma with shape 1 and the Poisson a negative binomial "
            "without overdispersion.",
            max_rows=50,
        )

        census = (
            table["best family"].value_counts().rename_axis("family").to_frame("n_columns")
        )
        census["share"] = (100.0 * census["n_columns"] / census["n_columns"].sum()).round(1)
        result.add_table(
            "family_census",
            census,
            "How many variables each distribution family best describes.",
            max_rows=20,
        )

        if not cfg.bootstrap_gof:
            result.note(
                "'ks_p_naive' is named that because it is not a valid p-value here: "
                "the Kolmogorov-Smirnov test assumes the distribution parameters were "
                "known in advance, and estimating them from the same data makes the "
                "fit look better than it is. Treat it as a relative diagnostic only, "
                "or enable distributions.bootstrap_gof for correctly calibrated "
                "Monte-Carlo p-values."
            )

        failed = {name: fit for name, fit in fits.items() if fit.best is None}
        if failed:
            result.note(
                f"no family converged for {len(failed)} column(s): "
                f"{', '.join(list(failed)[:5])}"
            )

    # -- Interpretation -------------------------------------------------------

    def _emit_findings(
        self, result: AnalysisResult, shape: pd.DataFrame, fits: dict[str, ColumnFit], cfg
    ) -> None:
        """Report distributional facts that change how the data should be handled."""
        heavily_skewed = shape[shape["skew"].abs() > 2.0]
        if not heavily_skewed.empty:
            worst = ", ".join(
                f"{name} ({row['skew']:.1f})" for name, row in heavily_skewed.head(5).iterrows()
            )
            result.add_finding(
                "warning",
                f"{len(heavily_skewed)} variable(s) are strongly skewed (|skew| > 2) "
                f"and would benefit from a log or Box-Cox transform before any "
                f"normal-theory method: {worst}",
            )

        heavy_tailed = shape[shape["excess kurtosis"] > 5.0]
        if not heavy_tailed.empty:
            result.add_finding(
                "warning",
                f"{len(heavy_tailed)} variable(s) are heavy-tailed (excess kurtosis > 5); "
                f"means and standard deviations will be unstable for these, and "
                f"medians and IQRs are the safer summaries: "
                f"{', '.join(str(c) for c in heavy_tailed.index[:5])}",
            )

        n_normal = int(shape["practically normal"].sum())
        if n_normal == 0 and len(shape) > 0:
            result.add_finding(
                "info",
                "no variable is close enough to normal for normal-theory methods to "
                "be used without transformation or a distribution-free alternative",
            )
        elif n_normal == len(shape):
            result.add_finding("info", "every numeric variable is practically normal")

        if fits:
            ambiguous = [name for name, fit in fits.items() if fit.is_ambiguous]
            if ambiguous:
                result.add_finding(
                    "info",
                    f"for {len(ambiguous)} variable(s) several families fit equally "
                    f"well (ΔAIC < {AIC_TIE:g}); the simpler family was reported, and "
                    f"the alternatives are listed in the fit table",
                )

    # -- Figures --------------------------------------------------------------

    def _add_figures(
        self,
        result: AnalysisResult,
        dataset: Dataset,
        names: list[str],
        values: np.ndarray,
        shape: pd.DataFrame,
        fits: dict[str, ColumnFit],
        ctx: RunContext,
    ) -> None:
        """Attach the distribution figures."""
        if not ctx.config.plotting.enabled:
            return
        cfg = ctx.config.plotting
        dist_cfg = ctx.config.distributions

        # Show the most skewed columns: a grid of near-normal bell curves teaches the
        # reader nothing, while the skewed ones are where the decisions are.
        focus = list(
            shape.reindex(shape["skew"].abs().sort_values(ascending=False).index)
            .head(dist_cfg.max_plot_columns)
            .index
        )
        focus = [str(c) for c in focus if str(c) in set(names)]
        if not focus:
            return

        result.add_figure(
            "histograms",
            dist_plots.plot_histogram_grid(dataset, focus, fits, cfg),
            "Empirical distributions with the best-fitting family overlaid, most "
            "skewed first. A visible gap between the bars and the curve means the "
            "family is the best of those tried, not that it is a good description.",
        )
        result.add_figure(
            "qq_grid",
            dist_plots.plot_qq_grid(dataset, focus[:12], cfg),
            "Normal quantile-quantile plots. Points on the line mean normal; a curve "
            "means skew; an S-shape means heavy or light tails.",
        )
        result.add_figure(
            "skew_kurtosis",
            dist_plots.plot_skew_kurtosis(shape, cfg),
            "Skewness against excess kurtosis for every variable. The shaded region "
            "is where normal-theory methods are safe; distance from the origin "
            "measures departure from normality.",
        )
        if fits:
            result.add_figure(
                "family_census",
                dist_plots.plot_family_census(fits, cfg),
                "How many variables each distribution family best describes.",
            )


def _fit_one(
    payload: tuple[str, np.ndarray, bool, bool, bool, bool],
    *,
    max_rows: int,
    min_observations: int,
    bootstrap_gof: bool,
    bootstrap_samples: int,
    random_state: int,
) -> ColumnFit | None:
    """Fit one column. Module-level so joblib can pickle it for the process pool."""
    name, values, all_positive, in_unit_interval, is_integral, all_non_negative = payload
    try:
        return fit_column(
            name,
            values,
            all_positive=all_positive,
            in_unit_interval=in_unit_interval,
            is_integral=is_integral,
            all_non_negative=all_non_negative,
            max_rows=max_rows,
            min_observations=min_observations,
            bootstrap_gof=bootstrap_gof,
            bootstrap_samples=bootstrap_samples,
            random_state=random_state,
        )
    except Exception:
        logger.exception("distribution fitting failed for column %r", name)
        return None
