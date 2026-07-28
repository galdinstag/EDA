"""Maximum-likelihood distribution fitting and family selection.

This answers the user-facing question directly: *is this variable normal, gamma,
beta, or something else?* It fits every admissible family by maximum likelihood,
ranks them by AIC, and reports the winner with goodness-of-fit statistics alongside.

Three design decisions carry most of the weight.

**Candidate families are gated by the column's domain.** Fitting a beta to data
outside ``(0, 1)``, or a gamma to data containing negatives, does not fail cleanly --
SciPy may return parameters that technically maximise a likelihood over a shifted
support, producing a "best fit" that is nonsense. The admissible set is therefore
derived from the domain flags computed during schema inference.

**Non-finite log-likelihoods are failures, not scores.** A single observation outside
a fitted distribution's support sends the log-likelihood to ``-inf`` and the AIC to
``+inf``. A naive ``argmin`` over AIC would then rank that family last, which is
correct, but the reverse case -- a degenerate fit yielding ``-inf`` AIC -- would rank
it *first*. Any non-finite result is excluded from the ranking and reported as a
failure instead.

**KS p-values from fitted parameters are anticonservative.** The Kolmogorov-Smirnov
test assumes the parameters were known in advance. Estimating them from the same data
makes the fit look better than it is, so the p-value is systematically too large. The
column is named ``ks_p_naive`` throughout and the report carries the caveat; a
correctly-calibrated Monte-Carlo p-value is available behind a config flag.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

__all__ = ["ColumnFit", "FitResult", "candidate_families", "fit_column", "fit_distribution"]

logger = logging.getLogger(__name__)


CONTINUOUS_FAMILIES: dict[str, str] = {
    "norm": "Normal",
    "t": "Student's t",
    "laplace": "Laplace",
    "logistic": "Logistic",
    "skewnorm": "Skew-normal",
    "uniform": "Uniform",
}
"""Families admissible for data anywhere on the real line."""

POSITIVE_FAMILIES: dict[str, str] = {
    "lognorm": "Log-normal",
    "gamma": "Gamma",
    "weibull_min": "Weibull",
    "expon": "Exponential",
    "invgauss": "Inverse Gaussian",
    "pareto": "Pareto",
}
"""Families requiring strictly positive support.

Chi-squared is deliberately absent: with SciPy's ``loc``/``scale`` parameters it is
exactly a re-parameterised gamma with the same number of free parameters, so it fits
identically, ties on AIC, and wins or loses by floating-point noise. Reporting
"chi-squared" where "gamma" is meant would be actively misleading.
"""

UNIT_FAMILIES: dict[str, str] = {
    "beta": "Beta",
    "uniform": "Uniform",
}
"""Families on the unit interval."""

DISCRETE_FAMILIES: dict[str, str] = {
    "poisson": "Poisson",
    "nbinom": "Negative binomial",
    "geom": "Geometric",
    "binom": "Binomial",
}
"""Count families, fitted by method of moments rather than SciPy's continuous ``fit``."""

DISPLAY_NAMES: dict[str, str] = {
    **CONTINUOUS_FAMILIES,
    **POSITIVE_FAMILIES,
    **UNIT_FAMILIES,
    **DISCRETE_FAMILIES,
}


@dataclass(slots=True)
class FitResult:
    """One family fitted to one column.

    Attributes
    ----------
    family:
        SciPy distribution name.
    display_name:
        Human-readable family name for the report.
    params:
        Fitted parameters, in SciPy's order.
    loglik, aic, bic:
        Log-likelihood and the information criteria derived from it. NaN when the fit
        failed or produced a non-finite likelihood.
    ks_stat, ks_p_naive:
        Kolmogorov-Smirnov statistic and its *uncorrected* p-value. See the module
        docstring: this p-value is anticonservative and is named accordingly.
    ad_stat:
        Anderson-Darling statistic, which weights the tails more heavily than KS and
        is therefore the better discriminator between families that differ mainly in
        their tail behaviour.
    mc_p:
        Monte-Carlo goodness-of-fit p-value, correctly calibrated for estimated
        parameters. NaN unless ``bootstrap_gof`` was enabled.
    converged:
        Whether the fit produced usable, finite results.
    error:
        Failure reason, when it did not.
    """

    family: str
    display_name: str = ""
    params: tuple[float, ...] = ()
    loglik: float = np.nan
    aic: float = np.nan
    bic: float = np.nan
    ks_stat: float = np.nan
    ks_p_naive: float = np.nan
    ad_stat: float = np.nan
    mc_p: float = np.nan
    converged: bool = False
    error: str = ""

    def __post_init__(self) -> None:
        if not self.display_name:
            self.display_name = DISPLAY_NAMES.get(self.family, self.family)

    @property
    def n_params(self) -> int:
        """Number of free parameters, which drives the parsimony tie-break."""
        return len(self.params)


@dataclass(slots=True)
class ColumnFit:
    """Every family tried for one column, ranked.

    Attributes
    ----------
    column:
        Column name.
    n_used:
        Observations the fit actually saw, after dropping non-finite values and any
        subsampling.
    n_total:
        Non-null observations available.
    fits:
        Successful fits, best AIC first.
    failed:
        Fits that did not converge, retained so the report can say what was tried.
    domain:
        Which admissible set was used (``real``, ``positive``, ``unit``, ``count``).
    note:
        Any transformation or subsampling applied.
    """

    column: str
    n_used: int = 0
    n_total: int = 0
    fits: list[FitResult] = field(default_factory=list)
    failed: list[FitResult] = field(default_factory=list)
    domain: str = "real"
    note: str = ""
    tied_with: list[str] = field(default_factory=list)
    """Families statistically indistinguishable from the winner (within AIC_TIE)."""

    @property
    def best(self) -> FitResult | None:
        """The selected family, or ``None`` if nothing converged.

        This is the AIC-best fit *after the parsimony tie-break* -- see
        :func:`select_best`. It is not simply ``min(aic)``.
        """
        return self.fits[0] if self.fits else None

    @property
    def delta_aic(self) -> float:
        """AIC gap between the tied-best group and the nearest family outside it.

        The honest measure of how settled the selection is: how much better the
        indistinguishable front-runners are than everything else. A large value means
        the answer is solid; a small one means another family is nearly as good.

        Measured from the *minimum* AIC rather than from the selected family's own
        AIC, because :func:`select_best` may promote a slightly-worse-fitting but
        simpler family to the front -- which would otherwise yield a negative gap.
        """
        if not self.fits:
            return float("nan")
        tie_group = len(self.tied_with) + 1
        if len(self.fits) <= tie_group:
            return float("inf")
        best_aic = min(f.aic for f in self.fits[:tie_group])
        return float(self.fits[tie_group].aic - best_aic)

    @property
    def is_ambiguous(self) -> bool:
        """Whether more than one family fits essentially as well."""
        return bool(self.tied_with)


AIC_TIE = 2.0
"""AIC gap below which two families are treated as indistinguishable.

The conventional Burnham-Anderson threshold: a difference of less than about two
units carries no evidential weight. Within that band, :func:`select_best` prefers
the simpler model.
"""


def select_best(fits: list[FitResult]) -> tuple[list[FitResult], list[str]]:
    """Order fits by AIC, breaking near-ties in favour of the simpler family.

    Pure AIC ranking misbehaves badly on *nested* families, and the admissible sets
    here are full of them: the exponential is a gamma with shape fixed at 1, the
    Poisson is a negative binomial with infinite dispersion, the normal is a
    Student's t with infinite degrees of freedom. The richer family can always match
    the simpler one's likelihood, so it wins or loses by a fraction of an AIC unit
    depending on optimiser noise -- and reporting "your Poisson counts are negative
    binomial" because of a 0.8-unit gap is simply wrong.

    So: among the families within :data:`AIC_TIE` of the best AIC, prefer the one
    with the fewest parameters, and record the rest as ties.

    Returns
    -------
    ordered, tied:
        The fits with the selected family first and the remainder in AIC order, and
        the display names of the families that tied with the winner.
    """
    if not fits:
        return [], []

    ordered = sorted(fits, key=lambda f: f.aic)
    best_aic = ordered[0].aic
    contenders = [f for f in ordered if f.aic - best_aic <= AIC_TIE]
    if len(contenders) < 2:
        return ordered, []

    # Fewest parameters wins; AIC breaks a remaining tie.
    winner = min(contenders, key=lambda f: (f.n_params, f.aic))
    tied = [f.display_name for f in contenders if f is not winner]
    return [winner, *(f for f in ordered if f is not winner)], tied


def candidate_families(
    *,
    all_positive: bool,
    in_unit_interval: bool,
    is_integral: bool,
    all_non_negative: bool,
) -> tuple[dict[str, str], str]:
    """Return the admissible families for a column, given its domain.

    Gating on the domain is what keeps the results meaningful -- see the module
    docstring. The unit-interval check is tried first because ``(0, 1)`` data is also
    positive, and beta is the more informative answer there.

    Returns
    -------
    families, domain_label
    """
    if is_integral and all_non_negative:
        return DISCRETE_FAMILIES, "count"
    if in_unit_interval:
        return {**UNIT_FAMILIES, "norm": "Normal", "logitnorm": "Logit-normal"}, "unit"
    if all_positive:
        return {**POSITIVE_FAMILIES, **CONTINUOUS_FAMILIES}, "positive"
    return CONTINUOUS_FAMILIES, "real"


def _fit_discrete(family: str, values: np.ndarray) -> FitResult:
    """Fit a count family by method of moments.

    SciPy's discrete distributions have no ``.fit``, so the parameters come from
    matching moments -- which for Poisson is also the maximum-likelihood estimate,
    and for the negative binomial is a standard and well-behaved estimator.
    """
    result = FitResult(family=family)
    counts = values.astype(np.float64)
    n = len(counts)
    mean = float(counts.mean())
    variance = float(counts.var(ddof=1)) if n > 1 else 0.0

    try:
        if family == "poisson":
            if mean <= 0:
                raise ValueError("the mean must be positive")
            params: tuple[float, ...] = (mean,)
            loglik = float(stats.poisson.logpmf(counts, mean).sum())

        elif family == "nbinom":
            # Requires overdispersion: with variance <= mean the negative binomial
            # degenerates toward the Poisson and the moment estimate diverges.
            if variance <= mean or mean <= 0:
                raise ValueError("the data are not overdispersed, so nbinom does not apply")
            size = mean**2 / (variance - mean)
            prob = size / (size + mean)
            params = (size, prob)
            loglik = float(stats.nbinom.logpmf(counts, size, prob).sum())

        elif family == "geom":
            if mean < 1:
                raise ValueError("the geometric distribution is supported on 1, 2, ...")
            prob = 1.0 / mean
            params = (prob,)
            loglik = float(stats.geom.logpmf(counts, prob).sum())

        elif family == "binom":
            upper = int(counts.max())
            if upper <= 0 or variance >= mean:
                raise ValueError("the data are not underdispersed, so binom does not apply")
            prob = mean / upper
            params = (upper, prob)
            loglik = float(stats.binom.logpmf(counts, upper, prob).sum())

        else:  # pragma: no cover - guarded by the caller
            raise ValueError(f"unsupported discrete family {family!r}")

    except (ValueError, FloatingPointError, ZeroDivisionError) as error:
        result.error = str(error)
        return result

    if not np.isfinite(loglik):
        result.error = "the log-likelihood is not finite (some observations lie outside the support)"
        return result

    k = len(params)
    result.params = params
    result.loglik = loglik
    result.aic = 2 * k - 2 * loglik
    result.bic = k * np.log(n) - 2 * loglik
    result.converged = True

    # A discrete KS test needs the CDF evaluated at integers; SciPy handles this
    # correctly when handed a frozen distribution.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            frozen = getattr(stats, family)(*params)
            ks = stats.ks_1samp(counts, frozen.cdf)
            result.ks_stat, result.ks_p_naive = float(ks.statistic), float(ks.pvalue)
        except (ValueError, TypeError):
            pass
    return result


def fit_distribution(
    family: str,
    values: np.ndarray,
    *,
    bootstrap_gof: bool = False,
    bootstrap_samples: int = 199,
    random_state: int = 0,
) -> FitResult:
    """Fit one family to one column by maximum likelihood.

    Every SciPy failure mode is contained here: non-convergence, ``FitDataError`` when
    the data leave the support, overflow inside the optimiser, and the RuntimeWarning
    flood that a poorly-conditioned fit produces. All of them become
    ``converged=False`` with a readable reason, because a report that says "Pareto did
    not converge" is more useful than one that crashed.

    Parameters
    ----------
    family:
        SciPy distribution name, or ``"logitnorm"`` for a normal fitted to the logit
        of unit-interval data.
    values:
        Finite observations.
    bootstrap_gof:
        Compute a Monte-Carlo goodness-of-fit p-value that accounts for parameter
        estimation. Correct, but costs ``bootstrap_samples`` refits.
    bootstrap_samples:
        Monte-Carlo replicates.
    random_state:
        Seed.
    """
    if family in DISCRETE_FAMILIES:
        return _fit_discrete(family, values)
    if family == "logitnorm":
        return _fit_logitnorm(values)

    result = FitResult(family=family)
    distribution = getattr(stats, family, None)
    if distribution is None:
        result.error = f"unknown distribution {family!r}"
        return result

    n = len(values)
    try:
        # np.errstate + catch_warnings: SciPy's optimisers routinely emit overflow and
        # invalid-value warnings on their way to a perfectly good answer, and would
        # otherwise flood the log with thousands of lines across a wide matrix.
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            params = distribution.fit(values)
            loglik = float(np.sum(distribution.logpdf(values, *params)))
    except (ValueError, RuntimeError, TypeError, FloatingPointError) as error:
        result.error = f"{type(error).__name__}: {error}"
        return result

    if not np.isfinite(loglik):
        result.error = (
            "the log-likelihood is not finite; some observations fall outside the "
            "fitted support"
        )
        result.params = tuple(float(p) for p in params)
        return result

    k = len(params)
    result.params = tuple(float(p) for p in params)
    result.loglik = loglik
    result.aic = 2 * k - 2 * loglik
    result.bic = k * np.log(n) - 2 * loglik
    result.converged = True

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            ks = stats.ks_1samp(values, distribution.cdf, args=params)
            result.ks_stat = float(ks.statistic)
            result.ks_p_naive = float(ks.pvalue)
        except (ValueError, TypeError):
            pass

        result.ad_stat = _anderson_darling(values, distribution, params)

        if bootstrap_gof:
            result.mc_p = _monte_carlo_gof(
                values, family, bootstrap_samples=bootstrap_samples, random_state=random_state
            )

    return result


def _fit_logitnorm(values: np.ndarray) -> FitResult:
    """Fit a normal to the logit of unit-interval data.

    The logit-normal has no SciPy implementation, but it is exactly a normal on the
    logit scale, and it is often the right answer for proportions -- so it is worth
    the twenty lines. The Jacobian term is essential: without it the log-likelihood
    is on the transformed scale and cannot be compared by AIC against families fitted
    on the original scale.
    """
    result = FitResult(family="logitnorm", display_name="Logit-normal")
    interior = values[(values > 0) & (values < 1)]
    if len(interior) < 8:
        result.error = "too few observations strictly inside (0, 1)"
        return result
    if len(interior) < len(values):
        result.error = (
            f"{len(values) - len(interior)} observation(s) sit exactly at 0 or 1, "
            f"where the logit is undefined"
        )
        return result

    with np.errstate(all="ignore"):
        logits = np.log(interior / (1.0 - interior))
        mu, sigma = float(logits.mean()), float(logits.std(ddof=1))
        if not np.isfinite(sigma) or sigma <= 0:
            result.error = "zero variance on the logit scale"
            return result

        # log f_X(x) = log f_logit(logit x) + log|d logit/dx|, the Jacobian being
        # 1 / (x(1-x)).
        loglik = float(
            np.sum(stats.norm.logpdf(logits, mu, sigma) - np.log(interior * (1.0 - interior)))
        )

    if not np.isfinite(loglik):
        result.error = "the log-likelihood is not finite"
        return result

    n = len(interior)
    result.params = (mu, sigma)
    result.loglik = loglik
    result.aic = 4 - 2 * loglik
    result.bic = 2 * np.log(n) - 2 * loglik
    result.converged = True

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ks = stats.ks_1samp(logits, stats.norm.cdf, args=(mu, sigma))
            result.ks_stat, result.ks_p_naive = float(ks.statistic), float(ks.pvalue)
        except ValueError:
            pass
    return result


def _anderson_darling(values: np.ndarray, distribution, params: tuple) -> float:
    """Return the Anderson-Darling statistic for a fitted distribution.

    Computed from the probability integral transform rather than via
    ``stats.anderson``, which only supports a handful of hard-coded families.
    Weights the tails more heavily than KS, which is what makes it the better
    discriminator between families that agree in the body and differ in the tails.
    """
    n = len(values)
    if n < 8:
        return float("nan")
    try:
        u = np.sort(distribution.cdf(values, *params))
    except (ValueError, TypeError):
        return float("nan")

    # Clip away from 0 and 1: log(0) is -inf and would swallow the whole statistic.
    u = np.clip(u, 1e-12, 1 - 1e-12)
    i = np.arange(1, n + 1)
    statistic = -n - np.mean((2 * i - 1) * (np.log(u) + np.log1p(-u[::-1])))
    return float(statistic) if np.isfinite(statistic) else float("nan")


def _monte_carlo_gof(
    values: np.ndarray,
    family: str,
    *,
    bootstrap_samples: int,
    random_state: int,
) -> float:
    """Return a parametric-bootstrap goodness-of-fit p-value.

    Refits the family to data simulated *from the fitted family*, building the null
    distribution of the KS statistic under estimated parameters. This is the
    correctly-calibrated alternative to ``ks_p_naive``; it costs one refit per
    replicate, which is why it is opt-in.
    """
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            outcome = stats.goodness_of_fit(
                getattr(stats, family),
                values,
                statistic="ks",
                n_mc_samples=bootstrap_samples,
                random_state=random_state,
            )
        return float(outcome.pvalue)
    except (ValueError, TypeError, AttributeError, RuntimeError) as error:
        logger.debug("Monte-Carlo goodness-of-fit unavailable for %s: %s", family, error)
        return float("nan")


def fit_column(
    name: str,
    values: np.ndarray,
    *,
    all_positive: bool,
    in_unit_interval: bool,
    is_integral: bool,
    all_non_negative: bool,
    max_rows: int = 50_000,
    min_observations: int = 20,
    bootstrap_gof: bool = False,
    bootstrap_samples: int = 199,
    random_state: int = 0,
) -> ColumnFit:
    """Fit every admissible family to one column and rank them by AIC.

    Parameters
    ----------
    name:
        Column name, for reporting.
    values:
        The column's values; non-finite entries are dropped.
    all_positive, in_unit_interval, is_integral, all_non_negative:
        Domain flags from :class:`~edapipe.core.schema.ColumnProfile`, which select
        the admissible family set.
    max_rows:
        Subsample above this many observations. MLE is superlinear in some families
        and the parameter estimates are already stable well below this.
    min_observations:
        Below this, no fit is attempted.
    bootstrap_gof, bootstrap_samples, random_state:
        Passed through to :func:`fit_distribution`.

    Returns
    -------
    ColumnFit
        With ``fits`` sorted best-AIC-first and ``failed`` retained for reporting.
    """
    present = values[np.isfinite(values)].astype(np.float64)
    outcome = ColumnFit(column=name, n_total=len(present))

    if len(present) < min_observations:
        outcome.note = f"only {len(present)} usable observations, below the minimum of {min_observations}"
        return outcome

    if len(present) > max_rows:
        rng = np.random.default_rng(random_state)
        present = rng.choice(present, size=max_rows, replace=False)
        outcome.note = f"fitted to a random subsample of {max_rows:,} of {outcome.n_total:,} observations"

    outcome.n_used = len(present)
    families, domain = candidate_families(
        all_positive=all_positive,
        in_unit_interval=in_unit_interval,
        is_integral=is_integral,
        all_non_negative=all_non_negative,
    )
    outcome.domain = domain

    for family in families:
        fit = fit_distribution(
            family,
            present,
            bootstrap_gof=bootstrap_gof,
            bootstrap_samples=bootstrap_samples,
            random_state=random_state,
        )
        # Only finite-AIC fits are eligible to win; see the module docstring on why a
        # non-finite criterion must never enter the ranking.
        if fit.converged and np.isfinite(fit.aic):
            outcome.fits.append(fit)
        else:
            outcome.failed.append(fit)

    outcome.fits, outcome.tied_with = select_best(outcome.fits)
    return outcome
