"""Statistical routines must recover known answers and match reference implementations."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from edapipe.stats.association import correlation_ratio, cramers_v
from edapipe.stats.clustering import cluster_features, correlation_distance
from edapipe.stats.corr_blocked import compute_correlation
from edapipe.stats.fitting import AIC_TIE, fit_column
from edapipe.stats.moments import describe_matrix, nan_moments
from edapipe.stats.multiple_testing import benjamini_hochberg
from edapipe.stats.normality import normality_tests, qq_r_squared
from edapipe.stats.outlier_rules import (
    iqr_outliers,
    modified_zscore_outliers,
    zscore_outliers,
)

REAL = dict(all_positive=False, in_unit_interval=False, is_integral=False, all_non_negative=False)
POSITIVE = dict(all_positive=True, in_unit_interval=False, is_integral=False, all_non_negative=True)
UNIT = dict(all_positive=True, in_unit_interval=True, is_integral=False, all_non_negative=True)
COUNT = dict(all_positive=False, in_unit_interval=False, is_integral=True, all_non_negative=True)


# --- Moments -----------------------------------------------------------------


def test_moments_match_scipy():
    """The hand-rolled vectorised moments must equal scipy's per-column ones."""
    rng = np.random.default_rng(0)
    values = rng.gamma(2.0, 3.0, size=(500, 4))
    moments = nan_moments(values)
    for j in range(values.shape[1]):
        assert moments["mean"][j] == pytest.approx(values[:, j].mean())
        assert moments["std"][j] == pytest.approx(values[:, j].std(ddof=1))
        assert moments["skew"][j] == pytest.approx(stats.skew(values[:, j], bias=False), rel=1e-6)
        assert moments["kurtosis"][j] == pytest.approx(
            stats.kurtosis(values[:, j], bias=False), rel=1e-6
        )


def test_moments_ignore_nan():
    """Missing values are excluded rather than propagating."""
    values = np.array([[1.0], [2.0], [np.nan], [3.0]])
    moments = nan_moments(values)
    assert moments["n"][0] == 3
    assert moments["mean"][0] == pytest.approx(2.0)


def test_describe_reports_zero_variance_shape_as_nan():
    """A constant column has no defined skew or kurtosis; NaN is the honest answer."""
    table = describe_matrix(["c"], np.full((50, 1), 4.0))
    assert np.isnan(table.loc["c", "skew"])
    assert table.loc["c", "std"] == pytest.approx(0.0)


# --- Normality ---------------------------------------------------------------


def test_qq_r_squared_separates_normal_from_skewed():
    """The QQ statistic must stay informative where p-values saturate."""
    rng = np.random.default_rng(0)
    assert qq_r_squared(rng.normal(size=3000)) > 0.99
    assert qq_r_squared(rng.exponential(size=3000)) < 0.95


def test_practical_normality_is_effect_size_based():
    """A large normal sample is still 'practically normal' despite a rejecting test."""
    rng = np.random.default_rng(0)
    outcome = normality_tests(rng.normal(size=20_000))
    assert outcome["practically_normal"] is True
    assert abs(outcome["skew"]) < 0.1


def test_shapiro_is_subsampled_above_the_cap():
    """Shapiro is only computed on a bounded sample, and says so."""
    rng = np.random.default_rng(0)
    outcome = normality_tests(rng.normal(size=8000), shapiro_max_n=5000)
    assert outcome.get("shapiro_n") == 5000


# --- Distribution fitting ----------------------------------------------------


@pytest.mark.parametrize(
    ("label", "sample", "flags", "expected"),
    [
        ("normal", lambda r: r.normal(5, 2, 4000), REAL, {"norm"}),
        ("lognormal", lambda r: r.lognormal(1, 0.6, 4000), POSITIVE, {"lognorm"}),
        ("gamma", lambda r: r.gamma(2.5, 3, 4000), POSITIVE, {"gamma"}),
        ("beta", lambda r: r.beta(2, 5, 4000), UNIT, {"beta"}),
        ("uniform", lambda r: r.uniform(-2, 5, 4000), REAL, {"uniform"}),
        ("laplace", lambda r: r.laplace(0, 2, 4000), REAL, {"laplace"}),
        ("poisson", lambda r: r.poisson(4, 4000).astype(float), COUNT, {"poisson"}),
        ("nbinom", lambda r: r.negative_binomial(5, 0.3, 4000).astype(float), COUNT, {"nbinom"}),
        # The exponential is a gamma with shape fixed at 1 and a Weibull with shape 1.
        # At finite n those nested generalisations legitimately win sometimes, so the
        # assertion admits them rather than encoding a coin flip as a requirement.
        ("exponential", lambda r: r.exponential(3, 4000), POSITIVE, {"expon", "gamma", "weibull_min"}),
    ],
)
def test_fitting_recovers_the_generating_family(label, sample, flags, expected):
    """AIC ranking with the parsimony tie-break must identify the true family."""
    rng = np.random.default_rng(7)
    fit = fit_column(label, sample(rng), **flags)
    assert fit.best is not None, f"nothing converged for {label}"
    assert fit.best.family in expected, f"{label}: got {fit.best.family}, expected one of {expected}"


def test_parsimony_breaks_nested_ties():
    """Within the AIC tie band the simpler family wins, not the richer one."""
    rng = np.random.default_rng(3)
    fit = fit_column("p", rng.poisson(4, 5000).astype(float), **COUNT)
    assert fit.best.family == "poisson"
    # nbinom fits identically here, so it should be recorded as a tie, not discarded.
    assert "Negative binomial" in fit.tied_with or fit.delta_aic > AIC_TIE


def test_delta_aic_is_never_negative(mixed):
    """The tie-break may promote a higher-AIC fit, so the gap needs the right origin."""
    frame, _ = mixed
    for column, flags in [("height_cm", REAL), ("income", POSITIVE), ("visits", COUNT)]:
        fit = fit_column(column, frame[column].to_numpy(dtype=float), **flags)
        assert fit.delta_aic >= 0, f"{column} produced a negative delta AIC"


def test_inadmissible_families_are_never_selected():
    """A beta cannot be fitted to data outside (0, 1), so it must not be a candidate."""
    rng = np.random.default_rng(0)
    fit = fit_column("x", rng.normal(0, 1, 500), **REAL)
    families = {f.family for f in fit.fits}
    assert "beta" not in families
    assert "lognorm" not in families, "positive-support families need positive data"


def test_failed_fits_are_reported_not_ranked():
    """A non-finite likelihood is a failure, never a winning score."""
    rng = np.random.default_rng(0)
    fit = fit_column("c", rng.poisson(2, 300).astype(float), **COUNT)
    assert all(np.isfinite(f.aic) for f in fit.fits)
    assert all(not f.converged or not np.isfinite(f.aic) for f in fit.failed)


# --- Outliers ----------------------------------------------------------------


def test_planted_outliers_are_all_found(mixed):
    """Every planted eight-sigma point must be flagged, and clean columns must not be."""
    frame, truth = mixed
    values = frame["contaminated"].to_numpy(dtype=float)
    mask = modified_zscore_outliers(values).mask
    found = set(np.flatnonzero(mask))
    assert set(truth.outlier_rows["contaminated"]) <= found

    clean = iqr_outliers(frame["height_cm"].to_numpy(dtype=float), multiplier=3.0)
    assert clean.n_flagged == 0, "a clean normal column should have no extreme outliers"


def test_zscore_is_masked_by_its_own_outliers():
    """The motivating case for reporting both rules: z misses what modified z catches.

    A cluster of outliers large enough to inflate the standard deviation hides itself
    from the z-score -- here z reaches only ~2.7 against a threshold of 4 -- while the
    median/MAD-based rule, which the outliers cannot shift, still finds them.
    """
    values = np.concatenate([np.zeros(60), np.full(8, 100.0)])
    assert zscore_outliers(values, 4.0).n_flagged == 0, "the plain z-score is masked"
    assert modified_zscore_outliers(values, 3.5).n_flagged == 8, "the robust rule is not"


def test_zero_mad_falls_back_rather_than_flagging_everything():
    """With >50% identical values the MAD is 0; dividing by it would flag every row."""
    values = np.concatenate([np.zeros(80), np.array([1.0, 2.0, 3.0, 40.0])])
    outcome = modified_zscore_outliers(values)
    assert outcome.note, "the fallback must be disclosed"
    assert outcome.n_flagged < len(values), "not every value can be an outlier"


def test_all_identical_column_is_skipped_cleanly():
    """No dispersion at all means no outliers, and an explanation."""
    outcome = modified_zscore_outliers(np.full(50, 2.0))
    assert outcome.n_flagged == 0
    assert "identical" in outcome.note


# --- Multiple testing --------------------------------------------------------


def test_benjamini_hochberg_matches_statsmodels():
    """Cross-checked against a reference implementation."""
    pytest.importorskip("statsmodels")
    from statsmodels.stats.multitest import multipletests

    rng = np.random.default_rng(0)
    p_values = np.concatenate([rng.uniform(0, 0.01, 20), rng.uniform(0, 1, 80)])
    expected = multipletests(p_values, method="fdr_bh")[1]
    assert benjamini_hochberg(p_values) == pytest.approx(expected)


def test_benjamini_hochberg_propagates_nan():
    """A test that could not be run must not inflate the correction for the others."""
    q = benjamini_hochberg(np.array([0.01, np.nan, 0.02]))
    assert np.isnan(q[1])
    assert np.isfinite(q[0]) and np.isfinite(q[2])


# --- Correlation -------------------------------------------------------------


@pytest.fixture(scope="module")
def correlated_block():
    """A matrix with real correlation structure plus independent noise columns."""
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(300, 5))
    values = np.hstack([latent @ rng.normal(size=(5, 350)), rng.normal(size=(300, 50))])
    return [f"f{i}" for i in range(400)], values.astype(np.float32)


def test_dense_matches_numpy(correlated_block):
    """The dense path must equal np.corrcoef to float32 precision."""
    names, values = correlated_block
    outcome = compute_correlation(names, values, max_features_dense=10**9, threshold=0.5)
    assert np.nanmax(np.abs(outcome.matrix - np.corrcoef(values, rowvar=False))) < 1e-5


def test_spearman_matches_scipy(correlated_block):
    """The blocked rank transform must equal scipy's spearmanr."""
    names, values = correlated_block
    outcome = compute_correlation(
        names[:60], values[:, :60], method="spearman", max_features_dense=10**9, threshold=1.1
    )
    reference, _ = stats.spearmanr(values[:, :60])
    assert np.nanmax(np.abs(outcome.matrix - reference)) < 1e-5


def test_blocked_and_dense_paths_agree_exactly(correlated_block):
    """The scale defence must not change the answer -- only the memory used."""
    names, values = correlated_block
    dense = compute_correlation(names, values, max_features_dense=10**9, threshold=0.5, top_k=15)
    blocked = compute_correlation(
        names, values, max_features_dense=10, threshold=0.5, top_k=15, block_memory_mb=1
    )
    assert blocked.path == "blocked" and dense.path == "dense"

    dense_pairs = {(int(p["i"]), int(p["j"])): float(p["r"]) for p in dense.pairs}
    blocked_pairs = {(int(p["i"]), int(p["j"])): float(p["r"]) for p in blocked.pairs}
    assert dense_pairs.keys() == blocked_pairs.keys()
    assert max(abs(dense_pairs[k] - blocked_pairs[k]) for k in dense_pairs) == 0.0


def test_blocked_neighbours_match_the_dense_top_k(correlated_block):
    """The neighbour list standing in for the unmaterialised matrix must be right."""
    names, values = correlated_block
    dense = compute_correlation(names, values, max_features_dense=10**9, threshold=0.5)
    blocked = compute_correlation(
        names, values, max_features_dense=10, threshold=0.5, top_k=15, block_memory_mb=1
    )
    matrix = dense.matrix.copy()
    np.fill_diagonal(matrix, 0.0)
    for feature in (0, 7, 123, 399):
        expected = set(map(int, np.argsort(-np.abs(matrix[:, feature]))[:15]))
        assert set(map(int, blocked.neighbour_index[feature])) == expected


def test_constant_columns_do_not_produce_nan():
    """A zero-variance column must correlate as 0, not poison the matrix with NaN."""
    rng = np.random.default_rng(0)
    values = np.column_stack([rng.normal(size=200), np.full(200, 3.0)]).astype(np.float32)
    outcome = compute_correlation(["a", "b"], values, max_features_dense=10**9, threshold=0.0)
    assert np.isfinite(outcome.matrix).all()


def test_memory_guard_falls_back_instead_of_dying():
    """An unaffordable dense matrix degrades to the blocked path, with a disclosure."""
    rng = np.random.default_rng(0)
    values = rng.normal(size=(50, 600)).astype(np.float32)
    outcome = compute_correlation(
        [f"g{i}" for i in range(600)],
        values,
        max_features_dense=10**9,
        threshold=0.9,
        memory_budget=1024,  # a byte budget nothing could satisfy
    )
    assert outcome.path == "blocked"
    assert any("budget" in note for note in outcome.notes)


# --- Clustering --------------------------------------------------------------


def test_correlated_features_cluster_together(mixed):
    """The planted r=0.9 and r=-0.85 sensors must land in one group."""
    frame, _ = mixed
    columns = ["sensor_a", "sensor_b", "sensor_c", "height_cm", "income", "conversion_rate"]
    values = frame[columns].to_numpy(dtype=np.float32)
    outcome = compute_correlation(columns, values, max_features_dense=10**9, threshold=0.0)
    clusters = cluster_features(columns, outcome.matrix, metric="one_minus_abs")

    labels = dict(zip(clusters.names, clusters.labels, strict=True))
    assert labels["sensor_a"] == labels["sensor_b"] == labels["sensor_c"]
    assert labels["height_cm"] != labels["sensor_a"]


def test_signed_distance_separates_anticorrelated_features(mixed):
    """The mRNA default must keep a gene and its repressor apart."""
    frame, _ = mixed
    columns = ["sensor_a", "sensor_b", "sensor_c"]
    values = frame[columns].to_numpy(dtype=np.float32)
    matrix = compute_correlation(columns, values, max_features_dense=10**9, threshold=0.0).matrix

    signed = cluster_features(columns, matrix, metric="one_minus_r", auto_threshold=False, threshold=0.3)
    labels = dict(zip(signed.names, signed.labels, strict=True))
    assert labels["sensor_a"] == labels["sensor_b"], "positively correlated: same module"
    assert labels["sensor_c"] != labels["sensor_a"], "anticorrelated: a different module"


def test_distance_conversion_is_valid_for_scipy():
    """squareform rejects asymmetry and a non-zero diagonal, so both are enforced."""
    matrix = np.array([[1.0, 0.5, np.nan], [0.5 + 1e-9, 1.0, -0.3], [np.nan, -0.3, 1.0]])
    distance = correlation_distance(matrix, "one_minus_abs")
    assert np.allclose(distance, distance.T)
    assert np.allclose(np.diag(distance), 0.0)
    assert np.isfinite(distance).all()


# --- Mixed-type association --------------------------------------------------


def test_cramers_v_is_zero_for_independent_and_one_for_determined():
    """Bias correction must keep an independent pair near zero."""
    import pandas as pd

    rng = np.random.default_rng(0)
    a = pd.Series(rng.choice(list("abcde"), 2000))
    independent = pd.Series(rng.choice(list("xyz"), 2000))
    assert cramers_v(a, independent) < 0.1
    assert cramers_v(a, a.map(str.upper)) > 0.95


def test_correlation_ratio_detects_group_separation():
    """Eta is near 1 when groups are cleanly separated and near 0 when they are not."""
    import pandas as pd

    rng = np.random.default_rng(0)
    groups = pd.Series(["a"] * 200 + ["b"] * 200)
    separated = pd.Series(np.concatenate([rng.normal(0, 0.1, 200), rng.normal(10, 0.1, 200)]))
    assert correlation_ratio(groups, separated) > 0.95
    assert correlation_ratio(groups, pd.Series(rng.normal(size=400))) < 0.2
