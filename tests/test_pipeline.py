"""End-to-end behaviour of the generic pipeline and its report."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edapipe import EDAReport
from edapipe.analysis.overview import OverviewAnalyzer
from edapipe.core.analyzer import BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.errors import SchemaError
from edapipe.core.pipeline import Pipeline
from edapipe.core.result import AnalysisResult


@pytest.fixture(scope="module")
def report(request):
    """A full pipeline run over the synthetic frame, shared across tests."""
    from edapipe.config import EDAConfig
    from edapipe.fixtures.synth import mixed_frame

    config = EDAConfig(
        plotting={"enabled": False},
        distributions={"fit_max_columns": 40},
        report={"timestamp": "2026-01-01 00:00"},
        runtime={"n_jobs": 1, "progress": False},
    )
    return EDAReport(mixed_frame(), config=config, name="synthetic").run()


def test_every_step_runs_without_failing(report):
    """No section may fail on the reference dataset."""
    assert report.failed_steps == []
    assert {r.name for r in report.results} == {
        "overview",
        "missingness",
        "distributions",
        "outliers",
        "correlation",
        "feature_clusters",
    }


def test_overview_counts_variable_types(report):
    """The type census is the headline answer to 'what is in this table'."""
    census = report.table("overview", "type_census")
    assert census.loc["Continuous", "n_columns"] >= 8
    assert census.loc["Binary", "n_columns"] == 2
    assert census.loc["Constant", "n_columns"] == 1
    assert census.loc["Empty", "n_columns"] == 1


def test_overview_finds_the_structural_problems(report):
    """The planted degenerate columns and duplicate rows are all reported."""
    messages = " ".join(f.message for f in report["overview"].findings)
    assert "never_measured" in messages, "the all-null column"
    assert "site_code" in messages, "the constant column"
    assert "duplicated" in messages, "the duplicated rows"
    assert "patient_id" in messages, "the identifier column"


def test_complete_rows_ignores_all_empty_columns(report):
    """One all-null column must not report every row as incomplete."""
    complete = report["overview"].summary["Complete rows"]
    assert float(complete.rstrip("%")) > 50.0


def test_missingness_detects_the_planted_dependency(report):
    """`lab_value` was made to go missing more often in one region; the screen must see it."""
    screen = report.table("missingness", "mcar_screen")
    hits = screen[screen.index == "lab_value"]
    assert "region" in set(hits["predictor"]), "the planted predictor was not identified"
    assert float(hits[hits["predictor"] == "region"]["q"].iloc[0]) < 0.01

    messages = " ".join(f.message for f in report["missingness"].findings)
    assert "not missing completely at random" in messages


def test_correlation_recovers_the_planted_coefficients(report, mixed):
    """The reported coefficients must match what the generator planted."""
    _, truth = mixed
    pairs = report.table("correlation", "top_pairs").reset_index()
    lookup = {
        frozenset((row["variable_a"], row["variable_b"])): row["pearson"]
        for _, row in pairs.iterrows()
    }
    for a, b, expected in truth.correlated_pairs:
        assert frozenset((a, b)) in lookup, f"{a}~{b} missing from the top pairs"
        assert lookup[frozenset((a, b))] == pytest.approx(expected, abs=0.06)


def test_feature_clustering_groups_only_genuine_redundancy(report):
    """The sensors group together, and nothing weakly correlated sneaks in."""
    groups = report.table("feature_clusters", "feature_groups")
    assert len(groups) >= 1

    mapping = report.table("feature_clusters", "feature_group_map")
    assert mapping.loc["sensor_a", "cluster"] == mapping.loc["sensor_b", "cluster"]
    # Every reported group must actually be redundant, not merely co-clustered.
    assert (groups["mean |r| within group"] > 0.4).all()


def test_distributions_identify_the_planted_families(report):
    """Family selection must recover the generator's choices where n permits."""
    fits = report.table("distributions", "distribution_fits")
    assert fits.loc["income", "best family"] == "Log-normal"
    assert fits.loc["height_cm", "best family"] == "Normal"
    assert fits.loc["conversion_rate", "best family"] == "Beta"
    assert fits.loc["visits", "best family"] == "Poisson"


def test_delta_aic_is_never_negative_in_the_report(report):
    """The parsimony tie-break must not produce a nonsensical gap in the output."""
    fits = report.table("distributions", "distribution_fits")
    assert (fits["ΔAIC to next"] >= 0).all()


def test_outliers_recover_the_planted_records(report, mixed):
    """Every planted extreme record appears in the ranked table."""
    _, truth = mixed
    records = report.table("outliers", "extreme_records")
    found = set(records[records["driven by"] == "contaminated"].index)
    assert set(truth.outlier_rows["contaminated"]) <= found


def test_result_is_programmatically_usable(report):
    """The report is for reading; the result object is for computing with."""
    assert isinstance(report.table("overview", "numeric_summary"), pd.DataFrame)
    assert len(report.findings) > 0
    assert not report.summary().empty
    with pytest.raises(KeyError, match="no step named"):
        report["nonexistent"]
    with pytest.raises(KeyError, match="has no table"):
        report.table("overview", "nonexistent")


# --- Containment and edge cases ----------------------------------------------


class _Exploding(BaseAnalyzer):
    """A step that always raises, for testing containment."""

    name = "exploding"
    title = "Exploding step"

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        raise RuntimeError("boom")


def test_a_failing_step_does_not_kill_the_report(mixed, fast_config):
    """One broken analysis must cost its own section, not the whole run."""
    frame, _ = mixed
    dataset = Dataset(frame, name="t", schema_config=fast_config.schema)
    outcome = Pipeline(steps=[_Exploding(), OverviewAnalyzer()], config=fast_config).run(dataset)

    assert outcome.failed_steps == ["exploding"]
    assert outcome["overview"].summary, "the surviving step still produced output"
    assert any("boom" in f.message for f in outcome["exploding"].findings)
    assert outcome["exploding"].findings[0].severity == "critical"


def test_a_step_with_unmet_requirements_is_skipped_not_run():
    """Declared artifact dependencies are enforced before the step runs."""

    class Dependent(BaseAnalyzer):
        name = "dependent"
        title = "Dependent"
        requires = ("nothing.provides_this",)

        def analyse(self, dataset, ctx):  # pragma: no cover - must never execute
            raise AssertionError("this step should not have run")

    dataset = Dataset(pd.DataFrame({"x": [1.0, 2.0, 3.0]}), name="t")
    outcome = Pipeline(steps=[Dependent()]).run(dataset)
    assert outcome["dependent"].failed
    assert "prerequisite" in outcome["dependent"].findings[0].message


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({"x": [1.0]}),
        pd.DataFrame({"a": ["x", "y", "z"], "b": ["p", "q", "r"]}),
        pd.DataFrame({"c": [np.nan] * 20}),
        pd.DataFrame({"k": [5.0] * 30}),
    ],
    ids=["single-row", "no-numeric", "all-null", "constant-only"],
)
def test_degenerate_inputs_produce_a_report_rather_than_an_exception(frame, fast_config):
    """Real datasets are degenerate in all these ways; none may crash the pipeline."""
    outcome = EDAReport(frame, config=fast_config).run()
    assert outcome.failed_steps == [], f"failed on {frame.shape}: {outcome.failed_steps}"
    assert outcome.to_html()


def test_non_string_column_labels_do_not_break_the_numeric_block(fast_config):
    """`pd.DataFrame(array)` labels its columns with integers, and that must just work.

    Schema inference keys every profile by ``str(name)``, so unless the frame's labels
    are normalised to match, the schema names nothing the frame contains and the first
    step to ask for the numeric block dies with an opaque ``KeyError``. This is the most
    ordinary input there is -- a frame built straight from an array -- and it once failed
    five of the six generic steps.
    """
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(60, 5)))
    assert not any(isinstance(c, str) for c in frame.columns), "fixture must be non-string"

    outcome = EDAReport(frame, config=fast_config).run()
    assert outcome.failed_steps == []
    names, values = outcome.dataset.numeric_matrix()
    assert names == ["0", "1", "2", "3", "4"]
    assert values.shape == (60, 5)


def test_column_labels_that_collide_as_text_are_refused():
    """Renaming would fuse two distinct columns under one ambiguous label."""
    frame = pd.DataFrame({1: [1.0, 2.0], "1": [3.0, 4.0]})
    with pytest.raises(SchemaError, match="collide"):
        Dataset(frame)


def test_normalising_labels_leaves_the_caller_frame_alone():
    """A Dataset describes a frame; it does not get to rename the caller's columns."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(5, 3)))
    Dataset(frame, name="t")
    assert list(frame.columns) == [0, 1, 2]


def test_config_selects_a_subset_of_steps(mixed, fast_config):
    """`config.steps` filters the pipeline by name."""
    frame, _ = mixed
    outcome = EDAReport(frame, config=fast_config.replace(steps=("overview",))).run()
    assert [r.name for r in outcome.results] == ["overview"]
