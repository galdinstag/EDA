"""Column-type inference must recover the semantic type of every planted column."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edapipe.core.schema import ColumnKind, infer_schema


def test_recovers_every_planted_kind(mixed):
    """Every column in the fixture is classified as its documented type."""
    frame, truth = mixed
    schema = infer_schema(frame)

    wrong = {
        name: (schema[name].kind.value, expected)
        for name, expected in truth.kinds.items()
        if schema[name].kind.value != expected
    }
    assert not wrong, f"misclassified columns (got, expected): {wrong}"


def test_binary_wins_over_dtype(mixed):
    """A 0/1 integer column is binary, not a count -- meaning beats storage."""
    frame, _ = mixed
    schema = infer_schema(frame)
    assert schema["is_member"].kind is ColumnKind.BINARY
    assert schema["is_member"].is_numeric_dtype, "it is still numerically stored"
    assert schema["consent"].kind is ColumnKind.BINARY, "and strings work the same way"


def test_domain_flags_gate_distribution_families(mixed):
    """Domain flags must be right, since they decide which families may be fitted."""
    frame, _ = mixed
    schema = infer_schema(frame)

    assert schema["income"].all_positive
    assert not schema["income"].in_unit_interval
    assert schema["conversion_rate"].in_unit_interval
    assert schema["visits"].is_integral and schema["visits"].all_non_negative
    assert not schema["height_cm"].in_unit_interval


def test_missingness_matches_what_was_planted(mixed):
    """The recorded missing rate matches the generator's, within sampling tolerance."""
    frame, truth = mixed
    schema = infer_schema(frame)
    expected = 100.0 * truth.missing_rate["lab_value"]
    assert schema["lab_value"].pct_missing == pytest.approx(expected, abs=1.0)


def test_infinity_is_counted_not_conflated_with_missing():
    """+/-inf is present-but-unusable, and is reported separately from NaN."""
    frame = pd.DataFrame({"x": [1.0, 2.0, np.inf, -np.inf, np.nan]})
    profile = infer_schema(frame)["x"]
    assert profile.n_infinite == 2
    assert profile.n_missing == 1


def test_vectorised_path_matches_pandas_exactly():
    """The blocked unique/modal computation must agree with the obvious pandas one.

    This is the guard on the optimisation: the fast path replaced ``nunique`` and
    ``value_counts`` per column, so it has to produce identical answers.
    """
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "a": rng.integers(0, 5, 400).astype(float),
            "b": rng.normal(size=400),
            "c": np.where(rng.random(400) < 0.3, np.nan, rng.integers(0, 3, 400)),
            "d": np.full(400, 7.0),
        }
    )
    schema = infer_schema(frame)
    for name in frame.columns:
        assert schema[name].n_unique == frame[name].nunique(dropna=True), name
        present = frame[name].notna().sum()
        expected_modal = frame[name].value_counts().iloc[0] / present if present else 0.0
        assert schema[name].modal_freq == pytest.approx(expected_modal), name


def test_empty_and_constant_are_distinguished():
    """An all-null column and a single-valued one are different problems."""
    frame = pd.DataFrame({"empty": [np.nan] * 10, "constant": [3.0] * 10})
    schema = infer_schema(frame)
    assert schema["empty"].kind is ColumnKind.EMPTY
    assert schema["constant"].kind is ColumnKind.CONSTANT
    assert not schema["empty"].analysable and not schema["constant"].analysable


def test_wide_matrix_inference_is_fast_and_correct():
    """The wide path must stay vectorised; a per-column loop would be minutes."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(200, 3000)).astype(np.float32))
    schema = infer_schema(frame, assume_numeric=True)
    assert len(schema) == 3000
    assert schema.counts_by_kind()["continuous"] == 3000
