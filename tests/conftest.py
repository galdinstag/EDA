"""Shared pytest fixtures and global test configuration."""

from __future__ import annotations

import pandas as pd
import pytest

from edapipe.config import EDAConfig
from edapipe.fixtures.synth import (
    CountMatrixTruth,
    MixedFrameTruth,
    TileFeaturesTruth,
    count_matrix,
    mixed_frame,
    tile_features,
)

# Copy-on-write surfaces chained-assignment bugs as errors rather than silent no-ops.
# It becomes the default in pandas 3; opting in now means the suite catches anything
# that would break then.
pd.options.mode.copy_on_write = True


@pytest.fixture(scope="session")
def mixed() -> tuple[pd.DataFrame, MixedFrameTruth]:
    """The synthetic mixed-type frame together with its ground truth."""
    return mixed_frame(with_truth=True)  # type: ignore[return-value]


@pytest.fixture(scope="session")
def counts() -> tuple[pd.DataFrame, pd.DataFrame, CountMatrixTruth]:
    """The synthetic count matrix, its metadata, and its ground truth."""
    return count_matrix(with_truth=True)  # type: ignore[return-value]


@pytest.fixture(scope="session")
def tiles() -> tuple[pd.DataFrame, pd.DataFrame, TileFeaturesTruth]:
    """The synthetic H&E tile embedding, its metadata, and its ground truth."""
    return tile_features(with_truth=True)  # type: ignore[return-value]


@pytest.fixture
def fast_config() -> EDAConfig:
    """A config that skips the slow parts, for tests about logic rather than output.

    Figures dominate the runtime of a full pipeline run and are irrelevant to a test
    asserting on a number, so most tests disable them and the few that check plotting
    enable it explicitly.
    """
    return EDAConfig(
        plotting={"enabled": False},
        distributions={"fit_max_columns": 40},
        report={"timestamp": "2026-01-01 00:00"},
        runtime={"n_jobs": 1, "progress": False},
    )
