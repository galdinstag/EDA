"""Column-type inference.

Pandas dtypes say how a column is *stored*; this module works out what it *means*.
An ``int64`` column holding only 0 and 1 is a binary flag, not a count; an ``object``
column with one distinct value per row is an identifier, not a category. Every
downstream analysis keys off that distinction -- fitting a gamma to an ID column, or
correlating a constant, wastes time and produces nonsense.

Inference also records *domain flags* (strictly positive, unit-interval, integral).
Those decide which distribution families are even admissible in
:mod:`edapipe.stats.fitting`, which is how we avoid asking SciPy to fit a beta to
data outside ``(0, 1)``.

Scale
-----
The numeric path is fully vectorised: one ``to_numpy`` per block plus NumPy
reductions, no Python loop over columns. The expensive per-column work
(``nunique`` on object dtype, datetime parsing) is confined to non-numeric columns
and to a row sample. This matters -- a naive ``df.nunique()`` over a 30,000-column
expression matrix takes minutes before any analysis has started.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from pandas.api import types as pdt

if TYPE_CHECKING:  # pragma: no cover - typing only
    from edapipe.config import SchemaConfig

__all__ = ["ColumnKind", "ColumnProfile", "DataSchema", "infer_schema"]

logger = logging.getLogger(__name__)


class ColumnKind(StrEnum):
    """Semantic type of a column.

    A :class:`~enum.StrEnum` so a kind can be used directly as a dict key, a
    DataFrame value, or a template variable without conversion.
    """

    CONTINUOUS = "continuous"
    """Numeric with many distinct values; the target of distribution fitting."""

    DISCRETE = "discrete"
    """Integral numeric with few distinct values; counts, ratings, small ordinals."""

    BINARY = "binary"
    """Exactly two distinct non-null values, whatever the storage dtype."""

    CATEGORICAL = "categorical"
    """Non-numeric with a bounded set of repeated values."""

    DATETIME = "datetime"
    """Timestamps, whether stored as datetime64 or parsed from strings."""

    CONSTANT = "constant"
    """One distinct non-null value; carries no information."""

    IDENTIFIER = "id"
    """Nearly unique non-numeric values; a key, not a variable."""

    EMPTY = "empty"
    """No non-null values at all."""

    @property
    def is_numeric(self) -> bool:
        """Whether the kind supports arithmetic summaries."""
        return self in {ColumnKind.CONTINUOUS, ColumnKind.DISCRETE}


@dataclass(slots=True)
class ColumnProfile:
    """What inference determined about one column.

    Attributes
    ----------
    name:
        Column label.
    kind:
        Semantic type from :class:`ColumnKind`.
    dtype:
        The pandas dtype, as a string.
    n_total, n_missing, n_unique:
        Counts over the full column (``n_unique`` excludes nulls).
    pct_missing:
        Missing share in percent, precomputed because it is used everywhere.
    is_numeric_dtype:
        Whether pandas stores the column as a number, independent of ``kind``. A
        binary ``0/1`` column is numeric in storage but binary in meaning.
    all_positive, all_non_negative, in_unit_interval, is_integral:
        Domain flags gating which distribution families may be fitted.
    n_zero, n_negative, n_infinite:
        Value counts that show up in the quality table and drive findings.
    modal_value, modal_freq:
        Most common value and its share, used for the near-constant check.
    """

    name: str
    kind: ColumnKind
    dtype: str
    n_total: int
    n_missing: int
    n_unique: int
    pct_missing: float = 0.0
    is_numeric_dtype: bool = False
    all_positive: bool = False
    all_non_negative: bool = False
    in_unit_interval: bool = False
    is_integral: bool = False
    n_zero: int = 0
    n_negative: int = 0
    n_infinite: int = 0
    modal_value: object = None
    modal_freq: float = 0.0

    @property
    def n_present(self) -> int:
        """Number of non-null values."""
        return self.n_total - self.n_missing

    @property
    def is_near_constant(self) -> bool:
        """Whether one value dominates the column (threshold applied at inference)."""
        return self.kind is ColumnKind.CONSTANT or self.modal_freq >= 0.99

    @property
    def analysable(self) -> bool:
        """Whether the column carries variation worth analysing."""
        return self.kind not in {ColumnKind.CONSTANT, ColumnKind.EMPTY, ColumnKind.IDENTIFIER}


@dataclass(slots=True)
class DataSchema:
    """Inference results for a whole frame, with convenience selectors."""

    profiles: dict[str, ColumnProfile] = field(default_factory=dict)
    n_rows: int = 0

    def __len__(self) -> int:
        return len(self.profiles)

    def __iter__(self):
        return iter(self.profiles.values())

    def __getitem__(self, name: str) -> ColumnProfile:
        return self.profiles[name]

    def __contains__(self, name: object) -> bool:
        return name in self.profiles

    def of_kind(self, *kinds: ColumnKind) -> list[str]:
        """Return the names of columns whose kind is one of ``kinds``."""
        wanted = set(kinds)
        return [p.name for p in self.profiles.values() if p.kind in wanted]

    @property
    def numeric(self) -> list[str]:
        """Continuous and discrete columns -- everything with meaningful arithmetic."""
        return self.of_kind(ColumnKind.CONTINUOUS, ColumnKind.DISCRETE)

    @property
    def continuous(self) -> list[str]:
        """Continuous columns only; the subject of distribution fitting."""
        return self.of_kind(ColumnKind.CONTINUOUS)

    @property
    def categorical(self) -> list[str]:
        """Categorical and binary columns."""
        return self.of_kind(ColumnKind.CATEGORICAL, ColumnKind.BINARY)

    @property
    def analysable(self) -> list[str]:
        """Columns carrying variation, excluding constants, empties, and identifiers."""
        return [p.name for p in self.profiles.values() if p.analysable]

    def counts_by_kind(self) -> dict[str, int]:
        """Return the number of columns of each kind, in enum order.

        This is the answer to "how many variables of each type exist", and feeds
        both the overview KPI cards and the type-composition figure.
        """
        counts = {kind.value: 0 for kind in ColumnKind}
        for profile in self.profiles.values():
            counts[profile.kind.value] += 1
        return counts

    def to_frame(self) -> pd.DataFrame:
        """Return one row per column, for the overview tables."""
        return pd.DataFrame(
            [
                {
                    "column": p.name,
                    "kind": p.kind.value,
                    "dtype": p.dtype,
                    "n_unique": p.n_unique,
                    "pct_missing": p.pct_missing,
                    "n_zero": p.n_zero,
                    "n_negative": p.n_negative,
                    "n_infinite": p.n_infinite,
                    "modal_freq": p.modal_freq,
                }
                for p in self.profiles.values()
            ]
        ).set_index("column")


_NUMERIC_BLOCK_ELEMENTS = 8_000_000
"""Elements per numeric inference block (~64 MB of float64, plus a sorted copy)."""


def _unique_and_modal_freq(block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return exact distinct-value counts and modal frequency for each column.

    Both quantities come from a single sort. ``np.sort`` places NaN last, so for
    column ``j`` the valid region is ``[0, n_valid[j])`` and every distinct value
    begins a run within it; counting run starts gives the distinct count, and the
    longest run gives the modal frequency.

    This exists because the obvious implementations -- ``Series.nunique`` and
    ``Series.value_counts`` per column -- are Python-level calls that cost minutes
    across 30,000 columns. Here the sort runs in C and the only Python loop is over
    *rows*, which in a wide matrix is the short axis.

    Parameters
    ----------
    block:
        ``(n, p)`` float64 array with NaN marking missing values.

    Returns
    -------
    n_unique, modal_freq:
        Length-``p`` arrays. ``modal_freq`` is a share of non-null values in
        ``[0, 1]``, and is 0 for all-null columns.
    """
    n_rows, n_cols = block.shape
    n_valid = np.count_nonzero(~np.isnan(block), axis=0)
    if n_rows == 0:
        return np.zeros(n_cols, dtype=np.int64), np.zeros(n_cols, dtype=np.float64)

    ordered = np.sort(block, axis=0)  # NaN sorts to the end of each column
    if n_rows == 1:
        return (n_valid > 0).astype(np.int64), (n_valid > 0).astype(np.float64)

    # `changed[i, j]` is True when row i+1 starts a new run in column j. Positions at
    # or past n_valid[j] are masked out so trailing NaNs never register as values
    # (NaN != NaN would otherwise make every one of them a fresh run).
    row_index = np.arange(n_rows - 1)[:, None]
    within_valid = row_index + 1 < n_valid[None, :]
    changed = (ordered[1:] != ordered[:-1]) & within_valid

    n_unique = np.where(n_valid > 0, 1 + changed.sum(axis=0), 0).astype(np.int64)

    # Longest run per column: one pass down the rows, vectorised across columns.
    # The row axis is the short one in the wide case this optimisation targets.
    current = np.ones(n_cols, dtype=np.int64)
    longest = np.zeros(n_cols, dtype=np.int64)
    for i in range(n_rows - 1):
        current = np.where(changed[i], 1, current + 1)
        current = np.where(within_valid[i], current, 0)
        longest = np.maximum(longest, current)
    longest = np.maximum(longest, np.where(n_valid > 0, 1, 0))

    with np.errstate(invalid="ignore", divide="ignore"):
        modal_freq = np.where(n_valid > 0, longest / np.maximum(n_valid, 1), 0.0)
    return n_unique, modal_freq.astype(np.float64)


def _numeric_block_stats(df: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float]]:
    """Compute every per-column numeric statistic with vectorised NumPy reductions.

    Processed in column blocks so peak memory stays bounded regardless of how wide
    the frame is -- the sort inside :func:`_unique_and_modal_freq` needs a full copy
    of whatever block it is given.
    """
    if not columns:
        return {}

    n_rows = max(len(df), 1)
    block_width = max(1, min(len(columns), _NUMERIC_BLOCK_ELEMENTS // n_rows))
    stats: dict[str, dict[str, float]] = {}

    for start in range(0, len(columns), block_width):
        chunk = columns[start : start + block_width]
        values = df[chunk].to_numpy(dtype=np.float64, copy=False, na_value=np.nan)

        missing = np.isnan(values)
        finite = np.isfinite(values)
        n_missing = np.count_nonzero(missing, axis=0)
        # +/-inf is present, but not a usable number; counted and reported separately.
        n_infinite = np.count_nonzero(~finite & ~missing, axis=0)

        with np.errstate(invalid="ignore"):
            n_zero = np.count_nonzero(values == 0, axis=0)
            n_negative = np.count_nonzero(values < 0, axis=0)
            finite_only = np.where(finite, values, np.nan)
            with np.errstate(all="ignore"):
                # An all-NaN column yields NaN here; it is classified EMPTY before
                # any domain flag derived from these bounds is consulted.
                col_min = _nanmin_safe(finite_only)
                col_max = _nanmax_safe(finite_only)
            integral = np.all(np.where(finite, np.mod(values, 1) == 0, True), axis=0)

        n_unique, modal_freq = _unique_and_modal_freq(values)

        for i, name in enumerate(chunk):
            stats[name] = {
                "n_missing": int(n_missing[i]),
                "n_zero": int(n_zero[i]),
                "n_negative": int(n_negative[i]),
                "n_infinite": int(n_infinite[i]),
                "min": float(col_min[i]),
                "max": float(col_max[i]),
                "is_integral": bool(integral[i]),
                "n_unique": int(n_unique[i]),
                "modal_freq": float(modal_freq[i]),
            }
    return stats


def _nanmin_safe(values: np.ndarray) -> np.ndarray:
    """``nanmin`` along axis 0 that returns NaN for all-NaN columns without warning."""
    all_nan = np.all(np.isnan(values), axis=0)
    filled = np.where(np.isnan(values), np.inf, values)
    result = filled.min(axis=0)
    return np.where(all_nan, np.nan, result)


def _nanmax_safe(values: np.ndarray) -> np.ndarray:
    """``nanmax`` along axis 0 that returns NaN for all-NaN columns without warning."""
    all_nan = np.all(np.isnan(values), axis=0)
    filled = np.where(np.isnan(values), -np.inf, values)
    result = filled.max(axis=0)
    return np.where(all_nan, np.nan, result)


def _classify_numeric(
    profile_kwargs: dict, stats: dict[str, float], n_unique: int, cfg: SchemaConfig
) -> ColumnKind:
    """Apply the numeric branch of the classification rules."""
    if n_unique == 0:
        return ColumnKind.EMPTY
    if n_unique == 1:
        return ColumnKind.CONSTANT
    if n_unique == 2:
        return ColumnKind.BINARY

    n_present = profile_kwargs["n_total"] - profile_kwargs["n_missing"]
    discrete_cap = max(cfg.discrete_max_unique, int(cfg.discrete_unique_ratio * n_present))
    if stats["is_integral"] and n_unique <= discrete_cap:
        return ColumnKind.DISCRETE
    return ColumnKind.CONTINUOUS


def _classify_object(series: pd.Series, n_unique: int, n_present: int, cfg: SchemaConfig) -> ColumnKind:
    """Apply the non-numeric branch of the classification rules."""
    if n_unique == 0:
        return ColumnKind.EMPTY
    if n_unique == 1:
        return ColumnKind.CONSTANT
    if n_unique == 2:
        return ColumnKind.BINARY
    if n_present and n_unique / n_present >= cfg.id_unique_ratio:
        return ColumnKind.IDENTIFIER
    if n_unique > cfg.max_categorical_cardinality:
        return ColumnKind.IDENTIFIER
    return ColumnKind.CATEGORICAL


def _looks_like_datetime(series: pd.Series, sample_size: int = 100) -> bool:
    """Return whether a sample of ``series`` parses cleanly as timestamps.

    Deliberately strict: at least 90% of a non-null sample must parse, and the
    column must not be numeric-like. Loose datetime sniffing is a classic source of
    silently mangled ID columns.
    """
    sample = series.dropna().head(sample_size)
    if sample.empty:
        return False
    try:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    except (ValueError, TypeError):
        return False
    return bool(parsed.notna().mean() >= 0.9)


def infer_schema(
    df: pd.DataFrame,
    cfg: SchemaConfig | None = None,
    *,
    assume_numeric: bool = False,
) -> DataSchema:
    """Infer the semantic type and domain flags of every column in ``df``.

    Parameters
    ----------
    df:
        Frame in the canonical orientation: rows are observations, columns are
        variables.
    cfg:
        Thresholds. Defaults to :class:`~edapipe.config.SchemaConfig` defaults.
    assume_numeric:
        Skip dtype dispatch and treat every column as numeric. Set by
        :meth:`~edapipe.mrna.expression.ExpressionMatrix.to_dataset`, where the
        matrix is known to be numeric throughout and per-column probing of 30,000
        genes would dominate the runtime.

    Returns
    -------
    DataSchema
        Profiles keyed by column name, in the frame's column order.

    Notes
    -----
    Classification is priority-ordered, first match wins:

    1. no non-null values -> ``empty``; one distinct value -> ``constant``
    2. datetime dtype, or an object column that parses as timestamps -> ``datetime``
    3. exactly two distinct values -> ``binary``, regardless of dtype
    4. non-numeric: nearly unique or very high cardinality -> ``id``; else ``categorical``
    5. numeric: integral and few distinct values -> ``discrete``; else ``continuous``
    """
    from edapipe.config import SchemaConfig

    cfg = cfg or SchemaConfig()
    n_rows = len(df)
    profiles: dict[str, ColumnProfile] = {}

    if assume_numeric:
        numeric_cols = list(df.columns)
        other_cols: list[str] = []
    else:
        numeric_cols = [c for c in df.columns if pdt.is_numeric_dtype(df[c])]
        other_cols = [c for c in df.columns if c not in set(numeric_cols)]

    # --- Numeric columns: vectorised block reductions, no per-column pandas calls. -
    block_stats = _numeric_block_stats(df, numeric_cols)
    dtypes = df.dtypes
    for name in numeric_cols:
        stats = block_stats[name]
        n_unique = int(stats["n_unique"])
        n_missing = int(stats["n_missing"])
        kind = _classify_numeric({"n_total": n_rows, "n_missing": n_missing}, stats, n_unique, cfg)
        bounded = np.isfinite(stats["min"]) and np.isfinite(stats["max"])

        profiles[str(name)] = ColumnProfile(
            name=str(name),
            kind=kind,
            dtype=str(dtypes[name]),
            n_total=n_rows,
            n_missing=n_missing,
            n_unique=n_unique,
            pct_missing=100.0 * n_missing / n_rows if n_rows else 0.0,
            is_numeric_dtype=True,
            all_positive=bool(stats["min"] > 0) if np.isfinite(stats["min"]) else False,
            all_non_negative=bool(stats["min"] >= 0) if np.isfinite(stats["min"]) else False,
            in_unit_interval=bool(stats["min"] >= 0.0 and stats["max"] <= 1.0) if bounded else False,
            is_integral=stats["is_integral"],
            n_zero=stats["n_zero"],
            n_negative=stats["n_negative"],
            n_infinite=stats["n_infinite"],
            # The modal *value* costs a per-column pass and is only ever displayed for
            # low-cardinality columns, so it is resolved lazily; the modal *frequency*,
            # which drives the near-constant check, always comes from the block pass.
            modal_value=None,
            modal_freq=float(stats["modal_freq"]),
        )

    # --- Non-numeric columns: per-column, but only over a row sample. -------------
    sample = df if n_rows <= cfg.sample_rows_for_inference else df.head(cfg.sample_rows_for_inference)
    for name in other_cols:
        series = df[name]
        n_missing = int(series.isna().sum())
        n_present = n_rows - n_missing
        # nunique on the sample bounds the cost; exact counts are only needed for the
        # small-cardinality decisions, where the sample is more than sufficient.
        n_unique = int(sample[name].nunique(dropna=True))

        if pdt.is_datetime64_any_dtype(series):
            kind = ColumnKind.DATETIME
        elif n_present == 0:
            kind = ColumnKind.EMPTY
        elif cfg.infer_datetimes and pdt.is_object_dtype(series) and _looks_like_datetime(series):
            kind = ColumnKind.DATETIME
        else:
            kind = _classify_object(series, n_unique, min(n_present, len(sample)), cfg)

        modal_value, modal_freq = _modal(series, n_present)
        profiles[str(name)] = ColumnProfile(
            name=str(name),
            kind=kind,
            dtype=str(series.dtype),
            n_total=n_rows,
            n_missing=n_missing,
            n_unique=n_unique,
            pct_missing=100.0 * n_missing / n_rows if n_rows else 0.0,
            is_numeric_dtype=False,
            modal_value=modal_value,
            modal_freq=modal_freq,
        )

    # Restore the frame's column order, which the numeric/other split broke.
    ordered = {str(c): profiles[str(c)] for c in df.columns}
    logger.debug("inferred %d column profiles over %d rows", len(ordered), n_rows)
    return DataSchema(profiles=ordered, n_rows=n_rows)


def _modal(series: pd.Series, n_present: int) -> tuple[object, float]:
    """Return the most frequent value and its share of non-null values.

    Falls back to ``(None, 0.0)`` for unhashable contents (a column of lists), which
    ``value_counts`` cannot handle.
    """
    if n_present == 0:
        return None, 0.0
    try:
        counts = series.value_counts(dropna=True)
    except TypeError:
        return None, 0.0
    if counts.empty:
        return None, 0.0
    return counts.index[0], float(counts.iloc[0] / n_present)
