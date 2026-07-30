"""The :class:`Dataset` -- a frame plus its inferred schema.

Analyzers take a ``Dataset`` rather than a bare ``DataFrame`` so that schema
inference happens exactly once per run, and so that the expensive numeric-block
extraction (``to_numpy`` over thousands of columns) is shared rather than repeated
by every step that wants it.

The orientation contract is fixed and stated everywhere it matters: **rows are
observations, columns are variables**. The mRNA layer transposes into this
convention rather than teaching every analysis about a second layout.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from edapipe.core.errors import SchemaError
from edapipe.core.schema import ColumnKind, DataSchema, infer_schema

if TYPE_CHECKING:  # pragma: no cover - typing only
    from edapipe.config import SchemaConfig

__all__ = ["Dataset"]

logger = logging.getLogger(__name__)


@dataclass
class Dataset:
    """An analysis-ready table: observations in rows, variables in columns.

    Parameters
    ----------
    frame:
        The data. Not copied -- treat it as read-only; no analyzer mutates it.
    schema:
        Pre-computed inference results. Inferred on first access when omitted.
    name:
        Label shown in the report header.
    metadata:
        Optional per-observation annotations (batch, sex, treatment), indexed
        compatibly with ``frame``. Used by the mRNA covariate analysis and to colour
        embeddings.

    Examples
    --------
    >>> ds = Dataset(df, name="cohort-2024")
    >>> ds.numeric_matrix().shape        # doctest: +SKIP
    (500, 12)
    """

    frame: pd.DataFrame
    schema: DataSchema | None = None
    name: str = "dataset"
    metadata: pd.DataFrame | None = None
    schema_config: SchemaConfig | None = field(default=None, repr=False)
    assume_numeric: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.frame, pd.DataFrame):
            raise TypeError(f"Dataset needs a DataFrame, got {type(self.frame).__name__}")
        self._normalise_column_names()
        if self.schema is None:
            self.schema = infer_schema(
                self.frame, self.schema_config, assume_numeric=self.assume_numeric
            )
        if self.metadata is not None:
            self._align_metadata()

    def _normalise_column_names(self) -> None:
        """Coerce column labels to strings, so the frame and its schema agree.

        Schema inference keys every profile by ``str(name)`` and the report renders names
        as text, so a frame whose labels are *not* strings ends up with a schema that
        matches nothing in the frame -- and every ``frame[names]`` lookup raises
        ``KeyError: None of [...] are in the [columns]`` from deep inside a later step.

        This is not an exotic input. ``pd.DataFrame(array)`` labels its columns with
        integers, which is the usual shape of an embedding matrix, and a Parquet file that
        stored those labels as ``"0"``..``"767"`` hands them back as integers again on
        read. Renaming once here is what keeps the two representations in step.
        """
        columns = self.frame.columns
        if all(type(c) is str for c in columns):
            return

        renamed = [str(c) for c in columns]
        seen: dict[str, int] = {}
        for name in renamed:
            seen[name] = seen.get(name, 0) + 1
        duplicates = {name for name, count in seen.items() if count > 1}
        if duplicates:
            # Both `1` and `"1"` present, say. Renaming would fuse two distinct columns
            # under one ambiguous label, which is worse than refusing.
            raise SchemaError(
                f"column label(s) {sorted(duplicates)[:5]} collide once converted to "
                f"text, which is how column names are keyed throughout. Rename them to "
                f"distinct strings before analysing."
            )
        self.frame = self.frame.set_axis(renamed, axis=1)

    def _align_metadata(self) -> None:
        """Reindex metadata onto the frame's index, warning about any shortfall.

        A silent inner join here would quietly shrink the covariate analysis; a
        reindex plus a warning keeps the mismatch visible.
        """
        assert self.metadata is not None
        shared = self.frame.index.intersection(self.metadata.index)
        if len(shared) < len(self.frame):
            logger.warning(
                "metadata covers %d of %d observations; the remainder will be NaN",
                len(shared),
                len(self.frame),
            )
        self.metadata = self.metadata.reindex(self.frame.index)

    # -- Shape ----------------------------------------------------------------

    @property
    def n_rows(self) -> int:
        """Number of observations."""
        return len(self.frame)

    @property
    def n_cols(self) -> int:
        """Number of variables."""
        return self.frame.shape[1]

    @property
    def shape(self) -> tuple[int, int]:
        """``(observations, variables)``."""
        return self.frame.shape

    def __len__(self) -> int:
        return len(self.frame)

    # -- Column selection -----------------------------------------------------

    @property
    def numeric_columns(self) -> list[str]:
        """Continuous and discrete column names."""
        assert self.schema is not None
        return self.schema.numeric

    @property
    def continuous_columns(self) -> list[str]:
        """Continuous column names -- the subject of distribution fitting."""
        assert self.schema is not None
        return self.schema.continuous

    @property
    def categorical_columns(self) -> list[str]:
        """Categorical and binary column names."""
        assert self.schema is not None
        return self.schema.categorical

    def analysable_numeric(self, *, exclude_constant: bool = True) -> list[str]:
        """Return numeric columns worth analysing.

        Constant columns have zero variance, which makes them useless to correlate
        (the coefficient is undefined) and impossible to standardise. Excluding them
        here means every downstream caller gets the same, already-safe list.
        """
        assert self.schema is not None
        return [
            name
            for name in self.schema.numeric
            if not (exclude_constant and self.schema[name].kind is ColumnKind.CONSTANT)
        ]

    # -- Matrix extraction ----------------------------------------------------

    @cached_property
    def _numeric_cache(self) -> tuple[list[str], np.ndarray]:
        """Names and float32 values of the analysable numeric block.

        Cached because several steps (correlation, outliers, PCA) each want this and
        the conversion is the single most expensive operation on a wide frame.
        float32 halves the footprint; correlation coefficients do not need more
        precision than that, and the blocked matmul accumulates in float32 anyway.
        """
        columns = self.analysable_numeric()
        if not columns:
            return [], np.empty((self.n_rows, 0), dtype=np.float32)

        values = self.frame[columns].to_numpy(dtype=np.float32, copy=False, na_value=np.nan)
        # Under copy-on-write (the pandas 3 default, and opt-in before that) a
        # zero-copy extraction hands back a read-only view of the frame's own buffer.
        # Writing through it raises, and forcing a copy unconditionally would double
        # the peak memory of a wide matrix -- so copy only when we actually have to.
        if not values.flags.writeable:
            values = values.copy()

        # +/-inf breaks every downstream reduction; treat it as missing, having
        # already counted and reported it during schema inference.
        np.putmask(values, ~np.isfinite(values), np.nan)
        return columns, values

    def numeric_matrix(self, columns: list[str] | None = None) -> tuple[list[str], np.ndarray]:
        """Return ``(names, values)`` for the numeric block as float32.

        Parameters
        ----------
        columns:
            Restrict to these columns, in this order. When ``None``, returns the
            cached full analysable-numeric block.

        Returns
        -------
        names, values:
            Column names and an ``(n_rows, len(names))`` float32 array in which
            missing and non-finite entries are NaN.
        """
        cached_names, cached_values = self._numeric_cache
        if columns is None:
            return cached_names, cached_values
        index = {name: i for i, name in enumerate(cached_names)}
        missing = [c for c in columns if c not in index]
        if missing:
            raise KeyError(f"not analysable numeric columns: {missing[:5]}")
        return list(columns), cached_values[:, [index[c] for c in columns]]

    def top_variance_columns(self, k: int, columns: list[str] | None = None) -> list[str]:
        """Return the ``k`` numeric columns with the highest variance.

        This is the preselection rule used wherever a quadratic algorithm has to be
        capped. Variance is the right criterion because a near-constant feature can
        neither be an informative correlate nor an interesting distribution, so
        dropping it costs the least information per column removed.
        """
        names, values = self.numeric_matrix(columns)
        if k <= 0 or k >= len(names):
            return list(names)
        with np.errstate(all="ignore"):
            variances = np.nanvar(values, axis=0)
        variances = np.nan_to_num(variances, nan=-np.inf)
        chosen = np.argpartition(variances, -k)[-k:]
        # Preserve the original column order; a reordered heatmap is harder to read.
        return [names[i] for i in sorted(chosen)]

    # -- Derived views --------------------------------------------------------

    def subset(self, columns: list[str], name_suffix: str = "") -> Dataset:
        """Return a new ``Dataset`` over ``columns``, reusing the existing profiles.

        Reusing profiles matters: re-inferring the schema of a 2,000-column subset of
        a 30,000-column matrix would repeat work whose answer is already known.
        """
        assert self.schema is not None
        sub_schema = DataSchema(
            profiles={c: self.schema[c] for c in columns if c in self.schema},
            n_rows=self.n_rows,
        )
        return Dataset(
            frame=self.frame[columns],
            schema=sub_schema,
            name=f"{self.name}{name_suffix}",
            metadata=self.metadata,
        )

    def memory_usage_mb(self) -> float:
        """Return the frame's in-memory size in megabytes, including the index."""
        return float(self.frame.memory_usage(deep=True).sum()) / 2**20

    def __repr__(self) -> str:
        return f"Dataset(name={self.name!r}, shape={self.shape}, columns={len(self.schema or [])})"
