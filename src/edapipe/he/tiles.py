"""The tile-embedding matrix and the two things it has to infer.

An H&E feature matrix is ``n_tiles x n_features``: one row per 256x256px patch of a
whole-slide image, one column per dimension of a foundation-model embedding. Unlike an
expression matrix its orientation is rarely in doubt -- tiles outnumber embedding
dimensions by orders of magnitude -- so :class:`TileMatrix` spends its effort on the
two things that *are* ambiguous and that silently degrade the analysis when guessed
wrong:

**Which slide each tile came from.** Pooling tiles from many slides without knowing
which is which makes staining and scanner differences look like tile-level anomalies.
The slide ID is worth finding.

**Where on the slide each tile sat.** With coordinates, a set of flagged tiles can be
called a *region* -- a pen stroke, a fold, an out-of-focus band -- and masked wholesale.
Without them the same tiles are just a list.

Both are optional, both are inferred from evidence in priority order, and both record
*how* they were resolved so the report can show its working. Absence is a normal
outcome that gets disclosed, never a silent omission.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from edapipe.core.errors import SchemaError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from edapipe.config import SchemaConfig
    from edapipe.core.dataset import Dataset

__all__ = ["CoordinatePattern", "TileMatrix", "detect_slide_ids", "parse_tile_coordinates"]

logger = logging.getLogger(__name__)

DuplicatePolicy = Literal["error", "first", "suffix"]
FeatureTransform = Literal["l2", "none", "standardize"]

_SLIDE_COLUMN_CANDIDATES: tuple[str, ...] = (
    "slide_id",
    "slide",
    "slide_name",
    "wsi_id",
    "wsi",
    "image_id",
    "image",
    "case_id",
    "case",
    "patient_id",
    "specimen_id",
)
"""Metadata column names that conventionally hold a slide identifier, best first."""

_COORDINATE_COLUMN_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("x", "y"),
    ("tile_x", "tile_y"),
    ("x_px", "y_px"),
    ("coord_x", "coord_y"),
    ("col", "row"),
    ("column", "row"),
)
"""Metadata column pairs holding tile coordinates, as ``(x, y)``."""


@dataclass(frozen=True)
class CoordinatePattern:
    """A named regex that extracts ``x`` and ``y`` from a tile label."""

    name: str
    pattern: re.Pattern[str]
    description: str


_COORDINATE_PATTERNS: tuple[CoordinatePattern, ...] = (
    CoordinatePattern(
        "x_y_labelled",
        re.compile(r"x(?P<x>-?\d+)[_\-]?y(?P<y>-?\d+)", re.IGNORECASE),
        "an x/y-labelled suffix such as tile_x12800_y4096",
    ),
    CoordinatePattern(
        "row_col_labelled",
        re.compile(r"(?:^|[_\-])(?:r|row)(?P<y>\d+)[_\-]?(?:c|col)(?P<x>\d+)", re.IGNORECASE),
        "a row/column-labelled suffix such as tile_r12_c34",
    ),
    CoordinatePattern(
        "trailing_pair",
        re.compile(r"[_\-](?P<x>\d+)[_\-](?P<y>\d+)$"),
        "a trailing number pair such as slide1_12_34, read as (x, y)",
    ),
)
"""Coordinate conventions, most explicit first.

The last is deliberately last. ``slide1_12_34`` gives no clue which number is which
axis, so it is only tried once the labelled forms have failed, and when it fires the
report states the inferred grid shape alongside worked examples -- someone who knows
their own slide's aspect ratio will spot a transposed reading immediately.
"""

_MIN_PARSE_SHARE = 0.95
"""Share of tile labels that must parse before a coordinate pattern is accepted.

Set high on purpose: a pattern matching only some labels is matching something else.
"""


def detect_slide_ids(
    tiles: pd.Index,
    metadata: pd.DataFrame | None,
    *,
    slide_column: str | None = None,
    parse_ids: bool = True,
) -> tuple[pd.Series | None, str]:
    """Resolve a slide ID per tile, and report which evidence decided it.

    Priority: an explicit column name, then a conventionally-named metadata column,
    then a prefix parsed from the tile labels.

    Returns
    -------
    slides, source
        ``(None, reason)`` when nothing usable was found. ``source`` is a short phrase
        for the report, e.g. ``"the metadata column 'slide_id'"``.
    """
    if slide_column:
        if metadata is None or slide_column not in metadata.columns:
            available = "" if metadata is None else ", ".join(map(str, metadata.columns[:10]))
            raise SchemaError(
                f"he.slide_column={slide_column!r} is not a metadata column "
                f"(available: {available or 'no metadata supplied'})"
            )
        return _validate_slides(metadata[slide_column], tiles, f"the metadata column {slide_column!r}")

    # A rejection reason from a *named* candidate is far more useful than the generic
    # fallback message -- "that column has one value per tile" tells the user what to
    # fix, where "nothing was found" does not -- so the last one is kept.
    rejection: str | None = None

    if metadata is not None:
        lowered = {str(c).strip().lower(): c for c in metadata.columns}
        for candidate in _SLIDE_COLUMN_CANDIDATES:
            if candidate in lowered:
                column = lowered[candidate]
                slides, source = _validate_slides(
                    metadata[column], tiles, f"the metadata column {column!r}"
                )
                if slides is not None:
                    return slides, source
                rejection = source

    if parse_ids:
        # A tile label is conventionally "<slide>_<position>", so everything before the
        # first coordinate-looking segment is the slide.
        parsed = pd.Series(
            [re.split(r"[_\-](?=(?:x-?\d|r\d|\d+[_\-]\d+$|\d+$))", str(t), maxsplit=1)[0] for t in tiles],
            index=tiles,
            dtype=object,
        )
        slides, source = _validate_slides(parsed, tiles, "a prefix parsed from the tile labels")
        if slides is not None:
            return slides, source

    return None, rejection or "no slide identifier could be resolved"


def _validate_slides(
    values: pd.Series, tiles: pd.Index, source: str
) -> tuple[pd.Series | None, str]:
    """Accept a slide assignment only if it partitions the tiles usefully."""
    slides = pd.Series(values, index=tiles).astype(str) if len(values) == len(tiles) else None
    if slides is None:
        return None, f"{source} did not cover every tile"
    n_levels = slides.nunique(dropna=True)
    if n_levels <= 1:
        # Not an error -- one slide is a perfectly normal input -- but there is no
        # grouping to be had, so say so rather than carrying a constant column around.
        return None, f"{source} holds a single value, so all tiles are one slide"
    if n_levels == len(tiles):
        # A "slide" column with one level per tile is a tile ID that got mislabelled.
        return None, f"{source} has one distinct value per tile, so it is a tile ID, not a slide"
    return slides, source


def parse_tile_coordinates(
    tiles: pd.Index,
    metadata: pd.DataFrame | None,
    *,
    coordinate_columns: tuple[str, ...] = (),
    parse_ids: bool = True,
) -> tuple[pd.DataFrame | None, str, list[str]]:
    """Resolve tile ``(x, y)`` coordinates, and report which evidence decided it.

    Priority: explicit column names, then a conventionally-named metadata pair, then a
    regex over the tile labels.

    Returns
    -------
    coordinates, source, examples
        ``coordinates`` is a two-column frame indexed by tile, or ``None``. ``examples``
        holds a few worked parses (``"slide1_12_34 -> x=12, y=34"``) so the report can
        make a wrong axis assignment visible instead of silent.
    """
    if coordinate_columns:
        if len(coordinate_columns) != 2:
            raise SchemaError(
                f"he.coordinate_columns needs exactly two names (x, y), got {coordinate_columns!r}"
            )
        if metadata is None or any(c not in metadata.columns for c in coordinate_columns):
            raise SchemaError(
                f"he.coordinate_columns={tuple(coordinate_columns)!r} are not both metadata columns"
            )
        frame = _numeric_coordinates(metadata, coordinate_columns, tiles)
        if frame is not None:
            return frame, f"the metadata columns {tuple(coordinate_columns)!r}", []
        raise SchemaError(
            f"he.coordinate_columns={tuple(coordinate_columns)!r} could not be read as numbers"
        )

    if metadata is not None:
        lowered = {str(c).strip().lower(): c for c in metadata.columns}
        for x_name, y_name in _COORDINATE_COLUMN_CANDIDATES:
            if x_name in lowered and y_name in lowered:
                pair = (lowered[x_name], lowered[y_name])
                frame = _numeric_coordinates(metadata, pair, tiles)
                if frame is not None:
                    return frame, f"the metadata columns {pair!r}", []

    if parse_ids:
        labels = [str(t) for t in tiles]
        for candidate in _COORDINATE_PATTERNS:
            matches = [candidate.pattern.search(label) for label in labels]
            hits = sum(m is not None for m in matches)
            if hits < _MIN_PARSE_SHARE * len(labels):
                continue
            xs = np.array([float(m.group("x")) if m else np.nan for m in matches])
            ys = np.array([float(m.group("y")) if m else np.nan for m in matches])
            # A pattern that resolves one axis to a constant has matched the wrong
            # thing -- a fixed magnification field, say, rather than a position.
            if len(np.unique(xs[np.isfinite(xs)])) < 2 or len(np.unique(ys[np.isfinite(ys)])) < 2:
                continue
            frame = pd.DataFrame({"x": xs, "y": ys}, index=tiles)
            examples = [
                f"{labels[i]} -> x={xs[i]:g}, y={ys[i]:g}"
                for i in range(min(3, len(labels)))
                if matches[i] is not None
            ]
            return frame, f"{candidate.description}, parsed from the tile labels", examples

    return None, "no tile coordinates could be resolved", []


def _numeric_coordinates(
    metadata: pd.DataFrame, pair: tuple[str, str], tiles: pd.Index
) -> pd.DataFrame | None:
    """Coerce a metadata column pair to numeric coordinates, or return ``None``."""
    x = pd.to_numeric(metadata[pair[0]], errors="coerce")
    y = pd.to_numeric(metadata[pair[1]], errors="coerce")
    if x.notna().sum() < _MIN_PARSE_SHARE * len(tiles):
        return None
    if y.notna().sum() < _MIN_PARSE_SHARE * len(tiles):
        return None
    return pd.DataFrame({"x": x.to_numpy(float), "y": y.to_numpy(float)}, index=tiles)


@dataclass
class TileMatrix:
    """An H&E tile-embedding matrix, with slide and coordinate context resolved.

    Parameters
    ----------
    data:
        ``n_tiles x n_features``. Rows are tiles; this orientation is the contract, not
        a guess, though an obviously transposed input is refused rather than analysed.
    metadata:
        Per-tile annotations, indexed by tile ID.
    slide_column, coordinate_columns:
        Override the corresponding auto-detection.
    parse_ids:
        Allow slide IDs and coordinates to be parsed out of the tile labels.
    duplicate_tiles:
        What to do about repeated tile IDs. ``"error"`` refuses, and is the default.
    feature_transform:
        ``"none"`` (the default), ``"l2"`` (unit-norm each tile), or ``"standardize"``.
        See :attr:`~edapipe.config.HEConfig.feature_transform` for why L2 is not the
        default: it discards the magnitude difference that separates background and
        whitespace tiles from tissue, and costs most of the detection power.

    Attributes
    ----------
    features:
        The float32 tiles x features frame, after ``feature_transform``.
    slides, coordinates:
        Resolved context, or ``None``.
    slide_source, coordinate_source:
        How each was resolved, phrased for the report.
    notes:
        Disclosures the report must surface.

    Examples
    --------
    >>> matrix = TileMatrix(features, metadata=tile_meta)   # doctest: +SKIP
    >>> matrix.shape                                        # doctest: +SKIP
    (12000, 768)
    """

    data: pd.DataFrame
    metadata: pd.DataFrame | None = None
    slide_column: str | None = None
    coordinate_columns: tuple[str, ...] = ()
    parse_ids: bool = True
    duplicate_tiles: DuplicatePolicy = "error"
    feature_transform: FeatureTransform = "none"

    features: pd.DataFrame = field(init=False)
    slides: pd.Series | None = field(init=False, default=None)
    coordinates: pd.DataFrame | None = field(init=False, default=None)
    slide_source: str = field(init=False, default="")
    coordinate_source: str = field(init=False, default="")
    coordinate_examples: list[str] = field(init=False, default_factory=list)
    tile_norms: pd.Series = field(init=False)
    notes: list[str] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.data, pd.DataFrame):
            raise TypeError(f"TileMatrix needs a DataFrame, got {type(self.data).__name__}")
        if self.data.empty:
            raise SchemaError("the tile feature matrix is empty")

        self.features = self.data
        self._check_orientation()
        self._separate_non_feature_columns()
        self._resolve_duplicate_tiles()
        self._coerce_numeric()
        self._align_metadata()

        self.slides, self.slide_source = detect_slide_ids(
            self.features.index,
            self.metadata,
            slide_column=self.slide_column,
            parse_ids=self.parse_ids,
        )
        if self.slides is None:
            self.notes.append(
                f"{self.slide_source}, so every tile was treated as coming from one slide "
                f"(set he.slide_column to name the column holding it)"
            )
        else:
            self.notes.append(
                f"slide identity came from {self.slide_source}: "
                f"{self.slides.nunique()} slides across {len(self.features):,} tiles"
            )

        self.coordinates, self.coordinate_source, self.coordinate_examples = (
            parse_tile_coordinates(
                self.features.index,
                self.metadata,
                coordinate_columns=self.coordinate_columns,
                parse_ids=self.parse_ids,
            )
        )
        self._note_coordinates()

        # The norm is computed before any transform, because for background and
        # whitespace tiles the magnitude is itself one of the strongest artifact
        # signals -- L2-normalising must not be allowed to discard it.
        raw = self.features.to_numpy(dtype=np.float32, copy=False)
        self.tile_norms = pd.Series(
            np.sqrt(np.nansum(np.square(raw), axis=1)),
            index=self.features.index,
            name="tile_norm",
        )
        self._apply_transform()

        logger.info(
            "tile matrix: %d tiles x %d features, %s, %s",
            *self.features.shape,
            f"{self.n_slides} slide(s)" if self.slides is not None else "slide unknown",
            "with coordinates" if self.coordinates is not None else "no coordinates",
        )

    # -- Construction helpers -------------------------------------------------

    def _check_orientation(self) -> None:
        """Refuse a matrix that is obviously features x tiles.

        Rows-are-tiles is the documented contract, so this is a guard rather than an
        inference. But a transposed matrix produces a report full of plausible numbers
        describing nothing, and the asymmetry is stark enough to catch cheaply.
        """
        n_rows, n_cols = self.features.shape
        if n_cols > n_rows and n_cols > 2_000:
            raise SchemaError(
                f"this {n_rows:,}x{n_cols:,} matrix looks like features x tiles: there are "
                f"more columns than rows, and {n_cols:,} tiles is more plausible than "
                f"{n_cols:,} embedding dimensions. Rows must be tiles -- transpose it "
                f"before analysing."
            )

    def _separate_non_feature_columns(self) -> None:
        """Move non-numeric columns out of the feature block and into the metadata.

        A ``slide_id`` or ``x``/``y`` column left in the feature matrix is the most
        likely defect in a real export, and it is worse than a crash: a string column
        would be coerced to all-missing and then silently correlated against the
        embedding.
        """
        numeric = [
            column
            for column, dtype in zip(self.features.columns, self.features.dtypes, strict=True)
            if pd.api.types.is_numeric_dtype(dtype)
        ]
        if len(numeric) == self.features.shape[1]:
            return
        extra = [c for c in self.features.columns if c not in set(numeric)]
        if not numeric:
            raise SchemaError(
                "no numeric columns in the tile matrix: every column is non-numeric, so "
                "this does not look like a feature matrix"
            )
        moved = self.features[extra]
        self.features = self.features[numeric]
        self.metadata = moved if self.metadata is None else self.metadata.join(moved, how="outer")
        self.notes.append(
            f"{len(extra)} non-numeric column(s) ({', '.join(map(str, extra[:5]))}) were "
            f"moved out of the feature matrix and treated as tile metadata"
        )

    def _resolve_duplicate_tiles(self) -> None:
        """Handle repeated tile labels according to ``duplicate_tiles``.

        There is no averaging option, deliberately. Two rows sharing a tile ID are
        either two distinct tiles whose identity was lost or one tile counted twice;
        combining their embeddings would fabricate a tile that was never imaged, which
        is a different failure from the one it appears to fix.
        """
        duplicated = self.features.index.duplicated()
        if not duplicated.any():
            return

        n_extra = int(duplicated.sum())
        examples = ", ".join(str(t) for t in self.features.index[duplicated].unique()[:5])
        if self.duplicate_tiles == "error":
            raise SchemaError(
                f"{n_extra} repeated tile ID(s) (e.g. {examples}). These cannot be combined: "
                f"two rows with one tile ID are either distinct tiles that lost their "
                f"identity or one tile counted twice, and averaging their embeddings would "
                f"invent a tile that was never imaged. Set he.duplicate_tiles to 'first' or "
                f"'suffix' to proceed anyway."
            )
        if self.duplicate_tiles == "first":
            self.features = self.features[~duplicated]
            self.notes.append(
                f"{n_extra} repeated tile ID(s) were dropped, keeping the first occurrence "
                f"of each (e.g. {examples})"
            )
            return

        # "suffix": keep every row, make the labels unique.
        counts: dict[object, int] = {}
        relabelled = []
        for tile in self.features.index:
            seen = counts.get(tile, 0)
            counts[tile] = seen + 1
            relabelled.append(tile if seen == 0 else f"{tile}#{seen}")
        self.features = self.features.set_axis(pd.Index(relabelled, name=self.features.index.name))
        self.notes.append(
            f"{n_extra} repeated tile ID(s) were kept and made unique with a '#n' suffix "
            f"(e.g. {examples})"
        )

    def _coerce_numeric(self) -> None:
        """Force the feature block to float32.

        Dtypes are read positionally rather than by label lookup: a duplicated feature
        name would make ``frame[label]`` return a DataFrame, which is never a numeric
        dtype, and every duplicated dimension would be reported as unparseable.
        """
        non_numeric = [
            column
            for column, dtype in zip(self.features.columns, self.features.dtypes, strict=True)
            if not pd.api.types.is_numeric_dtype(dtype)
        ]
        if non_numeric:
            self.notes.append(
                f"{len(non_numeric)} feature column(s) were not numeric and were coerced; "
                f"unparseable entries became missing"
            )
            self.features = self.features.apply(pd.to_numeric, errors="coerce")

        duplicated = self.features.columns.duplicated()
        if duplicated.any():
            # Renamed, never aggregated: embedding dimensions are not probes of a
            # shared quantity, so combining two of them means nothing.
            relabelled = [
                f"{c}#{i}" if dup else c
                for i, (c, dup) in enumerate(zip(self.features.columns, duplicated, strict=True))
            ]
            self.features = self.features.set_axis(relabelled, axis=1)
            self.notes.append(
                f"{int(duplicated.sum())} repeated feature name(s) were made unique; unlike "
                f"tiles, embedding dimensions are not combined -- they measure different things"
            )

        if not (self.features.dtypes == np.float32).all():
            self.features = self.features.astype(np.float32)

    def _align_metadata(self) -> None:
        """Reindex metadata onto the tile axis, warning about partial coverage."""
        if self.metadata is None:
            return
        if self.metadata.index.has_duplicates:
            self.metadata = self.metadata[~self.metadata.index.duplicated()]
        shared = self.features.index.intersection(self.metadata.index)
        if len(shared) == 0:
            self.notes.append(
                "no metadata rows matched the tile labels, so slide and covariate "
                "analysis were skipped"
            )
            self.metadata = None
            return
        if len(shared) < len(self.features):
            self.notes.append(
                f"metadata covers {len(shared):,} of {len(self.features):,} tiles; the "
                f"remainder are treated as missing"
            )
        self.metadata = self.metadata.reindex(self.features.index)

    def _note_coordinates(self) -> None:
        """Record how coordinates were resolved, including the grid shape."""
        if self.coordinates is None:
            self.notes.append(
                f"{self.coordinate_source}, so the spatial analysis was skipped "
                f"(set he.coordinate_columns to name the x and y columns)"
            )
            return

        x, y = self.coordinates["x"], self.coordinates["y"]
        detail = f"coordinates came from {self.coordinate_source}"
        if self.coordinate_examples:
            # Worked examples plus the grid shape make a transposed x/y reading
            # visible to anyone who knows their own slide's aspect ratio.
            detail += (
                f"; examples: {'; '.join(self.coordinate_examples)}"
                f"; inferred grid spans {x.nunique()} x by {y.nunique()} y positions"
            )
        self.notes.append(detail)

    def _apply_transform(self) -> None:
        """Apply ``feature_transform`` to the feature block."""
        if self.feature_transform == "none":
            return

        values = self.features.to_numpy(dtype=np.float32, copy=True)
        if self.feature_transform == "l2":
            norms = np.sqrt(np.nansum(np.square(values), axis=1, keepdims=True))
            # A zero-norm tile has no direction to preserve; leave it at the origin
            # rather than dividing by zero.
            np.divide(values, np.where(norms > 0, norms, 1.0), out=values)
            self.notes.append(
                "each tile's embedding was scaled to unit L2 norm, which makes Euclidean "
                "distance equivalent to cosine similarity; the original norm is retained "
                "as 'tile_norm', because for background and whitespace tiles the magnitude "
                "is itself an artifact signal"
            )
        else:  # "standardize"
            centre = np.nanmean(values, axis=0)
            spread = np.nanstd(values, axis=0)
            np.divide(values - centre, np.where(spread > 0, spread, 1.0), out=values)
            self.notes.append(
                "each embedding dimension was standardised to zero mean and unit variance; "
                "note this gives near-dead dimensions the same influence as informative ones"
            )
        self.features = pd.DataFrame(
            values, index=self.features.index, columns=self.features.columns
        )

    # -- Shape ----------------------------------------------------------------

    @property
    def n_tiles(self) -> int:
        """Number of tiles."""
        return self.features.shape[0]

    @property
    def n_features(self) -> int:
        """Number of embedding dimensions."""
        return self.features.shape[1]

    @property
    def shape(self) -> tuple[int, int]:
        """``(tiles, features)``."""
        return self.features.shape

    @property
    def tile_ids(self) -> pd.Index:
        """Tile labels."""
        return self.features.index

    @property
    def has_slides(self) -> bool:
        """Whether a slide ID was resolved."""
        return self.slides is not None

    @property
    def has_coordinates(self) -> bool:
        """Whether tile coordinates were resolved."""
        return self.coordinates is not None

    @property
    def n_slides(self) -> int:
        """Number of distinct slides; 1 when none was resolved."""
        return 1 if self.slides is None else int(self.slides.nunique())

    def slide_labels(self) -> pd.Series:
        """Slide ID per tile, falling back to a single synthetic slide."""
        if self.slides is not None:
            return self.slides
        return pd.Series("slide", index=self.features.index, name="slide")

    def slide_sizes(self) -> pd.Series:
        """Tiles per slide, largest first."""
        return self.slide_labels().value_counts()

    @cached_property
    def values(self) -> np.ndarray:
        """The ``(tiles, features)`` matrix as float32."""
        return self.features.to_numpy(dtype=np.float32, copy=False)

    def to_dataset(self, name: str = "tiles", schema_config: SchemaConfig | None = None) -> Dataset:
        """Wrap the feature block as a generic :class:`~edapipe.core.dataset.Dataset`.

        Passes ``assume_numeric=True``: the block is numeric by construction, and
        per-column dtype probing across several hundred embedding dimensions costs
        minutes for an answer already known.
        """
        from edapipe.core.dataset import Dataset

        return Dataset(
            frame=self.features,
            name=name,
            metadata=self.metadata,
            schema_config=schema_config,
            assume_numeric=True,
        )

    def __repr__(self) -> str:
        slides = f"{self.n_slides} slide(s)" if self.has_slides else "slide unknown"
        coords = "with coordinates" if self.has_coordinates else "no coordinates"
        return (
            f"TileMatrix({self.n_tiles:,} tiles x {self.n_features:,} features, "
            f"{slides}, {coords})"
        )
