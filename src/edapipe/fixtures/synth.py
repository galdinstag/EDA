"""Synthetic datasets with known ground truth.

These exist so the tests can assert on *recovery* rather than on "it ran without
raising". Every planted property -- the missingness rate, the correlated pair, the
lognormal column, the eight-sigma outliers, the batch effect -- is documented in the
generator and asserted in the corresponding test.

They double as demo data::

    from edapipe import EDAReport
    from edapipe.fixtures.synth import mixed_frame

    EDAReport(mixed_frame()).run().save("demo.html")
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "CountMatrixTruth",
    "MixedFrameTruth",
    "TileFeaturesTruth",
    "count_matrix",
    "mixed_frame",
    "tile_features",
]


@dataclass
class MixedFrameTruth:
    """Ground truth for :func:`mixed_frame`."""

    n_rows: int
    kinds: dict[str, str] = field(default_factory=dict)
    """Expected :class:`~edapipe.core.schema.ColumnKind` value per column."""

    missing_rate: dict[str, float] = field(default_factory=dict)
    """Planted missingness fraction per column."""

    correlated_pairs: list[tuple[str, str, float]] = field(default_factory=list)
    """``(column_a, column_b, target_pearson_r)`` for deliberately correlated pairs."""

    best_family: dict[str, str] = field(default_factory=dict)
    """Distribution family the fitter should rank first, per column."""

    outlier_rows: dict[str, list[int]] = field(default_factory=dict)
    """Positional row indices holding planted extreme values, per column."""


def mixed_frame(
    n_rows: int = 600,
    seed: int = 0,
    *,
    with_truth: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, MixedFrameTruth]:
    """Build a mixed-type frame exercising every branch of the generic pipeline.

    The frame deliberately contains everything that tends to break an EDA tool:

    ==========================  =========================================================
    Column                      Why it is here
    ==========================  =========================================================
    ``height_cm``               Clean normal; the "nothing is wrong" baseline.
    ``income``                  Lognormal; AIC must prefer ``lognorm`` over ``norm``.
    ``wait_minutes``            Gamma; strictly positive, right-skewed.
    ``conversion_rate``         Beta on (0, 1); only beta-family fits are admissible.
    ``visits``                  Poisson counts; integral, low cardinality -> discrete.
    ``sensor_a`` / ``sensor_b`` Correlated at r=0.9; must land in one feature cluster.
    ``sensor_c``                Anticorrelated with ``sensor_a`` at r=-0.85.
    ``lab_value``               15% missing, and the missingness depends on ``region``
                                (missing-at-random, not MCAR) so the MCAR screen fires.
    ``contaminated``            Normal plus five planted 8-sigma outliers.
    ``zero_inflated``           70% exact zeros; MAD is 0, exercising the fallback.
    ``is_member``               Binary stored as int -- must classify binary, not count.
    ``consent``                 Binary stored as strings.
    ``region`` / ``segment``    Categorical, one balanced and one heavily skewed.
    ``patient_id``              Unique strings; must classify as an identifier.
    ``enrolled_on``             Datetimes.
    ``site_code``               Single value; must classify as constant.
    ``never_measured``          All null; must classify as empty.
    ``<script>alert(1)</script>`` A hostile column name, for the escaping test.
    ==========================  =========================================================

    Parameters
    ----------
    n_rows:
        Number of observations.
    seed:
        Seed for reproducibility.
    with_truth:
        Also return a :class:`MixedFrameTruth` describing what was planted.

    Returns
    -------
    pandas.DataFrame or (DataFrame, MixedFrameTruth)
    """
    rng = np.random.default_rng(seed)
    truth = MixedFrameTruth(n_rows=n_rows)

    data: dict[str, object] = {}

    # --- Clean continuous baselines ------------------------------------------
    data["height_cm"] = rng.normal(170, 9, n_rows)
    data["income"] = rng.lognormal(mean=10.4, sigma=0.7, size=n_rows)
    data["wait_minutes"] = rng.gamma(shape=2.5, scale=6.0, size=n_rows)
    data["conversion_rate"] = rng.beta(2.0, 5.0, n_rows)
    truth.best_family |= {"income": "lognorm", "wait_minutes": "gamma", "height_cm": "norm"}

    # --- Discrete counts ------------------------------------------------------
    data["visits"] = rng.poisson(3.0, n_rows)

    # --- A correlated block, so feature clustering has something to find -------
    base = rng.normal(0, 1, n_rows)
    data["sensor_a"] = base
    data["sensor_b"] = 0.9 * base + np.sqrt(1 - 0.9**2) * rng.normal(0, 1, n_rows)
    data["sensor_c"] = -0.85 * base + np.sqrt(1 - 0.85**2) * rng.normal(0, 1, n_rows)
    truth.correlated_pairs = [("sensor_a", "sensor_b", 0.9), ("sensor_a", "sensor_c", -0.85)]

    # --- Categoricals ---------------------------------------------------------
    region = rng.choice(["north", "south", "east", "west"], n_rows)
    data["region"] = region
    # Deliberately imbalanced: the top level covers ~85% of rows.
    data["segment"] = rng.choice(["standard", "premium", "trial"], n_rows, p=[0.85, 0.1, 0.05])
    data["is_member"] = rng.integers(0, 2, n_rows)
    data["consent"] = rng.choice(["yes", "no"], n_rows)

    # --- Missing at random: `lab_value` goes missing far more often in `north`,
    #     so a test of missingness against `region` should reject MCAR. ---------
    lab = rng.normal(50, 12, n_rows)
    p_missing = np.where(region == "north", 0.45, 0.06)
    lab_missing = rng.random(n_rows) < p_missing
    lab[lab_missing] = np.nan
    data["lab_value"] = lab
    truth.missing_rate["lab_value"] = float(lab_missing.mean())

    # --- Planted extreme outliers --------------------------------------------
    contaminated = rng.normal(0, 1, n_rows)
    outlier_rows = rng.choice(n_rows, size=5, replace=False)
    contaminated[outlier_rows] = 8.0 * np.sign(rng.normal(size=5)) * rng.uniform(1.0, 1.4, 5)
    data["contaminated"] = contaminated
    truth.outlier_rows["contaminated"] = sorted(int(i) for i in outlier_rows)

    # --- Zero inflation: MAD is exactly 0 here, exercising the fallback chain --
    zero_inflated = rng.gamma(2.0, 3.0, n_rows)
    zero_inflated[rng.random(n_rows) < 0.7] = 0.0
    data["zero_inflated"] = zero_inflated

    # --- Degenerate and non-analysable columns --------------------------------
    data["patient_id"] = [f"PT{i:06d}" for i in range(n_rows)]
    data["enrolled_on"] = pd.date_range("2023-01-01", periods=n_rows, freq="6h")
    data["site_code"] = "SITE-01"
    data["never_measured"] = np.nan

    # --- A hostile column name, so escaping is exercised by the default fixture -
    data["<script>alert(1)</script>"] = rng.normal(0, 1, n_rows)

    frame = pd.DataFrame(data)

    # A handful of exact duplicate rows, for the duplicate-detection assertion.
    frame = pd.concat([frame, frame.iloc[:4]], ignore_index=True)

    truth.n_rows = len(frame)
    truth.kinds = {
        "height_cm": "continuous",
        "income": "continuous",
        "wait_minutes": "continuous",
        "conversion_rate": "continuous",
        "visits": "discrete",
        "sensor_a": "continuous",
        "sensor_b": "continuous",
        "sensor_c": "continuous",
        "region": "categorical",
        "segment": "categorical",
        "is_member": "binary",
        "consent": "binary",
        "lab_value": "continuous",
        "contaminated": "continuous",
        "zero_inflated": "continuous",
        "patient_id": "id",
        "enrolled_on": "datetime",
        "site_code": "constant",
        "never_measured": "empty",
    }

    return (frame, truth) if with_truth else frame


@dataclass
class CountMatrixTruth:
    """Ground truth for :func:`count_matrix`."""

    sample_names: list[str] = field(default_factory=list)
    gene_names: list[str] = field(default_factory=list)
    hvg: list[str] = field(default_factory=list)
    """Genes given deliberately inflated dispersion; HVG selection must recover them."""

    batch_genes: list[str] = field(default_factory=list)
    """Genes carrying the planted batch effect."""

    outlier_samples: list[str] = field(default_factory=list)
    """Samples given a degraded expression profile."""

    housekeeping: list[str] = field(default_factory=list)
    """Genes given deliberately stable expression."""

    module_genes: dict[str, list[str]] = field(default_factory=dict)
    """Co-expressed gene modules driven by a shared latent factor."""


def count_matrix(
    n_samples: int = 60,
    n_genes: int = 800,
    seed: int = 0,
    *,
    orientation: str = "genes_x_samples",
    with_truth: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame] | tuple[pd.DataFrame, pd.DataFrame, CountMatrixTruth]:
    """Build a synthetic RNA-seq count matrix with sample metadata.

    Counts are negative-binomially distributed around a gene-specific mean, with a
    log-normal library-size factor per sample -- the standard generative picture for
    bulk RNA-seq, and enough structure for the mRNA pipeline to have real work to do.

    Planted structure, all recorded in the returned :class:`CountMatrixTruth`:

    * **Batch effect** -- ``batch`` in the metadata shifts 120 genes by ~1.6-fold.
      PC1 should associate with ``batch`` at a small q-value.
    * **Co-expression modules** -- three groups of 40 genes each driven by a shared
      latent factor, which module clustering should recover.
    * **Highly variable genes** -- 60 genes given inflated dispersion.
    * **Housekeeping genes** -- 20 genes with high mean and low variance.
    * **Outlier samples** -- 3 samples with compressed dynamic range and low depth.
    * **A shuffled covariate** -- ``random_label``, associated with nothing. Any
      analysis that reports it as significant has a false-positive problem.

    Parameters
    ----------
    n_samples, n_genes:
        Matrix dimensions.
    seed:
        Seed for reproducibility.
    orientation:
        ``"genes_x_samples"`` (the layout most pipelines emit) or
        ``"samples_x_genes"``.
    with_truth:
        Also return the :class:`CountMatrixTruth`.

    Returns
    -------
    counts, metadata[, truth]
        ``counts`` in the requested orientation; ``metadata`` indexed by sample.
    """
    rng = np.random.default_rng(seed)
    truth = CountMatrixTruth()

    samples = [f"S{i:03d}" for i in range(n_samples)]
    genes = [f"ENSG{i:08d}" for i in range(n_genes)]
    truth.sample_names, truth.gene_names = samples, genes

    # Gene baseline expression: log-normal, the usual heavy-tailed shape where a few
    # genes dominate the library.
    log_mean = rng.normal(2.0, 1.8, n_genes)
    dispersion = np.clip(0.15 + 1.6 / np.exp(log_mean), 0.05, 3.0)

    # --- Planted highly variable genes ---------------------------------------
    hvg_index = rng.choice(n_genes, size=60, replace=False)
    dispersion[hvg_index] *= 6.0
    truth.hvg = [genes[i] for i in sorted(hvg_index)]

    # --- Planted housekeeping genes: high and stable --------------------------
    hk_index = rng.choice(np.setdiff1d(np.arange(n_genes), hvg_index), size=20, replace=False)
    log_mean[hk_index] = 6.5
    dispersion[hk_index] = 0.04
    truth.housekeeping = [genes[i] for i in sorted(hk_index)]

    # --- Sample-level design --------------------------------------------------
    batch = rng.choice(["A", "B"], n_samples)
    condition = rng.choice(["control", "treated"], n_samples)
    age = rng.normal(55, 12, n_samples)
    library_factor = rng.lognormal(0.0, 0.35, n_samples)

    # Latent factors driving the co-expression modules.
    module_factors = rng.normal(0, 1, size=(3, n_samples))
    remaining = np.setdiff1d(np.arange(n_genes), np.concatenate([hvg_index, hk_index]))
    module_index = rng.choice(remaining, size=120, replace=False).reshape(3, 40)
    for m in range(3):
        truth.module_genes[f"module_{m + 1}"] = [genes[i] for i in sorted(module_index[m])]

    # Genes carrying the batch effect. Deliberately a strong, broad effect: the point
    # of this fixture is to verify that the covariate screen *finds* a batch effect,
    # so it must be one that survives FDR correction across the full PC-by-covariate
    # grid at this sample size. A subtle effect would make the test assert nothing.
    batch_index = rng.choice(remaining, size=n_genes // 3, replace=False)
    truth.batch_genes = [genes[i] for i in sorted(batch_index)]

    # --- Assemble the log-mean matrix, then sample counts ---------------------
    log_mu = np.tile(log_mean[:, None], (1, n_samples))
    log_mu += np.log(library_factor)[None, :]
    log_mu[batch_index, :] += np.where(batch == "B", 1.4, 0.0)[None, :]
    for m in range(3):
        loading = rng.uniform(0.6, 1.1, size=len(module_index[m]))
        log_mu[module_index[m], :] += loading[:, None] * module_factors[m][None, :]

    # --- Outlier samples: shallow and compressed ------------------------------
    # Corrupted enough to be caught by the sample-similarity screen, but not so
    # corrupted that they dominate the leading principal components -- which would
    # bury the batch effect this fixture also plants and make the covariate test
    # vacuous.
    outlier_index = rng.choice(n_samples, size=3, replace=False)
    truth.outlier_samples = [samples[i] for i in sorted(outlier_index)]
    log_mu[:, outlier_index] = 0.55 * log_mu[:, outlier_index] + rng.normal(
        0, 0.8, size=(n_genes, len(outlier_index))
    )

    mu = np.exp(np.clip(log_mu, -5, 12))
    # NumPy parameterises the negative binomial by (successes n, probability p);
    # converting from (mean mu, dispersion phi) gives n = 1/phi, p = n / (n + mu).
    size = 1.0 / dispersion[:, None]
    prob = size / (size + mu)
    counts = rng.negative_binomial(size, prob).astype(np.int64)

    # A hard zero floor for genes that are simply not expressed in this tissue.
    silent = rng.choice(n_genes, size=n_genes // 12, replace=False)
    counts[silent, :] = 0

    frame = pd.DataFrame(counts, index=genes, columns=samples)
    if orientation == "samples_x_genes":
        frame = frame.T
    elif orientation != "genes_x_samples":
        raise ValueError(f"orientation must be genes_x_samples or samples_x_genes, got {orientation!r}")

    metadata = pd.DataFrame(
        {
            "batch": batch,
            "condition": condition,
            "age": age,
            "library_factor": library_factor,
            # Associated with nothing: the negative control for the covariate screen.
            "random_label": rng.permutation(np.repeat(["x", "y"], n_samples // 2 + 1)[:n_samples]),
        },
        index=samples,
    )

    return (frame, metadata, truth) if with_truth else (frame, metadata)


@dataclass
class TileFeaturesTruth:
    """Ground truth for :func:`tile_features`."""

    tile_ids: list[str] = field(default_factory=list)
    slide_ids: list[str] = field(default_factory=list)

    blur_tiles: list[str] = field(default_factory=list)
    """Tiles collapsed toward the global centroid with reduced variance: the blur
    signature. The easiest artifact class, and the one any working detector must find."""

    background_tiles: list[str] = field(default_factory=list)
    """Whitespace tiles: a tight cluster at its own centroid with a small norm.
    Because they form a *cluster*, a global distance sees a legitimate minor mode --
    these are what the local method is in the ensemble for."""

    pen_tiles: list[str] = field(default_factory=list)
    """Pen-mark tiles: a large offset on a handful of dimensions only. Each individual
    dimension stays inside its own distribution, so this is the class that justifies
    multivariate detection over any per-dimension rule."""

    fold_region_tiles: list[str] = field(default_factory=list)
    """A spatially *contiguous* rectangle of corrupted tiles on one slide, the way a
    tissue fold or pen stroke actually appears. Moran's I must call this clustered."""

    scattered_artifact_tiles: list[str] = field(default_factory=list)
    """Corrupted tiles at random positions on a *different* slide: the spatial negative
    control. Moran's I must not call this clustered."""

    batch_slide: str = ""
    """A slide given a global embedding offset -- a whole-slide staining or scanner
    effect. It must be found as a slide-level effect *without* its ordinary tiles being
    individually flagged, which is what within-slide scoring exists to achieve."""

    clean_slide: str = ""
    """A slide with no planted artifacts. The false-positive ceiling is measured here;
    without it a detector that flags everything would pass a recall test."""

    tissue_clusters: dict[str, list[str]] = field(default_factory=dict)
    """Tiles drawn from each latent tissue type. Tile clustering should recover them."""

    dead_dimensions: list[str] = field(default_factory=list)
    """Embedding dimensions given near-zero variance; must be reported as near-dead."""

    random_metadata_column: str = "random_label"
    """Associated with nothing. Any analysis reporting it as significant has a
    false-positive problem."""

    @property
    def artifact_tiles(self) -> list[str]:
        """Every planted artifact tile, deduplicated, in a stable order."""
        seen: dict[str, None] = {}
        for group in (
            self.blur_tiles,
            self.background_tiles,
            self.pen_tiles,
            self.fold_region_tiles,
            self.scattered_artifact_tiles,
        ):
            for tile in group:
                seen.setdefault(tile, None)
        return list(seen)


def tile_features(
    n_tiles: int = 3_000,
    n_features: int = 128,
    n_slides: int = 4,
    seed: int = 0,
    *,
    tile_id_style: str = "coords",
    with_truth: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame] | tuple[pd.DataFrame, pd.DataFrame, TileFeaturesTruth]:
    """Build a synthetic H&E tile-embedding matrix with per-tile metadata.

    Each tile's embedding is a noisy linear mixture of a few latent tissue factors.
    That is the structurally honest picture: a real foundation-model embedding has far
    lower effective rank than its nominal dimension, and detection behaves differently
    on low-rank data than on isotropic noise.

    Tiles are laid out on a per-slide rectangular grid, so coordinates are real rather
    than decorative and a spatially contiguous artifact can be planted.

    Planted structure, all recorded in the returned :class:`TileFeaturesTruth`:

    * **Three artifact classes** -- blur (collapsed toward the centroid), background
      (a tight cluster of its own), and pen marks (a few dimensions shifted hard).
      Each is designed to be caught by a different member of the ensemble.
    * **A contiguous fold region** on one slide, and **scattered artifacts** on
      another, so "clustered" and "not clustered" can both be asserted in one run.
    * **A batch slide** with a global offset, plus a **clean slide** with nothing
      planted, which is where the false-positive rate is measured.
    * **Near-dead dimensions** with almost no variance.
    * **A shuffled covariate** -- ``random_label``, associated with nothing.

    Parameters
    ----------
    n_tiles, n_features, n_slides:
        Matrix dimensions and cohort size. The default 128 features keeps the test
        suite fast; real embeddings are 768-2048 wide and are exercised separately.
    seed:
        Seed for reproducibility.
    tile_id_style:
        How tile labels encode position, which selects the parsing branch under test.
        ``"coords"`` gives ``slide1_x1280_y2560``, ``"grid"`` gives the ambiguous
        ``slide1_12_34``, and ``"opaque"`` gives ``tile_00001`` -- no position at all,
        so the spatial analysis must skip and say so.
    with_truth:
        Also return the :class:`TileFeaturesTruth`.

    Returns
    -------
    features, metadata[, truth]
        ``features`` is tiles x embedding dimensions; ``metadata`` is indexed by tile.
    """
    rng = np.random.default_rng(seed)
    truth = TileFeaturesTruth()

    if tile_id_style not in {"coords", "grid", "opaque"}:
        raise ValueError(
            f"tile_id_style must be 'coords', 'grid', or 'opaque', got {tile_id_style!r}"
        )

    slides = [f"slide{i + 1}" for i in range(n_slides)]
    truth.batch_slide = slides[-1]
    truth.clean_slide = slides[0]

    # --- Layout: a near-square grid per slide, so a contiguous region is meaningful.
    per_slide = n_tiles // n_slides
    grid_width = max(2, int(np.ceil(np.sqrt(per_slide))))

    slide_of: list[str] = []
    grid_x: list[int] = []
    grid_y: list[int] = []
    for slide in slides:
        for position in range(per_slide):
            slide_of.append(slide)
            grid_x.append(position % grid_width)
            grid_y.append(position // grid_width)
    n_tiles = len(slide_of)  # exact after the per-slide split

    # --- Tile labels. The style decides which coordinate-parsing branch is exercised.
    if tile_id_style == "coords":
        tiles = [
            f"{s}_x{x * 256}_y{y * 256}" for s, x, y in zip(slide_of, grid_x, grid_y, strict=True)
        ]
    elif tile_id_style == "grid":
        tiles = [f"{s}_{x}_{y}" for s, x, y in zip(slide_of, grid_x, grid_y, strict=True)]
    else:
        tiles = [f"tile_{i:05d}" for i in range(n_tiles)]
    truth.tile_ids = list(tiles)
    truth.slide_ids = list(slide_of)

    dimensions = [f"f{i:04d}" for i in range(n_features)]

    # --- Latent tissue factors. Three types, unequal proportions, each with its own
    #     loading vector: this is what gives the embedding its low effective rank.
    n_types = 3
    type_of = rng.choice(n_types, size=n_tiles, p=[0.5, 0.3, 0.2])
    loadings = rng.normal(0.0, 1.0, size=(n_types, n_features))
    centres = rng.normal(0.0, 2.0, size=(n_types, n_features))

    values = centres[type_of] + loadings[type_of] * rng.normal(
        0.0, 1.0, size=(n_tiles, 1)
    ) + rng.normal(0.0, 0.35, size=(n_tiles, n_features))

    for kind in range(n_types):
        member = [tiles[i] for i in np.flatnonzero(type_of == kind)]
        truth.tissue_clusters[f"tissue_{kind}"] = member

    position = {tile: i for i, tile in enumerate(tiles)}
    slide_rows = {slide: np.flatnonzero(np.asarray(slide_of) == slide) for slide in slides}

    # Artifacts are never planted on the clean slide -- it is the control.
    eligible = np.concatenate([slide_rows[s] for s in slides if s != truth.clean_slide])

    def _take(pool: np.ndarray, count: int, exclude: set[int]) -> np.ndarray:
        available = np.array([i for i in pool if i not in exclude], dtype=int)
        count = min(count, len(available))
        return rng.choice(available, size=count, replace=False) if count else available[:0]

    used: set[int] = set()
    global_centre = values.mean(axis=0)

    # --- Blur: collapsed toward the global centroid, variance crushed. Ends up in a
    #     region of feature space no real tissue occupies.
    blur = _take(eligible, max(4, n_tiles // 120), used)
    values[blur] = global_centre + 0.08 * (values[blur] - global_centre)
    used.update(blur.tolist())
    truth.blur_tiles = [tiles[i] for i in blur]

    # --- Background: a tight cluster at its own remote centroid with a small norm.
    background = _take(eligible, max(4, n_tiles // 120), used)
    background_centre = global_centre + rng.normal(0.0, 1.0, size=n_features) * 9.0
    values[background] = background_centre + rng.normal(
        0.0, 0.12, size=(len(background), n_features)
    )
    used.update(background.tolist())
    truth.background_tiles = [tiles[i] for i in background]

    # --- Pen marks: a hard shift on a few dimensions only.
    pen = _take(eligible, max(4, n_tiles // 150), used)
    pen_dims = rng.choice(n_features, size=max(3, n_features // 40), replace=False)
    values[np.ix_(pen, pen_dims)] += rng.normal(14.0, 1.0, size=(len(pen), len(pen_dims)))
    used.update(pen.tolist())
    truth.pen_tiles = [tiles[i] for i in pen]

    # --- A contiguous fold region on one slide, and scattered artifacts on another.
    #     Both are corrupted the same way, so only their *geometry* differs and the
    #     spatial test cannot be passed by accident.
    fold_slide = slides[1] if n_slides > 1 else slides[0]
    scatter_slide = slides[2] if n_slides > 2 else fold_slide

    def _corrupt(rows: np.ndarray) -> None:
        values[rows] += rng.normal(0.0, 1.0, size=n_features) * 7.0
        values[rows] += rng.normal(0.0, 0.4, size=(len(rows), n_features))

    fold_rows = [
        position[tiles[i]]
        for i in slide_rows[fold_slide]
        if 3 <= grid_x[i] < 3 + max(3, grid_width // 5)
        and 3 <= grid_y[i] < 3 + max(3, grid_width // 5)
    ]
    fold_rows = np.array([i for i in fold_rows if i not in used], dtype=int)
    if len(fold_rows):
        _corrupt(fold_rows)
        used.update(fold_rows.tolist())
    truth.fold_region_tiles = [tiles[i] for i in fold_rows]

    scattered = _take(slide_rows[scatter_slide], len(fold_rows) or 8, used)
    if len(scattered):
        _corrupt(scattered)
        used.update(scattered.tolist())
    truth.scattered_artifact_tiles = [tiles[i] for i in scattered]

    # --- Whole-slide batch effect: every tile on one slide shifted together. Strong
    #     enough to survive FDR across the PC grid -- a subtle one makes the test
    #     assert nothing -- but a uniform shift, so no single tile stands out locally.
    values[slide_rows[truth.batch_slide]] += rng.normal(0.0, 1.0, size=n_features) * 3.0

    # --- Near-dead dimensions, which a real embedding usually has a few of.
    dead = rng.choice(n_features, size=min(8, n_features // 8), replace=False)
    values[:, dead] = 0.5 + rng.normal(0.0, 1e-4, size=(n_tiles, len(dead)))
    truth.dead_dimensions = [dimensions[i] for i in sorted(dead)]

    features = pd.DataFrame(values.astype(np.float32), index=tiles, columns=dimensions)
    features.index.name = "tile_id"

    metadata = pd.DataFrame(
        {
            "slide_id": slide_of,
            "x": [x * 256 for x in grid_x],
            "y": [y * 256 for y in grid_y],
            "tissue_type": [f"tissue_{t}" for t in type_of],
            # Shuffled independently of everything above: the false-positive control.
            truth.random_metadata_column: rng.permutation(
                ["a", "b", "c"] * (n_tiles // 3 + 1)
            )[:n_tiles],
        },
        index=tiles,
    )
    metadata.index.name = "tile_id"

    return (features, metadata, truth) if with_truth else (features, metadata)
