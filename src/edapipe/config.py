"""Configuration objects for the EDA pipeline.

Configuration is a tree of frozen dataclasses rooted at :class:`EDAConfig`. Frozen
means a config cannot drift underneath a running pipeline, which keeps a report
reproducible from the config hash recorded in its appendix.

Three ergonomics are layered on top of plain dataclasses by :class:`ConfigBase`:

``from_dict``
    Build a config from nested plain dicts, so a JSON file round-trips into a config.
``replace``
    Return a modified copy from *dotted* keys, e.g.
    ``cfg.replace(**{"correlation.max_features_dense": 8000})``. This is what the
    CLI's ``--set`` flag drives.
``to_dict`` / :meth:`EDAConfig.fingerprint`
    Serialise for the report appendix and hash for provenance.

Sub-configs also accept a plain ``dict`` in place of an instance, so the common
case stays a one-liner::

    EDAConfig(distributions={"fit_max_columns": 2000})
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Literal, Self, TypeVar

from edapipe.core.errors import ConfigError

__all__ = [
    "ConfigBase",
    "CorrelationConfig",
    "DistributionConfig",
    "EDAConfig",
    "HEConfig",
    "MRNAConfig",
    "MissingnessConfig",
    "OutlierConfig",
    "PlottingConfig",
    "ReportConfig",
    "RuntimeConfig",
    "SchemaConfig",
]

_T = TypeVar("_T", bound="ConfigBase")

CorrelationMethod = Literal["pearson", "spearman"]
ClusterDistance = Literal["one_minus_abs", "one_minus_r"]
LinkageMethod = Literal["average", "complete", "ward", "single"]
Normalization = Literal["cpm", "tpm", "log1p_cpm", "log1p_tpm", "none"]


def _nested_config_type(f: dataclasses.Field) -> type[ConfigBase] | None:
    """Return the :class:`ConfigBase` subclass a field holds, if it holds one.

    ``from __future__ import annotations`` turns ``Field.type`` into a string, so the
    annotation is useless for this check. Instead we instantiate the field's default
    factory, which is how every nested config field is declared.
    """
    factory = f.default_factory
    if factory is dataclasses.MISSING or not callable(factory):
        return None
    cls = type(factory())
    return cls if is_dataclass(cls) and issubclass(cls, ConfigBase) else None


@dataclass(frozen=True)
class ConfigBase:
    """Mixin providing dict conversion and dotted-key overrides for configs."""

    def __post_init__(self) -> None:
        """Coerce nested plain dicts and list-valued fields into their proper types.

        This is what lets ``EDAConfig(correlation={"method": "spearman"})`` work, and
        it applies at every depth because every config inherits it.
        """
        for f in fields(self):
            value = getattr(self, f.name)
            nested = _nested_config_type(f)
            if nested is not None and isinstance(value, dict):
                object.__setattr__(self, f.name, nested.from_dict(value))
            elif isinstance(value, list):
                # Tuple-typed fields tolerate lists, which is what JSON gives us.
                object.__setattr__(self, f.name, tuple(value))

    @classmethod
    def from_dict(cls: type[_T], data: dict[str, Any] | _T | None) -> _T:
        """Coerce ``data`` into an instance of ``cls``.

        Accepts ``None`` (yielding all defaults), an existing instance (returned
        as-is, since configs are immutable), or a nested mapping. Nested mappings
        are converted by :meth:`__post_init__`.

        Raises
        ------
        ConfigError
            If ``data`` contains a key that is not a field of ``cls``.
        """
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        if not isinstance(data, dict):
            raise ConfigError(f"cannot build {cls.__name__} from {type(data).__name__}")

        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ConfigError(
                f"unknown {cls.__name__} option(s): {sorted(unknown)}; "
                f"valid options are {sorted(known)}"
            )
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable nested dict of every field."""
        return dataclasses.asdict(self)  # type: ignore[call-overload]

    def replace(self, **overrides: Any) -> Self:
        """Return a copy with ``overrides`` applied; keys may be dotted paths.

        Examples
        --------
        >>> cfg = EDAConfig()
        >>> cfg.replace(**{"correlation.max_features_dense": 8000}).correlation.max_features_dense
        8000
        """
        nested: dict[str, dict[str, Any]] = {}
        flat: dict[str, Any] = {}
        for key, value in overrides.items():
            head, _, rest = key.partition(".")
            if rest:
                nested.setdefault(head, {})[rest] = value
            else:
                flat[head] = value

        valid = {f.name for f in fields(self)}
        for key in (*nested, *flat):
            if key not in valid:
                raise ConfigError(
                    f"unknown option {key!r} for {type(self).__name__}; "
                    f"valid options are {sorted(valid)}"
                )

        for head, sub_overrides in nested.items():
            current = getattr(self, head)
            if not isinstance(current, ConfigBase):
                raise ConfigError(f"{head!r} is not a nested config, cannot use a dotted key")
            flat[head] = current.replace(**sub_overrides)

        return dataclasses.replace(self, **flat)  # type: ignore[type-var]


@dataclass(frozen=True)
class RuntimeConfig(ConfigBase):
    """Execution-environment knobs shared by every step."""

    n_jobs: int = -1
    """Worker processes for embarrassingly parallel work (-1 = all cores)."""

    random_state: int = 0
    """Seed for every stochastic routine, so reports are reproducible."""

    memory_budget_gb: float | None = None
    """Cap on a single allocation. ``None`` reads ``MemAvailable`` from the OS."""

    memory_safety_factor: float = 0.6
    """Fraction of available memory a single allocation may claim."""

    progress: bool = True
    """Emit per-step progress lines to the logger."""


@dataclass(frozen=True)
class SchemaConfig(ConfigBase):
    """Thresholds governing column-type inference."""

    max_categorical_cardinality: int = 50
    """Above this many distinct values, a non-numeric column is an ID, not a category."""

    id_unique_ratio: float = 0.95
    """A non-numeric column with this unique-value fraction is treated as an identifier."""

    discrete_max_unique: int = 20
    """Integral numeric columns with at most this many distinct values are discrete."""

    discrete_unique_ratio: float = 0.05
    """...or with at most this fraction of distinct values, whichever is larger."""

    near_constant_threshold: float = 0.99
    """A column whose modal value covers this share of rows is flagged near-constant."""

    sample_rows_for_inference: int = 20_000
    """Row cap for the per-column Python inference path (object/datetime columns)."""

    infer_datetimes: bool = True
    """Attempt to parse object columns as datetimes. Costly on very wide frames."""


@dataclass(frozen=True)
class MissingnessConfig(ConfigBase):
    """Options for the missing-value analysis."""

    max_columns_cooccurrence: int = 200
    """Cap on columns entering the missingness co-occurrence matrix."""

    mcar_test: bool = True
    """Test whether one column's missingness depends on another column's value."""

    fdr_alpha: float = 0.05
    """Benjamini-Hochberg level for the MCAR-violation screen."""

    matrix_max_rows: int = 2_000
    """Rows shown in the missingness matrix figure (subsampled above this)."""


@dataclass(frozen=True)
class DistributionConfig(ConfigBase):
    """Options for distribution characterisation.

    Tier 1 (vectorised moments and normality diagnostics) always runs on every
    column. Tier 2 (maximum-likelihood family fitting) is capped, because fitting a
    dozen families per column across 20k columns costs tens of minutes and rarely
    earns its keep.
    """

    fit_families: bool = True
    """Run tier-2 MLE family fitting at all."""

    fit_max_columns: int = 500
    """Columns entering tier 2, chosen by descending variance. ``0`` means no cap."""

    fit_max_rows: int = 50_000
    """Rows subsampled per column before fitting."""

    min_observations: int = 20
    """Columns with fewer non-null values are skipped, with a note."""

    shapiro_max_n: int = 5_000
    """Shapiro-Wilk is only valid (and only meaningful) below this sample size."""

    bootstrap_gof: bool = False
    """Compute Monte-Carlo goodness-of-fit p-values. Correct, but slow."""

    bootstrap_samples: int = 199
    """Monte-Carlo replicates when ``bootstrap_gof`` is enabled."""

    normal_skew_threshold: float = 0.5
    """``|skew|`` below this contributes to the practical-normality flag."""

    normal_kurtosis_threshold: float = 1.0
    """``|excess kurtosis|`` below this contributes to the practical-normality flag."""

    normal_qq_r2_threshold: float = 0.98
    """Normal QQ-plot R-squared above this contributes to the practical-normality flag."""

    max_plot_columns: int = 24
    """Panels in the histogram / QQ grids."""


@dataclass(frozen=True)
class OutlierConfig(ConfigBase):
    """Thresholds for univariate and multivariate outlier detection."""

    z_threshold: float = 4.0
    """Classic standard-score cutoff."""

    modified_z_threshold: float = 3.5
    """Iglewicz-Hoaglin MAD-based cutoff; robust to the outliers it is looking for."""

    iqr_multiplier: float = 1.5
    """Tukey fence multiplier for `mild` outliers."""

    extreme_iqr_multiplier: float = 3.0
    """Tukey fence multiplier for `extreme` outliers."""

    multivariate: bool = True
    """Run Mahalanobis and Isolation Forest over the numeric block."""

    multivariate_max_features: int = 200
    """Top-variance features entering the multivariate detectors."""

    isolation_contamination: float | Literal["auto"] = "auto"
    """Expected outlier fraction for Isolation Forest."""

    mahalanobis_alpha: float = 0.001
    """Chi-squared tail probability defining the Mahalanobis cutoff."""

    top_records: int = 25
    """Extreme records listed in the report, ranked by aggregate outlyingness."""


@dataclass(frozen=True)
class CorrelationConfig(ConfigBase):
    """Correlation and feature-clustering options.

    The three-path design (dense / blocked / preselected) lives here. Defaults are
    tuned for a server with tens of gigabytes free; the memory guard in
    :mod:`edapipe.utils.memory` degrades them automatically on a smaller machine.
    """

    method: CorrelationMethod = "pearson"
    """Coefficient for the numeric-numeric block."""

    also_spearman: bool = True
    """Additionally compute Spearman, to expose monotone-but-nonlinear structure."""

    max_features_dense: int = 30_000
    """Above this many features the full matrix is never materialised."""

    max_features_linkage: int = 8_000
    """Feature cap for hierarchical clustering (bounded by scipy's O(p^2) condensed array)."""

    heatmap_max_features: int = 2_000
    """Heatmap rows; larger matrices are block-averaged into this many bins."""

    block_memory_mb: int = 512
    """Working-set target per matmul block in the blocked path."""

    top_k_neighbours: int = 20
    """Neighbours retained per feature in the blocked top-k path."""

    corr_threshold: float = 0.5
    """``|r|`` floor for a pair to be retained in the blocked path."""

    distance: ClusterDistance = "one_minus_abs"
    """``one_minus_abs`` treats r=-0.95 as redundant; ``one_minus_r`` keeps sign."""

    linkage_method: LinkageMethod = "average"
    """scipy linkage method for feature clustering."""

    cluster_threshold: float = 0.4
    """Cophenetic distance at which the dendrogram is cut."""

    silhouette_sweep: bool = True
    """Sweep candidate cut heights and suggest one by silhouette score."""

    mixed_type_associations: bool = True
    """Compute Cramer's V / correlation-ratio associations for categorical columns."""

    max_features_mixed: int = 100
    """Feature cap for the (quadratic, Python-level) mixed-type association matrix."""

    vif_max_features: int = 50
    """Variance-inflation factors are only computed below this width."""

    top_pairs: int = 30
    """Strongest pairs listed and plotted."""


@dataclass(frozen=True)
class PlottingConfig(ConfigBase):
    """Figure generation and embedding budget.

    The per-figure and global caps are what keep a self-contained HTML report from
    growing to hundreds of megabytes when a dataset has thousands of columns.
    """

    enabled: bool = True
    """Generate figures at all. Disable for a tables-only, fast run."""

    dpi: int = 150
    """Starting resolution; :mod:`edapipe.plotting.capture` steps down to fit the cap."""

    dpi_ladder: tuple[int, ...] = (150, 110, 80)
    """Resolutions tried in order until a figure fits ``max_figure_kb``."""

    max_figure_kb: int = 400
    """Per-figure PNG budget."""

    max_total_mb: int = 25
    """Total embedded-image budget for one report."""

    scatter_max_points: int = 5_000
    """Above this, scatter plots switch to hexbin or a stated random subsample."""

    figure_width: float = 8.0
    """Default figure width in inches."""

    figure_height: float = 4.5
    """Default figure height in inches."""

    max_series: int = 3
    """Categorical series drawn before the remainder folds into "Other"."""


@dataclass(frozen=True)
class ReportConfig(ConfigBase):
    """HTML rendering options."""

    title: str = "Exploratory Data Analysis"
    """Document title and page heading."""

    dataset_name: str | None = None
    """Shown in the header; defaults to the input filename or ``"dataset"``."""

    max_table_rows: int = 50
    """Rows rendered per table before truncation (the truncation is stated)."""

    float_format: str = "{:,.4g}"
    """Format applied to floating-point table cells."""

    embed_figures: bool = True
    """Inline figures as base64 data URIs, keeping the report a single file."""

    include_appendix: bool = True
    """Append the resolved config, package versions, and per-step timings."""

    timestamp: str | None = None
    """Override the generation timestamp; used to make test output deterministic."""


@dataclass(frozen=True)
class MRNAConfig(ConfigBase):
    """mRNA-specific options layered on top of the generic analyses."""

    orientation: Literal["auto", "samples_x_genes", "genes_x_samples"] = "auto"
    """Input layout. ``auto`` infers it and raises on genuine ambiguity."""

    duplicate_genes: Literal["auto", "sum", "mean", "first", "error"] = "auto"
    """How to collapse repeated gene labels.

    Microarray platforms map many probes to one symbol, so duplicate labels are the
    norm rather than a defect. ``auto`` sums raw counts and averages anything already
    normalised -- summing a log-scale value is meaningless, and averaging counts throws
    away depth. See :meth:`~edapipe.mrna.expression.ExpressionMatrix.collapse_duplicate_genes`.
    """

    normalization: Normalization = "log1p_cpm"
    """Transform applied before the downstream structure analyses."""

    min_count: int = 1
    """A gene must reach this count in ``min_samples`` samples to be retained."""

    min_samples: int = 3
    """Number of samples in which ``min_count`` must be met."""

    prior_count: float = 1.0
    """Pseudocount added before the log transform."""

    n_hvg: int = 2_000
    """Highly variable genes selected for PCA, clustering, and embeddings."""

    hvg_method: Literal["dispersion", "variance_stabilizing"] = "dispersion"
    """``dispersion`` bins by mean expression; ``variance_stabilizing`` follows Seurat v3."""

    n_pcs: int = 10
    """Principal components retained and tested against covariates."""

    embedding: Literal["auto", "umap", "tsne", "none"] = "auto"
    """``auto`` uses UMAP when installed and falls back to t-SNE, stating which."""

    sample_corr_method: CorrelationMethod = "spearman"
    """Coefficient for the sample-sample similarity matrix."""

    sample_outlier_z: float = 3.0
    """Modified-z cutoff on median inter-sample correlation."""

    module_distance: ClusterDistance = "one_minus_r"
    """Co-expression modules default to *signed* distance: a repressor is not a proxy."""

    min_module_size: int = 20
    """Co-expression clusters smaller than this are merged into an "unassigned" module."""

    housekeeping_genes: tuple[str, ...] = ()
    """Override the bundled housekeeping panel."""

    covariate_fdr_alpha: float = 0.05
    """Benjamini-Hochberg level across the PC-by-covariate grid."""

    variance_partition_order: tuple[str, ...] = ()
    """Term order for the sequential (Type-I) variance partition. Empty = metadata order."""


@dataclass(frozen=True)
class HEConfig(ConfigBase):
    """H&E slide-tile options: an ``(n_tiles x n_features)`` embedding matrix.

    The workload this is tuned for is tens of thousands of tiles described by a
    few hundred deep-learning features, where the question is *which tiles are
    artifacts* -- blur, pen marks, background, tissue folds. Two defaults carry most
    of the weight and are explained where they are declared: ``n_components``, which
    puts every detector in principal-component space, and ``embedding``, which is off
    because the fallback is expensive.
    """

    # --- Input interpretation
    slide_column: str | None = None
    """Metadata column holding the slide ID. ``None`` auto-detects, then falls back to
    treating every tile as belonging to one slide."""

    coordinate_columns: tuple[str, ...] = ()
    """``(x, y)`` metadata columns. Empty auto-detects, then tries the tile labels."""

    parse_ids: bool = True
    """Extract slide IDs and tile coordinates from the tile index strings when no
    metadata column supplies them."""

    duplicate_tiles: Literal["error", "first", "suffix"] = "error"
    """Repeated tile IDs cannot be combined -- averaging two embeddings fabricates a
    tile that was never imaged -- so the default refuses."""

    feature_transform: Literal["l2", "none", "standardize"] = "none"
    """Transform applied to the embedding before analysis.

    ``none`` by default, on evidence: L2-normalising costs most of the detection power.
    Artifact tiles differ from tissue in *magnitude* as well as direction -- background
    and whitespace especially -- and projecting every tile onto the unit sphere throws
    that away. Measured on the synthetic fixture, recall over planted artifacts falls
    from 0.96 to 0.34, because distance-from-centre becomes constant by construction and
    the Mahalanobis tail all but disappears.

    Nothing is lost by leaving it off: ``knn_metric="cosine"`` already gives the
    neighbour-based methods the scale-free comparison L2 was wanted for, while the
    global methods keep the magnitude. ``tile_norm`` is reported either way."""

    # --- Shared representation
    n_components: int = 50
    """Principal components every outlier detector operates in.

    This is the load-bearing default. Working in PC space rather than the raw
    embedding fixes four problems at once: Mahalanobis needs more observations than
    dimensions, so 50 components make it usable from ~52 tiles instead of ~770;
    distance-based methods lose contrast as dimensions accumulate; axis-parallel
    isolation splits one dimension at a time and is nearly useless at several hundred;
    and the working matrix shrinks by an order of magnitude."""

    scale_features: bool = False
    """Scale dimensions to unit variance before PCA. Off: embedding dimensions already
    share a scale, and scaling promotes near-dead dimensions to equal influence."""

    # --- Ensemble outlier detection
    methods: tuple[str, ...] = ("centroid", "mahalanobis", "knn", "lof", "isolation")
    """Detectors entering the consensus. Unknown names are reported and ignored.

    Leave-one-out recall over the synthetic fixture's planted artifacts: all five 0.96;
    without centroid 0.78; without Mahalanobis 0.78; without k-NN 0.79; without LOF 0.79;
    without the isolation forest 0.96.

    So four are load-bearing and the isolation forest is not. It stays in the default
    because it is the only member that is not a distance -- it fails independently of the
    rest, and may matter on data the fixture does not resemble -- but it is the first
    thing to drop if runtime matters."""

    n_neighbors: int = 20
    """Neighbours for the k-NN distance and local outlier factor."""

    knn_metric: Literal["cosine", "euclidean"] = "cosine"
    """Distance for the neighbour-based methods. Cosine is the convention for
    foundation-model embeddings and ignores magnitude."""

    knn_max_reference_tiles: int = 200_000
    """Above this, the neighbour index is fitted on a random reference subsample while
    every tile is still queried against it."""

    isolation_n_estimators: int = 200
    """Trees in the isolation forest."""

    isolation_contamination: float | Literal["auto"] = "auto"
    """Expected outlier fraction. Only affects this method's own internal cutoff, which
    the consensus deliberately does not use."""

    mahalanobis_alpha: float = 0.001
    """Chi-squared tail for the Mahalanobis reference line. A *reference*, not the flag
    rule: tile embeddings are nowhere near multivariate normal, so this cutoff
    over-flags and the decision comes from the consensus instead."""

    extreme_modified_z: float = 3.0
    """A method calls a tile extreme at this one-sided MAD-based cutoff on its own scores.

    Adaptive on purpose, and not a fixed percentile. A percentile cutoff caps how many
    tiles *can* be extreme -- at the 99th, only 1% of them -- but artifact coverage on a
    real slide ranges from a few percent to a third, most of it background. A robust
    cutoff instead follows the shape of each method's score distribution: it returns
    nothing on a clean slide and scales up on a ruined one."""

    min_methods_agreeing: int = 2
    """Methods that must independently call a tile extreme before it is flagged.

    Agreement rather than a quantile of the consensus, so that a genuinely clean slide
    can return no flagged tiles at all -- a fixed quantile would make "1% of tiles are
    outliers" true by construction. Clamped to the number of methods that ran."""

    flag_max_fraction: float = 0.10
    """Safety cap. If the rule would flag more than this share, only the worst are kept
    and the truncation is disclosed, so a degenerate embedding cannot quietly condemn
    half a slide."""

    top_tiles: int = 50
    """Worst tiles listed in the report. The exported table is never truncated."""

    # --- Slides
    per_slide_scores: bool = True
    """Add each tile's percentile *within its own slide*. Cheap, and it is the column
    to trust when staining or scanner differences dominate the embedding."""

    min_tiles_per_slide: int = 20
    """Slides smaller than this are grouped as undersized for slide-level statistics."""

    max_slide_levels: int = 50
    """Above this many slides the one-hot variance partition becomes unusably wide, so
    a correlation ratio is reported instead."""

    covariate_fdr_alpha: float = 0.05
    """Benjamini-Hochberg level across the component-by-covariate grid."""

    # --- Tile structure
    n_tile_clusters: int = 8
    """Mini-batch k-means partitions of the tiles. Hierarchical clustering is never
    used on tiles: the condensed distance array alone is quadratic in tile count."""

    tile_corr: bool = False
    """Compute an explicit tile-by-tile correlation. Off by default because the
    neighbour graph already built for the outlier score answers the same question more
    cheaply and without a subsample."""

    tile_corr_max_tiles: int = 20_000
    """Tiles sampled for the tile-by-tile correlation."""

    tile_corr_threshold: float = 0.95
    """Minimum ``|r|`` for a retained tile pair. Must stay high: tiles from one slide
    are mutually correlated, and a low floor turns the memory-bounded blocked path back
    into a full pair list."""

    tile_corr_top_k: int = 20
    """Neighbours kept per tile regardless of the threshold."""

    # --- Feature structure
    feature_distance: ClusterDistance = "one_minus_abs"
    """Embedding dimensions carry no sign semantics, so ``r = -0.9`` is as redundant
    as ``r = 0.9``."""

    feature_cluster_threshold: float = 0.4
    """Correlation-distance cut defining a redundancy group."""

    near_dead_variance_quantile: float = 0.01
    """Dimensions below this variance quantile are reported as near-dead."""

    # --- Embedding and spatial
    embedding: Literal["auto", "umap", "tsne", "none"] = "auto"
    """2-D layout of the tiles, coloured by outlier score and by cluster.

    ``auto`` prefers UMAP and falls back to t-SNE, which is a normal outcome rather than
    an error -- the report always states which was used.

    This is the most expensive figure in the report by a wide margin, and its cost is
    front-loaded in a way worth knowing about: UMAP runs through numba, so the first call
    in a process pays roughly twelve seconds of JIT compilation before doing any work.
    Measured here, that is ~12 s of compilation plus ~9 s for 3,000 tiles or ~24 s for
    10,000, against about four seconds for the whole rest of the pipeline. Being seeded
    for reproducibility also forces UMAP single-threaded. Set ``"none"`` to skip it; the
    principal-component scatter answers a coarser version of the same question for free.

    Above ``embedding_max_tiles`` a seeded subsample is used. And if ``umap-learn`` is not
    installed, the t-SNE fallback is *declined* rather than attempted past roughly twelve
    thousand tiles, because at that size it stops being slow and becomes a hang."""

    embedding_max_tiles: int = 10_000
    """Tiles sampled when an embedding is explicitly requested."""

    spatial: bool = True
    """Spatial diagnostics. Silently skipped, with a disclosure, when no tile
    coordinates could be resolved."""

    spatial_grid: int = 120
    """Bins per side for the outlier-score heatmap in slide space."""

    spatial_max_slides: int = 4
    """Heatmap panels, taken from the slides with the most flagged tiles."""

    spatial_neighbours: int = 8
    """Neighbours defining the spatial weight matrix behind Moran's I."""


@dataclass(frozen=True)
class EDAConfig(ConfigBase):
    """Root configuration for a pipeline run.

    Every field is a nested config that also accepts a plain dict, so the common
    case of tweaking one knob stays terse::

        EDAConfig(correlation={"method": "spearman"})
    """

    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    schema: SchemaConfig = field(default_factory=SchemaConfig)
    missingness: MissingnessConfig = field(default_factory=MissingnessConfig)
    distributions: DistributionConfig = field(default_factory=DistributionConfig)
    outliers: OutlierConfig = field(default_factory=OutlierConfig)
    correlation: CorrelationConfig = field(default_factory=CorrelationConfig)
    plotting: PlottingConfig = field(default_factory=PlottingConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    mrna: MRNAConfig = field(default_factory=MRNAConfig)
    he: HEConfig = field(default_factory=HEConfig)

    steps: tuple[str, ...] | None = None
    """Explicit step whitelist. ``None`` runs the default pipeline for the entry point."""

    def fingerprint(self) -> str:
        """Return a short stable hash of the whole config, for report provenance.

        The report timestamp is excluded so that two runs of the same analysis
        share a fingerprint even though their headers differ.
        """
        payload = self.to_dict()
        payload.get("report", {}).pop("timestamp", None)
        blob = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    @classmethod
    def from_json(cls, path: str) -> EDAConfig:
        """Load a config from a JSON file of nested option mappings."""
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))
