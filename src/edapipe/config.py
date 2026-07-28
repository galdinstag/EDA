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
