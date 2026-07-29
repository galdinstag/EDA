# edapipe

Exploratory data analysis as a pipeline, not a notebook. Point it at a matrix and it
produces a single self-contained HTML report: data quality, distributional shape,
outliers, correlation structure, and — for RNA-seq — expression QC, sample QC, gene
modules, and batch effects. For H&E slide tile embeddings it finds the artifact tiles
and exports a score you can filter on.

```python
from edapipe import EDAReport

EDAReport(df).run().save("report.html")
```

```python
from edapipe import MRNAReport

MRNAReport(counts, metadata=samples).run().save("mrna_report.html")
```

```python
from edapipe import HEReport

report = HEReport(tile_features, metadata=tiles).run()
report.save("he_report.html")
report.save_scores("tile_scores.csv")     # every tile, with its outlier score
```

The report is one file. CSS inlined, figures embedded as base64 — email it, archive
it, open it on a machine with no network.

---

## Install

Requires Python 3.11+. Dependencies are managed with [uv](https://docs.astral.sh/uv/).

```bash
uv python install 3.11
uv sync --extra dev          # creates .venv/, resolves, writes uv.lock
uv run pytest                # no activation needed
```

UMAP is optional (`uv sync --extra umap`). Without it the sample-QC and tile embeddings
fall back to t-SNE and say so in the figure title. The extra pins `numba>=0.66`: numba's
NumPy support lags NumPy's own releases, and without a floor the resolver backtracks to a
numba that refuses to build on any Python past 3.9 — an opaque failure far from its cause.

The tile embedding is the most expensive figure in the H&E report by a wide margin. UMAP
runs through numba, so the first call in a process pays ~12 s of JIT compilation before
any work; after that it is ~9 s for 3,000 tiles and ~24 s for 10,000, against ~4 s for the
whole rest of the pipeline. Being seeded for reproducibility also forces it
single-threaded. Skip it with `--set he.embedding=none`.

Try it with no data of your own:

```bash
uv run edapipe demo -o demo.html
uv run edapipe demo --kind mrna -o demo-mrna.html
uv run edapipe demo --kind he -o demo-he.html
```

[examples/](examples/) holds a 20-tile, 3-slide H&E input you can read in a terminal, with
[a walkthrough](examples/README.md) of what is planted in it and which column to filter on:

```bash
uv run edapipe he examples/tile_features.csv --metadata examples/tile_metadata.csv -o he.html
```

---

## What the report contains

### Generic — any matrix

| Section | Answers |
|---|---|
| **Overview** | How many variables of each type (continuous, discrete, binary, categorical, datetime, constant, identifier, empty); missing-value rates; duplicate rows; near-constant columns; per-column zero/negative/infinite counts |
| **Missing values** | Per-column and per-row missingness; which columns go missing *together* (φ co-occurrence); whether missingness depends on other observed variables — i.e. whether complete-case analysis would be **biased** rather than merely smaller |
| **Distributions** | Skewness, excess kurtosis, QQ R², and normality tests for every column; maximum-likelihood fits of every admissible family (normal, lognormal, gamma, beta, Weibull, Poisson, negative binomial, …) ranked by AIC |
| **Outliers** | Four univariate rules side by side (z, MAD-based modified z, Tukey fences, percentile) plus Mahalanobis distance and isolation forest; the specific extreme *records*, ranked, with the column that drove each |
| **Correlation** | Pearson and Spearman; strongest pairs with scatter plots; where the two disagree (monotone but non-linear) |
| **Feature groups** | Hierarchical clustering on correlation distance, one representative per redundant group, VIF for narrow data |

### mRNA-specific

| Section | Answers |
|---|---|
| **Filtering & normalisation** | How the matrix was read; whether duplicate gene labels were collapsed and how; what the detection filter removed; CPM/TPM/log2 transform actually applied |
| **Expression QC** | Library size, genes detected, zero fraction, top-expressed genes, mean-variance (overdispersion) trend |
| **Gene structure** | Highly variable genes; housekeeping-gene stability as a normalisation control; co-expression modules with eigengenes and module-trait correlations |
| **Sample QC** | Sample-sample correlation, PCA, UMAP/t-SNE, outlying samples |
| **Covariate effects** | Every PC tested against every covariate (FDR-corrected); two-tier variance partition |

### H&E-specific

Input is `(tiles × features)`: one row per 256×256px patch, one column per dimension of a
foundation-model embedding (CTransPath = 768). The question is which tiles are artifacts.

| Section | Answers |
|---|---|
| **Tile matrix** | How slide identity and tile coordinates were resolved; the principal-component space everything else runs in; effective dimensionality |
| **Outlier tiles** | A continuous 0–1 score per tile from five multivariate detectors, which method drove each tile, and the ranked worst tiles |
| **Tile clusters** | Groups of similar tiles, so a whole *class* of bad tiles is visible as a class; each cluster's score and slide concentration |
| **Spatial** | Whether flagged tiles form a contiguous region (a pen mark, fold, or focus band — mask the area) or are scattered (borderline individual tiles) |
| **Slide effects** | Whether the embedding is describing tissue or staining: every PC against slide identity, FDR-corrected, plus whole-slide outliers |
| **Embedding structure** | How much of the 768 dimensions is independent information, and which are near-dead |

---

## Design decisions worth knowing

These shape what the numbers mean, so they are stated in the report too.

**Normality is judged by effect size, not p-values.** At n = 30,000 every normality
test rejects on departures far too small to affect anything. The report leads with
skewness, excess kurtosis, and QQ R², and derives a *practical normality* flag from
thresholds on those. The formal tests appear as supporting detail.

**`ks_p_naive` is named that on purpose.** The Kolmogorov–Smirnov test assumes the
distribution parameters were known in advance; estimating them from the same data
makes the fit look better than it is. Enable `distributions.bootstrap_gof` for
correctly calibrated Monte-Carlo p-values.

**Nested families are broken by parsimony.** The exponential is a gamma with shape 1;
the Poisson is a negative binomial without overdispersion. The richer model can always
match the simpler one's likelihood, so within 2 AIC units the simpler family wins and
the alternatives are listed as ties.

**Clustering distance differs between the two pipelines, deliberately.** The generic
path uses `1 − |r|`: for redundancy, `r = −0.95` *is* the same information. The mRNA
module path uses signed distance, because a gene and its repressor are biologically
distinct and should not be merged.

**Variance partition is reported in two labelled tiers.** *Marginal* R² per covariate
can sum past 100% — that overlap is exactly what confounding looks like. *Sequential*
(Type-I) shares are a true partition but depend on term order. Collapsing these into
one number is how a confounded design gets mistaken for a clean one.

**Outlier tiles are flagged by agreement, never by fraction.** Five detectors run — a
plain centroid distance, Mahalanobis, k-NN distance, LOF, and an isolation forest — and a
tile is flagged only when at least two independently place it beyond a robust cutoff on
their *own* scores. Two tempting alternatives were measured and rejected: cutting the
consensus at a fixed quantile makes "the worst 1% are outliers" true by construction on a
pristine cohort as much as a ruined one, and each detector's built-in cutoff is derived
from a `contamination` parameter, so it flags a preset share whatever it is shown. The
consequence is that a clean cohort reports *no* outlier tiles, which is an answer a QC
tool has to be able to give.

**The tile ensemble runs in principal-component space.** Every multivariate detector
degrades in high dimensions, each differently: Mahalanobis needs more tiles than
dimensions, neighbour distances lose contrast, axis-parallel isolation is near-useless at
several hundred. Reducing first fixes all three at once, and it is why Mahalanobis is
available at all below ~770 tiles on a 768-dimensional embedding.

**Four of the five detectors are load-bearing; the isolation forest is not.** Measured by
leave-one-out on the synthetic fixture, recall over planted artifacts:

| ensemble | recall |
|---|---|
| all five | 0.96 |
| without centroid distance | 0.78 |
| without Mahalanobis | 0.78 |
| without k-NN distance | 0.79 |
| without LOF | 0.79 |
| **without isolation forest** | **0.96** |

So the crude centroid distance earns its place: a large dense clump of background tiles
inflates the covariance that Mahalanobis then divides by, hiding behind variance it
created itself, and a plain distance has nothing to be masked by. The isolation forest,
on the other hand, contributes nothing measurable here. It is kept because it is the only
member that is structurally unlike the others — axis-parallel splits rather than a
distance — so it fails independently and may matter on real data the fixture does not
resemble. It is also the first thing to drop for runtime:
`--set he.methods='["centroid","mahalanobis","knn","lof"]'`.

**H&E embeddings are not L2-normalised by default.** Normalising is superficially
attractive — it turns Euclidean distance into cosine — but it projects every tile onto the
unit sphere, which makes distance-from-centre constant by construction. Measured on the
synthetic fixture, that alone drops recall over planted artifacts from 0.96 to 0.34, since
background and whitespace tiles differ from tissue in magnitude as much as direction.
`he.knn_metric="cosine"` gives the scale-free neighbours instead, and `tile_norm` is
reported either way.

**Every screen is FDR-corrected.** The missingness screen, the PC-by-covariate grid,
and module-trait tests each run hundreds to thousands of tests. Only q-values are
reported.

**Matrix orientation is inferred from evidence, or it raises.** Genes × samples and
samples × genes both occur in the wild and a wrong guess produces a plausible,
meaningless report. `ExpressionMatrix` weighs metadata overlap, then identifier
patterns, then housekeeping-gene overlap, then shape — and raises `SchemaError` when
none of it decides. Metadata supplied as covariates × samples — the usual GEO
layout — is detected the same way and transposed, because the alternative is an
empty covariate section rather than an error.

**Duplicate gene labels are aggregated by measurement type.** Microarray platforms map
many probes to one symbol, so repeated labels are normal input, not corruption. Raw
counts **sum** — two probes captured two portions of one gene's reads, and averaging
would halve its depth. Anything already normalised **averages** — CPM, TPM, log-scale
and intensities are per-unit quantities, and summing them would make a gene's
expression depend on how many probes the platform carried. `mrna.duplicate_genes`
overrides the choice or refuses outright. Duplicate *sample* labels always raise:
they are either distinct samples that lost their identity or one sample counted
twice, and combining them would fabricate a replicate.

---

## Scale

Designed for matrices up to ~30,000 features. The correlation matrix is quadratic —
30,000 × 30,000 float32 is 3.35 GiB — so there are two paths, and the report always
states which was used:

- **Dense** (`p ≤ correlation.max_features_dense`, default 30,000): one standardised
  matmul, checked against the real memory budget *before* allocating.
- **Blocked**: computed one column-block at a time and never materialised, keeping
  only pairs above a threshold plus each feature's top-k neighbours.

Both paths return **identical** pairs; only the memory differs. Measured on a 2,000 ×
30,000 matrix: 36 s at **1.21 GiB** peak, against the 3.35 GiB the dense matrix alone
would occupy.

The memory guard reads `MemAvailable` from the OS, so the same defaults use the dense
path on a large server and degrade to the blocked path on a laptop rather than getting
OOM-killed. When it does refuse, the exception names the config knob to change.

Hierarchical clustering is capped separately (`max_features_linkage`, default 8,000):
that limit is SciPy's `O(p²)` condensed distance array and superlinear runtime, not
RAM. Every cap is disclosed in the report's method notes.

---

## Configuration

Nested frozen dataclasses. Sub-configs accept plain dicts, and dotted keys work
everywhere:

```python
from edapipe import EDAConfig, EDAReport

config = EDAConfig(
    distributions={"fit_max_columns": 2000, "bootstrap_gof": True},
    correlation={"method": "spearman", "distance": "one_minus_r"},
    plotting={"max_total_mb": 50},
)
EDAReport(df, config=config).run().save("report.html")

config.replace(**{"correlation.max_features_dense": 8000})   # returns a copy
```

Every knob is reachable from the shell without a dedicated flag:

```bash
uv run edapipe run data.csv -o report.html --set distributions.fit_max_columns=2000
uv run edapipe mrna counts.tsv --metadata samples.csv -o mrna.html
uv run edapipe run data.csv --no-plots          # tables only, much faster
uv run edapipe he tiles.parquet --metadata tiles.csv --scores-csv scores.csv
```

The full resolved config, package versions, and per-step timings are recorded in the
report appendix, alongside a config fingerprint.

---

## Using the results programmatically

The report is for reading; the result object is for computing with.

```python
result = EDAReport(df).run()

result.summary()                                   # one row per step
result.findings                                    # every issue, most severe first
result.table("correlation", "top_pairs")           # any table as a DataFrame
result.artifact("feature_clusters.clusters")       # fitted objects
result.failed_steps                                # [] on a clean run
result.save_scores("tile_scores.csv")              # a per-row score table, in full
```

`save_scores` reads the published artifact rather than the rendered table, so the export
covers every row. Report tables are truncated for display, and silently exporting the 50
tiles a reader can see out of 50,000 scored would defeat the purpose of the file.

A step that raises becomes a failed section carrying the traceback as a critical
finding — one broken analysis never costs you the whole report.

---

## Extending it

Implement `analyse` and the section appears. No renderer changes:

```python
from edapipe.core.analyzer import BaseAnalyzer
from edapipe.core.pipeline import Pipeline, default_steps

class MyAnalyzer(BaseAnalyzer):
    name, title = "my_check", "My check"

    def analyse(self, dataset, ctx):
        result = self.new_result()
        result.add_table("counts", dataset.frame.describe())
        result.add_finding("warning", "something worth knowing")
        return result

Pipeline(steps=[*default_steps(), MyAnalyzer()]).run(dataset)
```

Plotters are separate from analyzers, so `plot_correlation_heatmap(corr)` works
standalone in a notebook and every analysis can run headless with
`plotting.enabled=False`.

---

## Project layout

```
src/edapipe/
├── config.py        # frozen dataclass config tree, dotted-key overrides
├── cli.py           # run / mrna / demo
├── core/            # schema inference, Dataset, Analyzer protocol, Pipeline, results
├── stats/           # moments, normality, MLE fitting, outlier rules, blocked
│                    #   correlation, clustering, associations, FDR, linear models
├── analysis/        # the six generic analyzers
├── mrna/            # ExpressionMatrix, normalisation, HVG, the four mRNA analyzers
├── he/              # TileMatrix, the outlier ensemble, the six H&E analyzers
├── plotting/        # theme, figure capture + budget, primitives, per-analysis plots
├── report/          # Jinja2 renderer and templates
└── fixtures/        # synthetic data with documented ground truth
```

---

## Tests

```bash
uv run pytest                    # fast suite
uv run pytest -m slow -s         # scale benchmarks, with timings
uv run ruff check src tests
```

Tests assert **recovery of known ground truth**, not merely that code runs. The
synthetic fixtures plant a 15% missingness rate that depends on another column,
correlated pairs at r = 0.9 and −0.85, a lognormal column, five 8σ outliers, a
zero-inflated column that forces the MAD fallback, a batch effect, co-expression
modules, and three degraded samples. The suite checks each is recovered — and that a
deliberately shuffled covariate is **not** reported as significant.

Also enforced: library code never imports `pyplot` (checked by AST over the source
tree), hostile column names and cell values are escaped, embedded PNGs are
byte-identical across runs, and the blocked and dense correlation paths agree exactly.

---

## Notes and limitations

- Figures are static PNGs and the report is **light mode only**. A dark variant would
  need the figures re-rendered against a dark surface with a separately validated
  palette; inverting the CSS alone produces muddy, low-contrast charts.
- Missing values are mean-imputed before correlating. Pairwise-complete correlation
  would turn one matmul into a quadratic loop. This biases coefficients toward zero —
  the conservative direction for a screen — and the report says so.
- Distribution family fitting is capped at the 500 highest-variance columns by
  default. Per-gene family identification across 24,000 genes is not a scientifically
  useful output and costs 20–40 minutes; the mean-variance trend answers the question
  that matters at that scale. Raise `distributions.fit_max_columns` to widen it.
- The missing-at-random screen can only detect dependence on *observed* data. Genuine
  MNAR is untestable from the data alone.
