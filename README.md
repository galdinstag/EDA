# edapipe

Exploratory data analysis as a pipeline, not a notebook. Point it at a matrix and it
produces a single self-contained HTML report: data quality, distributional shape,
outliers, correlation structure, and — for RNA-seq — expression QC, sample QC, gene
modules, and batch effects.

```python
from edapipe import EDAReport

EDAReport(df).run().save("report.html")
```

```python
from edapipe import MRNAReport

MRNAReport(counts, metadata=samples).run().save("mrna_report.html")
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

UMAP is optional (`uv sync --extra umap`). Without it the sample-QC embedding falls
back to t-SNE and says so in the figure title.

Try it with no data of your own:

```bash
uv run edapipe demo -o demo.html
uv run edapipe demo --kind mrna -o demo-mrna.html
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
```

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
