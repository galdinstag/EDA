# Example input for `edapipe he`

Two files showing the shape the H&E mode expects, small enough to read in a terminal.

| File | What it is |
|---|---|
| [tile_features.csv](tile_features.csv) | The feature matrix: **one row per tile**, one column per embedding dimension |
| [tile_metadata.csv](tile_metadata.csv) | Per-tile annotations, indexed by the same tile IDs |

```bash
uv run edapipe he examples/tile_features.csv \
    --metadata examples/tile_metadata.csv \
    -o he.html --scores-csv tile_scores.csv
```

Both are CSV here so they are readable. At real scale the feature matrix is the one worth
storing as Parquet: measured on 50,000 x 768 float32, roughly 220 MB as Parquet against
420 MB as CSV, and Parquet keeps the dtype instead of re-parsing every value as text. (That
was random data, which compresses about as badly as it gets; a real embedding does better.)
`load_table` dispatches on the suffix, so `edapipe he tiles.parquet` needs no other change:

```python
pd.read_csv("examples/tile_features.csv", index_col=0).to_parquet("tiles.parquet")
```

## Scale, and how these differ from real data

These files are 20 tiles x 8 dimensions. A real cohort is **10,000–100,000 tiles x 768
dimensions** (CTransPath; other foundation models run to 1024 or 1536). Nothing about the
format changes — only the row and column counts.

At 20 tiles some sections cannot say anything, and the report says so rather than going
quiet. On this input it discloses that tile clustering was skipped (too few tiles to
partition), that the spatial section was skipped (no slide reaches the 30 tiles needed to
describe a layout), and that 8 principal components were retained rather than the
requested 50 because the matrix cannot support more.

## The columns

**tile_features.csv** — the index is the tile ID and every other column is numeric. Names
are arbitrary; `feat_00`-style is used here for legibility. Values are unnormalised
embedding output, which is what the default `he.feature_transform = "none"` expects.

**tile_metadata.csv** — all four columns are optional, and each is auto-detected:

| Column | Effect |
|---|---|
| `slide_id` | Enables per-slide scoring, slide-level outlier detection, and batch-effect testing. Auto-detected from a set of conventional names (`slide`, `wsi_id`, `case_id`, …); override with `--slide-column`. |
| `x`, `y` | Enables the spatial section, which decides whether flagged tiles form a contiguous region to mask or are scattered. Override with `--x-column` / `--y-column`. |
| `stain_batch` | Any extra column is tested against every principal component, FDR-corrected. This is how you find out the embedding is tracking processing rather than tissue. |

The tile IDs here are `slide_A_x512_y256`, which the mode can also parse **without any
metadata at all** — the slide prefix and the `x…y…` coordinates both come out of the label.
Try it:

```bash
uv run edapipe he examples/tile_features.csv -o he.html   # no --metadata
```

The report states which evidence it used either way, and an explicit metadata column always
outranks a label-parsing guess.

## What is planted, so you can see it working

Three slides, and two deliberate artifact tiles:

- **`slide_A_x512_y256`** — a *background*-style tile: far from the tissue cloud, with
  almost no internal variation. Caught mainly by the plain centroid distance, which is
  what that method is in the ensemble for.
- **`slide_B_x256_y256`** — a *pen-mark*-style tile: two dimensions shifted hard while the
  other six stay ordinary. This is the case no per-dimension rule can find, and it is why
  the detection is multivariate.

Both are flagged, each by 3 of the 5 detectors, and nothing else is.

- **`slide_C`** carries a **whole-slide offset** — every one of its tiles shifted together,
  the way a staining or scanner difference behaves. It is the interesting case: its tiles
  get elevated *pooled* scores (0.5–0.74 against ~0.3–0.4 elsewhere), but **none is
  flagged**, and their `outlier_score_within_slide` values spread normally across 0.14–0.93.
  A whole slide differing is not twenty defective tiles, and the report finds it as a slide
  effect instead — `stain_batch` associates with PC1 at q = 0.009.

That last point is the one worth taking from this example. When `he_slide_effects` reports a
strong batch effect, `outlier_score_within_slide` is the column to filter on;
`outlier_score` is the pooled comparison and will rank the unusual slide's tiles highly for
a reason that has nothing to do with tile quality.
