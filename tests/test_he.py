"""The H&E layer must recover the planted artifacts without condemning clean tiles.

Recall alone is not evidence: a detector that flags every tile scores perfectly on it.
Every recovery claim here is therefore paired with a false-positive ceiling, measured on
the one slide with nothing planted on it and on a pure-noise cohort.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edapipe.core.errors import AnalysisError, SchemaError
from edapipe.fixtures.synth import tile_features
from edapipe.he.pipeline import HEReport, he_steps
from edapipe.he.scores import METHODS, compute_ensemble, percentile_rank
from edapipe.he.spatial import connected_flagged_regions, morans_i, score_grid
from edapipe.he.tiles import TileMatrix
from edapipe.stats.outlier_multivariate import centroid_distances, mahalanobis_distances

_FAST: dict[str, object] = {
    "plotting": {"enabled": False},
    "runtime": {"progress": False},
    # The 2-D layout is the slowest step in the pipeline by a wide margin and none of
    # these tests are about it, so it is opted out of everywhere except the one test
    # below that exercises it deliberately.
    "he": {"embedding": "none"},
}

# --- The tile container -------------------------------------------------------


def test_rows_are_tiles_and_a_transposed_matrix_is_refused():
    """A transposed matrix yields a report full of plausible numbers describing nothing."""
    rng = np.random.default_rng(0)
    transposed = pd.DataFrame(rng.normal(size=(40, 3000)))
    with pytest.raises(SchemaError, match="features x tiles"):
        TileMatrix(transposed)

    # The same shape below the threshold is a legitimate wide feature matrix.
    assert TileMatrix(pd.DataFrame(rng.normal(size=(40, 100)))).n_tiles == 40


@pytest.mark.parametrize(
    ("style", "expect_coordinates"),
    [("coords", True), ("grid", True), ("opaque", False)],
)
def test_tile_labels_yield_coordinates_only_when_they_encode_them(style, expect_coordinates):
    """Parsing must fire on labels that carry a position and stay silent otherwise.

    The silent case is the one that matters: inventing coordinates from an opaque label
    would put every tile in the wrong place on a heatmap that still looks plausible.
    """
    features, _ = tile_features(n_tiles=400, n_features=32, tile_id_style=style)
    matrix = TileMatrix(features)  # no metadata, so the labels are the only evidence

    assert matrix.has_coordinates is expect_coordinates
    if expect_coordinates:
        assert "parsed from the tile labels" in matrix.coordinate_source
        assert matrix.coordinate_examples, "a parsed pattern must show its working"
    else:
        assert matrix.coordinate_source == "no tile coordinates could be resolved"


def test_metadata_columns_outrank_label_parsing(tiles):
    """Explicit evidence beats a heuristic, the same priority the mRNA layer uses."""
    features, metadata, _ = tiles
    matrix = TileMatrix(features, metadata=metadata)
    assert "metadata column" in matrix.slide_source
    assert "metadata columns" in matrix.coordinate_source


def test_duplicate_tile_ids_raise_instead_of_being_combined(tiles):
    """Averaging two embeddings would invent a tile that was never imaged."""
    features, _, _ = tiles
    doubled = pd.concat([features, features.iloc[:3]])

    with pytest.raises(SchemaError, match="repeated tile ID"):
        TileMatrix(doubled)

    # Both escapes keep the analysis possible without silently fabricating anything.
    assert TileMatrix(doubled, duplicate_tiles="first").n_tiles == len(features)
    assert TileMatrix(doubled, duplicate_tiles="suffix").n_tiles == len(features) + 3


def test_metadata_pasted_into_the_feature_matrix_is_separated(tiles):
    """The likeliest real export defect: a slide column left among the features."""
    features, metadata, _ = tiles
    contaminated = features.copy()
    contaminated["slide_id"] = metadata["slide_id"]

    matrix = TileMatrix(contaminated)
    assert matrix.n_features == features.shape[1], "the string column must not be a feature"
    assert matrix.has_slides, "and it should still be used, as metadata"
    assert any("moved out of the feature matrix" in note for note in matrix.notes)


def test_a_slide_column_with_one_value_per_tile_is_rejected(tiles):
    """A 'slide' column with one level per tile is a tile ID that was mislabelled."""
    features, _, _ = tiles
    metadata = pd.DataFrame({"slide_id": [f"s{i}" for i in range(len(features))]}, index=features.index)
    matrix = TileMatrix(features, metadata=metadata, parse_ids=False)
    assert not matrix.has_slides
    assert "tile ID, not a slide" in matrix.slide_source


def test_the_tile_norm_survives_l2_normalisation(tiles):
    """L2 discards magnitude, which is itself an artifact signal, so it is kept aside."""
    features, _, _ = tiles
    matrix = TileMatrix(features, feature_transform="l2")

    assert matrix.tile_norms.std() > 0, "the pre-transform norm must still vary"
    row_norms = np.linalg.norm(matrix.features.to_numpy(), axis=1)
    assert np.allclose(row_norms, 1.0, atol=1e-5)


# --- The ensemble -------------------------------------------------------------


def test_percentile_rank_puts_unscoreable_rows_lowest():
    """NumPy sorts NaN last, which would make an unscoreable tile the worst one."""
    ranks = percentile_rank(np.array([3.0, 1.0, np.nan, 2.0]))
    assert ranks[2] == 0.0
    assert ranks[0] == pytest.approx(1.0)


def test_a_clean_cohort_is_allowed_to_return_no_outliers():
    """The property that makes the flag rule meaningful rather than a quota.

    A rule that flags a fixed share would report the same 1% of a pristine cohort as of
    a ruined one, which is exactly the answer a QC tool must not give.
    """
    rng = np.random.default_rng(1)
    noise = rng.normal(size=(1500, 40))
    outcome = compute_ensemble(noise, pd.Index([f"n{i}" for i in range(1500)]), n_jobs=1)

    assert outcome.methods, "the methods should still run"
    assert outcome.n_flagged / 1500 < 0.01, (
        f"flagged {outcome.n_flagged} of 1500 pure-noise rows; the robust cutoff is too loose"
    )


def test_every_method_contributes_its_own_columns(tiles):
    """The CSV must let a reader see *which* method drove a tile, not just the total."""
    features, metadata, _ = tiles
    report = HEReport(features, metadata=metadata, config=_FAST).run()
    frame = report.artifact("tile_scores")

    for method in METHODS:
        assert method in frame, f"{method} produced no raw score column"
        assert f"{method}_pct" in frame, f"{method} produced no percentile column"
    assert frame["driven_by"].unique().size > 1, "one method cannot be driving every tile"


def test_the_consensus_score_is_continuous_and_bounded(tiles):
    """The score is the deliverable, so it has to be usable as a continuous filter."""
    features, metadata, _ = tiles
    report = HEReport(features, metadata=metadata, config=_FAST).run()
    score = report.artifact("tile_scores")["outlier_score"]

    assert score.notna().all()
    assert score.between(0.0, 1.0).all()
    assert score.nunique() > len(score) / 2, "a score with heavy ties cannot rank tiles"


def test_the_consensus_survives_a_missing_method(tiles):
    """A method dropped by config or degeneracy must not take the section with it."""
    features, metadata, _ = tiles
    report = HEReport(
        features,
        metadata=metadata,
        config={**_FAST, "he": {"embedding": "none", "methods": ("knn", "lof")}},
    ).run()

    assert report.failed_steps == []
    frame = report.artifact("tile_scores")
    assert "mahalanobis" not in frame
    assert {"knn", "lof"} <= set(frame.columns)


def test_an_unknown_method_is_reported_and_ignored():
    """A typo in the config should not silently reduce the ensemble to nothing."""
    rng = np.random.default_rng(0)
    outcome = compute_ensemble(
        rng.normal(size=(300, 12)),
        pd.Index([f"t{i}" for i in range(300)]),
        methods=("bogus", "knn"),
        n_jobs=1,
    )
    assert outcome.methods == ["knn"]
    assert "bogus" in outcome.skipped


def test_mahalanobis_works_with_fewer_tiles_than_features():
    """The specific regression the principal-component step exists for.

    ``OutlierAnalyzer._multivariate`` skips entirely when observations do not exceed
    features, so on 768-dimensional embeddings the generic path is unavailable below
    about 770 tiles. Reducing first removes that wall.
    """
    features, metadata = tile_features(n_tiles=200, n_features=768, n_slides=2)
    report = HEReport(features, metadata=metadata, config=_FAST).run()

    frame = report.artifact("tile_scores")
    assert frame is not None, "no score was produced for a wide, short matrix"
    assert np.isfinite(frame["mahalanobis"]).all()

    # And the generic path really would have refused, which is what justifies the above:
    # its guard is `n <= p + 1`, which this matrix trips.
    raw = features.to_numpy(dtype=np.float64)
    assert raw.shape[0] <= raw.shape[1] + 1


def test_centroid_distance_is_not_masked_by_a_dense_cluster():
    """Why the crude method earns its place beside Mahalanobis.

    A tight group of anomalies sharing one direction inflates the covariance along that
    direction, and Mahalanobis then divides by the variance the group itself created.
    A plain distance has nothing to be masked by.
    """
    rng = np.random.default_rng(0)
    values = rng.normal(size=(600, 10))
    # 40 near-identical rows, far out along one direction.
    offset = np.zeros(10)
    offset[0] = 30.0
    values[:40] = offset + rng.normal(scale=0.05, size=(40, 10))

    plain = centroid_distances(values)
    shrunk, _ = mahalanobis_distances(values)
    cluster, rest = slice(0, 40), slice(40, None)

    plain_ratio = plain[cluster].mean() / plain[rest].mean()
    shrunk_ratio = shrunk[cluster].mean() / shrunk[rest].mean()
    assert plain_ratio > shrunk_ratio, (
        f"the plain distance should separate a masked cluster better "
        f"({plain_ratio:.1f}x vs {shrunk_ratio:.1f}x)"
    )


# --- Recovery of the planted artifacts ----------------------------------------


@pytest.fixture(scope="module")
def he_report():
    """One full H&E run, reused by the recovery tests."""
    features, metadata, truth = tile_features(with_truth=True)
    report = HEReport(
        features,
        metadata=metadata,
        config={**_FAST, "report": {"timestamp": "2026-01-01 00:00"}},
    ).run()
    return report, truth


def test_planted_artifact_tiles_are_recovered(he_report):
    """The claim the whole mode rests on."""
    report, truth = he_report
    frame = report.artifact("tile_scores")
    flagged = set(frame.index[frame["flagged"]])
    planted = set(truth.artifact_tiles)

    recall = len(planted & flagged) / len(planted)
    assert recall >= 0.8, f"recovered only {recall:.0%} of the planted artifact tiles"


@pytest.mark.parametrize(
    "group",
    ["blur_tiles", "background_tiles", "pen_tiles", "fold_region_tiles", "scattered_artifact_tiles"],
)
def test_every_artifact_class_is_recovered(he_report, group):
    """Per class, because a good average can hide one class being missed entirely.

    Each class is designed to defeat a different detector, so this is also the test that
    the ensemble is doing something no single member could.
    """
    report, truth = he_report
    frame = report.artifact("tile_scores")
    flagged = set(frame.index[frame["flagged"]])
    planted = set(getattr(truth, group))

    recall = len(planted & flagged) / len(planted)
    assert recall >= 0.6, f"recovered only {recall:.0%} of the planted {group}"


def test_the_clean_slide_is_almost_untouched(he_report):
    """The false-positive ceiling. Without it the recall test above is vacuous."""
    report, truth = he_report
    frame = report.artifact("tile_scores")
    clean = frame[frame["slide"] == truth.clean_slide]

    rate = float(clean["flagged"].mean())
    assert rate < 0.02, f"{rate:.1%} of the artifact-free slide's tiles were flagged"


def test_a_whole_slide_offset_does_not_flag_its_ordinary_tiles(he_report):
    """What within-slide scoring is for.

    A slide shifted as a whole is a staining or scanner difference. Its individual tiles
    are fine, and a detector that flags them all has confused a batch effect for a pile
    of artifacts.
    """
    report, truth = he_report
    frame = report.artifact("tile_scores")
    batch = frame[frame["slide"] == truth.batch_slide]
    ordinary = batch.drop(index=[t for t in truth.artifact_tiles if t in batch.index])

    rate = float(ordinary["flagged"].mean())
    assert rate < 0.05, f"{rate:.1%} of the offset slide's ordinary tiles were flagged"


def test_pen_marks_need_the_multivariate_view(he_report):
    """Proves the section needs to be multivariate rather than a per-dimension rule.

    Pen tiles are shifted hard on a few dimensions only, so each dimension on its own
    stays unremarkable. A per-dimension robust rule should do materially worse here than
    the ensemble does.
    """
    from edapipe.stats.outlier_rules import modified_zscore_outliers

    report, truth = he_report
    frame = report.artifact("tile_scores")
    ensemble_recall = len(set(truth.pen_tiles) & set(frame.index[frame["flagged"]])) / len(
        truth.pen_tiles
    )

    features, _ = tile_features()
    values = features.to_numpy(dtype=np.float64)
    per_dimension = np.zeros(len(features), dtype=bool)
    for column in range(values.shape[1]):
        mask = modified_zscore_outliers(values[:, column], 3.5)
        if mask.scores is not None:
            per_dimension |= mask.mask
    univariate = pd.Index(features.index)[per_dimension]
    univariate_precision = len(set(truth.pen_tiles) & set(univariate)) / max(len(univariate), 1)

    assert ensemble_recall >= 0.6
    assert univariate_precision < 0.2, (
        "a per-dimension rule was unexpectedly precise here, so this fixture no longer "
        "demonstrates why multivariate detection is needed"
    )


def test_the_slide_batch_effect_is_found(he_report):
    """A whole-slide offset must surface as a slide effect, not as scattered noise."""
    report, _ = he_report
    associations = report.table("he_slide_effects", "pc_associations")
    slide_rows = associations[associations["covariate"] == "slide"]

    assert not slide_rows.empty, "slide was never tested against the components"
    assert slide_rows["q"].min() < 0.01, "the planted whole-slide offset was not detected"


def test_the_shuffled_covariate_is_not_significant(he_report):
    """The false-positive control: `random_label` is associated with nothing."""
    report, truth = he_report
    associations = report.table("he_slide_effects", "pc_associations")
    noise = associations[associations["covariate"] == truth.random_metadata_column]

    assert not noise.empty, "the control covariate was never tested, so this proves nothing"
    assert noise["q"].min() > 0.05, "a covariate associated with nothing was called significant"


def test_dead_embedding_dimensions_are_reported(he_report):
    """Dimensions with no variance contribute nothing and should be named."""
    report, truth = he_report
    reported = set(report.table("he_feature_structure", "near_dead_dimensions").index)
    planted = set(truth.dead_dimensions)

    assert planted <= reported, f"missed {sorted(planted - reported)}"


# --- Spatial ------------------------------------------------------------------


def test_a_contiguous_artifact_region_is_called_clustered(he_report):
    """The distinction that decides whether to mask an area or individual tiles."""
    report, truth = he_report
    spatial = report.table("he_spatial", "spatial_autocorrelation")
    fold_slide = next(
        slide
        for slide, tile in zip(truth.slide_ids, truth.tile_ids, strict=True)
        if tile in set(truth.fold_region_tiles)
    )

    assert fold_slide in spatial.index, "the slide holding the planted region was not assessed"
    row = spatial.loc[fold_slide]
    assert row["Moran's I"] > 0 and row["p"] < 0.05, "a contiguous region was not called clustered"
    assert row["in largest region (%)"] >= 40.0, (
        f"only {row['in largest region (%)']:.0f}% of flagged tiles fell in one region"
    )


def test_scattered_artifacts_are_not_called_clustered(he_report):
    """The spatial negative control: identical corruption, random positions."""
    report, truth = he_report
    spatial = report.table("he_spatial", "spatial_autocorrelation")
    scatter_slide = next(
        slide
        for slide, tile in zip(truth.slide_ids, truth.tile_ids, strict=True)
        if tile in set(truth.scattered_artifact_tiles)
    )

    row = spatial.loc[scatter_slide]
    assert row["in largest region (%)"] < 40.0, (
        "randomly placed artifacts were reported as one contiguous region"
    )


def test_absent_coordinates_are_disclosed_not_silently_skipped():
    """A silently missing section is the failure mode this package exists to avoid."""
    features, metadata = tile_features(n_tiles=600, n_features=32, tile_id_style="opaque")
    metadata = metadata.drop(columns=["x", "y"])
    report = HEReport(features, metadata=metadata, config=_FAST).run()

    assert report.failed_steps == []
    messages = [f.message for f in report["he_spatial"].findings]
    assert any("coordinate" in m for m in messages), "the skip was not explained"
    assert any("he.coordinate_columns" in m for m in messages), "the fix was not named"


def test_the_spatial_grid_never_bins_finer_than_the_tiles():
    """Binning finer than the tile lattice leaves gaps between adjacent tiles.

    That silently breaks the adjacency the region test depends on, turning one
    contiguous patch into a scatter of isolated cells.
    """
    x = np.repeat(np.arange(10) * 256.0, 10)
    y = np.tile(np.arange(10) * 256.0, 10)
    flagged = np.zeros(100, dtype=bool)
    flagged[[11, 12, 21, 22]] = True  # a 2x2 block

    n_regions, largest, share = connected_flagged_regions(x, y, flagged, bins=120)
    assert n_regions == 1, f"a contiguous 2x2 block was split into {n_regions} regions"
    assert largest == 4
    assert share == pytest.approx(1.0)


def test_morans_i_separates_clustered_from_random():
    """The statistic itself, on layouts whose answer is not in doubt."""
    coords = np.array([[i, j] for i in range(20) for j in range(20)], dtype=float)
    rng = np.random.default_rng(0)

    clustered = coords[:, 0] + coords[:, 1]  # a smooth gradient
    random = rng.normal(size=len(coords))

    i_clustered, _, p_clustered = morans_i(clustered, coords)
    i_random, _, p_random = morans_i(random, coords)

    assert i_clustered > 0.5 and p_clustered < 0.01
    assert abs(i_random) < 0.2 and p_random > 0.05


def test_score_grid_preserves_aspect_ratio():
    """Stretching a slide to a square grid would make a round bubble look like a streak."""
    x = np.repeat(np.arange(40) * 1.0, 10)
    y = np.tile(np.arange(10) * 1.0, 40)
    grid = score_grid(x, y, np.ones(400), bins=40)

    assert grid is not None
    assert grid.shape[1] > grid.shape[0], "a wide slide should give a wide grid"


# --- Pipeline and export ------------------------------------------------------


def test_all_he_steps_succeed(he_report):
    """Every section ran, in the documented order."""
    report, _ = he_report
    assert report.failed_steps == []
    assert [r.name for r in report.results] == [step.name for step in he_steps()]
    assert [r.name for r in report.results] == [
        "he_preparation",
        "he_tile_outliers",
        "he_tile_structure",
        "he_spatial",
        "he_slide_effects",
        "he_feature_structure",
    ]


def test_the_report_renders(he_report):
    """A smoke test over the whole rendering path."""
    report, _ = he_report
    html = report.to_html()
    assert "Outlier tiles and artifact detection" in html
    assert "Spatial distribution of outliers" in html


def test_the_exported_csv_holds_every_tile_not_just_the_displayed_ones(he_report, tmp_path):
    """The worst possible failure for this table would be exporting the visible head."""
    report, _ = he_report
    frame = report.artifact("tile_scores")

    path = report.save_scores(tmp_path / "scores.csv")
    reloaded = pd.read_csv(path, index_col=0)

    assert len(reloaded) == len(frame), "the export was truncated to the report's row cap"
    assert len(reloaded) > report.config.he.top_tiles
    assert list(reloaded.index) == [str(i) for i in frame.index]
    np.testing.assert_allclose(
        reloaded["outlier_score"], frame["outlier_score"].to_numpy(), atol=1e-5
    )


def test_save_scores_names_the_available_artifacts_when_the_key_is_wrong(he_report, tmp_path):
    """The usual cause is an earlier failed step, so the message has to help."""
    report, _ = he_report
    with pytest.raises(AnalysisError, match="nonexistent"):
        report.save_scores(tmp_path / "x.csv", key="nonexistent")


def test_running_without_slides_or_metadata_degrades_gracefully():
    """No slide, no coordinates, no covariates: still a report, with reasons."""
    features, _ = tile_features(n_tiles=600, n_features=32, tile_id_style="opaque")
    report = HEReport(features, config=_FAST).run()

    assert report.failed_steps == []
    frame = report.artifact("tile_scores")
    assert len(frame) == len(features), "every tile should still be scored"
    assert any(
        "no slide identifier" in f.message or "one slide" in f.message
        for f in report["he_preparation"].findings
    )


def test_the_2d_layout_is_produced_and_named():
    """The layout is only useful if the report says which algorithm made it.

    UMAP and t-SNE do not mean the same thing -- one preserves more global structure than
    the other -- so a reader must never have to guess which produced a picture.
    """
    features, metadata = tile_features(n_tiles=400, n_features=24, n_slides=2)
    report = HEReport(
        features,
        metadata=metadata,
        config={"plotting": {"enabled": False}, "runtime": {"progress": False}},
    ).run()

    assert report.failed_steps == []
    embedding = report.artifact("embedding")
    method = report.artifact("embedding_method")

    assert embedding is not None, "the default configuration should produce a layout"
    assert list(embedding.columns) == ["e1", "e2"]
    assert len(embedding) == len(features)
    assert np.isfinite(embedding.to_numpy()).all()
    assert method in {"UMAP", "t-SNE"}
    assert any(method in note for note in report["he_preparation"].notes), (
        "the report must state which algorithm produced the layout"
    )


def test_the_2d_layout_is_subsampled_and_says_so():
    """Above the cap the layout covers a stated sample, and every tile is still scored."""
    features, metadata = tile_features(n_tiles=800, n_features=24, n_slides=2)
    report = HEReport(
        features,
        metadata=metadata,
        config={
            "plotting": {"enabled": False},
            "runtime": {"progress": False},
            "he": {"embedding_max_tiles": 300},
        },
    ).run()

    embedding = report.artifact("embedding")
    assert len(embedding) == 300, "the cap was not applied"
    assert any("random sample of 300" in note for note in report["he_preparation"].notes)
    # The cap is a display concession, never an analysis one.
    assert len(report.artifact("tile_scores")) == len(features)


def test_the_layout_can_be_switched_off():
    """It is the slowest step, so skipping it must be a supported, disclosed choice."""
    features, metadata = tile_features(n_tiles=300, n_features=24, n_slides=2)
    report = HEReport(features, metadata=metadata, config=_FAST).run()

    assert report.failed_steps == []
    assert report.artifact("embedding") is None
    assert report.artifact("embedding_method") == "disabled"
    assert len(report.artifact("tile_scores")) == len(features), "scoring must be unaffected"


def test_the_same_input_produces_the_same_report(tiles):
    """Every stochastic step must be seeded, or the report is not reproducible."""
    features, metadata, _ = tiles
    config = {**_FAST, "report": {"timestamp": "2026-01-01 00:00"}}

    first = HEReport(features, metadata=metadata, config=config).run()
    second = HEReport(features, metadata=metadata, config=config).run()

    pd.testing.assert_frame_equal(
        first.artifact("tile_scores"), second.artifact("tile_scores")
    )


@pytest.mark.slow
def test_each_distance_method_earns_its_place():
    """Leave-one-out over the ensemble, so a member that stops contributing is noticed.

    The README publishes these numbers, and an ensemble whose members are redundant is
    just runtime. The isolation forest is deliberately excluded from the assertion: it
    measurably contributes nothing on this fixture and is kept only because it is the one
    member that is not a distance, so it fails independently of the rest.
    """
    features, metadata, truth = tile_features(with_truth=True)
    planted = set(truth.artifact_tiles)
    def recall(methods: tuple[str, ...]) -> float:
        report = HEReport(
            features,
            metadata=metadata,
            config={**_FAST, "he": {"embedding": "none", "methods": methods}},
        ).run()
        frame = report.artifact("tile_scores")
        return len(planted & set(frame.index[frame["flagged"]])) / len(planted)

    full = recall(METHODS)
    assert full >= 0.9, f"the full ensemble only reached {full:.2f}"

    for dropped in ("centroid", "mahalanobis", "knn", "lof"):
        without = recall(tuple(m for m in METHODS if m != dropped))
        assert without < full - 0.05, (
            f"dropping {dropped} changed recall by only {full - without:+.3f}, so it is "
            f"redundant with the rest and the README's ablation table is stale"
        )
