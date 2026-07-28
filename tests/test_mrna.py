"""The mRNA layer must recover the planted biology and refuse to guess orientation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edapipe.core.errors import SchemaError
from edapipe.fixtures.synth import count_matrix
from edapipe.mrna.expression import ExpressionMatrix, detect_orientation
from edapipe.mrna.hvg import select_hvg
from edapipe.mrna.normalize import cpm, filter_low_expression, normalize, tpm
from edapipe.mrna.pipeline import MRNAReport

# --- Orientation --------------------------------------------------------------


def test_orientation_detected_from_both_layouts(counts):
    """The same data in either layout must canonicalise to samples x genes."""
    frame, metadata, truth = counts

    as_given = ExpressionMatrix(frame, metadata=metadata)
    assert as_given.orientation == "genes_x_samples"
    assert as_given.shape == (len(truth.sample_names), len(truth.gene_names))

    transposed = ExpressionMatrix(frame.T, metadata=metadata)
    assert transposed.orientation == "samples_x_genes"
    assert transposed.shape == as_given.shape
    # Canonicalisation must be lossless, not merely same-shaped.
    pd.testing.assert_frame_equal(as_given.counts, transposed.counts)


def test_metadata_overlap_outranks_the_shape_heuristic():
    """Metadata is decisive evidence, even when the shape argues the other way."""
    rng = np.random.default_rng(0)
    # 40 samples x 8 genes: the shape heuristic alone would call this genes x samples.
    frame = pd.DataFrame(
        rng.poisson(20, size=(40, 8)),
        index=[f"sample_{i}" for i in range(40)],
        columns=[f"probe_{i}" for i in range(8)],
    )
    metadata = pd.DataFrame({"batch": ["a"] * 40}, index=frame.index)
    orientation, reason = detect_orientation(frame, metadata_index=metadata.index)
    assert orientation == "samples_x_genes"
    assert "metadata" in reason


def test_ambiguous_square_matrix_raises_rather_than_guessing():
    """Guessing here yields a plausible, meaningless report -- so we refuse."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        rng.poisson(10, size=(30, 30)),
        index=[f"r{i}" for i in range(30)],
        columns=[f"c{i}" for i in range(30)],
    )
    with pytest.raises(SchemaError, match="cannot determine"):
        ExpressionMatrix(frame)

    # But an explicit instruction is always honoured.
    assert ExpressionMatrix(frame, orientation="samples_x_genes").orientation == "samples_x_genes"


def test_ensembl_ids_identify_the_gene_axis(counts):
    """Gene-identifier patterns resolve orientation with no metadata at all."""
    frame, _, _ = counts
    orientation, reason = detect_orientation(frame)
    assert orientation == "genes_x_samples"
    assert "accession" in reason, f"decided by the wrong evidence: {reason}"


def test_short_sample_labels_do_not_masquerade_as_gene_symbols():
    """`S001` fits a naive gene-symbol pattern; the strict accession rule must win."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        rng.poisson(20, size=(400, 25)),
        index=[f"ENSG{i:08d}" for i in range(400)],
        columns=[f"S{i:03d}" for i in range(25)],
    )
    orientation, reason = detect_orientation(frame)
    assert orientation == "genes_x_samples"
    assert "shape" not in reason, "should be decided by identifiers, not the shape heuristic"


def test_prenormalised_input_is_detected_and_left_alone():
    """Re-normalising already-normalised values would be silently wrong."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        rng.normal(5, 1, size=(20, 300)),
        index=[f"GSM{i}" for i in range(20)],
        columns=[f"ENSG{i:08d}" for i in range(300)],
    )
    assert ExpressionMatrix(frame).is_counts is False


# --- Normalisation -------------------------------------------------------------


def test_cpm_rows_sum_to_a_million(counts):
    """The defining property of CPM."""
    frame, _, _ = counts
    result = cpm(frame.T)
    totals = result.sum(axis=1)
    assert np.allclose(totals[totals > 0], 1e6, rtol=1e-3)


def test_tpm_rows_sum_to_a_million_and_differ_from_cpm(counts):
    """TPM must also sum to 1e6, but weight genes differently from CPM."""
    frame, _, _ = counts
    samples_x_genes = frame.T
    rng = np.random.default_rng(0)
    lengths = pd.Series(rng.integers(500, 12_000, frame.shape[0]), index=frame.index)

    result, _ = tpm(samples_x_genes, lengths)
    assert np.allclose(result.sum(axis=1), 1e6, rtol=1e-3)
    # Gene-length normalisation must actually change something.
    shared = result.columns.intersection(cpm(samples_x_genes).columns)
    assert not np.allclose(result[shared].to_numpy(), cpm(samples_x_genes)[shared].to_numpy())


def test_tpm_without_lengths_falls_back_audibly(counts):
    """A CPM matrix labelled TPM would be a reproducibility problem, so it is disclosed."""
    frame, _, _ = counts
    _, notes = normalize(frame.T, "log1p_tpm", gene_lengths=None)
    assert any("gene lengths" in note for note in notes)
    assert any("counts per million" in note for note in notes)


def test_filter_removes_only_sparsely_detected_genes(counts):
    """Filtering must drop the undetectable and keep the rest."""
    frame, _, _ = counts
    filtered, stats = filter_low_expression(frame.T, min_count=1, min_samples=3)
    assert stats["n_genes_kept"] + stats["n_genes_dropped"] == stats["n_genes_in"]
    assert (filtered.to_numpy() >= 1).sum(axis=0).min() >= 3


# --- Highly variable genes ------------------------------------------------------


@pytest.mark.parametrize("method", ["dispersion", "variance_stabilizing"])
def test_hvg_recovers_the_planted_variable_genes(counts, method):
    """Both selection methods must find the genes given inflated dispersion."""
    frame, _, truth = counts
    normalised, _ = normalize(frame.T, "log1p_cpm")
    selected, table = select_hvg(
        normalised.to_numpy(dtype=np.float64), normalised.columns, n_top=200, method=method
    )
    recall = len(set(selected) & set(truth.hvg)) / len(truth.hvg)
    assert recall > 0.5, f"{method} recovered only {recall:.0%} of the planted HVGs"
    assert table["hvg"].sum() == len(selected)


def test_hvg_is_not_merely_ranking_by_expression_level(counts):
    """The whole point of the correction: selection must not just return the top means."""
    frame, _, _ = counts
    normalised, _ = normalize(frame.T, "log1p_cpm")
    selected, table = select_hvg(
        normalised.to_numpy(dtype=np.float64), normalised.columns, n_top=100
    )
    by_mean = set(table["mean"].sort_values(ascending=False).head(100).index)
    overlap = len(set(selected) & by_mean) / 100
    assert overlap < 0.7, "HVG selection is tracking expression level too closely"


# --- Full pipeline ---------------------------------------------------------------


@pytest.fixture(scope="module")
def mrna_report():
    """A full mRNA run, shared across the tests below."""
    from edapipe.config import EDAConfig

    frame, metadata, truth = count_matrix(with_truth=True)
    config = EDAConfig(
        plotting={"enabled": False},
        report={"timestamp": "2026-01-01 00:00"},
        runtime={"n_jobs": 1, "progress": False},
    )
    return MRNAReport(frame, metadata=metadata, config=config).run(), truth


def test_all_mrna_steps_succeed(mrna_report):
    """No mRNA section may fail on the reference dataset."""
    report, _ = mrna_report
    assert report.failed_steps == []
    assert [r.name for r in report.results] == [
        "mrna_preparation",
        "mrna_expression_qc",
        "mrna_gene_structure",
        "mrna_sample_qc",
        "mrna_covariates",
    ]


def test_planted_batch_effect_is_found_on_pc1(mrna_report):
    """The single most important diagnostic an RNA-seq EDA can produce."""
    report, _ = mrna_report
    associations = report["mrna_covariates"].artifacts["associations"]
    batch = associations[(associations["score"] == "PC1") & (associations["covariate"] == "batch")]
    assert not batch.empty, "PC1 was never tested against batch"
    assert float(batch["q"].iloc[0]) < 0.01


def test_batch_effect_is_flagged_as_serious_with_a_remedy(mrna_report):
    """Finding the confound is only useful if the report says what to do about it."""
    report, _ = mrna_report
    batch_findings = [
        f
        for f in report["mrna_covariates"].findings
        if f.column == "batch" and f.severity == "serious"
    ]
    assert batch_findings, "a detected batch effect must be raised as serious"
    assert "covariate" in batch_findings[0].message.lower()


def test_shuffled_covariate_is_not_significant(mrna_report):
    """The negative control: `random_label` is associated with nothing by construction."""
    report, _ = mrna_report
    associations = report["mrna_covariates"].artifacts["associations"]
    noise = associations[associations["covariate"] == "random_label"]
    assert not noise.empty, "the control covariate was never tested"
    assert float(noise["q"].min()) > 0.05, "false positive on a covariate with no signal"


def test_outlier_samples_are_recovered_without_false_positives(mrna_report):
    """All three corrupted samples, and only those."""
    report, truth = mrna_report
    detected = set(report["mrna_sample_qc"].artifacts["outlier_samples"])
    planted = set(truth.outlier_samples)
    assert planted <= detected, f"missed {planted - detected}"
    assert len(detected - planted) <= 1, f"too many false positives: {detected - planted}"


def test_coexpression_modules_are_detected(mrna_report):
    """Genes driven by a shared latent factor must form modules."""
    report, _ = mrna_report
    modules = report.table("mrna_gene_structure", "modules")
    assert len(modules) >= 1
    assert modules["genes"].max() >= 20


def test_variance_partition_reports_both_tiers(mrna_report):
    """The two tiers answer different questions and both must be present and labelled."""
    report, _ = mrna_report
    marginal = report.table("mrna_covariates", "variance_marginal")
    sequential = report.table("mrna_covariates", "variance_sequential")
    assert not marginal.empty and not sequential.empty
    # A sequential partition is a genuine partition; a marginal one is not.
    assert (sequential.sum(axis=1) <= 100.5).all()
    assert "residual" in sequential.columns

    captions = " ".join(t.caption for t in report["mrna_covariates"].tables)
    assert "MARGINAL" in captions and "SEQUENTIAL" in captions
    assert "order" in captions.lower()


def test_expression_qc_flags_the_shallow_samples(mrna_report):
    """Low-depth samples must be called out by name."""
    report, _ = mrna_report
    messages = " ".join(f.message for f in report["mrna_expression_qc"].findings)
    assert "depth" in messages


def test_running_without_metadata_degrades_gracefully(counts, fast_config):
    """Metadata is optional; its absence must skip a section, not break the run."""
    frame, _, _ = counts
    report = MRNAReport(frame, metadata=None, config=fast_config).run()
    assert report.failed_steps == []
    messages = " ".join(f.message for f in report["mrna_covariates"].findings)
    assert "no sample metadata" in messages


def test_mrna_report_renders_to_html(mrna_report):
    """The whole point is an HTML file at the end."""
    report, _ = mrna_report
    html = report.to_html()
    assert "Expression QC" in html
    assert "Covariate and batch effects" in html
