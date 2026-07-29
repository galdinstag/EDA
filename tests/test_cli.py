"""The CLI must reach the same code paths as the API and fail readably."""

from __future__ import annotations

import pytest

from edapipe.cli import _parse_override, build_parser, main


@pytest.fixture(scope="module")
def tabular_csv(tmp_path_factory):
    from edapipe.fixtures.synth import mixed_frame

    path = tmp_path_factory.mktemp("data") / "table.csv"
    mixed_frame(n_rows=120).to_csv(path)
    return path


@pytest.fixture(scope="module")
def expression_files(tmp_path_factory):
    from edapipe.fixtures.synth import count_matrix

    directory = tmp_path_factory.mktemp("mrna")
    counts, metadata = count_matrix(n_samples=30, n_genes=300)
    counts.to_csv(directory / "counts.tsv", sep="\t")
    metadata.to_csv(directory / "meta.csv")
    return directory / "counts.tsv", directory / "meta.csv"


@pytest.fixture(scope="module")
def tile_files(tmp_path_factory):
    from edapipe.fixtures.synth import tile_features

    directory = tmp_path_factory.mktemp("he")
    features, metadata = tile_features(n_tiles=600, n_features=32)
    features.to_csv(directory / "tiles.csv")
    metadata.to_csv(directory / "tile_meta.csv")
    return directory / "tiles.csv", directory / "tile_meta.csv"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("correlation.max_features_dense=8000", ("correlation.max_features_dense", 8000)),
        ("plotting.enabled=false", ("plotting.enabled", False)),
        ("mrna.n_hvg=500", ("mrna.n_hvg", 500)),
        # Not valid JSON, so it falls back to a plain string -- the user should not
        # have to quote a title as JSON.
        ("report.title=My cohort", ("report.title", "My cohort")),
    ],
)
def test_override_parsing_infers_types(text, expected):
    assert _parse_override(text) == expected


def test_override_without_equals_is_rejected():
    import argparse

    with pytest.raises(argparse.ArgumentTypeError, match="key=value"):
        _parse_override("no-equals-sign")


def test_run_writes_a_report(tabular_csv, tmp_path, capsys):
    output = tmp_path / "out.html"
    code = main(
        [
            "run",
            str(tabular_csv),
            "-o",
            str(output),
            "--no-plots",
            "--set",
            "distributions.fit_max_columns=6",
            "-q",
        ]
    )
    assert code == 0
    assert output.exists()
    assert "Dataset overview" in output.read_text(encoding="utf-8")
    assert str(output) in capsys.readouterr().out


def test_overrides_reach_the_config(tabular_csv, tmp_path):
    """`--set` must actually change behaviour, not merely be accepted."""
    output = tmp_path / "titled.html"
    assert main(["run", str(tabular_csv), "-o", str(output), "--no-plots",
                 "--title", "Cohort Alpha", "-q"]) == 0
    assert "Cohort Alpha" in output.read_text(encoding="utf-8")


def test_mrna_subcommand_writes_a_report(expression_files, tmp_path):
    counts, metadata = expression_files
    output = tmp_path / "mrna.html"
    code = main(
        ["mrna", str(counts), "--metadata", str(metadata), "-o", str(output), "--no-plots", "-q"]
    )
    assert code == 0
    assert "Expression QC" in output.read_text(encoding="utf-8")


def test_he_subcommand_writes_a_report(tile_files, tmp_path):
    features, metadata = tile_files
    output = tmp_path / "he.html"
    code = main(
        ["he", str(features), "--metadata", str(metadata), "-o", str(output), "--no-plots", "-q"]
    )
    assert code == 0
    assert "Outlier tiles and artifact detection" in output.read_text(encoding="utf-8")


def test_he_scores_csv_is_written_only_when_asked(tile_files, tmp_path):
    """The score table is the point of this mode, but it is still a side effect."""
    features, metadata = tile_files

    quiet = tmp_path / "quiet"
    quiet.mkdir()
    assert main(["he", str(features), "-o", str(quiet / "he.html"), "--no-plots", "-q"]) == 0
    assert not list(quiet.glob("*.csv")), "a CSV was written without --scores-csv"

    scores = tmp_path / "scores.csv"
    code = main(
        [
            "he",
            str(features),
            "--metadata",
            str(metadata),
            "-o",
            str(tmp_path / "he2.html"),
            "--scores-csv",
            str(scores),
            "--no-plots",
            "-q",
        ]
    )
    assert code == 0
    import pandas as pd

    exported = pd.read_csv(scores, index_col=0)
    assert len(exported) == 600, "the export must cover every tile, not the displayed head"
    assert "outlier_score" in exported.columns


def test_he_coordinate_flags_must_be_given_together(tile_files, tmp_path):
    features, _ = tile_files
    code = main(
        ["he", str(features), "-o", str(tmp_path / "he.html"), "--x-column", "x", "--no-plots", "-q"]
    )
    assert code == 1, "one half of a coordinate pair should be rejected, not silently ignored"


def test_demo_subcommand_needs_no_input(tmp_path):
    output = tmp_path / "demo.html"
    assert main(["demo", "-o", str(output), "--no-plots", "-q"]) == 0
    assert output.exists()


def test_missing_file_exits_one_with_a_readable_message(tmp_path, capsys):
    """An expected failure prints one actionable line, not a traceback."""
    assert main(["run", str(tmp_path / "absent.csv"), "-q"]) == 1
    captured = capsys.readouterr()
    assert "no such file" in captured.err
    assert "Traceback" not in captured.err


def test_ambiguous_orientation_exits_one_with_guidance(tmp_path, capsys):
    """A SchemaError must reach the user as advice, not a crash."""
    import numpy as np
    import pandas as pd

    path = tmp_path / "square.csv"
    rng = np.random.default_rng(0)
    pd.DataFrame(
        rng.poisson(10, size=(25, 25)),
        index=[f"r{i}" for i in range(25)],
        columns=[f"c{i}" for i in range(25)],
    ).to_csv(path)

    assert main(["mrna", str(path), "-q"]) == 1
    captured = capsys.readouterr()
    assert "orientation=" in captured.err, "the message must name the fix"
    assert "Traceback" not in captured.err


def test_parser_exposes_both_entry_points():
    parser = build_parser()
    assert parser.parse_args(["run", "x.csv"]).command == "run"
    assert parser.parse_args(["mrna", "x.tsv"]).command == "mrna"
    with pytest.raises(SystemExit):
        parser.parse_args([])
