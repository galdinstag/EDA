"""Report rendering, figure budgeting, and the safety properties of the output."""

from __future__ import annotations

import ast
import base64
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes

import edapipe
from edapipe import EDAReport
from edapipe.config import EDAConfig, PlottingConfig
from edapipe.plotting.capture import FigureBudget, encode_figure, new_figure
from edapipe.plotting.mrna_plots import plot_embedding_scatter
from edapipe.report.renderer import slugify

SRC = Path(edapipe.__file__).parent


@pytest.fixture(scope="module")
def html(request):
    """A rendered report over the synthetic frame, with figures enabled."""
    from edapipe.fixtures.synth import mixed_frame

    config = EDAConfig(
        distributions={"fit_max_columns": 30},
        report={"timestamp": "2026-01-01 00:00"},
        runtime={"n_jobs": 1, "progress": False},
    )
    return EDAReport(mixed_frame(), config=config, name="synthetic").run().to_html()


# --- Self-containment ---------------------------------------------------------


def test_report_is_a_single_self_contained_file(html):
    """No external requests: it must open on a machine with no network."""
    assert html.startswith("<!DOCTYPE html>")
    assert "<style>" in html, "the stylesheet is inlined"
    assert "data:image/png;base64," in html, "figures are embedded"

    external = re.findall(r'(?:src|href)="(?!#|data:)([^"]+)"', html)
    assert not external, f"report references external resources: {external}"


def test_report_contains_every_section(html):
    """Each analysis contributes a section with an anchor the contents list points at."""
    for title in (
        "Dataset overview",
        "Missing values",
        "Distributions",
        "Outliers and extreme values",
        "Correlation structure",
        "Feature groups and redundancy",
    ):
        assert title in html, f"missing section: {title}"
    for anchor in ("summary", "overview", "correlation", "appendix"):
        assert f'id="{anchor}"' in html


def test_embedded_images_are_valid_png(html):
    """A truncated or mis-encoded payload would render as a broken image."""
    payloads = re.findall(r'src="data:image/png;base64,([^"]+)"', html)
    assert payloads, "no figures were embedded"
    for payload in payloads[:5]:
        assert base64.b64decode(payload).startswith(b"\x89PNG\r\n\x1a\n")


# --- Escaping -----------------------------------------------------------------


def test_hostile_column_names_are_escaped(html):
    """The fixture ships a `<script>` column name precisely so this is always tested."""
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html

    # The only script tag permitted is the report's own scroll-spy.
    assert len(re.findall(r"<script[^>]*>", html)) == 1


def test_hostile_cell_values_are_escaped():
    """Markup in the *data* must be escaped too, not just in the column names.

    The payload is made the modal level deliberately: the categorical summary reports
    the dominant value, so anything rarer would never reach the rendered output and
    the test would pass without exercising the escaping at all.
    """
    payload = "<img src=x onerror=alert(1)>"
    frame = pd.DataFrame(
        {
            "category": [payload] * 30 + ["safe"] * 10,
            "value": np.arange(40, dtype=float),
        }
    )
    html = EDAReport(frame, config=EDAConfig(plotting={"enabled": False})).run().to_html()
    assert payload in frame["category"].to_numpy(), "sanity: the payload is in the input"
    assert payload not in html, "raw markup reached the rendered report"
    assert "&lt;img src=x onerror" in html, "the payload should appear, escaped"


@pytest.mark.parametrize(
    ("value", "expected"),
    [("Feature A", "feature-a"), ("a/b?c", "a-b-c"), ("???", "item"), ("", "item")],
)
def test_slugify_always_yields_a_usable_anchor(value, expected):
    """Anchors go into HTML ids, so they must never be empty or contain markup."""
    assert slugify(value) == expected


# --- Figure construction ------------------------------------------------------


def test_title_placement_follows_what_subplots_returned():
    """`squeeze=False` yields an array even at 1x1, which has no `set_title`.

    Deciding from ``nrows``/``ncols`` instead of the returned object made a
    single-panel caller crash with ``'numpy.ndarray' object has no attribute
    'set_title'`` -- and only when the panel count happened to collapse to one.
    """
    # A single Axes carries the title itself. The theme puts titles on the left,
    # so that is the slot to read.
    fig, ax = new_figure(4, 3, title="single")
    assert isinstance(ax, Axes)
    assert ax.get_title(loc="left") == "single"
    assert fig._suptitle is None

    # A grid gets a suptitle instead, whatever its shape.
    for ncols, kwargs in ((3, {}), (1, {"squeeze": False}), (3, {"squeeze": False})):
        fig, axes = new_figure(8, 3, ncols=ncols, title="grid", **kwargs)
        assert not isinstance(axes, Axes), f"expected an array for ncols={ncols} {kwargs}"
        assert fig._suptitle.get_text() == "grid"
        assert np.asarray(axes).size == ncols


def test_single_panel_embedding_scatter_renders(counts):
    """Metadata with no low-cardinality column collapses the grid to one panel."""
    frame, _, _ = counts
    coordinates = np.asarray(frame.iloc[:2, :].to_numpy(dtype=float).T[:, :2])

    # No metadata at all is the case that produced a 1x1 grid under squeeze=False.
    assert plot_embedding_scatter(coordinates, None, title="Embedding") is not None
    # A column with one level is skipped too, leaving the same single-panel path.
    constant = pd.DataFrame({"batch": ["a"] * len(coordinates)})
    assert plot_embedding_scatter(coordinates, constant, title="Embedding") is not None


# --- Figure budgeting ---------------------------------------------------------


def test_encoding_is_deterministic():
    """Byte-identical output across runs, so reports can be diffed and tests compared."""
    first, _ = encode_figure(new_figure(4, 3)[0])
    second, _ = encode_figure(new_figure(4, 3)[0])
    assert first == second, "PNG metadata is leaking non-determinism into the output"


def test_dpi_steps_down_to_meet_the_per_figure_cap():
    """A tight budget must reduce resolution rather than emit an oversized figure."""
    fig, ax = new_figure(10, 8)
    rng = np.random.default_rng(0)
    ax.scatter(rng.normal(size=20_000), rng.normal(size=20_000), s=2)

    generous, big = encode_figure(fig, PlottingConfig(dpi_ladder=(200,), max_figure_kb=100_000))
    tight, small = encode_figure(fig, PlottingConfig(dpi_ladder=(200, 110, 60), max_figure_kb=60))
    assert small < big, "the tight budget did not reduce the payload"
    assert len(tight) < len(generous)


def test_budget_drops_figures_loudly_once_exhausted():
    """A truncated report that says so is honest; one that stays silent is not."""
    budget = FigureBudget(max_total_bytes=1)
    cfg = PlottingConfig()
    assert budget.try_encode(new_figure(4, 3)[0], cfg, "first") is None
    assert budget.dropped == 1
    assert "dropped" in budget.summary()


def test_exhausted_budget_becomes_a_warning_in_the_report():
    """The reader must be told that figures are missing."""
    from edapipe.fixtures.synth import mixed_frame

    config = EDAConfig(
        plotting={"max_total_mb": 0},
        distributions={"fit_max_columns": 10},
        runtime={"n_jobs": 1, "progress": False},
    )
    html = EDAReport(mixed_frame(), config=config).run().to_html()
    assert "image budget was exhausted" in html


# --- Library hygiene ----------------------------------------------------------


def _imported_modules(path: Path) -> set[str]:
    """Return every module name imported by a source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def test_library_code_never_imports_pyplot():
    """pyplot brings global figure state and a backend chosen at import time.

    Using it would make the package unsafe in threads and worker processes, and would
    leak a figure per plot unless every one were explicitly closed. Figures are built
    from `matplotlib.figure.Figure` with an explicit Agg canvas instead, and this test
    is what keeps it that way.
    """
    offenders = [
        path.relative_to(SRC)
        for path in SRC.rglob("*.py")
        if any("pyplot" in name for name in _imported_modules(path))
    ]
    assert not offenders, f"these modules import pyplot: {offenders}"


def test_banned_seaborn_helpers_are_not_used():
    """clustermap and pairplot force pyplot and do not scale; we have replacements.

    Checked against the parsed syntax tree rather than the raw text, so that the
    docstrings explaining *why* these are banned do not themselves trip the test.
    """
    banned = {"clustermap", "pairplot"}
    offenders: list[str] = []

    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr in banned
                and isinstance(node.value, ast.Name)
                and node.value.id in {"sns", "seaborn"}
            ):
                offenders.append(f"{path.relative_to(SRC)}:{node.lineno} -> {node.attr}")

    assert not offenders, f"banned seaborn helpers called at: {offenders}"


def test_importing_edapipe_is_cheap():
    """The top-level import must not drag in matplotlib, scipy, and sklearn.

    Those are deferred behind a module __getattr__ so that `import edapipe` stays fast
    in a notebook and for anyone who only wants the config objects.
    """
    import subprocess
    import sys

    code = (
        "import sys, edapipe; "
        "heavy = [m for m in ('matplotlib', 'sklearn', 'scipy.stats') if m in sys.modules]; "
        "print(','.join(heavy))"
    )
    output = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert output == "", f"import edapipe eagerly loaded: {output}"


# --- Determinism ---------------------------------------------------------------


_TIMING = re.compile(r"\d+\.\d+s")


def _without_timings(html: str) -> str:
    """Blank out wall-clock durations, which are legitimately run-to-run variable.

    Everything else in the report -- every figure byte, table cell, and finding --
    must be reproducible; the elapsed seconds in the header and appendix must not be,
    since they measure the machine rather than the data.
    """
    return _TIMING.sub("Xs", html)


def test_the_same_input_produces_the_same_report():
    """Reproducibility: identical input and config give an identical document.

    This is what makes a report trustworthy as an artifact -- two people running the
    same analysis get the same file, so a difference between two reports means a
    difference in the data.
    """
    from edapipe.fixtures.synth import mixed_frame

    config = EDAConfig(
        distributions={"fit_max_columns": 12},
        report={"timestamp": "2026-01-01 00:00"},
        runtime={"n_jobs": 1, "progress": False},
    )
    first = EDAReport(mixed_frame(), config=config, name="x").run().to_html()
    second = EDAReport(mixed_frame(), config=config, name="x").run().to_html()
    assert _without_timings(first) == _without_timings(second)


def test_figures_are_byte_identical_across_runs():
    """The strongest form of the determinism claim: the embedded PNGs match exactly."""
    from edapipe.fixtures.synth import mixed_frame

    config = EDAConfig(
        distributions={"fit_max_columns": 8},
        report={"timestamp": "2026-01-01 00:00"},
        runtime={"n_jobs": 1, "progress": False},
    )
    pattern = re.compile(r'src="data:image/png;base64,([^"]+)"')
    first = pattern.findall(EDAReport(mixed_frame(), config=config, name="x").run().to_html())
    second = pattern.findall(EDAReport(mixed_frame(), config=config, name="x").run().to_html())
    assert first and first == second


def test_config_fingerprint_ignores_only_the_timestamp():
    """Two runs of the same analysis share a fingerprint; a real change breaks it."""
    base = EDAConfig()
    assert base.replace(**{"report.timestamp": "later"}).fingerprint() == base.fingerprint()
    assert base.replace(**{"correlation.method": "spearman"}).fingerprint() != base.fingerprint()


def test_saving_writes_a_file(tmp_path):
    """`save` creates parent directories and returns the resolved path."""
    frame = pd.DataFrame({"a": np.arange(30, dtype=float), "b": np.arange(30, dtype=float) ** 2})
    destination = tmp_path / "nested" / "report.html"
    written = EDAReport(frame, config=EDAConfig(plotting={"enabled": False})).run().save(destination)
    assert written == destination.resolve()
    assert written.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
