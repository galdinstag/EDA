"""Command-line interface.

Two subcommands mirroring the two entry points::

    edapipe run counts.csv -o report.html
    edapipe mrna counts.tsv --metadata samples.csv -o mrna.html

Configuration follows the same three-layer pattern as the Python API: defaults, then
an optional JSON file, then ``--set`` overrides using the dotted keys that
:meth:`~edapipe.config.ConfigBase.replace` understands. That means every knob
documented for the API is reachable from the shell without the CLI needing a flag for
each one.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from edapipe.config import EDAConfig
from edapipe.core.errors import EDAError
from edapipe.utils.logging import configure_logging
from edapipe.version import __version__

__all__ = ["build_parser", "main"]

logger = logging.getLogger(__name__)


def _parse_override(text: str) -> tuple[str, Any]:
    """Parse a ``key=value`` override, inferring the value's type via JSON.

    JSON parsing gives ``true``/``false``/numbers/``null``/lists for free with correct
    types, and anything that is not valid JSON falls back to a plain string -- so
    ``--set report.title=Cohort A`` works without the user quoting it as JSON.

    Examples
    --------
    >>> _parse_override("correlation.max_features_dense=8000")
    ('correlation.max_features_dense', 8000)
    >>> _parse_override("plotting.enabled=false")
    ('plotting.enabled', False)
    >>> _parse_override("report.title=My cohort")
    ('report.title', 'My cohort')
    """
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"--set expects key=value, got {text!r}")
    key, _, raw = text.partition("=")
    try:
        return key.strip(), json.loads(raw)
    except json.JSONDecodeError:
        return key.strip(), raw


def _resolve_config(args: argparse.Namespace) -> EDAConfig:
    """Layer the config file and CLI overrides onto the defaults."""
    config = EDAConfig.from_json(args.config) if args.config else EDAConfig()
    if args.set:
        config = config.replace(**dict(args.set))
    if getattr(args, "no_plots", False):
        config = config.replace(**{"plotting.enabled": False})
    if args.title:
        config = config.replace(**{"report.title": args.title})
    return config


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser, exposed separately so it can be tested."""
    parser = argparse.ArgumentParser(
        prog="edapipe",
        description="Exploratory data analysis reports for tabular and mRNA expression data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  edapipe run data.csv -o report.html\n"
            "  edapipe run data.csv --set distributions.fit_max_columns=2000\n"
            "  edapipe mrna counts.tsv --metadata samples.csv -o mrna.html\n"
            "  edapipe demo -o demo.html\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"edapipe {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("-o", "--output", default=None, help="output HTML path")
        sub.add_argument("--config", default=None, help="JSON config file")
        sub.add_argument(
            "--set",
            action="append",
            type=_parse_override,
            metavar="KEY=VALUE",
            help="override a config value by dotted key; repeatable",
        )
        sub.add_argument("--title", default=None, help="report title")
        sub.add_argument("--no-plots", action="store_true", help="skip figures (much faster)")
        sub.add_argument("-v", "--verbose", action="store_true", help="debug logging")
        sub.add_argument("-q", "--quiet", action="store_true", help="warnings and errors only")

    run = subparsers.add_parser("run", help="generic EDA report for a tabular dataset")
    run.add_argument("input", help="CSV, TSV, Parquet, Feather, or Excel file")
    run.add_argument(
        "--index-col",
        default="0",
        help="index column, by position or name; 'none' for no index column",
    )
    run.add_argument("--sep", default=None, help="explicit delimiter for text files")
    add_common(run)

    mrna = subparsers.add_parser("mrna", help="mRNA expression QC report")
    mrna.add_argument("input", help="expression matrix in either orientation")
    mrna.add_argument("--metadata", default=None, help="per-sample metadata table")
    mrna.add_argument("--gene-lengths", default=None, help="two-column gene length table, for TPM")
    mrna.add_argument(
        "--orientation",
        choices=["auto", "samples_x_genes", "genes_x_samples"],
        default="auto",
        help="matrix layout; 'auto' infers it and fails loudly when ambiguous",
    )
    mrna.add_argument(
        "--include-generic",
        action="store_true",
        help="also run the generic analyses over the normalised matrix",
    )
    mrna.add_argument("--sep", default=None, help="explicit delimiter for text files")
    add_common(mrna)

    demo = subparsers.add_parser("demo", help="run against built-in synthetic data")
    demo.add_argument(
        "--kind", choices=["tabular", "mrna"], default="tabular", help="which demo dataset"
    )
    add_common(demo)

    return parser


def _run_generic(args: argparse.Namespace, config: EDAConfig) -> Path:
    """Handle the ``run`` subcommand."""
    from edapipe.core.pipeline import EDAReport
    from edapipe.io.loaders import load_table

    index_col: int | str | None
    if str(args.index_col).lower() in {"none", "null", ""}:
        index_col = None
    elif str(args.index_col).isdigit():
        index_col = int(args.index_col)
    else:
        index_col = args.index_col

    frame = load_table(args.input, index_col=index_col, sep=args.sep)
    output = Path(args.output or Path(args.input).with_suffix(".eda.html"))
    return EDAReport(frame, config=config, name=Path(args.input).stem).run().save(output)


def _run_mrna(args: argparse.Namespace, config: EDAConfig) -> Path:
    """Handle the ``mrna`` subcommand."""
    from edapipe.io.loaders import load_table
    from edapipe.mrna.pipeline import MRNAReport

    counts = load_table(args.input, index_col=0, sep=args.sep)
    metadata = load_table(args.metadata, index_col=0) if args.metadata else None

    gene_lengths = None
    if args.gene_lengths:
        lengths = load_table(args.gene_lengths, index_col=0)
        gene_lengths = lengths.iloc[:, 0]

    output = Path(args.output or Path(args.input).with_suffix(".mrna.html"))
    report = MRNAReport(
        counts,
        metadata=metadata,
        gene_lengths=gene_lengths,
        config=config,
        orientation=args.orientation,
        name=Path(args.input).stem,
        include_generic=args.include_generic,
    )
    return report.run().save(output)


def _run_demo(args: argparse.Namespace, config: EDAConfig) -> Path:
    """Handle the ``demo`` subcommand."""
    from edapipe.fixtures.synth import count_matrix, mixed_frame

    if args.kind == "mrna":
        from edapipe.mrna.pipeline import MRNAReport

        counts, metadata = count_matrix()
        output = Path(args.output or "edapipe-demo-mrna.html")
        return MRNAReport(counts, metadata=metadata, config=config).run().save(output)

    from edapipe.core.pipeline import EDAReport

    output = Path(args.output or "edapipe-demo.html")
    return EDAReport(mixed_frame(), config=config, name="synthetic demo").run().save(output)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Returns
    -------
    int
        ``0`` on success, ``1`` on an expected failure (bad input, ambiguous matrix
        orientation, exhausted memory budget), ``2`` on an unexpected one. Expected
        failures print a single actionable line; unexpected ones print a traceback,
        because those are bugs and the traceback is the bug report.
    """
    args = build_parser().parse_args(argv)
    configure_logging(verbose=args.verbose, quiet=args.quiet)

    try:
        config = _resolve_config(args)
        handler = {"run": _run_generic, "mrna": _run_mrna, "demo": _run_demo}[args.command]
        output = handler(args, config)
    except EDAError as error:
        # Raised deliberately by the package: the message already says what to do.
        print(f"error: {error}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except Exception:
        logger.exception("unexpected failure")
        return 2

    print(f"wrote {output}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
