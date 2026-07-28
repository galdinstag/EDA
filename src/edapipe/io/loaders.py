"""Reading tabular data from files.

A thin dispatch over pandas readers, existing so the CLI can accept whatever a user
happens to have -- CSV, TSV, Parquet, Excel -- without every call site repeating the
format sniffing.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

__all__ = ["SUPPORTED_SUFFIXES", "load_table"]

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES: dict[str, str] = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".txt": "tsv",
    ".tab": "tsv",
    ".parquet": "parquet",
    ".pq": "parquet",
    ".feather": "feather",
    ".xlsx": "excel",
    ".xls": "excel",
}
"""File suffix to reader. ``.txt`` maps to TSV because that is what bioinformatics
tools emit; a comma-delimited ``.txt`` needs an explicit ``--sep``."""


def load_table(
    path: str | Path,
    *,
    index_col: int | str | None = 0,
    sep: str | None = None,
) -> pd.DataFrame:
    """Read a table, dispatching on the file suffix.

    Parameters
    ----------
    path:
        File to read. Compressed variants (``.csv.gz``, ``.tsv.bz2``) are handled by
        pandas transparently.
    index_col:
        Column to use as the index. Defaults to the first, which is the convention for
        expression matrices and most exported data frames. Pass ``None`` for a file
        with no label column.
    sep:
        Explicit delimiter, overriding the suffix-based guess.

    Returns
    -------
    pandas.DataFrame

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the suffix is not recognised.
    """
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"no such file: {target}")

    # Look past a compression suffix so `counts.tsv.gz` still resolves to TSV.
    suffixes = [s.lower() for s in target.suffixes]
    kind = next(
        (SUPPORTED_SUFFIXES[s] for s in reversed(suffixes) if s in SUPPORTED_SUFFIXES),
        None,
    )
    if kind is None:
        raise ValueError(
            f"unrecognised file type {target.name!r}; supported suffixes are "
            f"{sorted(SUPPORTED_SUFFIXES)}"
        )

    logger.info("reading %s as %s", target, kind)
    if kind == "parquet":
        frame = pd.read_parquet(target)
    elif kind == "feather":
        frame = pd.read_feather(target)
    elif kind == "excel":
        frame = pd.read_excel(target, index_col=index_col)
    else:
        delimiter = sep or ("\t" if kind == "tsv" else ",")
        frame = pd.read_csv(target, sep=delimiter, index_col=index_col)

    logger.info("read %d rows x %d columns", *frame.shape)
    return frame
