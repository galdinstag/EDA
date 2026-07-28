"""Single source of truth for the package version.

``pyproject.toml`` reads ``__version__`` from here via setuptools' dynamic
version attr, so the version is declared exactly once.
"""

__version__ = "0.1.0"
