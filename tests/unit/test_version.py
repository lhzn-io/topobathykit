"""topobathykit.__version__ follows the installed package metadata."""

from importlib.metadata import version

import topobathykit


def test_dunder_version_matches_metadata() -> None:
    assert topobathykit.__version__ == version("topobathykit")
