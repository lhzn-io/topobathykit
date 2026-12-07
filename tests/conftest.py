"""Shared test setup: no test reaches VDatum or the BlueTopo bucket to learn current versions."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from topobathykit import vdatum

TEST_VDATUM_RELEASE = "4.8"


@pytest.fixture(autouse=True)
def _offline_vintages(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Pin the VDatum release, keep offsets in a temporary database, skip scheme checks."""
    monkeypatch.setenv("TOPOBATHY_VDATUM_RELEASE", TEST_VDATUM_RELEASE)
    monkeypatch.setenv("TOPOBATHY_BLUETOPO_SCHEME_REFRESH", "0")
    monkeypatch.setattr(vdatum, "VDATUM_DB_PATH", tmp_path / "vdatum.sqlite")
    vdatum.clear_memo()
    yield
    vdatum.clear_memo()
