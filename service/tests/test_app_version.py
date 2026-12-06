"""The service reports the installed topobathykit version, not a hardcoded string."""

from importlib.metadata import version


def test_openapi_version_matches_package() -> None:
    from topobathyserve.main import app

    assert app.version == version("topobathykit")
    assert app.openapi()["info"]["version"] == version("topobathykit")
