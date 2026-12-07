"""Source vintages: restated upstream data is kept, and products name the vintages they used."""

import hashlib
import sqlite3
from pathlib import Path
from typing import Any, ClassVar, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import xarray as xr
from fastapi.testclient import TestClient
from rasterio.io import MemoryFile
from topobathyserve import main

from topobathykit import runtime, vdatum, vintages
from topobathykit.policy.schema import CompositionStep, FusionPolicy, OperatorType, VariableStrategy
from topobathykit.providers.base import Provider
from topobathykit.providers.bluetopo_archive import BlueTopoArchive, read_scheme
from topobathykit.providers.noaa_bluetopo import NoaaBlueTopoProvider
from topobathykit.providers.registry import registry
from topobathykit.vintages import VintagePinError, VintageUnavailableError

TILE = "BH4ZB5FV"
BUCKET = "https://noaa-ocs-nationalbathymetry-pds.s3.amazonaws.com/BlueTopo"


# ---------------------------------------------------------------------------
# Vintage sets
# ---------------------------------------------------------------------------


def test_vintage_set_id_is_content_addressed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOPOBATHYKIT_CACHE_DIR", str(tmp_path))
    a = {"vdatum": {"release": "4.8", "geoid": "geoid18"}, "noaa_bluetopo": {TILE: "20261116-5dd5daf4"}}
    b = {"noaa_bluetopo": {TILE: "20261116-5dd5daf4"}, "vdatum": {"geoid": "geoid18", "release": "4.8"}}
    assert vintages.set_id(a) == vintages.set_id(b)
    assert len(vintages.set_id(a)) == vintages.SET_ID_LENGTH
    assert vintages.set_id({"gmrt": {}}) == ""

    sid = vintages.save(a)
    assert vintages.load(sid) == a
    assert (tmp_path / "vintage_sets" / f"{sid}.json").is_file()
    with pytest.raises(KeyError):
        vintages.load("0123456789abcdef")
    with pytest.raises(KeyError):
        vintages.load("../etc/passwd")


def test_vintage_merge_and_attrs() -> None:
    merged = vintages.merge([{"noaa_bluetopo": {"A": "1"}}, None, {"noaa_bluetopo": {"B": "2"}}])
    assert merged == {"noaa_bluetopo": {"A": "1", "B": "2"}}
    assert vintages.from_attrs({"source_vintages_json": vintages.canonical_json(merged)}) == merged
    assert vintages.from_attrs({"source_vintages": merged}) == merged
    assert vintages.from_attrs({}) == {}


# ---------------------------------------------------------------------------
# BlueTopo archive: a re-issued tile keeps both vintages
# ---------------------------------------------------------------------------


def _write_scheme(path: Path, rows: list[tuple[str, str | None, str | None]]) -> Path:
    """A minimal tile scheme GeoPackage: the gpkg_contents row and the tile attribute columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = path.stem
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT)")
        conn.execute("INSERT INTO gpkg_contents VALUES (?, 'features')", (table,))
        conn.execute(
            f'CREATE TABLE "{table}" (tile TEXT, GeoTIFF_Link TEXT, GeoTIFF_SHA256_Checksum TEXT, '
            "RAT_Link TEXT, RAT_SHA256_Checksum TEXT, Delivered_Date TEXT)"
        )
        conn.executemany(
            f'INSERT INTO "{table}" VALUES (?, ?, ?, NULL, NULL, NULL)',
            rows,
        )
    return path


def _issue_row(date: str, payload: bytes) -> tuple[str, str, str]:
    link = f"{BUCKET}/{TILE}/BlueTopo_{TILE}_{date}.tiff"
    return TILE, link, hashlib.sha256(payload).hexdigest()


def _fake_bucket(files: dict[str, bytes]) -> Any:
    """Stands in for BlueTopoArchive.download: writes the URL's bytes, returns their SHA-256."""

    def download(url: str, dest: Path) -> str:
        data = files[url]
        dest.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    return download


def test_reissued_tile_keeps_both_vintages(tmp_path: Path) -> None:
    archive = BlueTopoArchive(tmp_path / "noaa_bluetopo")
    old_bytes, new_bytes = b"tile issued 2024-09-13", b"tile re-issued 2026-11-16"
    old_row, new_row = _issue_row("20240913", old_bytes), _issue_row("20261116", new_bytes)
    old_scheme = _write_scheme(archive.schemes_dir / "BlueTopo_Tile_Scheme_20261016_000000.gpkg", [old_row])
    new_scheme = _write_scheme(archive.schemes_dir / "BlueTopo_Tile_Scheme_20261203_000000.gpkg", [new_row])
    old_issue, new_issue = read_scheme(old_scheme)[TILE], read_scheme(new_scheme)[TILE]
    assert old_issue.vintage == f"20240913-{old_row[2][:8]}"
    assert new_issue.vintage == f"20261116-{new_row[2][:8]}"

    with patch.object(
        BlueTopoArchive, "download", side_effect=_fake_bucket({old_row[1]: old_bytes, new_row[1]: new_bytes})
    ):
        archive.ensure_archived(old_issue)
        archive.ensure_archived(new_issue)

    assert archive.vintages(TILE) == [old_issue.vintage, new_issue.vintage]
    for issue, payload in ((old_issue, old_bytes), (new_issue, new_bytes)):
        assert issue.vintage is not None
        path = archive.geotiff_path(TILE, issue.vintage)
        assert path is not None and path.read_bytes() == payload
        record = archive.record(TILE, issue.vintage)
        assert record is not None
        assert record["sha256"] == issue.geotiff_sha256
        assert record["upstream_url"] == issue.geotiff_link
        assert record["scheme"] == issue.scheme
    assert archive.local_schemes() == [old_scheme, new_scheme]


def test_archive_rejects_bytes_that_do_not_match_the_scheme(tmp_path: Path) -> None:
    archive = BlueTopoArchive(tmp_path / "noaa_bluetopo")
    row = _issue_row("20261116", b"expected")
    issue = read_scheme(
        _write_scheme(archive.schemes_dir / "BlueTopo_Tile_Scheme_20261203_000000.gpkg", [row])
    )[TILE]

    with (
        patch.object(BlueTopoArchive, "download", side_effect=_fake_bucket({row[1]: b"corrupted"})),
        pytest.raises(ValueError, match="does not match"),
    ):
        archive.ensure_archived(issue)
    assert archive.vintages(TILE) == []


def _bluetopo_provider(tmp_path: Path) -> NoaaBlueTopoProvider:
    NoaaBlueTopoProvider._singleton = None
    return NoaaBlueTopoProvider(cache_dir=str(tmp_path))


def test_new_scheme_moves_latest_and_old_vintage_stays_readable(tmp_path: Path) -> None:
    provider = _bluetopo_provider(tmp_path)
    old_bytes, new_bytes = b"old", b"new"
    old_row, new_row = _issue_row("20240913", old_bytes), _issue_row("20261116", new_bytes)
    _write_scheme(provider.archive.schemes_dir / "BlueTopo_Tile_Scheme_20261016_000000.gpkg", [old_row])
    old_vintage = read_scheme(provider.archive.local_schemes()[0])[TILE].vintage
    assert old_vintage is not None

    with (
        patch("topobathykit.providers.noaa_bluetopo.gpd.read_file", return_value=MagicMock()),
        patch.object(
            BlueTopoArchive,
            "download",
            side_effect=_fake_bucket({old_row[1]: old_bytes, new_row[1]: new_bytes}),
        ),
    ):
        assert provider.latest_vintage(TILE) == old_vintage
        old_source = provider._vintage_source(TILE, old_vintage)

        # NOAA re-issues the tile: a newer scheme names a new GeoTIFF.
        _write_scheme(provider.archive.schemes_dir / "BlueTopo_Tile_Scheme_20261203_000000.gpkg", [new_row])
        provider._scheme_next_check = 0.0
        new_vintage = provider.latest_vintage(TILE)
        assert new_vintage is not None and new_vintage != old_vintage
        new_source = provider._vintage_source(TILE, new_vintage)

        # The superseded vintage is still served from the archive, and named in the key.
        assert provider._vintage_source(TILE, old_vintage) == old_source
        assert old_source.read_bytes() == old_bytes and new_source.read_bytes() == new_bytes
        with patch.object(provider, "resolve_tiles_in_bbox", return_value=[TILE]):
            assert provider.key_vintages((0, 0, 1, 1)) == {"noaa_bluetopo": {TILE: new_vintage}}
            pin = {"noaa_bluetopo": {TILE: old_vintage}}
            assert provider.key_vintages((0, 0, 1, 1), pin) == pin

    # A vintage superseded before it was archived cannot be served.
    with pytest.raises(VintageUnavailableError):
        provider._vintage_source(TILE, "20230101-deadbeef")
    with pytest.raises(VintageUnavailableError):
        provider._vintage_source(TILE, "legacy-20261020")


def test_bluetopo_pin_must_name_every_tile_with_data(tmp_path: Path) -> None:
    provider = _bluetopo_provider(tmp_path)
    with (
        patch.object(provider, "resolve_tiles_in_bbox", return_value=["A", "B", "NODATA"]),
        patch.object(
            provider, "latest_vintage", side_effect=lambda t: None if t == "NODATA" else f"{t}-latest"
        ),
    ):
        assert provider.key_vintages((0, 0, 1, 1)) == {"noaa_bluetopo": {"A": "A-latest", "B": "B-latest"}}
        with pytest.raises(VintagePinError, match="B"):
            provider.key_vintages((0, 0, 1, 1), {"noaa_bluetopo": {"A": "A-old"}})
        with pytest.raises(VintagePinError):
            provider.fetch_layer((0, 0, 1, 1), pin={"noaa_bluetopo": {"A": "A-old"}})


def test_bluetopo_fetch_loads_and_records_the_pinned_vintage(tmp_path: Path) -> None:
    provider = _bluetopo_provider(tmp_path)
    x, y = np.linspace(-72.0, -71.9, 16), np.linspace(41.1, 41.0, 16)
    tile = xr.Dataset(
        {
            "elevation": (("y", "x"), np.full((16, 16), -5.0, dtype=np.float32)),
            "source_id": (("y", "x"), np.ones((16, 16), dtype=np.uint32)),
        },
        coords={"x": x, "y": y},
    ).rio.write_crs("EPSG:4326")
    loaded: list[str | None] = []

    def _load(tid: str, bbox: Any, vintage: str | None = None) -> xr.Dataset:
        loaded.append(vintage)
        out = cast(xr.Dataset, tile.copy())
        out.attrs["bluetopo_vintage"] = vintage or "20261116-5dd5daf4"
        return out

    with (
        patch.object(provider, "resolve_tiles_in_bbox", return_value=[TILE]),
        patch.object(provider, "load_tile_as_da", side_effect=_load),
        patch.object(provider, "_resolve_from_sidecar_rat", return_value=None),
        patch.object(provider, "get_source_survey_id", return_value="H_TEST"),
    ):
        latest = provider.fetch_layer(bbox=(-72.0, 41.0, -71.9, 41.1), crs="EPSG:4326")
        pinned = provider.fetch_layer(
            bbox=(-72.0, 41.0, -71.9, 41.1),
            crs="EPSG:4326",
            pin={"noaa_bluetopo": {TILE: "20240913-0a1b2c3d"}},
        )

    assert loaded == [None, "20240913-0a1b2c3d"]
    assert latest.attrs["source_vintages"] == {"noaa_bluetopo": {TILE: "20261116-5dd5daf4"}}
    assert pinned.attrs["source_vintages"] == {"noaa_bluetopo": {TILE: "20240913-0a1b2c3d"}}


# ---------------------------------------------------------------------------
# Products: the fused result names its vintage set, and the set rebuilds it
# ---------------------------------------------------------------------------


class _VintagedProvider(Provider):
    """A provider whose upstream restates data: each vintage has its own constant value."""

    latest: ClassVar[str] = "v1"
    values: ClassVar[dict[str, float]] = {"v1": 1.0, "v2": 2.0}

    def key_vintages(self, bbox: Any, pin: Any = None) -> dict[str, dict[str, str]]:
        return {"fake": {"tile": self._vintage(pin)}}

    def _vintage(self, pin: Any) -> str:
        if pin is None:
            return self.latest
        if "fake" not in pin:
            raise VintagePinError("vintage set names no fake vintage")
        return str(pin["fake"]["tile"])

    def fetch_layer(
        self,
        bbox: tuple[float, float, float, float],
        resolution: float | None = None,
        crs: str = "EPSG:4326",
        **kwargs: Any,
    ) -> xr.DataArray:
        vintage = self._vintage(kwargs.get("pin"))
        if vintage not in self.values:
            raise VintageUnavailableError(f"fake vintage {vintage} is not archived")
        west, south, east, north = bbox
        dx, dy = (east - west) / 20, (north - south) / 20
        layer = xr.DataArray(
            np.full((20, 20), self.values[vintage], dtype=np.float32),
            coords={
                "x": np.linspace(west + dx / 2, east - dx / 2, 20),
                "y": np.linspace(north - dy / 2, south + dy / 2, 20),
            },
            dims=("y", "x"),
        )
        layer.attrs["source_vintages"] = {"fake": {"tile": vintage}}
        return cast(xr.DataArray, layer.rio.write_crs(crs))

    def get_metadata(self) -> dict[str, Any]:
        return {"name": "vintaged"}


def _fuse(client: TestClient, bbox: list[float], vintage_set: str | None = None) -> Any:
    body: dict[str, Any] = {"bbox": bbox, "resolution": 500, "format": "geotiff"}
    if vintage_set is not None:
        body["vintage_set"] = vintage_set
    return client.post("/fuse", json=body)


def _value(response: Any) -> float:
    with MemoryFile(response.content) as mem, mem.open() as src:
        return float(np.nanmean(src.read(1)))


def test_fused_product_records_and_rebuilds_from_its_vintage_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(registry._providers, "vintaged_test", _VintagedProvider)
    monkeypatch.setattr(_VintagedProvider, "latest", "v1")
    policy = FusionPolicy(
        name="Vintages",
        crs="EPSG:3857",
        variables=[
            VariableStrategy(
                name="elevation",
                steps=[CompositionStep(provider="vintaged_test", operation=OperatorType.overwrite)],
            )
        ],
    )
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(policy.model_dump_json())
    monkeypatch.setitem(main.app.dependency_overrides, main.get_policy_path, lambda: policy_path)
    monkeypatch.setenv("TOPOBATHYKIT_CACHE_DIR", str(tmp_path / "cache"))
    bbox = [-70.735, 43.049, -70.681, 43.0885]
    client = TestClient(main.app)

    first = _fuse(client, bbox)
    assert first.status_code == 200, first.text
    v1_set = first.headers["X-Topobathy-Vintage-Set"]
    assert vintages.load(v1_set) == {"fake": {"tile": "v1"}}
    assert _value(first) == pytest.approx(1.0)

    ds = runtime.run(str(policy_path), (bbox[0], bbox[1], bbox[2], bbox[3]), resolution=500)
    assert ds.attrs["vintage_set"] == v1_set
    assert ds.attrs["source_vintages"] == {"fake": {"tile": "v1"}}

    # Upstream restates the data: the default request moves to the new vintage...
    monkeypatch.setattr(_VintagedProvider, "latest", "v2")
    second = _fuse(client, bbox)
    assert second.status_code == 200, second.text
    assert second.headers["X-Topobathy-Vintage-Set"] != v1_set
    assert _value(second) == pytest.approx(2.0)

    # ...and the first product's vintage set still rebuilds the first product.
    pinned = _fuse(client, bbox, vintage_set=v1_set)
    assert pinned.status_code == 200, pinned.text
    assert pinned.headers["X-Topobathy-Vintage-Set"] == v1_set
    assert _value(pinned) == pytest.approx(1.0)

    assert _fuse(client, bbox, vintage_set="0123456789abcdef").status_code == 404
    uncovered = vintages.save({"other": {"item": "x"}})
    assert _fuse(client, bbox, vintage_set=uncovered).status_code == 409
    gone = vintages.save({"fake": {"tile": "v0"}})
    assert _fuse(client, bbox, vintage_set=gone).status_code == 410


# ---------------------------------------------------------------------------
# VDatum releases
# ---------------------------------------------------------------------------


def _api_returns(value: float) -> Any:
    return patch.object(vdatum, "_convert", return_value=(value, 0.064, "geoid18"))


def test_vdatum_release_change_keeps_both_offsets(monkeypatch: pytest.MonkeyPatch) -> None:
    with _api_returns(-0.552) as api:
        assert vdatum.get_offset("mllw_navd88", 41.25, -72.0) == pytest.approx(-0.552)
    assert api.call_count == 1

    monkeypatch.setenv("TOPOBATHY_VDATUM_RELEASE", "4.9")
    vdatum.clear_memo()
    with _api_returns(-0.560) as api:
        assert vdatum.get_offset("mllw_navd88", 41.25, -72.0) == pytest.approx(-0.560)
        # The older release is read from the cache, never from the API (which serves 4.9).
        assert vdatum.get_offset("mllw_navd88", 41.25, -72.0, release="4.8") == pytest.approx(-0.552)
        with pytest.raises(vdatum.VDatumReleaseUnavailableError):
            vdatum.get_offset("mllw_navd88", 40.0, -73.0, release="4.8")
    assert api.call_count == 1


def test_reoffset_applies_the_release_difference(monkeypatch: pytest.MonkeyPatch) -> None:
    with _api_returns(-0.552):
        offset = vdatum.get_robust_offset("mllw_navd88", 41.25, -72.0)
    attrs = vdatum.applied_offset_attrs("mllw_navd88", offset, 41.25, -72.0, "4.8")
    assert vdatum.reoffset(attrs) is None

    monkeypatch.setenv("TOPOBATHY_VDATUM_RELEASE", "4.9")
    vdatum.clear_memo()
    with _api_returns(-0.560):
        result = vdatum.reoffset(attrs)
    assert result is not None
    delta, new_attrs = result
    assert delta == pytest.approx(-0.008)
    assert new_attrs["vdatum_release"] == "4.9"
    assert vdatum.vintage_of(new_attrs) == {"release": "4.9", "geoid": "geoid18"}


def test_pinned_robust_search_treats_uncached_points_as_no_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Points without VDatum data are never cached, so the cache-only search must skip them."""
    lat, lon = 41.0, -72.0
    ring_point = (lat + 0.01, lon)

    def _convert(params: dict[str, Any]) -> tuple[float, float, str]:
        if (round(params["s_y"], 6), round(params["s_x"], 6)) == (
            round(ring_point[0], 6),
            round(ring_point[1], 6),
        ):
            return -0.5, 0.06, "geoid18"
        raise vdatum.VDatumNoDataError("no data")

    with patch.object(vdatum, "_convert", side_effect=_convert):
        built = vdatum.get_robust_offset("mllw_navd88", lat, lon)

    monkeypatch.setenv("TOPOBATHY_VDATUM_RELEASE", "4.9")
    vdatum.clear_memo()
    with patch.object(vdatum, "_convert", side_effect=AssertionError("no API call for 4.8")):
        assert vdatum.get_robust_offset("mllw_navd88", lat, lon, release="4.8") == pytest.approx(built)
        with pytest.raises(vdatum.VDatumReleaseUnavailableError):
            vdatum.get_robust_offset("mllw_navd88", 30.0, -80.0, release="4.8")


def test_canary_change_without_version_change_is_a_new_release() -> None:
    assert vdatum._record_release("4.8", -0.552, 0.064, "20261207") == "4.8"
    assert vdatum._record_release("4.8", -0.5521, 0.064, "20261208") == "4.8"
    assert vdatum._record_release("4.8", -0.570, 0.064, "20270115") == "4.8+20270115"
    assert vdatum._record_release("4.9", -0.570, 0.064, "20270301") == "4.9"


def test_mixed_or_unlabeled_vdatum_cannot_be_a_pin() -> None:
    assert vdatum.pinned_release(None) is None
    assert vdatum.pinned_release({"vdatum": {"release": "4.8", "geoid": "geoid18"}}) == "4.8"
    for release in ("4.8,4.9", vdatum.UNLABELED):
        with pytest.raises(VintagePinError):
            vdatum.pinned_release({"vdatum": {"release": release, "geoid": "geoid18"}})


# ---------------------------------------------------------------------------
# Archived data survives purges and clears
# ---------------------------------------------------------------------------


def _archive_layout(root: Path) -> dict[str, Path]:
    bt = root / "noaa_bluetopo"
    paths = {
        "scheme": bt / "schemes" / "BlueTopo_Tile_Scheme_20261203_000000.gpkg",
        "archived_tiff": bt / "archive" / TILE / "20261116-5dd5daf4" / f"BlueTopo_{TILE}_20261116.tiff",
        "rebuildable_zarr": bt / "zarr" / f"{TILE}@20261116-5dd5daf4_navd88_v3.zarr",
        "legacy_zarr": bt / "zarr" / "BH4XC5FJ@legacy-20261020_navd88_v3.zarr",
        "vdatum_db": root / "vdatum.sqlite",
        "vintage_set": root / "vintage_sets" / "0123456789abcdef.json",
        "bag_zarr": root / "ncei_bag" / "zarr" / "H12345_navd88_v2.zarr",
    }
    for key, path in paths.items():
        if key.endswith("zarr"):
            path.mkdir(parents=True, exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
    return paths


def test_is_archive_path(tmp_path: Path) -> None:
    p = _archive_layout(tmp_path)
    for key in ("scheme", "archived_tiff", "legacy_zarr", "vdatum_db", "vintage_set"):
        assert vintages.is_archive_path(p[key], tmp_path), key
    for key in ("rebuildable_zarr", "bag_zarr"):
        assert not vintages.is_archive_path(p[key], tmp_path), key
    assert not vintages.is_archive_path(Path("/elsewhere/vdatum.sqlite"), tmp_path)


def test_cache_manager_purge_keeps_archived_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from topobathykit.scripts import cache_manager

    p = _archive_layout(tmp_path)
    monkeypatch.setattr(cache_manager, "CACHE_ROOT", tmp_path)
    monkeypatch.setattr("topobathykit.vintages.get_cache_root", lambda: tmp_path)
    purged = {path for tier in cache_manager.TIERS for path in tier.purge_paths()}
    assert p["rebuildable_zarr"] in purged and p["bag_zarr"] in purged
    for key in ("scheme", "archived_tiff", "legacy_zarr", "vdatum_db", "vintage_set"):
        assert p[key] not in purged, key


def test_cache_clear_keeps_archived_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = _archive_layout(tmp_path)
    monkeypatch.setenv("TOPOBATHYKIT_CACHE_DIR", str(tmp_path))
    response = TestClient(main.app).post("/cache/clear", params={"type": "source"})
    assert response.status_code == 200, response.text
    assert not p["rebuildable_zarr"].exists() and not p["bag_zarr"].exists()
    for key in ("scheme", "archived_tiff", "legacy_zarr", "vdatum_db", "vintage_set"):
        assert p[key].exists(), key


# ---------------------------------------------------------------------------
# Migration of a cache built before vintage tracking
# ---------------------------------------------------------------------------


def _small_zarr(path: Path, attrs: dict[str, Any] | None = None) -> None:
    da = xr.DataArray(
        np.zeros((4, 4), dtype=np.float32),
        coords={"y": [3.0, 2.0, 1.0, 0.0], "x": [0.0, 1.0, 2.0, 3.0]},
        dims=("y", "x"),
        name="elevation",
        attrs=attrs or {},
    )
    da = da.rio.write_crs("EPSG:4326")
    da.to_dataset().to_zarr(path, mode="w", consolidated=True)


def test_migration_labels_bluetopo_zarrs_and_bag_releases(tmp_path: Path) -> None:
    import json

    from topobathykit.scripts import vintage_migration

    bt = tmp_path / "noaa_bluetopo"
    row = _issue_row("20261116", b"published")
    _write_scheme(bt / "BlueTopo_Tile_Scheme.gpkg", [row])
    (bt / "zarr").mkdir(parents=True)
    _small_zarr(bt / "zarr" / f"{TILE}_navd88_v2.zarr")
    _small_zarr(bt / "zarr" / "BH4XC5FJ_navd88_v2.zarr")
    (bt / "tile_url_cache.json").write_text(json.dumps({TILE: row[1]}))
    bag = tmp_path / "ncei_bag" / "zarr" / "H12345_navd88_v2.zarr"
    bag.parent.mkdir(parents=True)
    _small_zarr(bag)
    topobathy = tmp_path / "noaa_topobathy" / "zarr" / "tile_ellipsoid.zarr"
    topobathy.parent.mkdir(parents=True)
    _small_zarr(topobathy, {"vdatum_offset": -30.1, "correction_method": "VDatum Geoid18"})

    preview = vintage_migration.label_bluetopo(dry_run=True, cache_root=tmp_path)
    assert (bt / "zarr" / f"{TILE}_navd88_v2.zarr").exists()
    labels = vintage_migration.label_bluetopo(dry_run=False, cache_root=tmp_path)
    assert labels == preview

    matched = f"20261116-{row[2][:8]}"
    assert labels[TILE] == matched
    assert labels["BH4XC5FJ"].startswith("legacy-")
    renamed = bt / "zarr" / f"{TILE}@{matched}_navd88_v3.zarr"
    assert renamed.exists() and not (bt / "zarr" / f"{TILE}_navd88_v2.zarr").exists()
    with xr.open_zarr(renamed) as ds:
        assert ds.attrs["bluetopo_vintage"] == matched
    # Neither GeoTIFF is archived, so both Zarrs are the only copies and purges keep them.
    for path in (bt / "zarr").glob("*@*"):
        assert vintages.is_archive_path(path, tmp_path)

    counts = vintage_migration.label_vdatum("4.8", dry_run=False, cache_root=tmp_path)
    assert counts["bag_release_only"] == 1
    assert counts["topobathy_labeled"] == 1
    with xr.open_zarr(topobathy) as ds:
        attrs = dict(ds["elevation"].attrs)
    assert attrs["vdatum_release"] == "4.8"
    assert attrs["vdatum_offset_type"] == "ellipsoid_navd88"
    assert attrs["vdatum_offset"] == pytest.approx(-30.1)
    assert (attrs["vdatum_lat"], attrs["vdatum_lon"]) == pytest.approx((1.5, 1.5))
    with xr.open_zarr(bag) as ds:
        assert vdatum.vintage_of(dict(ds["elevation"].attrs), shifted=True) == {
            "release": "4.8",
            "geoid": "geoid18",
        }
