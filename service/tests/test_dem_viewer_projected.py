"""DEM viewer mosaic of a dataset in a projected CRS other than EPSG:3857.

/meta reports bounds in degrees and the viewer lays the grid out evenly between them.
A UTM dataset's grid was painted between those bounds as it was, so its grid lines,
which cross meridians and parallels at about one degree here, were sheared onto the
lon/lat layout. The mosaic is now reprojected onto the lon/lat grid /meta describes.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from fastapi.testclient import TestClient
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).parent.parent))

from topobathyserve.main import app
from topobathyserve.routers import dem_viewer

UTM = "EPSG:6347"  # NAD83(2011) / UTM zone 18N
RES = 20.0
DATASET_ID = "beef1234_20m"
BASE = f"/api/v1/dem/datasets/{DATASET_ID}"
# Two 0.05 degree cells side by side, 1.25 degrees east of the zone's central meridian.
CELLS = {
    "w.zarr": (-73.75, 40.90, -73.70, 40.95),
    "e.zarr": (-73.70, 40.90, -73.65, 40.95),
}

client = TestClient(app)


def _field(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Elevation as a function of position: 1 m per 0.001 degree of longitude, 2 m per 0.001 of latitude."""
    out: np.ndarray = 1000.0 * (lon + 73.70) + 2000.0 * (lat - 40.92)
    return out


def _source(lon: np.ndarray) -> np.ndarray:
    """Source id by position, as a survey's id is: 1 west of 73.70 W, 2 east of it."""
    return np.where(lon < -73.70, 1, 2).astype(np.uint32)


def _write_cell(policy_dir: Path, name: str, cell_bbox: tuple[float, float, float, float]) -> None:
    """A cell as hydration writes it: the box enclosing the lon/lat cell, on the global UTM grid.

    Adjacent cells overlap where that box reaches past the cell, and hold the same values there.
    """
    to_utm = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)
    min_x, min_y, max_x, max_y = to_utm.transform_bounds(*cell_bbox, densify_pts=21)
    xs = (np.arange(np.floor(min_x / RES), np.ceil(max_x / RES)) + 0.5) * RES
    ys = (np.arange(np.ceil(max_y / RES) - 1, np.floor(min_y / RES) - 1, -1) + 0.5) * RES
    xx, yy = np.meshgrid(xs, ys)
    lon, lat = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True).transform(xx, yy)
    ds = xr.Dataset(
        {
            "elevation": (("y", "x"), _field(lon, lat).astype(np.float32)),
            "source_elevation": (("y", "x"), _source(lon)),
        },
        coords={"x": xs, "y": ys},
        attrs={"crs": UTM, "cell_bbox": list(cell_bbox), "policy_legend": ""},
    )
    ds.to_zarr(policy_dir / name, mode="w", consolidated=True)


@pytest.fixture
def policy_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "fused_zarr"
    pdir = root / "beef1234"
    pdir.mkdir(parents=True)
    monkeypatch.setattr(dem_viewer, "_fused_zarr_root", lambda: root)
    monkeypatch.setattr(
        dem_viewer, "_parse_dataset_id", lambda _root, _id, _bbox=None: (_id, "beef1234", RES, RES, None)
    )
    monkeypatch.setattr(dem_viewer, "_resolve_policy_dir", lambda _root, _prefix: pdir)
    for name, cell_bbox in CELLS.items():
        _write_cell(pdir, name, cell_bbox)
    return pdir


def _grid(meta: dict) -> tuple[np.ndarray, np.ndarray]:
    """Lon and lat of every pixel of the served grid, as the viewer places them."""
    west, south, east, north = meta["bounds"]
    w, h = meta["width"], meta["height"]
    lon = west + np.arange(w) * (east - west) / (w - 1)
    lat = north - np.arange(h) * (north - south) / (h - 1)
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    return lon_grid, lat_grid


def test_projected_mosaic_matches_the_field_at_its_lonlat_positions(policy_dir: Path) -> None:
    meta = client.get(f"{BASE}/meta").json()
    assert meta["bounds"] == [-73.75, 40.90, -73.65, 40.95]
    elev = client.get(f"{BASE}/elevation.bin").content
    values = np.frombuffer(elev, dtype=np.float32).reshape(meta["height"], meta["width"])
    lon, lat = _grid(meta)

    # Every pixel of the two cells holds data: no seam along the meridian between them.
    margin = 2 * max(meta["dx"], meta["dy"])
    inside = (
        (lon > -73.75 + margin) & (lon < -73.65 - margin) & (lat > 40.90 + margin) & (lat < 40.95 - margin)
    )
    assert np.isfinite(values[inside]).all()

    # Each pixel holds the field at its own lon/lat, to well within one pixel's change.
    tolerance = 0.25 * 1000.0 * meta["dx"]
    assert np.abs(values[inside] - _field(lon[inside], lat[inside])).max() < tolerance


def test_projected_provenance_follows_the_cells(policy_dir: Path) -> None:
    meta = client.get(f"{BASE}/meta").json()
    prov = client.get(f"{BASE}/provenance.bin").content
    ids = np.frombuffer(prov, dtype=np.uint32).reshape(meta["height"], meta["width"])
    lon, lat = _grid(meta)
    margin = 2 * max(meta["dx"], meta["dy"])
    rows = (lat > 40.90 + margin) & (lat < 40.95 - margin)
    assert (ids[rows & (lon < -73.70 - margin)] == 1).all()
    assert (ids[rows & (lon > -73.70 + margin) & (lon < -73.65 - margin)] == 2).all()
