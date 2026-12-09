"""POST /fuse writes a box inside one cached cell in both output formats.

A fusion whose box lies inside one grid cell returns that cell as read from its zarr
store, so its variables carry the store's encoding: zarr v3 codecs (``serializer``,
``compressors``, ``shards``) and ``_FillValue``. Both writers then failed after the
fusion itself had succeeded: the zarr export with "Zarr format 2 arrays do not support
`serializer`", the GeoTIFF export with "Key '_FillValue' already exists in attrs".
A box over several cells went through the mosaic, which builds fresh arrays, and
worked. Here the real runtime fuses with a synthetic provider; the second request of
each pair is served from the cache.
"""

import zipfile
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
import xarray as xr
import yaml
from affine import Affine
from fastapi.testclient import TestClient
from topobathyserve.main import app, get_policy_path

from topobathykit.providers.base import Provider
from topobathykit.providers.registry import registry

UTM = "EPSG:6347"  # NAD83(2011) / UTM zone 18N
# Inside the 0.05 degree cell (-73.70, 40.95, -73.65, 41.00).
BBOX = [-73.676, 40.9715, -73.6535, 40.9885]
RES_M = 30.0

client = TestClient(app)


class _PlaneSurface(Provider):
    """A sloping plane on an EPSG:4326 grid over the requested bbox."""

    def fetch_layer(self, bbox: Any, resolution: Any = None, crs: str = "EPSG:4326", **kw: Any) -> Any:
        west, south, east, north = bbox
        res = 0.0003
        xs = west + (np.arange(int(np.ceil((east - west) / res))) + 0.5) * res
        ys = north - (np.arange(int(np.ceil((north - south) / res))) + 0.5) * res
        lon, lat = np.meshgrid(xs, ys)
        z = (100.0 * (lon + 73.67) - 50.0 * (lat - 40.98)).astype(np.float32)
        da = xr.DataArray(z, coords={"y": ys, "x": xs}, dims=("y", "x"))
        da.rio.write_crs("EPSG:4326", inplace=True)
        da.rio.write_transform(Affine.translation(west, north) @ Affine.scale(res, -res), inplace=True)
        return da

    def get_metadata(self) -> dict[str, Any]:
        return {"name": "plane"}


POLICY = {
    "name": "CachedCellWriters",
    "crs": UTM,
    "variables": [{"name": "elevation", "steps": [{"provider": "it_plane", "operation": "overwrite"}]}],
}


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A private cache, the synthetic provider, and a default policy file for the handlers."""
    monkeypatch.setenv("TOPOBATHYKIT_CACHE_DIR", str(tmp_path / "cache"))
    registry.register("it_plane", _PlaneSurface)
    default_policy = tmp_path / "default_policy.yaml"
    default_policy.write_text(yaml.dump(POLICY))
    app.dependency_overrides[get_policy_path] = lambda: default_policy
    yield
    app.dependency_overrides.pop(get_policy_path, None)


def _payload(fmt: str) -> dict[str, Any]:
    return {"bbox": BBOX, "resolution": RES_M, "format": fmt, "policy_yaml": yaml.dump(POLICY)}


@pytest.mark.parametrize("fmt", ["geotiff", "zarr"])
def test_fresh_and_cached_cell_write_in_each_format(fmt: str) -> None:
    for request in ("fresh", "cached"):
        response = client.post("/fuse", json=_payload(fmt))
        assert response.status_code == 200, f"{request}: {response.text}"
        if fmt == "geotiff":
            with rasterio.open(BytesIO(response.content)) as tif:
                assert tif.crs.to_epsg() == 6347
                band = tif.read(1)
                assert np.isfinite(band).mean() > 0.99
                assert np.isnan(tif.nodata)
        else:
            with zipfile.ZipFile(BytesIO(response.content)) as zf:
                meta = zf.read(".zmetadata")
            assert b'"zarr_format": 2' in meta
            assert b"source_elevation" in meta
