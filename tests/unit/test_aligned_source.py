"""
Tests that a source on the canvas grid reaches the canvas unchanged.

Background: the NOAA topobathy provider resampled every tile onto a grid of its own,
built in EPSG:4326 from the unsnapped halo bounds, and the runtime then resampled
that grid onto the canvas. A 1 m survey in EPSG:6347 fused onto a 1 m EPSG:6347
canvas, whose pixels coincide with the survey's, came out 7 mm (median) and 10 cm
(99th percentile) off its own values. The provider now resamples onto the canvas
grid the runtime passes down (or, without one, onto a grid snapped to whole pixel
multiples), and `align_to_grid` copies a source whose pixels coincide with the
grid's.
"""

from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pytest
import xarray as xr
import yaml
from affine import Affine
from pyproj import Transformer
from rasterio.enums import Resampling
from shapely.geometry import box

import topobathykit.runtime as runtime
from topobathykit.providers.base import align_to_grid, grid_for_bounds

UTM = "EPSG:6347"  # NAD83(2011) / UTM zone 18N
# A 1 m tile on whole-meter edges, as NOAA Digital Coast topobathy tiles are.
TILE_WEST, TILE_NORTH = 605_000.0, 4_530_600.0
TILE_PX = 600


def _utm_tile() -> xr.DataArray:
    """A 600 x 600 tile at 1 m whose values change between any two pixels."""
    rng = np.random.default_rng(10274)
    z = rng.normal(-2.0, 1.5, (TILE_PX, TILE_PX)).astype(np.float32)
    z[100:120, 200:260] = np.nan  # a void, which must stay a void
    xs = TILE_WEST + np.arange(TILE_PX) + 0.5
    ys = TILE_NORTH - np.arange(TILE_PX) - 0.5
    da = xr.DataArray(z, coords={"y": ys, "x": xs}, dims=("y", "x"), name="elevation")
    da.rio.write_crs(UTM, inplace=True)
    da.rio.write_transform(Affine.translation(TILE_WEST, TILE_NORTH) @ Affine.scale(1.0, -1.0), inplace=True)
    return da


def _tile_lonlat_bounds() -> tuple[float, float, float, float]:
    to_ll = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True)
    return tuple(  # type: ignore[return-value]
        to_ll.transform_bounds(TILE_WEST, TILE_NORTH - TILE_PX, TILE_WEST + TILE_PX, TILE_NORTH)
    )


def _values_at(ds_xy: xr.DataArray, tile: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    """(fused, source) values at the fused pixels that fall inside the tile."""
    inside = ds_xy.sel(x=slice(TILE_WEST, TILE_WEST + TILE_PX), y=slice(TILE_NORTH, TILE_NORTH - TILE_PX))
    assert inside.size > 0
    source = tile.sel(x=inside.x, y=inside.y)
    return np.asarray(inside.values), np.asarray(source.values)


def test_align_to_grid_copies_a_whole_pixel_offset_exactly() -> None:
    tile = _utm_tile()
    # A grid 37 columns east and 12 rows south of the tile's origin, overhanging its corner.
    transform = Affine.translation(TILE_WEST + 37, TILE_NORTH - 12) @ Affine.scale(1.0, -1.0)
    for resampling in (Resampling.bilinear, Resampling.cubic, Resampling.nearest):
        out = align_to_grid(tile, UTM, transform, (700, 700), resampling)
        np.testing.assert_array_equal(out.values[: TILE_PX - 12, : TILE_PX - 37], tile.values[12:, 37:])
        assert np.isnan(out.values[TILE_PX - 12 :, :]).all()
        assert np.isnan(out.values[:, TILE_PX - 37 :]).all()
        assert out.rio.transform() == transform


def test_align_to_grid_still_resamples_a_fractional_offset() -> None:
    tile = _utm_tile()
    transform = Affine.translation(TILE_WEST + 0.5, TILE_NORTH) @ Affine.scale(1.0, -1.0)
    out = align_to_grid(tile, UTM, transform, (TILE_PX, TILE_PX - 1), Resampling.bilinear)
    both = np.isfinite(out.values) & np.isfinite(tile.values[:, :-1])
    assert not np.array_equal(out.values[both], tile.values[:, :-1][both])


def test_snapped_grid_lands_on_whole_multiples() -> None:
    transform, (height, width) = grid_for_bounds(
        (605_000.3, 4_530_000.7, 605_010.2, 4_530_009.9), UTM, 1.0, snap=True
    )
    assert (transform.c, transform.f) == (605_000.0, 4_530_010.0)
    assert (height, width) == (10, 11)


def _fresh_provider(cache_dir: Path) -> Any:
    from topobathykit.providers.noaa_topobathy import NoaaTopobathyProvider

    NoaaTopobathyProvider._singleton = None
    NoaaTopobathyProvider._cls_spatial_index = None
    NoaaTopobathyProvider._cls_projects.clear()
    NoaaTopobathyProvider._cls_projects_metadata_urls.clear()
    NoaaTopobathyProvider._cls_tile_indices.clear()
    provider = NoaaTopobathyProvider(cache_dir=str(cache_dir))
    provider._projects.update({"10274": "Project_10274"})
    NoaaTopobathyProvider._cls_tile_indices["10274"] = gpd.GeoDataFrame(
        {"name": ["t.tif"]}, geometry=[box(*_tile_lonlat_bounds())], crs="EPSG:4326"
    )
    return provider


def _patched(provider: Any) -> ExitStack:
    stack = ExitStack()
    stack.enter_context(patch.object(provider, "find_projects_by_box", return_value=["10274"]))
    stack.enter_context(patch.object(provider, "fetch_tile", side_effect=lambda *_a, **_k: _utm_tile()))
    return stack


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOPOBATHYKIT_CACHE_DIR", str(tmp_path / "cache"))


def test_provider_fetch_in_the_tile_crs_round_trips_exactly(tmp_path: Path) -> None:
    """Fetched at 1 m in its own CRS, without a canvas, the tile comes back unchanged."""
    provider = _fresh_provider(tmp_path)
    bbox = (TILE_WEST + 100.3, TILE_NORTH - 500.6, TILE_WEST + 480.2, TILE_NORTH - 50.1)
    with _patched(provider):
        ds = provider.fetch_layer(bbox, resolution=1.0, crs=UTM)
    fused, source = _values_at(ds["elevation"], _utm_tile())
    assert np.isfinite(fused).sum() > 100_000
    np.testing.assert_array_equal(fused, source)


def test_runtime_cell_on_the_tile_grid_round_trips_exactly(tmp_path: Path) -> None:
    """A policy in the tile's CRS at 1 m reads every tile pixel unchanged into the cell."""
    provider = _fresh_provider(tmp_path / "tb")
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(
        yaml.dump(
            {
                "name": "AlignedSourceTest",
                "crs": UTM,
                "variables": [
                    {"name": "elevation", "steps": [{"provider": "noaa_topobathy", "operation": "overwrite"}]}
                ],
            }
        )
    )
    policy = runtime._resolve_policy(str(policy_path))
    west, south, east, north = _tile_lonlat_bounds()
    # A small cell inside the tile; its halo reaches past the tile on every side.
    cell = (west + 0.001, south + 0.001, east - 0.001, north - 0.001)
    with _patched(provider):
        ds = runtime._run_cell(policy, cell, 1.0, None, UTM)
    fused, source = _values_at(ds["elevation"], _utm_tile())
    assert np.isfinite(fused).sum() > 100_000
    np.testing.assert_array_equal(fused, source)
    assert np.isnan(fused[np.isnan(source)]).all()
