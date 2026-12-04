"""
Tests for the GEBCO 2025 type identifier (TID) filter (`exclude_tid` / `include_tid`).

GEBCO publishes a TID grid alongside its elevation grid, on the same 15 arc-second
coordinates; the provider caches it as `source_id`. The filter drops elevation cells by
their TID on that native grid.
"""

from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr

from topobathykit.providers.base import ProviderFetchError, mask_offset_plateaus
from topobathykit.providers.gebco_2025 import GEBCO2025Provider, mask_by_tid

TIDS = np.array(
    [
        [0, 0, 11, 11],
        [11, 17, 17, 40],
        [41, 17, 11, 70],
    ],
    dtype=np.int16,
)


def _ds(with_tid: bool = True) -> xr.Dataset:
    ny, nx = TIDS.shape
    coords = {"y": 40.0 + np.arange(ny) / 240.0, "x": -71.0 + np.arange(nx) / 240.0}
    elev = xr.DataArray(
        -100.0 - np.arange(ny * nx, dtype=np.float32).reshape(ny, nx), coords=coords, dims=("y", "x")
    )
    data = {"elevation": elev}
    if with_tid:
        data["source_id"] = xr.DataArray(TIDS, coords=coords, dims=("y", "x"))
    ds = xr.Dataset(data)
    ds.attrs["provenance_dict"] = {
        int(t): {"name": f"GEBCO 2025 (TID {int(t)})", "provider": "gebco_2025"} for t in np.unique(TIDS) if t
    }
    return ds


def test_exclude_drops_exactly_the_listed_tids() -> None:
    out = mask_by_tid(_ds(), exclude=[40, 41, 70])
    dropped = np.isin(TIDS, [40, 41, 70])
    assert np.isnan(out["elevation"].values[dropped]).all()
    np.testing.assert_array_equal(out["elevation"].values[~dropped], _ds()["elevation"].values[~dropped])
    assert (out["source_id"].values[dropped] == 0).all()
    assert out["source_id"].dtype == TIDS.dtype
    assert set(out.attrs["provenance_dict"]) == {11, 17}
    assert out.attrs["tid_masked"] == 3


def test_include_keeps_only_the_listed_tids() -> None:
    out = mask_by_tid(_ds(), include=[11, 17])
    kept = np.isin(TIDS, [11, 17])
    assert np.isfinite(out["elevation"].values[kept]).all()
    assert np.isnan(out["elevation"].values[~kept]).all()
    assert out.attrs["tid_masked"] == int((~kept).sum())


def test_missing_tid_grid_raises() -> None:
    with pytest.raises(ProviderFetchError, match="no TID grid"):
        mask_by_tid(_ds(with_tid=False), exclude=[11])


def test_exactly_one_list_is_required() -> None:
    with pytest.raises(ValueError):
        mask_by_tid(_ds())
    with pytest.raises(ValueError):
        mask_by_tid(_ds(), exclude=[11], include=[17])


def test_fetch_layer_applies_the_filter_and_passes_through_without_it(tmp_path: Any) -> None:
    provider = GEBCO2025Provider(cache_dir=tmp_path)
    bbox = (-71.0, 40.0, -70.99, 40.01)
    with patch.object(GEBCO2025Provider, "fetch", return_value=_ds()):
        plain = provider.fetch_layer(bbox, filter={})
        filtered = provider.fetch_layer(bbox, filter={"exclude_tid": [11]})
    assert int(np.isnan(plain["elevation"].values).sum()) == 0
    assert "tid_masked" not in plain.attrs
    assert int(np.isnan(filtered["elevation"].values).sum()) == int((TIDS == 11).sum())


# --- Real data: the two shelf-break artifacts that motivated these filters ----------

# (lat, lon, artifact level in m): flat blocks about 110 to 140 m shallower than the
# surveyed slope around them, found by relief QA on 2026-12-01.
SHELF_BREAK_ARTIFACTS = [(40.015, -70.855, -137.0), (40.025, -70.528, -126.0)]


@pytest.mark.integration
@pytest.mark.network
@pytest.mark.parametrize(("lat", "lon", "level"), SHELF_BREAK_ARTIFACTS)
def test_shelf_break_artifacts_are_multibeam_and_dropped_by_plateau_filter(
    lat: float, lon: float, level: float, tmp_path: Any
) -> None:
    provider = GEBCO2025Provider(cache_dir=tmp_path)
    ds = provider.fetch_layer((lon - 0.02, lat - 0.02, lon + 0.02, lat + 0.02)).compute()
    elev = ds["elevation"]
    tid = ds["source_id"]
    assert np.array_equal(elev["y"].values, tid["y"].values)
    assert np.array_equal(elev["x"].values, tid["x"].values)

    i = int(np.abs(elev["y"].values - lat).argmin())
    j = int(np.abs(elev["x"].values - lon).argmin())
    window = (slice(i - 3, i + 4), slice(j - 3, j + 4))
    patch_cells = np.abs(elev.values[window] - level) <= 2.0
    assert patch_cells.sum() >= 4
    # GEBCO labels the artifact multibeam (TID 11), so a TID filter cannot single it out.
    assert (tid.values[window][patch_cells] == 11).all()

    out, n = mask_offset_plateaus(elev, min_offset_m=50.0)
    masked = np.isnan(out.values[window]) & np.isfinite(elev.values[window])
    np.testing.assert_array_equal(masked, patch_cells)
    assert n >= int(patch_cells.sum())
