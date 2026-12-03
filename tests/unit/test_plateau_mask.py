"""
Tests for `mask_offset_plateaus` and the `drop_plateaus` step filter.

Background: on a shelf break GEBCO 2025 holds blocks of 4 to 9 cells about 120 m
shallower than the surveyed slope around them (-137 m among -250 to -280 m). They are
labeled multibeam (TID 11), like the genuine multibeam beside them, so a TID filter
cannot remove them; the despike filter cannot either, because a 3x3 median inside a
3x3 block is the block itself.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
import yaml
from affine import Affine

import topobathykit.runtime as runtime
from topobathykit.providers.base import Provider, mask_offset_plateaus
from topobathykit.providers.registry import registry


def _da(values: np.ndarray) -> xr.DataArray:
    ny, nx = values.shape
    return xr.DataArray(
        values.astype(np.float32), coords={"y": np.arange(ny), "x": np.arange(nx)}, dims=("y", "x")
    )


def _slope(ny: int = 15, nx: int = 15, step: float = 7.0) -> np.ndarray:
    """A shelf-break slope deepening southward by `step` m per row, from -200 m."""
    return np.repeat((-200.0 - step * np.arange(ny))[:, None], nx, axis=1)


def test_offset_block_on_a_slope_is_masked() -> None:
    z = _slope()
    z[6:9, 6:9] = -137.0
    z[6, 6] = -138.0  # one unit of rounding inside the block, as in the GEBCO case
    out, n = mask_offset_plateaus(_da(z), min_offset_m=50.0)
    assert n == 9
    assert np.isnan(out.values[6:9, 6:9]).all()
    keep = np.ones_like(z, dtype=bool)
    keep[6:9, 6:9] = False
    np.testing.assert_array_equal(out.values[keep], z.astype(np.float32)[keep])


def test_small_offset_is_kept() -> None:
    z = _slope()
    ring_median = -200.0 - 7.0 * 7
    z[6:9, 6:9] = ring_median + 20.0
    out, n = mask_offset_plateaus(_da(z), min_offset_m=50.0)
    assert n == 0
    np.testing.assert_array_equal(out.values, z.astype(np.float32))


def test_irregular_block_inside_real_terrain_is_masked() -> None:
    # The second shelf-break case: an L-shaped block of five cells at -126 m.
    z = _slope()
    for r, c in [(7, 5), (8, 5), (8, 6), (8, 7), (7, 6)]:
        z[r, c] = -126.0
    out, n = mask_offset_plateaus(_da(z), min_offset_m=50.0)
    assert n == 5
    assert np.isnan(out.values[8, 5:8]).all() and np.isnan(out.values[7, 5:7]).all()


def test_block_below_min_cells_is_kept() -> None:
    z = _slope()
    z[7, 7] = z[7, 8] = -137.0
    _, n = mask_offset_plateaus(_da(z), min_offset_m=50.0, min_cells=4)
    assert n == 0


def test_large_flat_is_terrain() -> None:
    # A 30 x 30 flat shelf beside a deep basin: a plateau, but larger than max_cells.
    z = np.full((40, 40), -400.0)
    z[5:35, 5:35] = -60.0
    _, n = mask_offset_plateaus(_da(z), min_offset_m=50.0, max_cells=400)
    assert n == 0


def test_gentle_slope_chaining_through_tolerance_is_not_a_patch() -> None:
    # A band falling 1 m per column links all its cells within tolerance and sits 300 m
    # above a frame too steep to link (10 m per column). The span rule rejects the band.
    band = np.repeat((-100.0 - np.arange(12))[None, :], 3, axis=0)
    frame = np.repeat((-400.0 - 10.0 * np.arange(12))[None, :], 2, axis=0)
    z = np.vstack([frame, band, frame])
    _, n = mask_offset_plateaus(_da(z), min_offset_m=50.0, max_cells=400)
    assert n == 0


def test_nan_neighbors_and_sparse_rings() -> None:
    z = np.full((7, 7), np.nan)
    z[2:5, 2:5] = -137.0
    z[1, 2] = -260.0
    z[1, 3] = -260.0
    # Two finite ring cells: too few to judge.
    _, n = mask_offset_plateaus(_da(z), min_offset_m=50.0)
    assert n == 0
    z[5, 2:5] = -260.0
    out, n = mask_offset_plateaus(_da(z), min_offset_m=50.0)
    assert n == 9
    assert np.isnan(out.values[0, 0])


# --- _run_cell integration ---------------------------------------------------------

HYDRATE_BBOX = (-70.90, 40.00, -70.87, 40.03)
CELL_BBOX = runtime._get_grid_cells(HYDRATE_BBOX, "EPSG:4326")[0][0]
RES_M = 500.0
PLATEAU = -137.0


class _PlateauSlope(Provider):
    """A slope with a 3x3 shallow block near the center, on the runtime's canvas grid.

    As in test_despike, the grid matches the EPSG:4326 canvas, so alignment is an identity.
    """

    def fetch_layer(self, bbox: Any, resolution: Any = None, crs: str = "EPSG:4326", **kw: Any) -> Any:
        min_lon, min_lat, max_lon, max_lat = bbox
        res = float(resolution) / 111320.0
        x0 = int(np.floor(min_lon / res))
        x1 = int(np.ceil(max_lon / res))
        y0 = int(np.floor(min_lat / res))
        y1 = int(np.ceil(max_lat / res))
        nx, ny = x1 - x0, y1 - y0
        z = np.repeat((-200.0 - 7.0 * np.arange(ny, dtype=np.float32))[:, None], nx, axis=1)
        cy, cx = ny // 2, nx // 2
        z[cy - 1 : cy + 2, cx - 1 : cx + 2] = PLATEAU
        da = xr.DataArray(
            z.astype(np.float32),
            coords={
                "y": (np.arange(y1 - 1, y0 - 1, -1) + 0.5) * res,
                "x": (np.arange(x0, x1) + 0.5) * res,
            },
            dims=("y", "x"),
        )
        da.rio.write_crs(crs, inplace=True)
        da.rio.write_transform(Affine.translation(x0 * res, y1 * res) @ Affine.scale(res, -res), inplace=True)
        return da

    def get_metadata(self) -> dict[str, Any]:
        return {"name": "plateau"}


@pytest.fixture
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOPOBATHYKIT_CACHE_DIR", str(tmp_path / "cache"))
    registry.register("it_plateau", _PlateauSlope)


def _run(tmp_path: Path, step_filter: dict[str, Any] | None) -> tuple[xr.Dataset, dict[str, Any]]:
    step: dict[str, Any] = {"provider": "it_plateau", "operation": "overwrite"}
    if step_filter is not None:
        step["filter"] = step_filter
    content = {
        "name": "PlateauTest",
        "crs": "EPSG:4326",
        "variables": [{"name": "elevation", "steps": [step]}],
    }
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.dump(content))
    ds = runtime._run_cell(runtime._resolve_policy(str(path)), CELL_BBOX, RES_M, None, "EPSG:4326")
    return ds, json.loads(ds.attrs["step_outcomes_json"])[0]


@pytest.mark.usefixtures("_isolated")
def test_run_cell_keeps_the_plateau_without_a_filter(tmp_path: Path) -> None:
    ds, outcome = _run(tmp_path, None)
    assert (ds["elevation"].values == PLATEAU).any()
    assert "plateaus_masked" not in outcome


@pytest.mark.usefixtures("_isolated")
def test_run_cell_drops_the_plateau_when_drop_plateaus_is_set(tmp_path: Path) -> None:
    ds, outcome = _run(tmp_path, {"drop_plateaus": {"min_offset_m": 50.0}})
    assert not (ds["elevation"].values == PLATEAU).any()
    assert outcome["status"] == "ok"
    assert outcome["plateaus_masked"] == 9
