import json
import zipfile
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import xarray as xr
from fastapi.testclient import TestClient
from topobathyserve.main import app, get_policy_path

from topobathykit.policy.loader import hash_policy, load_policy

client = TestClient(app)

_SPECIAL_POLICY = """
name: special_policy
crs: EPSG:4326
variables:
  - name: elevation
    steps:
      - provider: noaa_bluetopo
"""

_DEFAULT_POLICY = """
name: default_policy
crs: EPSG:4326
variables:
  - name: elevation
    steps:
      - provider: gebco_2025
"""


@pytest.fixture(autouse=True)
def _policy_path(tmp_path: Path) -> Iterator[None]:
    """Point get_policy_path at a real policy file for these tests only.

    The /fuse handlers load the policy to log its hash before calling run(), so the
    file must exist. The override is removed afterwards so it cannot leak into other
    test modules that share the app.
    """
    policy = tmp_path / "default_policy.yaml"
    policy.write_text(_DEFAULT_POLICY)
    (tmp_path / "special_policy.yaml").write_text(_SPECIAL_POLICY)
    app.dependency_overrides[get_policy_path] = lambda: policy
    yield
    app.dependency_overrides.pop(get_policy_path, None)


@pytest.fixture
def mock_run_dataset() -> xr.Dataset:
    """Create a minimal xarray dataset for mock returns."""
    bbox = (-74.0, 40.0, -73.0, 41.0)
    width, height = 10, 10

    # Create coords using simple linspace
    import numpy as np

    x = np.linspace(bbox[0], bbox[2], width)
    y = np.linspace(bbox[3], bbox[1], height)  # North up (descending Y) usually

    data = np.zeros((height, width))

    ds = xr.Dataset(data_vars={"elevation": (("y", "x"), data)}, coords={"y": y, "x": x})
    if not hasattr(ds, "rio"):
        pass
    ds.rio.write_crs("EPSG:4326", inplace=True)
    return ds


@patch("topobathyserve.main.run")
def test_post_fuse_with_policy_yaml(mock_run: MagicMock, mock_run_dataset: xr.Dataset) -> None:
    """Test POST /fuse with policy_yaml string."""
    mock_run.return_value = mock_run_dataset

    override_policy = """
    name: override_policy
    crs: EPSG:4326
    variables:
      - name: elevation
        steps:
          - provider: noaa_bluetopo
            filter:
              min_elevation: -50.0
    """

    payload = {
        "bbox": [-74.0, 40.0, -73.0, 41.0],
        "resolution": 30.0,
        "format": "geotiff",
        "policy_yaml": override_policy,
    }

    response = client.post("/fuse", json=payload)

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/tiff"

    # Check that run was called with the override string as 'policy_input'
    mock_run.assert_called_once()
    call_args = mock_run.call_args
    # signature: run(policy_input, bbox, resolution=..., use_cache=...)
    assert call_args.kwargs["policy_input"] == override_policy
    assert call_args.kwargs["use_cache"] is True


def _policy_hash(path: Path) -> str:
    return hash_policy(load_policy(str(path)).model_dump())


def _zarr_attrs(content: bytes) -> dict:
    with zipfile.ZipFile(BytesIO(content)) as zf:
        return dict(json.loads(zf.read(".zattrs")))


def _fuse_payload(**policy: str) -> dict:
    return {"bbox": [-74.0, 40.0, -73.0, 41.0], "resolution": 30.0, "format": "geotiff", **policy}


@pytest.mark.parametrize("name", ["special_policy", "special_policy.yaml"])
@patch("topobathyserve.main.run")
def test_post_fuse_with_policy_name(
    mock_run: MagicMock, mock_run_dataset: xr.Dataset, tmp_path: Path, name: str
) -> None:
    """A named policy is fused with that file, with or without its suffix, not the default."""
    mock_run.return_value = mock_run_dataset
    special = tmp_path / "special_policy.yaml"

    response = client.post("/fuse", json=_fuse_payload(policy_name=name))

    assert response.status_code == 200
    assert mock_run.call_args.kwargs["policy_input"] == special
    assert response.headers["X-Topobathy-Policy"] == "special_policy.yaml"
    assert response.headers["X-Topobathy-Policy-Hash"] == _policy_hash(special)
    assert _policy_hash(special) != _policy_hash(tmp_path / "default_policy.yaml")


@patch("topobathyserve.main.run")
def test_post_fuse_zarr_records_policy_used(
    mock_run: MagicMock, mock_run_dataset: xr.Dataset, tmp_path: Path
) -> None:
    """Zarr attributes name the resolved policy file and its hash."""
    mock_run.return_value = mock_run_dataset

    response = client.post("/fuse", json=_fuse_payload(policy_name="special_policy", format="zarr"))

    assert response.status_code == 200
    attrs = _zarr_attrs(response.content)
    assert attrs["policy"] == "special_policy.yaml"
    assert attrs["policy_hash"] == _policy_hash(tmp_path / "special_policy.yaml")


@patch("topobathyserve.main.run")
def test_post_fuse_without_policy_records_default(
    mock_run: MagicMock, mock_run_dataset: xr.Dataset, tmp_path: Path
) -> None:
    """A request that names no policy is fused with the default, and says so."""
    mock_run.return_value = mock_run_dataset
    default = tmp_path / "default_policy.yaml"

    response = client.post("/fuse", json=_fuse_payload(format="zarr"))

    assert response.status_code == 200
    assert mock_run.call_args.kwargs["policy_input"] == default
    attrs = _zarr_attrs(response.content)
    assert attrs["policy"] == "default_policy.yaml"
    assert attrs["policy_hash"] == _policy_hash(default)


@patch("topobathyserve.main.run")
def test_post_fuse_unknown_policy_name_is_404(mock_run: MagicMock) -> None:
    """An unknown name is refused, not served with the default policy."""
    response = client.post("/fuse", json=_fuse_payload(policy_name="no_such_policy"))

    assert response.status_code == 404
    assert "no_such_policy" in response.json()["detail"]
    mock_run.assert_not_called()


@pytest.mark.parametrize("name", ["../default_policy", "sub/special_policy.yaml", "..", "/etc/passwd"])
@patch("topobathyserve.main.run")
def test_post_fuse_policy_name_must_be_bare(mock_run: MagicMock, name: str) -> None:
    """A policy name that is a path is refused before anything is read."""
    response = client.post("/fuse", json=_fuse_payload(policy_name=name))

    assert response.status_code == 400
    mock_run.assert_not_called()


@patch("topobathyserve.main.run")
def test_post_fuse_policy_name_and_yaml_is_400(mock_run: MagicMock) -> None:
    """Naming a policy and sending YAML is ambiguous, so it is refused."""
    response = client.post(
        "/fuse", json=_fuse_payload(policy_name="special_policy", policy_yaml=_SPECIAL_POLICY)
    )

    assert response.status_code == 400
    mock_run.assert_not_called()


def test_hydrate_unknown_policy_name_is_404() -> None:
    """/hydrate refuses an unknown policy name before it starts a job."""
    response = client.post(
        "/hydrate", json={"bbox": [-74.0, 40.0, -73.0, 41.0], "policy_name": "no_such_policy"}
    )

    assert response.status_code == 404


def test_analyze_unknown_policy_name_is_404() -> None:
    """/analyze refuses an unknown policy name instead of analyzing the default."""
    response = client.post(
        "/analyze", json={"bbox": [-74.0, 40.0, -73.0, 41.0], "policy_name": "no_such_policy"}
    )

    assert response.status_code == 404
