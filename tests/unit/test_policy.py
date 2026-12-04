"""
Unit tests for the policy schema and loader.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
import yaml
from pydantic import ValidationError

from topobathykit.policy.loader import generate_provider_legend, hash_policy, load_policy
from topobathykit.policy.schema import (
    CompositionStep,
    FusionPolicy,
    OperatorType,
    TransitionRule,
    VariableStrategy,
)
from topobathykit.providers.base import Provider
from topobathykit.providers.registry import registry


# Mock Provider
class MockProvider(Provider):
    def fetch_layer(
        self,
        bbox: tuple[float, float, float, float],
        resolution: float | None = None,
        crs: str = "EPSG:4326",
        **kwargs: Any,
    ) -> xr.DataArray:
        # Return dummy data to satisfy interface
        return xr.DataArray(np.zeros((2, 2)), dims=("y", "x"), coords={"y": [0, 1], "x": [0, 1]})

    def get_metadata(self) -> dict[str, Any]:
        return {"name": "Mock Provider"}


# Register mock provider
registry.register("mock_provider", MockProvider)
registry.register("gebco", MockProvider)


@pytest.fixture
def valid_policy_dict() -> dict[str, Any]:
    return {
        "name": "Test Policy",
        "version": "1.0.0",
        "crs": "EPSG:4326",
        "variables": [
            {
                "name": "elevation",
                "background": -10000.0,
                "steps": [
                    {
                        "provider": "mock_provider",
                        "operation": "overwrite",
                        "blend_mode": "feather",
                        "blend_distance": 500.0,
                        "zone": {"type": "bbox", "coords": [-180, -90, 180, 90], "priority": 10},
                    }
                ],
            }
        ],
    }


def test_load_valid_policy(valid_policy_dict: dict[str, Any], tmp_path: Path) -> None:
    policy_file = tmp_path / "policy.yaml"
    with open(policy_file, "w") as f:
        yaml.dump(valid_policy_dict, f)

    policy = load_policy(str(policy_file))
    assert policy.name == "Test Policy"
    assert len(policy.variables) == 1
    assert policy.variables[0].steps[0].provider == "mock_provider"


def test_load_invalid_provider(valid_policy_dict: dict[str, Any], tmp_path: Path) -> None:
    # Modify to use unregistered provider
    valid_policy_dict["variables"][0]["steps"][0]["provider"] = "unknown_provider"

    policy_file = tmp_path / "invalid_policy.yaml"
    with open(policy_file, "w") as f:
        yaml.dump(valid_policy_dict, f)

    # The schema validator allows unregistered providers during static loading
    # (it suppresses KeyError in validation), but we verify the policy loads with the invalid key.
    policy = load_policy(str(policy_file))
    assert policy.variables[0].steps[0].provider == "unknown_provider"


def test_hash_policy(valid_policy_dict: dict[str, Any]) -> None:
    hash1 = hash_policy(valid_policy_dict)

    # Same content, different key order in dict (Python dicts preserve order since 3.7)
    dict2 = valid_policy_dict.copy()
    hash2 = hash_policy(dict2)

    assert hash1 == hash2

    # Modify content
    valid_policy_dict["name"] = "Modified Policy"
    hash3 = hash_policy(valid_policy_dict)
    assert hash1 != hash3


def test_generate_provider_legend() -> None:
    policy = FusionPolicy(
        name="Legend Test",
        variables=[
            VariableStrategy(
                name="elevation",
                steps=[
                    CompositionStep(provider="gebco"),
                    CompositionStep(provider="mock_provider"),
                ],
                background=0,
            )
        ],
    )

    legend = generate_provider_legend(policy)

    # Legend keys should be integers starting from 1
    assert 1 in legend
    assert 2 in legend

    # Values should be provider strings
    values = list(legend.values())
    assert "gebco" in values
    assert "mock_provider" in values

    # Check deterministic ordering (alphabetical)
    # "gebco" comes before "mock_provider"
    assert legend[1] == "gebco"
    assert legend[2] == "mock_provider"


def test_step_operator_alias_maps_to_operation() -> None:
    """The documented-but-unsupported step key `operator` must not be dropped."""
    with pytest.warns(FutureWarning, match="operator"):
        step = CompositionStep(provider="mock_provider", operator="overwrite")  # type: ignore[call-arg]
    assert step.operation == OperatorType.overwrite


def test_step_operator_alias_conflict_is_rejected() -> None:
    with pytest.raises(ValidationError, match="operation only"):
        CompositionStep(provider="mock_provider", operation="overwrite", operator="metric_feather")  # type: ignore[call-arg, arg-type]


def test_step_informational_fields_are_accepted() -> None:
    step = CompositionStep(provider="mock_provider", product="geotiff", description="BlueTopo")
    assert step.product == "geotiff"
    assert step.operation == OperatorType.metric_feather


@pytest.mark.parametrize(
    ("model", "kwargs"),
    [
        (CompositionStep, {"provider": "mock_provider", "operaton": "overwrite"}),
        (TransitionRule, {"target_provider": "gebco", "operator": "overwrite", "operation": "overwrite"}),
        (VariableStrategy, {"name": "elevation", "steps": [], "stpes": []}),
    ],
)
def test_unknown_policy_keys_are_rejected(model: type, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        model(**kwargs)


def test_example_policies_validate_without_deprecation_warnings() -> None:
    import warnings

    examples = Path(__file__).resolve().parents[2] / "policies" / "examples"
    for path in sorted(examples.glob("*.yaml")):
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            FusionPolicy(**yaml.safe_load(path.read_text()))


# --- GEBCO TID and plateau filters ------------------------------------------------

# A policy with filter blocks on two steps. Its hash was recorded on 72e0aab, before
# FilterConfig gained exclude_tid, include_tid and drop_plateaus; it must not change,
# or every cached cell of a policy with a filter block would be orphaned.
KEY_STABILITY_POLICY = """
name: golden
variables:
  - name: elevation
    steps:
      - provider: gebco_2025
        operation: overwrite
      - provider: gmrt
        operation: metric_feather
        blend_distance: 500
        filter:
          layer: topo-mask
      - provider: noaa_bluetopo
        operation: overwrite
        filter:
          exclude_patterns: ["*Chart*"]
          max_deviation: 15
"""
KEY_STABILITY_HASH = "2b1e81d0bf8bf184275787dc6758ae148d216bcfa14dd3e82d5920d051612b8e"


def test_new_filter_options_leave_existing_policy_hashes_unchanged() -> None:
    policy = FusionPolicy(**yaml.safe_load(KEY_STABILITY_POLICY))
    assert hash_policy(policy.model_dump()) == KEY_STABILITY_HASH
    dumped = policy.variables[0].steps[2].filter.model_dump()  # type: ignore[union-attr]
    assert not {"exclude_tid", "include_tid", "drop_plateaus"} & set(dumped)


@pytest.mark.parametrize(
    "gebco_filter",
    [{"exclude_tid": [70]}, {"include_tid": [11, 17]}, {"drop_plateaus": {"min_offset_m": 50}}],
)
def test_using_a_new_filter_option_changes_the_hash(gebco_filter: dict[str, Any]) -> None:
    content = yaml.safe_load(KEY_STABILITY_POLICY)
    content["variables"][0]["steps"][0]["filter"] = gebco_filter
    policy = FusionPolicy(**content)
    assert hash_policy(policy.model_dump()) != KEY_STABILITY_HASH
    # The option survives a dump and reload, as the runtime's policy cache file does.
    reloaded = FusionPolicy(**policy.model_dump(mode="json"))
    assert reloaded == policy


def test_tid_filter_parses_on_gebco_step() -> None:
    step = CompositionStep(provider="gebco_2025", filter={"exclude_tid": [40, 41, 70]})  # type: ignore[arg-type]
    assert step.filter is not None and step.filter.exclude_tid == [40, 41, 70]
    plateau = CompositionStep(provider="gmrt", filter={"drop_plateaus": {"min_offset_m": 50}})  # type: ignore[arg-type]
    assert plateau.filter is not None and plateau.filter.drop_plateaus is not None
    assert plateau.filter.drop_plateaus.min_cells == 4
    assert plateau.filter.drop_plateaus.max_cells == 400
    assert plateau.filter.drop_plateaus.tolerance_m == 1.0


@pytest.mark.parametrize(
    ("provider", "step_filter", "message"),
    [
        ("gmrt", {"exclude_tid": [11]}, "only to a gebco_2025 step"),
        ("gebco_2025", {"exclude_tid": [11], "include_tid": [17]}, "not both"),
        ("gebco_2025", {"exclude_tid": [11, 99]}, r"does not define: \[99\]"),
        ("gebco_2025", {"drop_plateaus": {"min_offset_m": 0}}, "greater than 0"),
        ("gebco_2025", {"drop_plateaus": {"min_offset_m": 50, "min_cells": 1}}, "greater than or equal to 2"),
        (
            "gebco_2025",
            {"drop_plateaus": {"min_offset_m": 50, "min_cells": 9, "max_cells": 4}},
            "below min_cells",
        ),
        ("gebco_2025", {"drop_plateaus": {"min_offset_m": 50, "min_size": 4}}, "Extra inputs"),
    ],
)
def test_invalid_tid_and_plateau_filters_are_rejected(
    provider: str, step_filter: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        CompositionStep(provider=provider, filter=step_filter)  # type: ignore[arg-type]
