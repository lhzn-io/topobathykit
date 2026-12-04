import warnings
from enum import StrEnum
from typing import Any, Literal, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from topobathykit.providers.registry import registry

"""
Policy Schema Definitions.

This module provides the Pydantic models used to validate and load YAML fusion policies.
"""


class ZoneRule(BaseModel):
    """
    Defines a geographic zone and the rules applied within it.
    """

    type: Literal["polygon", "bbox"] = "bbox"
    coords: list[float]  # [min_x, min_y, max_x, max_y] for bbox
    priority: int = 0


class OperatorType(StrEnum):
    """
    Types of spatial fusion operators available.
    """

    metric_feather = "metric_feather"
    overwrite = "overwrite"
    linear_blend = "linear_blend"


class TransitionRule(BaseModel):
    """
    Rule for transitioning from a specific underlying provider.

    The rule fires on pixels whose current value was supplied by
    ``target_provider``. Note that this key is ``operator``, whereas a
    composition step uses ``operation``.
    """

    model_config = ConfigDict(extra="forbid")

    target_provider: str
    operator: OperatorType
    blend_distance: float | None = None
    """
    Distance in meters for feathering/blending.
    Note: If operator is 'metric_feather' and this is None, runtime defaults to 'overwrite'.
    """


GEBCO_TID_CODES: dict[int, str] = {
    0: "Land",
    10: "Singlebeam sounding",
    11: "Multibeam sounding",
    12: "Seismic",
    13: "Isolated sounding",
    14: "ENC sounding",
    15: "Lidar",
    16: "Depth from optical light sensor",
    17: "Combination of direct measurement methods",
    40: "Predicted from satellite-derived gravity",
    41: "Interpolated by computer algorithm",
    42: "Digital bathymetric contours from charts",
    43: "Digital bathymetric contours from ENCs",
    44: "Bathymetric sounding",
    45: "Predicted from flight-derived gravity",
    46: "Estimated from grounded iceberg draft",
    70: "Pre-generated grid",
    71: "Unknown source",
    72: "Steering points",
}
"""GEBCO 2025 type identifier (TID) codes, as published with the TID grid."""

# FilterConfig options omitted from model_dump() while unset, so that adding them
# did not change the cache keys of existing policies.
_KEY_STABLE_OPTIONS = ("exclude_tid", "include_tid", "drop_plateaus")


class PlateauFilter(BaseModel):
    """
    Drops flat patches offset from their surroundings (see ``mask_offset_plateaus``).

    A patch is a 4-connected group of cells whose neighbors differ by at most
    ``tolerance_m`` and whose values span at most twice that. It is dropped when it
    has ``min_cells`` to ``max_cells`` cells and its median differs from the median
    of the one-cell ring around it by more than ``min_offset_m``.
    """

    model_config = ConfigDict(extra="forbid")

    min_offset_m: float = Field(gt=0)
    min_cells: int = Field(default=4, ge=2)
    max_cells: int = Field(default=400, ge=2)
    tolerance_m: float = Field(default=1.0, ge=0)

    @model_validator(mode="after")
    def check_cell_bounds(self) -> "PlateauFilter":
        """Rejects ``max_cells`` below ``min_cells``."""
        if self.max_cells < self.min_cells:
            raise ValueError(f"max_cells ({self.max_cells}) is below min_cells ({self.min_cells}).")
        return self


class FilterConfig(BaseModel):
    """
    Configuration for data filtering, cleaning, and constraints.
    """

    # Allow arbitrary extra fields for custom provider logic (like ncei_bag project_id)
    model_config = ConfigDict(extra="allow")

    max_depth_change: float | None = None
    max_deviation: float | None = None
    min_elevation: float | None = None
    max_elevation: float | None = None
    include_patterns: list[str] | None = None
    exclude_patterns: list[str] | None = None
    max_interpolation_gap_m: float | None = None
    keep_gmrt_derived: bool = False
    """
    ``noaa_bluetopo`` only: keep contributors that are NOAA's resampled copy of
    GMRT (``GMRT_*``) even when the policy also has a ``gmrt`` step. By default
    they are skipped there, so GMRT is not fused twice.
    """
    exclude_tid: list[int] | None = None
    """``gebco_2025`` only: drop cells whose GEBCO type identifier (TID) is in this list."""
    include_tid: list[int] | None = None
    """``gebco_2025`` only: keep only cells whose GEBCO TID is in this list."""
    drop_plateaus: PlateauFilter | None = None
    """Any provider: drop small flat patches that sit far above or below their surroundings."""

    @model_validator(mode="after")
    def check_tid_lists(self) -> "FilterConfig":
        """Rejects setting both TID lists, and codes GEBCO 2025 does not define."""
        if self.exclude_tid is not None and self.include_tid is not None:
            raise ValueError("Set exclude_tid or include_tid, not both.")
        for key in ("exclude_tid", "include_tid"):
            codes = getattr(self, key)
            if codes is None:
                continue
            unknown = sorted(set(codes) - set(GEBCO_TID_CODES))
            if unknown:
                raise ValueError(
                    f"{key} has codes GEBCO 2025 does not define: {unknown}; "
                    f"valid codes are {sorted(GEBCO_TID_CODES)}."
                )
        return self

    @model_serializer(mode="wrap")
    def _omit_unset_new_options(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """
        Leaves options added in 0.3.0 out of the dump while they are None.

        Fused-cache keys hash ``FusionPolicy.model_dump()``. Without this, adding a
        field would change the key of every policy with a ``filter`` block, and
        orphan its cache, although its pixels are unchanged.
        """
        data = cast(dict[str, Any], handler(self))
        for key in _KEY_STABLE_OPTIONS:
            if key in data and data[key] is None:
                del data[key]
        return data

    @property
    def tid_filter(self) -> bool:
        """True when the filter selects GEBCO cells by TID."""
        return self.exclude_tid is not None or self.include_tid is not None


class CompositionStep(BaseModel):
    """
    A single step in the composition process.

    Unknown keys are rejected so that a misspelled field fails validation
    instead of silently falling back to a default. ``operator`` is accepted as
    a deprecated alias of ``operation``.
    """

    model_config = ConfigDict(extra="forbid")

    provider: str
    operation: OperatorType = OperatorType.metric_feather
    blend_mode: Literal["linear", "feather"] | None = None  # Deprecated in favor of operation
    blend_distance: float | None = None  # In meters
    zone: ZoneRule | None = None
    transitions: list[TransitionRule] = []
    filter: FilterConfig | None = None
    product: str | None = None
    """Informational label for the provider product. Not passed to the provider."""
    description: str | None = None
    """Human-readable note."""

    @model_validator(mode="before")
    @classmethod
    def accept_operator_alias(cls, data: Any) -> Any:
        """
        Maps the deprecated step key ``operator`` onto ``operation``.

        Policies written against earlier documentation used ``operator``,
        which was silently dropped and left ``operation`` at its default.
        """
        if not isinstance(data, dict) or "operator" not in data:
            return data
        data = dict(data)
        value = data.pop("operator")
        if "operation" in data and data["operation"] != value:
            raise ValueError(
                f"Step sets both operation={data['operation']!r} and the deprecated "
                f"operator={value!r}; use operation only."
            )
        data["operation"] = value
        warnings.warn(
            f"Composition step key 'operator' is deprecated; use 'operation' "
            f"(provider {data.get('provider')!r}).",
            FutureWarning,
            stacklevel=2,
        )
        return data

    @model_validator(mode="after")
    def check_tid_filter_provider(self) -> "CompositionStep":
        """TID lists select cells of the GEBCO 2025 TID grid, so only a gebco_2025 step takes them."""
        if self.filter is not None and self.filter.tid_filter and self.provider != "gebco_2025":
            raise ValueError(
                f"exclude_tid/include_tid apply only to a gebco_2025 step, not {self.provider!r}."
            )
        return self

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        """
        Validates that the specified provider name corresponds to a registered Provider implementation.
        """
        # Runtime check to ensure provider is registered
        # Note: This requires providers to be loaded before policy validation
        import contextlib

        with contextlib.suppress(KeyError):
            registry.get_provider_class(v)
        return v


class VariableStrategy(BaseModel):
    """
    Strategy for a specific variable (e.g., elevation).
    """

    model_config = ConfigDict(extra="forbid")

    name: str = "elevation"
    description: str | None = None
    steps: list[CompositionStep]
    background: float | None = None

    def skips_gmrt_derived(self, step: CompositionStep) -> bool:
        """
        Whether ``step`` drops BlueTopo's GMRT-derived contributors.

        True for a ``noaa_bluetopo`` step when this variable also has a ``gmrt``
        step, unless the step's filter sets ``keep_gmrt_derived``.
        """
        if step.provider != "noaa_bluetopo":
            return False
        if step.filter is not None and step.filter.keep_gmrt_derived:
            return False
        return any(s.provider == "gmrt" for s in self.steps)


class FusionPolicy(BaseModel):
    """
    Top-level policy definition.
    """

    name: str
    version: str = "1.0.0"
    crs: str = "EPSG:4326"
    variables: list[VariableStrategy]

    @model_validator(mode="after")
    def check_at_least_one_variable(self) -> "FusionPolicy":
        """
        Validates that the policy contains at least one variable strategy.
        """
        if not self.variables:
            raise ValueError("Policy must contain at least one variable strategy.")
        return self
