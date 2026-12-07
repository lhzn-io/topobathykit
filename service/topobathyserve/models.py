from typing import Any

from pydantic import BaseModel, Field, ValidationInfo, field_validator  # type: ignore


class LatLonRequest(BaseModel):
    lat: float = Field(..., ge=-90, le=90, description="Latitude in decimal degrees")
    lon: float = Field(..., ge=-180, le=180, description="Longitude in decimal degrees")


class BoundingBoxRequest(BaseModel):
    north: float = Field(..., ge=-90, le=90)
    south: float = Field(..., ge=-90, le=90)
    west: float = Field(..., ge=-180, le=180)
    east: float = Field(..., ge=-180, le=180)

    @field_validator("north")
    def north_must_be_greater_than_south(cls, v: float, values: ValidationInfo) -> float:  # noqa: N805
        if "south" in values.data and v <= values.data["south"]:
            raise ValueError("north must be greater than south")
        return v


class HydrateRequest(BaseModel):
    bbox: tuple[float, float, float, float] = Field(
        ...,
        description="Bounding box as (west, south, east, north) in WGS84 decimal degrees",
        examples=[[-73.82607, 40.75870, -72.85789, 41.20501]],
    )
    resolution: float = Field(30.0, description="Output resolution in meters", examples=[30.0])
    zoom: int | None = Field(
        None,
        description="Slippy map zoom level. When set, resolution is computed per-cell "
        "to match the tile endpoint (accounts for latitude). Overrides 'resolution'.",
        ge=0,
        le=22,
    )
    policy_name: str | None = Field(
        None,
        description=(
            "File name of a policy beside the server's default policy, with or without "
            "its suffix (e.g., 'wlis'); see GET /policies. An unknown name is a 404."
        ),
    )
    policy_yaml: str | None = Field(None, description="Optional raw YAML config to override default policy")

    vintage_set: str | None = Field(
        None,
        description=(
            "Vintage set ID (from a product's vintage_set attribute or X-Topobathy-Vintage-Set "
            "header) to rebuild from those upstream data versions instead of the latest. "
            "Unknown ID: 404. The set does not cover the request: 409. A named vintage is "
            "not available on this host: 410."
        ),
    )
    max_workers: int = Field(
        2, description="Number of workers to use for parallel grid fetching", ge=1, le=16
    )


class PolicyUpdateRequest(BaseModel):
    name: str = Field(..., description="Target name for the saved policy file")
    policy_yaml: str | None = Field(None, description="Full YAML content to save directly")
    base_yaml: str | None = Field(None, description="Base YAML to use when applying curations")
    curations: dict[int, list[str]] | None = Field(
        None, description="Step index to list of source names to EXCLUDE (requires base_yaml)"
    )


class FusionRequest(BaseModel):
    bbox: tuple[float, float, float, float] = Field(
        ...,
        description="Bounding box as (west, south, east, north) in WGS84 decimal degrees",
    )
    resolution: float = Field(30.0, description="Output resolution in meters")
    format: str = Field("zarr", description="Output format: zarr or geotiff")

    # Dynamic Policy Switching
    policy_name: str | None = Field(
        None,
        description=(
            "File name of a policy beside the server's default policy, with or without "
            "its suffix (e.g., 'wlis'); see GET /policies. An unknown name is a 404."
        ),
    )
    policy_yaml: str | None = Field(None, description="Raw YAML policy content to use for this request")

    vintage_set: str | None = Field(
        None,
        description=(
            "Vintage set ID (from a product's vintage_set attribute or X-Topobathy-Vintage-Set "
            "header) to rebuild from those upstream data versions instead of the latest. "
            "Unknown ID: 404. The set does not cover the request: 409. A named vintage is "
            "not available on this host: 410."
        ),
    )


class ElevationResponse(BaseModel):
    elevation: float | None
    unit: str = "meters"


class TIDReportResponse(BaseModel):
    report: dict[str, Any]
    description: str = "Percentage of data sources by quality tier."


class TileMetadataResponse(BaseModel):
    z: int
    x: int
    y: int
    bounds: dict[str, float]
    created_at: str | None = None
    fusion_sources: str | None = None
    cache_status: str
    request_params: str | None = None
    provenance_dict: dict[str, dict[str, Any]] | None = None


class DEMQualityStats(BaseModel):
    max_slope_deg: float
    missing_data_pct: float
    vdatum_risk_score: int
    steep_cliffs_count: int


class DEMQualityReport(BaseModel):
    stats: DEMQualityStats
    features: dict[str, Any]
