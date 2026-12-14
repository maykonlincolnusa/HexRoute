from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from routing.costing import RoutingProfile


class GeoPoint(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0, description="Latitude in WGS84 degrees")
    lon: float = Field(..., ge=-180.0, le=180.0, description="Longitude in WGS84 degrees")


class RouteRequest(BaseModel):
    origin: GeoPoint
    destination: GeoPoint
    departure_time: datetime | None = Field(
        default=None,
        description="Departure UTC timestamp for time-bucket risk lookup (defaults to now)",
    )
    profile: RoutingProfile = Field(
        default=RoutingProfile.SAFE,
        description="Safety vs. speed trade-off profile",
    )
    max_risk_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional override for H3 risk exclusion threshold [0.0, 1.0]",
    )


class SafetySummary(BaseModel):
    profile: RoutingProfile
    alpha: float
    beta: float
    time_bucket: int = Field(..., ge=0, le=23)
    composite_cost: float
    avg_route_risk: float = Field(..., ge=0.0, le=1.0)
    max_route_risk: float = Field(..., ge=0.0, le=1.0)
    hard_blocks_applied: int = Field(..., ge=0)
    risk_hexagons_excluded: int = Field(..., ge=0)
    wrong_way_flags_avoided: int = Field(..., ge=0)
    degraded_mode: bool = False
    warnings: list[str] = Field(default_factory=list)


class RouteResponse(BaseModel):
    distance_km: float
    duration_seconds: float
    geometry: dict[str, Any]
    h3_cells: list[str]
    safety_summary: SafetySummary
    cache_hit: bool = False
