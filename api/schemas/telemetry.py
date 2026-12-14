from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class GPSPointIn(BaseModel):
    trip_id: UUID
    recorded_at: datetime
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    heading: float = Field(..., ge=0.0, lt=360.0)
    speed_kmh: float = Field(..., ge=0.0, le=300.0)


class GPSTelemetryBatchRequest(BaseModel):
    points: list[GPSPointIn] = Field(..., min_length=1, max_length=2000)


class GPSTelemetryIngestResponse(BaseModel):
    inserted: int
    unique_h3_res10: int


class HardBlockCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    reason: Literal["risk_zone", "wrong_way_corridor", "infrastructure", "manual"] = "manual"
    severity: int = Field(default=5, ge=1, le=5)
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    geometry: dict[str, Any] = Field(
        ...,
        description="GeoJSON Polygon or MultiPolygon in WGS84",
    )
    source: str = Field(default="api", max_length=128)


class HardBlockResponse(BaseModel):
    id: str
    name: str
    reason: str
    active: bool


class ETLTriggerRequest(BaseModel):
    region: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-z0-9_-]+$")
    min_lon: float = Field(..., ge=-180.0, le=180.0)
    min_lat: float = Field(..., ge=-90.0, le=90.0)
    max_lon: float = Field(..., ge=-180.0, le=180.0)
    max_lat: float = Field(..., ge=-90.0, le=90.0)
    gps_pages: int = Field(default=1, ge=0, le=5)
    sync_postgres: bool = False


class ETLTriggerResponse(BaseModel):
    region: str
    counts: dict[str, int]
    gold_paths: dict[str, str]
    synced: dict[str, int]
    warnings: list[str]


class ModelStatusResponse(BaseModel):
    models_dir: str
    artifacts: dict[str, bool]
    metrics: dict[str, Any]
