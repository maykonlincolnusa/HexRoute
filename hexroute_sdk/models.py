from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class PlatformPreset(StrEnum):
    """Domain-tuned safety presets for ride-hailing, European fleets, GPS apps, and AVs."""

    RIDE_HAILING = "uber_99_didi"
    EUROPEAN_MOBILITY = "bolt_freenow_eu"
    CONSUMER_GPS = "waze_gmaps_nav"
    AUTONOMOUS_FLEET = "autonomous_fleet"


@dataclass(frozen=True, slots=True)
class PresetConfig:
    alpha: float
    beta: float
    risk_veto_threshold: float
    uncertainty_alert_threshold: float
    max_risk_for_pickup: float


_PRESET_TABLE: dict[PlatformPreset, PresetConfig] = {
    PlatformPreset.RIDE_HAILING: PresetConfig(
        alpha=3.0,
        beta=5.0,
        risk_veto_threshold=0.72,
        uncertainty_alert_threshold=0.18,
        max_risk_for_pickup=0.55,
    ),
    PlatformPreset.EUROPEAN_MOBILITY: PresetConfig(
        alpha=2.5,
        beta=5.0,
        risk_veto_threshold=0.75,
        uncertainty_alert_threshold=0.18,
        max_risk_for_pickup=0.58,
    ),
    PlatformPreset.CONSUMER_GPS: PresetConfig(
        alpha=1.8,
        beta=4.5,
        risk_veto_threshold=0.82,
        uncertainty_alert_threshold=0.22,
        max_risk_for_pickup=0.65,
    ),
    PlatformPreset.AUTONOMOUS_FLEET: PresetConfig(
        alpha=4.5,
        beta=8.0,
        risk_veto_threshold=0.55,
        uncertainty_alert_threshold=0.12,
        max_risk_for_pickup=0.40,
    ),
}


def get_preset_config(preset: PlatformPreset) -> PresetConfig:
    return _PRESET_TABLE[preset]


class CandidateRoute(BaseModel):
    """Candidate route polyline emitted by any upstream router (Valhalla, OSRM, Google, Waze)."""

    route_id: str = Field(..., min_length=1, max_length=64)
    coordinates: list[tuple[float, float]] = Field(
        ...,
        min_length=2,
        description="Ordered [lon, lat] WGS84 vertices along the candidate route",
    )
    duration_seconds: float = Field(..., gt=0.0)
    distance_km: float = Field(..., ge=0.0)
    provider: str = Field(default="external_router", max_length=64)


class SegmentAlert(BaseModel):
    h3_index: str
    lat: float
    lon: float
    alert_type: Literal[
        "high_risk_zone",
        "high_uncertainty",
        "wrong_way_trap",
        "hard_block_violation",
    ]
    severity: float = Field(..., ge=0.0, le=1.0)
    detail: str


class RouteAuditResult(BaseModel):
    route_id: str
    provider: str
    approved: bool
    recommended_rank: int = Field(..., ge=1)
    safety_score_0_100: float = Field(..., ge=0.0, le=100.0)
    composite_cost: float
    avg_risk: float = Field(..., ge=0.0, le=1.0)
    max_risk: float = Field(..., ge=0.0, le=1.0)
    epistemic_uncertainty: float = Field(..., ge=0.0)
    alerts: list[SegmentAlert] = Field(default_factory=list)


class SafePinResult(BaseModel):
    original_lat: float
    original_lon: float
    safe_lat: float
    safe_lon: float
    snapped: bool
    walk_distance_m: float = Field(..., ge=0.0)
    original_h3: str
    safe_h3: str
    original_risk: float = Field(..., ge=0.0, le=1.0)
    safe_risk: float = Field(..., ge=0.0, le=1.0)
    reason: str
