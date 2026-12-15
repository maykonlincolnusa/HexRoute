from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from api.config import Settings, get_settings
from hexroute_sdk.component import HexRouteSafetyComponent
from hexroute_sdk.models import (
    CandidateRoute,
    PlatformPreset,
    RouteAuditResult,
    SafePinResult,
)

router = APIRouter(prefix="/v1/guardrails", tags=["guardrails-component"])


class AuditRoutesRequest(BaseModel):
    candidates: list[CandidateRoute] = Field(..., min_length=1, max_length=10)
    time_bucket: int = Field(default=22, ge=0, le=23)
    preset: PlatformPreset = PlatformPreset.RIDE_HAILING


class AuditRoutesResponse(BaseModel):
    preset: PlatformPreset
    time_bucket: int
    recommended_route_id: str
    results: list[RouteAuditResult]


class SafePinRequest(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    time_bucket: int = Field(default=22, ge=0, le=23)
    max_walk_m: float = Field(default=280.0, ge=20.0, le=1000.0)
    preset: PlatformPreset = PlatformPreset.RIDE_HAILING


@lru_cache
def _cached_component(models_dir: str, warehouse_dir: str) -> HexRouteSafetyComponent:
    gold_path = (
        Path(warehouse_dir) / "gold" / "multi_region" / "gold_risk_training_features.parquet"
    )
    if gold_path.exists():
        return HexRouteSafetyComponent.from_gold_parquet(gold_path, models_dir=models_dir)
    return HexRouteSafetyComponent(models_dir=models_dir)


def get_safety_component(
    settings: Annotated[Settings, Depends(get_settings)],
) -> HexRouteSafetyComponent:
    return _cached_component(settings.models_dir, settings.warehouse_dir)


@router.post("/audit-routes", response_model=AuditRoutesResponse)
async def audit_candidate_routes(
    payload: AuditRoutesRequest,
    component: Annotated[HexRouteSafetyComponent, Depends(get_safety_component)],
) -> AuditRoutesResponse:
    results = component.audit_candidates(
        payload.candidates,
        time_bucket=payload.time_bucket,
        preset=payload.preset,
    )
    return AuditRoutesResponse(
        preset=payload.preset,
        time_bucket=payload.time_bucket,
        recommended_route_id=results[0].route_id,
        results=results,
    )


@router.post("/safe-pin", response_model=SafePinResult)
async def snap_safe_pickup_pin(
    payload: SafePinRequest,
    component: Annotated[HexRouteSafetyComponent, Depends(get_safety_component)],
) -> SafePinResult:
    return component.snap_safe_pin(
        lat=payload.lat,
        lon=payload.lon,
        time_bucket=payload.time_bucket,
        max_walk_m=payload.max_walk_m,
        preset=payload.preset,
    )


@router.get("/export/{engine}")
async def export_engine_guardrails(
    engine: Literal["valhalla", "graphhopper", "waze_cifs", "google_routes"],
    component: Annotated[HexRouteSafetyComponent, Depends(get_safety_component)],
    time_bucket: Annotated[int, Query(ge=0, le=23)] = 22,
    preset: Annotated[PlatformPreset, Query()] = PlatformPreset.RIDE_HAILING,
) -> dict[str, Any]:
    return component.export_guardrails(
        engine=engine,
        time_bucket=time_bucket,
        preset=preset,
    )
