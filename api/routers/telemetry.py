import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import h3
from fastapi import APIRouter, Depends, HTTPException, status
from shapely.geometry import MultiPolygon, Polygon, shape
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from api.config import Settings, get_settings
from api.dependencies import get_db_session
from api.schemas.telemetry import (
    ETLTriggerRequest,
    ETLTriggerResponse,
    GPSTelemetryBatchRequest,
    GPSTelemetryIngestResponse,
    HardBlockCreateRequest,
    HardBlockResponse,
    ModelStatusResponse,
)
from data_pipeline.extractors.base import BBox
from data_pipeline.pipeline import HexRouteETLPipeline

router = APIRouter(prefix="/v1", tags=["telemetry-etl-models"])


def get_etl_pipeline(
    settings: Annotated[Settings, Depends(get_settings)],
) -> HexRouteETLPipeline:
    return HexRouteETLPipeline(warehouse_dir=settings.warehouse_dir)


@router.post(
    "/telemetry/gps",
    response_model=GPSTelemetryIngestResponse,
    status_code=status.HTTP_201_CREATED,
)
async def ingest_gps_telemetry(
    payload: GPSTelemetryBatchRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> GPSTelemetryIngestResponse:
    stmt = text(
        """
        INSERT INTO gps_trajectories (
            trip_id, recorded_at, lat, lon, heading, speed_kmh, h3_index_res10, geom
        )
        VALUES (
            CAST(:trip_id AS uuid), :recorded_at, :lat, :lon, :heading, :speed_kmh,
            :h3_index_res10, ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)
        )
        """
    )
    cells: set[str] = set()
    for pt in payload.points:
        cell = h3.latlng_to_cell(pt.lat, pt.lon, 10)
        cells.add(cell)
        await session.execute(
            stmt,
            {
                "trip_id": str(pt.trip_id),
                "recorded_at": pt.recorded_at,
                "lat": pt.lat,
                "lon": pt.lon,
                "heading": pt.heading,
                "speed_kmh": pt.speed_kmh,
                "h3_index_res10": cell,
            },
        )
    await session.commit()
    return GPSTelemetryIngestResponse(
        inserted=len(payload.points),
        unique_h3_res10=len(cells),
    )


@router.post(
    "/constraints/hard-blocks",
    response_model=HardBlockResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_hard_block(
    payload: HardBlockCreateRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> HardBlockResponse:
    try:
        geom = shape(payload.geometry)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid GeoJSON geometry: {exc}",
        ) from exc

    if isinstance(geom, Polygon):
        geom = MultiPolygon([geom])
    elif not isinstance(geom, MultiPolygon) or geom.is_empty:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Geometry must be a non-empty GeoJSON Polygon or MultiPolygon.",
        )

    stmt = text(
        """
        INSERT INTO hard_block_polygons (
            name, reason, severity, active, valid_from, valid_until, geom, source
        )
        VALUES (
            :name, :reason, :severity, TRUE, :valid_from, :valid_until,
            ST_GeomFromText(:wkt_geom, 4326), :source
        )
        RETURNING id::text
        """
    )
    result = await session.execute(
        stmt,
        {
            "name": payload.name,
            "reason": payload.reason,
            "severity": payload.severity,
            "valid_from": payload.valid_from or datetime.now(UTC),
            "valid_until": payload.valid_until,
            "wkt_geom": geom.wkt,
            "source": payload.source,
        },
    )
    new_id = str(result.scalar_one())
    await session.commit()
    return HardBlockResponse(
        id=new_id,
        name=payload.name,
        reason=payload.reason,
        active=True,
    )


@router.post("/etl/trigger", response_model=ETLTriggerResponse)
async def trigger_etl_pipeline(
    payload: ETLTriggerRequest,
    pipeline: Annotated[HexRouteETLPipeline, Depends(get_etl_pipeline)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ETLTriggerResponse:
    if payload.min_lon >= payload.max_lon or payload.min_lat >= payload.max_lat:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Bounding box min coordinates must be strictly smaller than max coordinates.",
        )

    bbox = BBox(
        min_lon=payload.min_lon,
        min_lat=payload.min_lat,
        max_lon=payload.max_lon,
        max_lat=payload.max_lat,
    )
    summary = await pipeline.run(
        bbox=bbox,
        region_name=payload.region,
        gps_pages=payload.gps_pages,
        sync_postgres=payload.sync_postgres,
        database_url=settings.database_url if payload.sync_postgres else None,
        redis_url=settings.redis_url if payload.sync_postgres else None,
    )
    return ETLTriggerResponse(**summary)


@router.get("/models/status", response_model=ModelStatusResponse)
async def get_models_status(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ModelStatusResponse:
    models_path = Path(settings.models_dir)
    artifacts = {
        "model_a_lgbm": (models_path / "model_a_lgbm.txt").exists(),
        "model_a_hgb_fallback": (models_path / "model_a_hgb.pkl").exists(),
        "model_a_keras": (models_path / "model_a_keras.keras").exists(),
        "feature_scaler": (models_path / "feature_scaler.json").exists(),
        "model_b_keras": (models_path / "model_b_keras.keras").exists(),
        "tensorboard_logs_present": Path("logs/tensorboard").exists(),
    }
    metrics: dict[str, Any] = {}
    for key, filename in (
        ("model_a", "model_a_metrics.json"),
        ("model_b", "model_b_metrics.json"),
    ):
        metric_file = models_path / filename
        if metric_file.exists():
            metrics[key] = json.loads(metric_file.read_text(encoding="utf-8"))

    return ModelStatusResponse(
        models_dir=str(models_path),
        artifacts=artifacts,
        metrics=metrics,
    )
