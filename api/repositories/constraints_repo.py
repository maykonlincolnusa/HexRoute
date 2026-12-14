import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime

from redis.asyncio import Redis
from redis.exceptions import RedisError
from shapely import wkt
from shapely.geometry import MultiPolygon, Polygon
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from routing.spatial import CorridorBBox

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CorridorConstraints:
    hard_block_geoms: list[Polygon | MultiPolygon] = field(default_factory=list)
    high_risk_h3: dict[str, float] = field(default_factory=dict)
    wrong_way_points: list[dict[str, float]] = field(default_factory=list)
    cache_hit: bool = False


class ConstraintsRepository:
    """Fetches spatial constraints from Redis cache-aside and PostGIS."""

    def __init__(
        self,
        session: AsyncSession,
        redis: Redis | None,
        cache_ttl_seconds: int = 60,
    ) -> None:
        self._session = session
        self._redis = redis
        self._cache_ttl = cache_ttl_seconds

    async def fetch_corridor_constraints(
        self,
        bbox: CorridorBBox,
        time_bucket: int,
        risk_threshold: float,
        now: datetime | None = None,
    ) -> CorridorConstraints:
        ref_time = now or datetime.now(UTC)
        cache_key = (
            f"corridor:{bbox.cache_key_fragment()}:t{time_bucket}:r{risk_threshold:.2f}"
        )

        cached = await self._read_cache(cache_key)
        if cached is not None:
            return cached

        hard_geoms = await self._query_hard_blocks(bbox, ref_time)
        high_risk_h3 = await self._query_high_risk_hexagons(bbox, time_bucket, risk_threshold)
        wrong_way_points = await self._query_confirmed_wrong_way(bbox)

        constraints = CorridorConstraints(
            hard_block_geoms=hard_geoms,
            high_risk_h3=high_risk_h3,
            wrong_way_points=wrong_way_points,
            cache_hit=False,
        )
        await self._write_cache(cache_key, constraints)
        return constraints

    async def get_risk_scores_for_h3(
        self,
        h3_indices: list[str],
        time_bucket: int,
    ) -> dict[str, float]:
        if not h3_indices:
            return {}

        scores: dict[str, float] = {}
        missing: list[str] = []

        if self._redis is not None:
            try:
                keys = [f"risk:h3:{time_bucket}:{cell}" for cell in h3_indices]
                values = await self._redis.mget(keys)
                for cell, raw in zip(h3_indices, values, strict=True):
                    if raw is not None:
                        scores[cell] = float(raw)
                    else:
                        missing.append(cell)
            except RedisError as exc:
                logger.warning("Redis mget failed for H3 scores: %s", exc)
                missing = list(h3_indices)
        else:
            missing = list(h3_indices)

        if not missing:
            return scores

        stmt = text(
            """
            SELECT h3_index, composite_risk
            FROM risk_hexagons
            WHERE time_bucket = :time_bucket
              AND h3_index = ANY(:cells)
            """
        )
        result = await self._session.execute(
            stmt, {"time_bucket": time_bucket, "cells": missing}
        )
        fetched = {row.h3_index: float(row.composite_risk) for row in result.fetchall()}
        scores.update(fetched)

        if self._redis is not None and fetched:
            try:
                pipe = self._redis.pipeline()
                for cell, val in fetched.items():
                    pipe.setex(f"risk:h3:{time_bucket}:{cell}", self._cache_ttl, str(val))
                await pipe.execute()
            except RedisError as exc:
                logger.warning("Redis pipeline setex failed for H3 scores: %s", exc)

        return scores

    async def _query_hard_blocks(
        self,
        bbox: CorridorBBox,
        ref_time: datetime,
    ) -> list[Polygon | MultiPolygon]:
        stmt = text(
            """
            SELECT ST_AsText(geom) AS wkt_geom
            FROM hard_block_polygons
            WHERE active = TRUE
              AND valid_from <= :ref_time
              AND (valid_until IS NULL OR valid_until >= :ref_time)
              AND ST_Intersects(
                    geom,
                    ST_MakeEnvelope(:min_lon, :min_lat, :max_lon, :max_lat, 4326)
                  )
            """
        )
        result = await self._session.execute(
            stmt,
            {
                "ref_time": ref_time,
                "min_lon": bbox.min_lon,
                "min_lat": bbox.min_lat,
                "max_lon": bbox.max_lon,
                "max_lat": bbox.max_lat,
            },
        )
        geoms: list[Polygon | MultiPolygon] = []
        for row in result.fetchall():
            parsed = wkt.loads(row.wkt_geom)
            if isinstance(parsed, (Polygon, MultiPolygon)) and not parsed.is_empty:
                geoms.append(parsed)
        return geoms

    async def _query_high_risk_hexagons(
        self,
        bbox: CorridorBBox,
        time_bucket: int,
        risk_threshold: float,
    ) -> dict[str, float]:
        stmt = text(
            """
            SELECT h3_index, composite_risk
            FROM risk_hexagons
            WHERE time_bucket = :time_bucket
              AND composite_risk >= :risk_threshold
              AND ST_Intersects(
                    geom,
                    ST_MakeEnvelope(:min_lon, :min_lat, :max_lon, :max_lat, 4326)
                  )
            ORDER BY composite_risk DESC
            LIMIT 200
            """
        )
        result = await self._session.execute(
            stmt,
            {
                "time_bucket": time_bucket,
                "risk_threshold": risk_threshold,
                "min_lon": bbox.min_lon,
                "min_lat": bbox.min_lat,
                "max_lon": bbox.max_lon,
                "max_lat": bbox.max_lat,
            },
        )
        return {row.h3_index: float(row.composite_risk) for row in result.fetchall()}

    async def _query_confirmed_wrong_way(
        self,
        bbox: CorridorBBox,
    ) -> list[dict[str, float]]:
        stmt = text(
            """
            SELECT
                ST_Y(ST_LineInterpolatePoint(geom, 0.5)) AS lat,
                ST_X(ST_LineInterpolatePoint(geom, 0.5)) AS lon
            FROM wrong_way_flags
            WHERE status = 'confirmed'
              AND ST_Intersects(
                    geom,
                    ST_MakeEnvelope(:min_lon, :min_lat, :max_lon, :max_lat, 4326)
                  )
            ORDER BY confidence DESC
            LIMIT 50
            """
        )
        result = await self._session.execute(
            stmt,
            {
                "min_lon": bbox.min_lon,
                "min_lat": bbox.min_lat,
                "max_lon": bbox.max_lon,
                "max_lat": bbox.max_lat,
            },
        )
        return [{"lat": float(row.lat), "lon": float(row.lon)} for row in result.fetchall()]

    async def _read_cache(self, key: str) -> CorridorConstraints | None:
        if self._redis is None:
            return None
        try:
            raw = await self._redis.get(key)
            if raw is None:
                return None
            payload = json.loads(raw)
            hard_geoms: list[Polygon | MultiPolygon] = []
            for wkt_str in payload.get("hard_block_wkts", []):
                parsed = wkt.loads(wkt_str)
                if isinstance(parsed, (Polygon, MultiPolygon)):
                    hard_geoms.append(parsed)
            return CorridorConstraints(
                hard_block_geoms=hard_geoms,
                high_risk_h3=payload.get("high_risk_h3", {}),
                wrong_way_points=payload.get("wrong_way_points", []),
                cache_hit=True,
            )
        except (RedisError, ValueError, TypeError) as exc:
            logger.warning("Redis cache read failed for %s: %s", key, exc)
            return None

    async def _write_cache(self, key: str, constraints: CorridorConstraints) -> None:
        if self._redis is None:
            return
        try:
            payload = {
                "hard_block_wkts": [geom.wkt for geom in constraints.hard_block_geoms],
                "high_risk_h3": constraints.high_risk_h3,
                "wrong_way_points": constraints.wrong_way_points,
            }
            await self._redis.setex(key, self._cache_ttl, json.dumps(payload))
        except (RedisError, TypeError) as exc:
            logger.warning("Redis cache write failed for %s: %s", key, exc)
