import json
from typing import Any

import pandas as pd
from redis.asyncio import Redis
from sqlalchemy import text

from api.db.session import create_engine, create_session_factory
from routing.spatial import h3_to_polygon_ring


def _h3_to_wkt(h3_index: str) -> str:
    ring = h3_to_polygon_ring(h3_index)
    coords_sql = ", ".join(f"{lon} {lat}" for lon, lat in ring)
    return f"POLYGON(({coords_sql}))"


async def sync_gold_to_serving(
    *,
    database_url: str,
    redis_url: str | None,
    risk_df: pd.DataFrame,
    gps_points: list[dict[str, Any]] | None = None,
    wrong_way_flags: list[dict[str, Any]] | None = None,
    cache_ttl_seconds: int = 300,
) -> dict[str, int]:
    """Upsert Gold H3 risk hexagons, GPS trajectories, and wrong-way flags into PostGIS & Redis."""
    engine = create_engine(database_url)
    session_factory = create_session_factory(engine)
    redis = Redis.from_url(redis_url, decode_responses=True) if redis_url else None

    synced_hexagons = 0
    synced_gps = 0
    synced_flags = 0

    try:
        async with session_factory() as session:
            if not risk_df.empty:
                upsert_hex = text(
                    """
                    INSERT INTO risk_hexagons (
                        h3_index, h3_res, time_bucket,
                        structural_score, dynamic_score, composite_risk,
                        geom, metadata, updated_at
                    )
                    VALUES (
                        :h3_index, :h3_res, :time_bucket,
                        :structural_score, :dynamic_score, :composite_risk,
                        ST_GeomFromText(:wkt_geom, 4326), CAST(:metadata AS jsonb), NOW()
                    )
                    ON CONFLICT (h3_index, time_bucket) DO UPDATE SET
                        structural_score = EXCLUDED.structural_score,
                        dynamic_score = EXCLUDED.dynamic_score,
                        composite_risk = EXCLUDED.composite_risk,
                        metadata = EXCLUDED.metadata,
                        updated_at = NOW()
                    """
                )
                for row in risk_df.to_dict(orient="records"):
                    cell = str(row["h3_index"])
                    comp = float(row.get("predicted_risk", row.get("risk_label", 0.0)))
                    await session.execute(
                        upsert_hex,
                        {
                            "h3_index": cell,
                            "h3_res": int(row.get("h3_res", 9)),
                            "time_bucket": int(row["time_bucket"]),
                            "structural_score": float(row.get("structural_score", comp)),
                            "dynamic_score": float(row.get("dynamic_score", 0.0)),
                            "composite_risk": comp,
                            "wkt_geom": _h3_to_wkt(cell),
                            "metadata": json.dumps({"source": "hexroute_etl"}),
                        },
                    )
                    synced_hexagons += 1

            if gps_points:
                insert_gps = text(
                    """
                    INSERT INTO gps_trajectories (
                        trip_id, recorded_at, lat, lon, heading, speed_kmh, h3_index_res10, geom
                    )
                    VALUES (
                        CAST(:trip_id AS uuid), CAST(:recorded_at AS timestamptz),
                        :lat, :lon, :heading, :speed_kmh, :h3_index_res10,
                        ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)
                    )
                    """
                )
                for pt in gps_points[:5000]:
                    await session.execute(insert_gps, pt)
                    synced_gps += 1

            if wrong_way_flags:
                upsert_ww = text(
                    """
                    INSERT INTO wrong_way_flags (
                        osm_way_id, h3_index, osm_oneway_tag,
                        observed_dominant_bearing, conflict_ratio,
                        sample_count, confidence, status, geom, updated_at
                    )
                    VALUES (
                        :osm_way_id, :h3_index, :osm_oneway_tag,
                        :observed_dominant_bearing, :conflict_ratio,
                        :sample_count, :confidence, :status,
                        ST_GeomFromText(:wkt_geom, 4326), NOW()
                    )
                    ON CONFLICT (osm_way_id, h3_index) DO UPDATE SET
                        observed_dominant_bearing = EXCLUDED.observed_dominant_bearing,
                        conflict_ratio = EXCLUDED.conflict_ratio,
                        sample_count = EXCLUDED.sample_count,
                        confidence = EXCLUDED.confidence,
                        status = EXCLUDED.status,
                        updated_at = NOW()
                    """
                )
                for flag in wrong_way_flags:
                    await session.execute(upsert_ww, flag)
                    synced_flags += 1

            await session.commit()

        if redis is not None and not risk_df.empty:
            pipe = redis.pipeline()
            for row in risk_df.to_dict(orient="records"):
                key = f"risk:h3:{int(row['time_bucket'])}:{row['h3_index']}"
                val = float(row.get("predicted_risk", row.get("risk_label", 0.0)))
                pipe.setex(key, cache_ttl_seconds, str(round(val, 4)))
            await pipe.execute()
    finally:
        if redis is not None:
            await redis.aclose()
        await engine.dispose()

    return {
        "risk_hexagons": synced_hexagons,
        "gps_trajectories": synced_gps,
        "wrong_way_flags": synced_flags,
    }
