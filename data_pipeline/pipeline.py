import argparse
import asyncio
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from data_pipeline.extractors.base import BBox, ExtractorError
from data_pipeline.extractors.open_crashes import NYCCrashesExtractor
from data_pipeline.extractors.open_meteo import OpenMeteoExtractor
from data_pipeline.extractors.osm_notes import OsmNotesExtractor
from data_pipeline.extractors.osm_traces import OsmTracesExtractor
from data_pipeline.extractors.osmose_qa import OsmoseExtractor
from data_pipeline.extractors.overpass import OverpassExtractor
from data_pipeline.transforms.h3_aggregator import (
    build_h3_structural_table,
    build_risk_training_dataset,
    build_wrong_way_sequences,
)
from data_pipeline.warehouse.duckdb_dw import HexRouteWarehouse
from data_pipeline.warehouse.postgres_loader import sync_gold_to_serving

logger = logging.getLogger(__name__)


class HexRouteETLPipeline:
    """End-to-end Bronze -> Silver -> Gold ETL orchestrator across 5 open geospatial APIs."""

    def __init__(
        self,
        warehouse_dir: str | Path = "data/warehouse",
        overpass: OverpassExtractor | None = None,
        open_meteo: OpenMeteoExtractor | None = None,
        osmose: OsmoseExtractor | None = None,
        osm_notes: OsmNotesExtractor | None = None,
        osm_traces: OsmTracesExtractor | None = None,
        nyc_crashes: NYCCrashesExtractor | None = None,
    ) -> None:
        self.warehouse = HexRouteWarehouse(warehouse_dir)
        self._overpass = overpass or OverpassExtractor()
        self._open_meteo = open_meteo or OpenMeteoExtractor()
        self._osmose = osmose or OsmoseExtractor()
        self._osm_notes = osm_notes or OsmNotesExtractor()
        self._osm_traces = osm_traces or OsmTracesExtractor()
        self._nyc_crashes = nyc_crashes or NYCCrashesExtractor()

    async def run(
        self,
        bbox: BBox,
        region_name: str,
        *,
        gps_pages: int = 1,
        sync_postgres: bool = False,
        database_url: str | None = None,
        redis_url: str | None = None,
    ) -> dict[str, Any]:
        warnings: list[str] = []
        center_lat, center_lon = bbox.center

        overpass_res, weather, osmose_issues, notes, gps_points, crashes = await asyncio.gather(
            self._safe_call("overpass", self._overpass.extract(bbox), warnings, None),
            self._safe_call(
                "open_meteo_weather",
                self._open_meteo.extract_hourly_weather(center_lat, center_lon),
                warnings,
                [],
            ),
            self._safe_call("osmose_qa", self._osmose.extract(bbox), warnings, []),
            self._safe_call("osm_notes", self._osm_notes.extract(bbox), warnings, []),
            self._safe_call(
                "osm_traces",
                self._osm_traces.extract(bbox, max_pages=gps_pages),
                warnings,
                [],
            ),
            self._safe_call("nyc_crashes", self._nyc_crashes.extract(bbox), warnings, []),
        )

        ways = overpass_res.ways if overpass_res is not None else []
        building_counts = overpass_res.building_h3_counts if overpass_res is not None else {}

        # Extract H3 centroid elevations from Open-Meteo DEM (batched 100/req)
        elevations_by_h3: dict[str, float] = {}
        if ways:
            unique_h3_coords: dict[str, tuple[float, float]] = {
                str(w["h3_res9"]): (float(w["centroid_lat"]), float(w["centroid_lon"]))
                for w in ways
            }
            cells = list(unique_h3_coords.keys())[:200]
            coords = [unique_h3_coords[c] for c in cells]
            elevs = await self._safe_call(
                "open_meteo_elevation",
                self._open_meteo.extract_elevations(coords),
                warnings,
                [],
            )
            if len(elevs) == len(cells):
                elevations_by_h3 = dict(zip(cells, elevs, strict=True))

        # 1. Bronze
        self.warehouse.write_bronze(
            region_name,
            ways=ways,
            weather=weather,
            osmose_issues=osmose_issues,
            osm_notes=notes,
            gps_points=gps_points,
        )

        # 2. Silver Star Schema
        structural_df = build_h3_structural_table(
            ways=ways,
            building_h3_counts=building_counts,
            elevations_by_h3=elevations_by_h3,
            osmose_issues=osmose_issues,
            osm_notes=notes,
        )
        self.warehouse.build_silver_star_schema(
            region=region_name,
            structural_df=structural_df,
            weather_records=weather,
            osmose_issues=osmose_issues,
            osm_notes=notes,
            gps_points=gps_points,
        )

        # 3. Gold Feature Store
        risk_df = build_risk_training_dataset(
            structural_df,
            weather_records=weather,
            crash_records=crashes,
        )
        ww_df = build_wrong_way_sequences(ways, gps_points, osmose_issues)
        gold_paths = self.warehouse.build_gold_feature_store(
            region=region_name,
            risk_training_df=risk_df,
            wrong_way_seq_df=ww_df,
        )

        synced_counts: dict[str, int] = {}
        if sync_postgres and database_url:
            synced_counts = await sync_gold_to_serving(
                database_url=database_url,
                redis_url=redis_url,
                risk_df=risk_df,
                gps_points=gps_points,
            )

        return {
            "region": region_name,
            "counts": {
                "osm_ways": len(ways),
                "h3_cells": len(structural_df),
                "risk_training_rows": len(risk_df),
                "wrong_way_sequences": len(ww_df),
                "osmose_issues": len(osmose_issues),
                "osm_notes": len(notes),
                "gps_points": len(gps_points),
                "crash_records": len(crashes),
                "weather_hours": len(weather),
            },
            "gold_paths": {k: str(v) for k, v in gold_paths.items()},
            "synced": synced_counts,
            "warnings": warnings,
        }

    async def run_multi_region(
        self,
        regions: dict[str, BBox],
        *,
        gps_pages: int = 1,
        delay_seconds: float = 1.5,
    ) -> dict[str, Any]:
        """Execute ETL sequentially across multiple regions and build consolidated Gold store."""
        region_summaries: list[dict[str, Any]] = []
        risk_frames: list[pd.DataFrame] = []
        ww_frames: list[pd.DataFrame] = []

        for idx, (region_name, bbox) in enumerate(regions.items()):
            if idx > 0 and delay_seconds > 0:
                await asyncio.sleep(delay_seconds)
            summary = await self.run(bbox=bbox, region_name=region_name, gps_pages=gps_pages)
            region_summaries.append(summary)

            risk_p = Path(summary["gold_paths"]["gold_risk_training_features"])
            if risk_p.exists():
                rdf = pd.read_parquet(risk_p)
                if not rdf.empty:
                    risk_frames.append(rdf)
            ww_p = Path(summary["gold_paths"]["gold_wrong_way_sequences"])
            if ww_p.exists():
                wdf = pd.read_parquet(ww_p)
                if not wdf.empty:
                    wdf["region"] = region_name
                    ww_frames.append(wdf)

        merged_risk = pd.concat(risk_frames, ignore_index=True) if risk_frames else pd.DataFrame()
        merged_ww = pd.concat(ww_frames, ignore_index=True) if ww_frames else pd.DataFrame()
        multi_paths = self.warehouse.build_gold_feature_store(
            region="multi_region",
            risk_training_df=merged_risk,
            wrong_way_seq_df=merged_ww,
        )
        return {
            "regions": region_summaries,
            "total_risk_rows": len(merged_risk),
            "total_wrong_way_sequences": len(merged_ww),
            "multi_region_gold_paths": {k: str(v) for k, v in multi_paths.items()},
        }

    @staticmethod
    async def _safe_call(name: str, coro: Any, warnings: list[str], default: Any) -> Any:
        try:
            return await coro
        except (ExtractorError, Exception) as exc:
            logger.warning("Open API %s failed during ETL: %s", name, exc)
            warnings.append(f"{name}: {exc}")
            return default


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HexRoute Open-API ETL & Medallion DW build")
    parser.add_argument("--region", required=True, help="Region slug (e.g. andorra, sao_paulo)")
    parser.add_argument(
        "--bbox",
        required=True,
        help="min_lon,min_lat,max_lon,max_lat (e.g. 1.48,42.48,1.58,42.54)",
    )
    parser.add_argument("--warehouse-dir", default="data/warehouse")
    parser.add_argument("--gps-pages", type=int, default=1)
    args = parser.parse_args()

    parts = [float(x.strip()) for x in args.bbox.split(",")]
    if len(parts) != 4:
        raise ValueError("--bbox must be min_lon,min_lat,max_lon,max_lat")
    bbox = BBox(min_lon=parts[0], min_lat=parts[1], max_lon=parts[2], max_lat=parts[3])

    pipeline = HexRouteETLPipeline(warehouse_dir=args.warehouse_dir)
    summary = asyncio.run(
        pipeline.run(bbox=bbox, region_name=args.region, gps_pages=args.gps_pages)
    )
    print(summary)


if __name__ == "__main__":
    main()
