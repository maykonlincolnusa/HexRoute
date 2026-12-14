import math
from pathlib import Path
from typing import Any

import duckdb
import h3
import pandas as pd

from routing.spatial import h3_to_polygon_ring


def _h3_to_wkt(h3_index: str) -> str:
    ring = h3_to_polygon_ring(h3_index)
    coords_sql = ", ".join(f"{lon} {lat}" for lon, lat in ring)
    return f"POLYGON(({coords_sql}))"


def _period_of_day(hour: int) -> str:
    if 0 <= hour < 6:
        return "late_night"
    if 6 <= hour < 12:
        return "morning"
    if 12 <= hour < 18:
        return "afternoon"
    return "evening_night"


class HexRouteWarehouse:
    """Medallion Data Warehouse (Bronze -> Silver Star Schema -> Gold Feature Store) on DuckDB."""

    def __init__(self, warehouse_dir: str | Path = "data/warehouse") -> None:
        self.root = Path(warehouse_dir)
        self.bronze_dir = self.root / "bronze"
        self.silver_dir = self.root / "silver"
        self.gold_dir = self.root / "gold"
        for d in (self.bronze_dir, self.silver_dir, self.gold_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "hexroute.duckdb"

    def write_bronze(
        self,
        region: str,
        *,
        ways: list[dict[str, Any]],
        weather: list[dict[str, Any]],
        osmose_issues: list[dict[str, Any]],
        osm_notes: list[dict[str, Any]],
        gps_points: list[dict[str, Any]],
    ) -> dict[str, Path]:
        region_dir = self.bronze_dir / region
        region_dir.mkdir(parents=True, exist_ok=True)
        outputs: dict[str, Path] = {}

        # Flatten coords list to string length/WKT-friendly representation for Parquet
        ways_clean = [
            {k: v for k, v in w.items() if k != "coords"}
            for w in ways
        ]
        datasets = {
            "osm_ways": ways_clean,
            "open_meteo_weather": weather,
            "osmose_issues": osmose_issues,
            "osm_notes": osm_notes,
            "osm_gps_points": gps_points,
        }
        for name, rows in datasets.items():
            path = region_dir / f"{name}.parquet"
            df = pd.DataFrame(rows) if rows else pd.DataFrame()
            df.to_parquet(path, index=False)
            outputs[name] = path

        return outputs

    def build_silver_star_schema(
        self,
        region: str,
        structural_df: pd.DataFrame,
        weather_records: list[dict[str, Any]],
        osmose_issues: list[dict[str, Any]],
        osm_notes: list[dict[str, Any]],
        gps_points: list[dict[str, Any]],
    ) -> dict[str, Path]:
        region_dir = self.silver_dir / region
        region_dir.mkdir(parents=True, exist_ok=True)

        # Dimension 1: dim_h3_cell
        if not structural_df.empty:
            dim_h3 = structural_df[
                ["h3_index", "h3_res", "spatial_block_h3_res6", "centroid_lat", "centroid_lon"]
            ].drop_duplicates("h3_index").copy()
            dim_h3["polygon_wkt"] = dim_h3["h3_index"].map(_h3_to_wkt)
            dim_h3["region"] = region
        else:
            dim_h3 = pd.DataFrame(
                columns=[
                    "h3_index",
                    "h3_res",
                    "spatial_block_h3_res6",
                    "centroid_lat",
                    "centroid_lon",
                    "polygon_wkt",
                    "region",
                ]
            )

        # Dimension 2: dim_time_bucket
        dim_time = pd.DataFrame(
            [
                {
                    "time_bucket": hr,
                    "hour_sin": round(math.sin(2.0 * math.pi * hr / 24.0), 4),
                    "hour_cos": round(math.cos(2.0 * math.pi * hr / 24.0), 4),
                    "is_night": hr >= 20 or hr <= 5,
                    "period_of_day": _period_of_day(hr),
                }
                for hr in range(24)
            ]
        )

        # Facts
        fact_weather = (
            pd.DataFrame(weather_records)
            if weather_records
            else pd.DataFrame(
                columns=[
                    "timestamp",
                    "time_bucket",
                    "precipitation_mm",
                    "visibility_m",
                    "wind_speed_kmh",
                    "weather_code",
                    "is_day",
                    "weather_risk_factor",
                ]
            )
        )
        fact_qa = pd.DataFrame(osmose_issues) if osmose_issues else pd.DataFrame()
        fact_notes = pd.DataFrame(osm_notes) if osm_notes else pd.DataFrame()
        fact_gps = pd.DataFrame(gps_points) if gps_points else pd.DataFrame()

        tables = {
            "dim_h3_cell": dim_h3,
            "dim_time_bucket": dim_time,
            "fact_weather_hourly": fact_weather,
            "fact_qa_issues": fact_qa,
            "fact_crowd_notes": fact_notes,
            "fact_gps_points": fact_gps,
        }
        paths: dict[str, Path] = {}
        with duckdb.connect(str(self.db_path)) as conn:
            for name, df in tables.items():
                path = region_dir / f"{name}.parquet"
                df.to_parquet(path, index=False)
                paths[name] = path
                if not df.empty:
                    conn.register(f"_tmp_{name}", df)
                    conn.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _tmp_{name}")
                    conn.unregister(f"_tmp_{name}")

        return paths

    def build_gold_feature_store(
        self,
        region: str,
        risk_training_df: pd.DataFrame,
        wrong_way_seq_df: pd.DataFrame,
    ) -> dict[str, Path]:
        region_dir = self.gold_dir / region
        region_dir.mkdir(parents=True, exist_ok=True)

        risk_path = region_dir / "gold_risk_training_features.parquet"
        ww_path = region_dir / "gold_wrong_way_sequences.parquet"

        if not risk_training_df.empty:
            risk_out = risk_training_df.copy()
            if "region" not in risk_out.columns:
                risk_out["region"] = region
            risk_out["polygon_wkt"] = risk_out["h3_index"].map(_h3_to_wkt)
        else:
            risk_out = risk_training_df

        risk_out.to_parquet(risk_path, index=False)
        wrong_way_seq_df.to_parquet(ww_path, index=False)

        with duckdb.connect(str(self.db_path)) as conn:
            if not risk_out.empty:
                conn.register("_tmp_gold_risk", risk_out)
                conn.execute(
                    "CREATE OR REPLACE TABLE gold_risk_training_features AS "
                    "SELECT * FROM _tmp_gold_risk"
                )
                conn.unregister("_tmp_gold_risk")
            if not wrong_way_seq_df.empty:
                conn.register("_tmp_gold_ww", wrong_way_seq_df)
                conn.execute(
                    "CREATE OR REPLACE TABLE gold_wrong_way_sequences AS "
                    "SELECT * FROM _tmp_gold_ww"
                )
                conn.unregister("_tmp_gold_ww")

        return {
            "gold_risk_training_features": risk_path,
            "gold_wrong_way_sequences": ww_path,
        }

    def query(self, sql: str) -> pd.DataFrame:
        with duckdb.connect(str(self.db_path), read_only=True) as conn:
            return conn.execute(sql).df()

    @staticmethod
    def enrich_h3_neighbors(h3_index: str, k: int = 1) -> list[str]:
        return [c for c in h3.grid_disk(h3_index, k) if c != h3_index]
