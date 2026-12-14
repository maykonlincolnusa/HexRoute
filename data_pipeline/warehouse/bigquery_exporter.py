import json
from pathlib import Path

import pandas as pd


def generate_bigquery_ddl(
    project_id: str = "hexroute-prod",
    dataset_id: str = "hexroute_dw",
) -> str:
    """Generate BigQuery Star Schema & Gold Feature Store DDL (partitioned & clustered)."""
    return f"""-- HexRoute BigQuery Data Warehouse DDL
CREATE SCHEMA IF NOT EXISTS `{project_id}.{dataset_id}`;

CREATE TABLE IF NOT EXISTS `{project_id}.{dataset_id}.dim_h3_cell` (
  h3_index STRING NOT NULL,
  h3_res INT64 NOT NULL,
  spatial_block_h3_res6 STRING NOT NULL,
  centroid_lat FLOAT64 NOT NULL,
  centroid_lon FLOAT64 NOT NULL,
  polygon_wkt STRING NOT NULL,
  region STRING NOT NULL
)
CLUSTER BY region, spatial_block_h3_res6, h3_index;

CREATE TABLE IF NOT EXISTS `{project_id}.{dataset_id}.gold_risk_training_features` (
  h3_index STRING NOT NULL,
  spatial_block_h3_res6 STRING NOT NULL,
  time_bucket INT64 NOT NULL,
  road_class_rank FLOAT64,
  lane_count FLOAT64,
  estimated_width_m FLOAT64,
  has_lighting_ratio FLOAT64,
  dead_end_density FLOAT64,
  intersection_degree FLOAT64,
  speed_limit_kmh FLOAT64,
  sidewalk_ratio FLOAT64,
  building_density FLOAT64,
  unpaved_ratio FLOAT64,
  oneway_ratio FLOAT64,
  terrain_slope_proxy FLOAT64,
  osmose_issue_density FLOAT64,
  osm_note_hazard_score FLOAT64,
  nbr_avg_lighting_ratio FLOAT64,
  nbr_avg_dead_end_density FLOAT64,
  nbr_avg_road_class_rank FLOAT64,
  nbr_avg_unpaved_ratio FLOAT64,
  nbr_avg_osmose_density FLOAT64,
  hour_sin FLOAT64,
  hour_cos FLOAT64,
  is_night FLOAT64,
  weather_risk_factor FLOAT64,
  crash_severity_density FLOAT64,
  label_source STRING,
  structural_score FLOAT64,
  dynamic_score FLOAT64,
  risk_label FLOAT64,
  high_risk_label INT64,
  region STRING,
  exported_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP()
)
PARTITION BY DATE(exported_at)
CLUSTER BY region, h3_index, time_bucket;

CREATE TABLE IF NOT EXISTS `{project_id}.{dataset_id}.gold_wrong_way_sequences` (
  osm_way_id INT64 NOT NULL,
  h3_index STRING NOT NULL,
  osm_oneway_tag STRING NOT NULL,
  sample_count INT64 NOT NULL,
  conflict_ratio FLOAT64 NOT NULL,
  has_osmose_oneway_issue BOOL NOT NULL,
  is_dead_end_oneway BOOL NOT NULL,
  label_wrong_way INT64 NOT NULL,
  exported_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP()
)
PARTITION BY DATE(exported_at)
CLUSTER BY h3_index, osm_way_id;
"""


def export_gold_for_bigquery(
    warehouse_dir: str | Path,
    region: str,
    output_dir: str | Path,
    project_id: str = "hexroute-prod",
    dataset_id: str = "hexroute_dw",
) -> dict[str, Path]:
    """Export Gold Parquet tables + BigQuery DDL + load manifest for cloud DW ingestion."""
    gold_region = Path(warehouse_dir) / "gold" / region
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ddl_path = out_dir / "bigquery_schema.sql"
    ddl_path.write_text(generate_bigquery_ddl(project_id, dataset_id), encoding="utf-8")

    exported: dict[str, Path] = {"ddl": ddl_path}
    load_commands: list[str] = []

    for table_name in ("gold_risk_training_features", "gold_wrong_way_sequences"):
        src = gold_region / f"{table_name}.parquet"
        if not src.exists():
            continue
        df = pd.read_parquet(src)
        if table_name == "gold_wrong_way_sequences" and "sequence_features" in df.columns:
            df = df.drop(columns=["sequence_features"])
        dest = out_dir / f"{region}_{table_name}.parquet"
        df.to_parquet(dest, index=False)
        exported[table_name] = dest
        load_commands.append(
            f"bq load --source_format=PARQUET {project_id}:{dataset_id}.{table_name} {dest.name}"
        )

    manifest_path = out_dir / "bq_load_manifest.json"
    manifest_path.write_text(
        json.dumps({"region": region, "commands": load_commands}, indent=2),
        encoding="utf-8",
    )
    exported["manifest"] = manifest_path
    return exported
