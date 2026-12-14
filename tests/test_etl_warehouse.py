import asyncio

from data_pipeline.extractors.base import BBox
from data_pipeline.extractors.overpass import OverpassExtractor
from data_pipeline.pipeline import HexRouteETLPipeline
from data_pipeline.transforms.h3_aggregator import (
    build_h3_structural_table,
    build_risk_training_dataset,
    build_wrong_way_sequences,
)
from data_pipeline.warehouse.bigquery_exporter import export_gold_for_bigquery
from data_pipeline.warehouse.duckdb_dw import HexRouteWarehouse


def test_h3_aggregator_and_duckdb_medallion_dw(tmp_path):
    elements = [
        {"type": "node", "id": 1, "lat": -23.5500, "lon": -46.6330},
        {"type": "node", "id": 2, "lat": -23.5500, "lon": -46.6320},
        {"type": "node", "id": 3, "lat": -23.5520, "lon": -46.6300},
        {"type": "node", "id": 4, "lat": -23.5520, "lon": -46.6290},
        {
            "type": "way",
            "id": 100,
            "nodes": [1, 2],
            "tags": {"highway": "primary", "oneway": "yes", "lit": "yes"},
        },
        {
            "type": "way",
            "id": 101,
            "nodes": [3, 4],
            "tags": {"highway": "residential", "oneway": "yes", "lit": "no"},
        },
    ]
    parsed = OverpassExtractor.parse_overpass_elements(elements)
    structural = build_h3_structural_table(parsed.ways)
    assert len(structural) >= 1
    assert "nbr_avg_lighting_ratio" in structural.columns
    assert "spatial_block_h3_res6" in structural.columns

    risk_df = build_risk_training_dataset(
        structural,
        weather_records=[{"time_bucket": 22, "weather_risk_factor": 0.4}],
    )
    assert len(risk_df) == len(structural) * 24

    # Build GPS sequence opposing way 100 (bearing ~90 -> observed ~270)
    w100 = next(w for w in parsed.ways if w["osm_way_id"] == 100)
    gps_pts = [
        {
            "lat": w100["centroid_lat"],
            "lon": w100["centroid_lon"],
            "heading": 270.0,
            "speed_kmh": 35.0,
            "h3_index_res10": w100["h3_res10"],
        }
        for _ in range(6)
    ]
    ww_df = build_wrong_way_sequences(parsed.ways, gps_pts, seq_len=16)
    assert len(ww_df) == 1
    assert ww_df.iloc[0]["label_wrong_way"] == 1

    dw = HexRouteWarehouse(tmp_path / "dw")
    dw.write_bronze(
        "sp_test",
        ways=parsed.ways,
        weather=[{"time_bucket": 22, "weather_risk_factor": 0.4}],
        osmose_issues=[],
        osm_notes=[],
        gps_points=gps_pts,
    )
    dw.build_silver_star_schema(
        "sp_test",
        structural,
        [{"time_bucket": 22, "weather_risk_factor": 0.4}],
        [],
        [],
        gps_pts,
    )
    gold_paths = dw.build_gold_feature_store("sp_test", risk_df, ww_df)
    assert gold_paths["gold_risk_training_features"].exists()

    top_df = dw.query(
        "SELECT h3_index, time_bucket, risk_label "
        "FROM gold_risk_training_features ORDER BY risk_label DESC LIMIT 5"
    )
    assert len(top_df) == 5

    bq = export_gold_for_bigquery(tmp_path / "dw", "sp_test", tmp_path / "bq_out")
    assert bq["ddl"].exists()
    assert "CREATE TABLE IF NOT EXISTS" in bq["ddl"].read_text(encoding="utf-8")


def test_etl_pipeline_runs_with_mocked_extractors(tmp_path):
    class MockOverpass:
        async def extract(self, bbox):
            return OverpassExtractor.parse_overpass_elements(
                [
                    {"type": "node", "id": 1, "lat": 42.5063, "lon": 1.5218},
                    {"type": "node", "id": 2, "lat": 42.5070, "lon": 1.5230},
                    {"type": "way", "id": 1, "nodes": [1, 2], "tags": {"highway": "primary"}},
                ]
            )

    class MockWeather:
        async def extract_hourly_weather(self, lat, lon, forecast_days=1):
            return [{"time_bucket": 12, "weather_risk_factor": 0.1}]

        async def extract_elevations(self, coords):
            return [1020.0 for _ in coords]

    class MockEmpty:
        async def extract(self, bbox, **kwargs):
            return []

    pipeline = HexRouteETLPipeline(
        warehouse_dir=tmp_path / "dw",
        overpass=MockOverpass(),  # type: ignore[arg-type]
        open_meteo=MockWeather(),  # type: ignore[arg-type]
        osmose=MockEmpty(),  # type: ignore[arg-type]
        osm_notes=MockEmpty(),  # type: ignore[arg-type]
        osm_traces=MockEmpty(),  # type: ignore[arg-type]
        nyc_crashes=MockEmpty(),  # type: ignore[arg-type]
    )
    summary = asyncio.run(
        pipeline.run(bbox=BBox(1.50, 42.49, 1.56, 42.53), region_name="andorra_mock")
    )
    assert summary["counts"]["osm_ways"] == 1
    assert summary["counts"]["risk_training_rows"] == 24
    assert summary["warnings"] == []
