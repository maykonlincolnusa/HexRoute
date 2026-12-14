from data_pipeline.extractors.base import BBox
from data_pipeline.extractors.open_crashes import NYCCrashesExtractor
from data_pipeline.extractors.open_meteo import OpenMeteoExtractor
from data_pipeline.extractors.osm_notes import OsmNotesExtractor
from data_pipeline.extractors.osm_traces import OsmTracesExtractor
from data_pipeline.extractors.osmose_qa import OsmoseExtractor
from data_pipeline.extractors.overpass import OverpassExtractor


def test_bbox_formats():
    bbox = BBox(min_lon=-46.66, min_lat=-23.57, max_lon=-46.61, max_lat=-23.53)
    assert bbox.as_osm_bbox() == "-46.66,-23.57,-46.61,-23.53"
    assert bbox.as_overpass_bbox() == "-23.57,-46.66,-23.53,-46.61"


def test_overpass_parser_extracts_ways_degrees_and_buildings():
    elements = [
        {"type": "node", "id": 1, "lat": -23.5500, "lon": -46.6330},
        {"type": "node", "id": 2, "lat": -23.5500, "lon": -46.6320},
        {"type": "node", "id": 3, "lat": -23.5510, "lon": -46.6320, "tags": {"noexit": "yes"}},
        {"type": "node", "id": 10, "lat": -23.5505, "lon": -46.6325},
        {"type": "node", "id": 11, "lat": -23.5506, "lon": -46.6326},
        {
            "type": "way",
            "id": 100,
            "nodes": [1, 2],
            "tags": {"highway": "primary", "lanes": "2", "lit": "yes", "oneway": "yes"},
        },
        {
            "type": "way",
            "id": 101,
            "nodes": [2, 3],
            "tags": {"highway": "residential", "surface": "unpaved", "lit": "no"},
        },
        {
            "type": "way",
            "id": 200,
            "nodes": [10, 11],
            "tags": {"building": "yes"},
        },
    ]
    res = OverpassExtractor.parse_overpass_elements(elements)
    assert len(res.ways) == 2
    assert res.node_degrees[2] == 2
    assert res.node_degrees[3] == 1
    assert sum(res.building_h3_counts.values()) == 1

    w100 = next(w for w in res.ways if w["osm_way_id"] == 100)
    w101 = next(w for w in res.ways if w["osm_way_id"] == 101)
    assert w100["oneway"] == "yes"
    assert w100["lit_score"] == 1.0
    assert w101["is_dead_end"] == 1.0
    assert w101["is_unpaved"] == 1.0


def test_open_meteo_weather_and_elevation_parsers():
    weather_payload = {
        "hourly": {
            "time": ["2026-12-14T22:00", "2026-12-14T23:00"],
            "precipitation": [12.0, 0.0],
            "visibility": [1500.0, 10000.0],
            "wind_speed_10m": [50.0, 5.0],
            "weather_code": [65, 0],
            "is_day": [0, 0],
        }
    }
    records = OpenMeteoExtractor.parse_hourly_weather(weather_payload)
    assert len(records) == 2
    assert records[0]["time_bucket"] == 22
    assert records[0]["weather_risk_factor"] > records[1]["weather_risk_factor"]

    elevs = OpenMeteoExtractor.parse_elevations({"elevation": [760.5, 780.0]})
    assert elevs == [760.5, 780.0]


def test_osmose_and_osm_notes_parsers():
    osmose_payload = {
        "issues": [
            {
                "id": "abc-1",
                "lat": -23.5505,
                "lon": -46.6333,
                "item": 1070,
                "class": 1,
                "level": 1,
                "title": "Possible oneway conflict",
            }
        ]
    }
    issues = OsmoseExtractor.parse_issues(osmose_payload)
    assert len(issues) == 1
    assert issues[0]["is_oneway_issue"] is True
    assert issues[0]["severity_weight"] == 1.0

    notes_payload = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [-46.6333, -23.5505]},
                "properties": {
                    "id": 999,
                    "status": "open",
                    "date_created": "2026-12-10 10:00:00 UTC",
                    "comments": [{"text": "Esta rua mudou para contramão ontem!"}],
                },
            }
        ],
    }
    notes = OsmNotesExtractor.parse_notes(notes_payload)
    assert len(notes) == 1
    assert notes[0]["oneway_hint"] is True
    assert notes[0]["category"] == "oneway_error"
    assert notes[0]["hazard_score"] >= 0.8


def test_osm_gpx_traces_parser():
    gpx_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">
      <trk><trkseg>
        <trkpt lat="-23.550000" lon="-46.633000"><time>2026-12-14T10:00:00Z</time></trkpt>
        <trkpt lat="-23.550000" lon="-46.632500"><time>2026-12-14T10:00:05Z</time></trkpt>
      </trkseg></trk>
    </gpx>"""
    points = OsmTracesExtractor.parse_gpx(gpx_xml)
    assert len(points) == 2
    assert points[1]["speed_kmh"] > 0.0
    # Moving east -> heading ~ 90 degrees
    assert 80.0 <= points[1]["heading"] <= 100.0


def test_nyc_crashes_extractor_bbox_and_parser():
    assert NYCCrashesExtractor.overlaps_nyc(BBox(-73.995, 40.745, -73.972, 40.765)) is True
    assert NYCCrashesExtractor.overlaps_nyc(BBox(-46.65, -23.56, -46.62, -23.54)) is False

    parsed = NYCCrashesExtractor.parse_crashes(
        [
            {
                "collision_id": "470001",
                "latitude": "40.7549",
                "longitude": "-73.9840",
                "crash_time": "22:30",
                "number_of_persons_injured": "2",
                "number_of_persons_killed": "0",
            },
            {
                "collision_id": "470002",
                "latitude": None,
                "longitude": None,
            },
        ]
    )
    assert len(parsed) == 1
    assert parsed[0]["time_bucket"] == 22
    assert parsed[0]["severity_weight"] == 5.0
