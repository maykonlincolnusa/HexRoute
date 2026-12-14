import h3
from shapely.geometry import box

from ml_wrong_way.detector import angular_diff_deg, evaluate_way_direction
from routing.spatial import (
    build_corridor_bbox,
    decode_polyline6,
    h3_to_polygon_ring,
    merge_and_cap_exclude_polygons,
    route_points_to_h3,
)


def _encode_polyline6(points: list[tuple[float, float]]) -> str:
    output: list[str] = []
    prev_lat = 0
    prev_lon = 0
    for lat, lon in points:
        lat_i = round(lat * 1e6)
        lon_i = round(lon * 1e6)
        for val in (lat_i - prev_lat, lon_i - prev_lon):
            v = ~(val << 1) if val < 0 else (val << 1)
            while v >= 0x20:
                output.append(chr((0x20 | (v & 0x1F)) + 63))
                v >>= 5
            output.append(chr(v + 63))
        prev_lat = lat_i
        prev_lon = lon_i
    return "".join(output)


def test_build_corridor_bbox_clamps_and_buffers():
    bbox = build_corridor_bbox(42.5063, 1.5218, 42.5089, 1.5345)
    assert bbox.min_lon < 1.5218
    assert bbox.max_lon > 1.5345
    assert bbox.min_lat < 42.5063
    assert bbox.max_lat > 42.5089


def test_h3_to_polygon_ring_returns_closed_lon_lat():
    cell = h3.latlng_to_cell(42.5063, 1.5218, 9)
    ring = h3_to_polygon_ring(cell)
    assert len(ring) >= 7
    assert ring[0] == ring[-1]
    # Longitude ~1.52, Latitude ~42.50
    lon, lat = ring[0]
    assert 1.4 < lon < 1.7
    assert 42.4 < lat < 42.6


def test_merge_and_cap_exclude_polygons():
    overlapping = [box(0.0, 0.0, 0.01, 0.01), box(0.005, 0.0, 0.015, 0.01)]
    disjoint = [
        box(0.1 * i, 0.1 * i, 0.1 * i + 0.01 * (i + 1), 0.1 * i + 0.01) for i in range(1, 6)
    ]
    rings = merge_and_cap_exclude_polygons([*overlapping, *disjoint], max_polygons=3)
    assert len(rings) == 3
    for ring in rings:
        assert ring[0] == ring[-1]


def test_decode_polyline6_and_route_points_to_h3():
    original = [(42.5063, 1.5218), (42.5075, 1.5280), (42.5089, 1.5345)]
    encoded = _encode_polyline6(original)
    decoded = decode_polyline6(encoded)
    assert len(decoded) == 3
    assert abs(decoded[0][0] - original[0][0]) < 1e-5
    assert abs(decoded[0][1] - original[0][1]) < 1e-5

    cells = route_points_to_h3(decoded, res=9)
    assert len(cells) >= 1
    assert all(h3.is_valid_cell(c) for c in cells)


def test_wrong_way_directional_detection():
    assert angular_diff_deg(350.0, 10.0) == 20.0
    assert angular_diff_deg(0.0, 180.0) == 180.0

    confirmed = evaluate_way_direction(
        osm_way_id=123456,
        h3_index=h3.latlng_to_cell(42.5063, 1.5218, 10),
        osm_oneway_tag="yes",
        edge_bearing_deg=90.0,
        observed_headings=[270.0] * 12,
        min_samples=10,
        conflict_threshold=0.7,
    )
    assert confirmed.status == "confirmed"
    assert confirmed.conflict_ratio == 1.0
    assert confirmed.confidence == 1.0

    bidirectional = evaluate_way_direction(
        osm_way_id=123456,
        h3_index=h3.latlng_to_cell(42.5063, 1.5218, 10),
        osm_oneway_tag="no",
        edge_bearing_deg=90.0,
        observed_headings=[270.0] * 12,
    )
    assert bidirectional.status == "dismissed"
