from dataclasses import dataclass

import h3
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union


@dataclass(frozen=True, slots=True)
class CorridorBBox:
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float

    def cache_key_fragment(self, precision: int = 3) -> str:
        return (
            f"{self.min_lon:.{precision}f}:{self.min_lat:.{precision}f}:"
            f"{self.max_lon:.{precision}f}:{self.max_lat:.{precision}f}"
        )


def build_corridor_bbox(
    origin_lat: float,
    origin_lon: float,
    dest_lat: float,
    dest_lon: float,
    buffer_ratio: float = 0.25,
    min_buffer_deg: float = 0.015,
    max_buffer_deg: float = 0.25,
) -> CorridorBBox:
    """Build an expanded bounding box around origin and destination for spatial filtering."""
    lat_span = abs(origin_lat - dest_lat)
    lon_span = abs(origin_lon - dest_lon)
    buffer_deg = min(max(max(lat_span, lon_span) * buffer_ratio, min_buffer_deg), max_buffer_deg)

    return CorridorBBox(
        min_lon=max(-180.0, min(origin_lon, dest_lon) - buffer_deg),
        min_lat=max(-90.0, min(origin_lat, dest_lat) - buffer_deg),
        max_lon=min(180.0, max(origin_lon, dest_lon) + buffer_deg),
        max_lat=min(90.0, max(origin_lat, dest_lat) + buffer_deg),
    )


def h3_to_polygon_ring(h3_index: str) -> list[list[float]]:
    """Convert an H3 cell index to a closed [lon, lat] exterior ring for Valhalla."""
    boundary_lat_lon = h3.cell_to_boundary(h3_index)
    ring = [[round(lon, 6), round(lat, 6)] for lat, lon in boundary_lat_lon]
    if ring and ring[0] != ring[-1]:
        ring.append(ring[0])
    return ring


def _polygon_to_valhalla_ring(poly: Polygon) -> list[list[float]]:
    coords = [[round(x, 6), round(y, 6)] for x, y in poly.exterior.coords]
    if coords and coords[0] != coords[-1]:
        coords.append(coords[0])
    return coords


def merge_and_cap_exclude_polygons(
    geoms: list[Polygon | MultiPolygon],
    max_polygons: int = 25,
    simplify_tolerance: float = 0.0001,
) -> list[list[list[float]]]:
    """Union overlapping polygons, simplify, and cap to Valhalla's exclude_polygons limit."""
    if not geoms or max_polygons <= 0:
        return []

    merged = unary_union(geoms)
    if merged.is_empty:
        return []

    if simplify_tolerance > 0:
        merged = merged.simplify(simplify_tolerance, preserve_topology=True)

    polys: list[Polygon] = []
    if isinstance(merged, Polygon):
        polys = [merged]
    elif isinstance(merged, MultiPolygon):
        polys = [p for p in merged.geoms if not p.is_empty]
    else:
        polys = [
            g for g in getattr(merged, "geoms", []) if isinstance(g, Polygon) and not g.is_empty
        ]

    polys.sort(key=lambda p: p.area, reverse=True)
    return [_polygon_to_valhalla_ring(poly) for poly in polys[:max_polygons]]


def decode_polyline6(encoded: str) -> list[tuple[float, float]]:
    """Decode a Valhalla precision-6 encoded polyline into (lat, lon) pairs."""
    points: list[tuple[float, float]] = []
    index = 0
    lat = 0
    lon = 0
    length = len(encoded)

    while index < length:
        for is_lon in (False, True):
            shift = 0
            result = 0
            while True:
                b = ord(encoded[index]) - 63
                index += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            delta = ~(result >> 1) if (result & 1) else (result >> 1)
            if is_lon:
                lon += delta
            else:
                lat += delta
        points.append((lat * 1e-6, lon * 1e-6))

    return points


def route_points_to_h3(points: list[tuple[float, float]], res: int = 9) -> list[str]:
    """Map (lat, lon) route vertices to deduplicated H3 cells preserving order."""
    seen: set[str] = set()
    cells: list[str] = []
    for lat, lon in points:
        cell = h3.latlng_to_cell(lat, lon, res)
        if cell not in seen:
            seen.add(cell)
            cells.append(cell)
    return cells
