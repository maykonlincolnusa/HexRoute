import re
from dataclasses import dataclass
from typing import Any

import h3
import httpx

from data_pipeline.extractors.base import (
    BBox,
    fetch_with_retry,
    forward_azimuth_deg,
    haversine_meters,
)

ROAD_CLASS_RANK: dict[str, float] = {
    "motorway": 1.0,
    "motorway_link": 0.95,
    "trunk": 0.9,
    "trunk_link": 0.85,
    "primary": 0.8,
    "primary_link": 0.75,
    "secondary": 0.7,
    "secondary_link": 0.65,
    "tertiary": 0.6,
    "tertiary_link": 0.55,
    "residential": 0.45,
    "living_street": 0.35,
    "unclassified": 0.35,
    "service": 0.25,
    "track": 0.1,
    "path": 0.05,
    "footway": 0.05,
    "pedestrian": 0.05,
    "steps": 0.02,
    "cycleway": 0.08,
}

DEFAULT_LANES_BY_HIGHWAY: dict[str, float] = {
    "motorway": 3.0,
    "trunk": 2.5,
    "primary": 2.0,
    "secondary": 2.0,
    "tertiary": 1.5,
    "residential": 1.0,
    "living_street": 1.0,
    "service": 1.0,
    "track": 1.0,
}

UNPAVED_SURFACES = {
    "unpaved",
    "gravel",
    "dirt",
    "earth",
    "sand",
    "mud",
    "grass",
    "ground",
    "compacted",
}

_NUMBER_RE = re.compile(r"(\d+(?:\.\d+)?)")


def _parse_float_tag(raw: Any, default: float) -> float:
    if raw is None:
        return default
    match = _NUMBER_RE.search(str(raw))
    return float(match.group(1)) if match else default


def _parse_lit_flag(tags: dict[str, Any]) -> float:
    lit = str(tags.get("lit", "")).strip().lower()
    if lit in {"yes", "24/7", "automatic", "sunset-sunrise"}:
        return 1.0
    if lit in {"no", "false", "0"}:
        return 0.0
    highway = str(tags.get("highway", "")).lower()
    return 0.7 if highway in {"motorway", "trunk", "primary", "secondary"} else 0.3


@dataclass(slots=True)
class OverpassResult:
    ways: list[dict[str, Any]]
    node_degrees: dict[int, int]
    building_h3_counts: dict[str, int]


class OverpassExtractor:
    """Extracts road network morphology and building density from Overpass OSM API."""

    def __init__(
        self,
        base_url: str = "https://overpass-api.de/api/interpreter",
        timeout: float = 60.0,
    ) -> None:
        self._base_url = base_url
        self._timeout = timeout

    async def extract(self, bbox: BBox) -> OverpassResult:
        b = bbox.as_overpass_bbox()
        query = (
            f"[out:json][timeout:60];"
            f"("
            f'way["highway"]({b});'
            f'way["building"]({b});'
            f");"
            f"(._;>;);"
            f"out body;"
        )
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await fetch_with_retry(
                client,
                "POST",
                self._base_url,
                data={"data": query},
            )
            payload = resp.json()
        return self.parse_overpass_elements(payload.get("elements", []))

    @staticmethod
    def parse_overpass_elements(elements: list[dict[str, Any]]) -> OverpassResult:
        nodes: dict[int, tuple[float, float, dict[str, Any]]] = {}
        raw_ways: list[dict[str, Any]] = []

        for el in elements:
            el_type = el.get("type")
            if el_type == "node":
                nodes[int(el["id"])] = (
                    float(el["lat"]),
                    float(el["lon"]),
                    el.get("tags", {}),
                )
            elif el_type == "way":
                raw_ways.append(el)

        node_degrees: dict[int, int] = {}
        highway_ways: list[dict[str, Any]] = []
        building_h3_counts: dict[str, int] = {}

        for way in raw_ways:
            tags = way.get("tags", {})
            node_ids = [int(nid) for nid in way.get("nodes", [])]
            if "highway" in tags and len(node_ids) >= 2:
                highway_ways.append(way)
                for nid in node_ids:
                    node_degrees[nid] = node_degrees.get(nid, 0) + 1
            elif "building" in tags and node_ids:
                pts = [nodes[nid][:2] for nid in node_ids if nid in nodes]
                if pts:
                    clat = sum(p[0] for p in pts) / len(pts)
                    clon = sum(p[1] for p in pts) / len(pts)
                    cell = h3.latlng_to_cell(clat, clon, 9)
                    building_h3_counts[cell] = building_h3_counts.get(cell, 0) + 1

        parsed_ways: list[dict[str, Any]] = []
        for way in highway_ways:
            tags = way.get("tags", {})
            node_ids = [int(nid) for nid in way.get("nodes", [])]
            coords = [(nodes[nid][0], nodes[nid][1]) for nid in node_ids if nid in nodes]
            if len(coords) < 2:
                continue

            length_m = sum(
                haversine_meters(coords[i][0], coords[i][1], coords[i + 1][0], coords[i + 1][1])
                for i in range(len(coords) - 1)
            )
            bearing_deg = forward_azimuth_deg(
                coords[0][0], coords[0][1], coords[-1][0], coords[-1][1]
            )
            mid_idx = len(coords) // 2
            clat, clon = coords[mid_idx]
            highway = str(tags.get("highway", "unclassified")).lower()
            lanes = _parse_float_tag(
                tags.get("lanes"), DEFAULT_LANES_BY_HIGHWAY.get(highway, 1.5)
            )
            width_m = _parse_float_tag(tags.get("width"), lanes * 3.25)
            maxspeed_kmh = _parse_float_tag(
                tags.get("maxspeed"),
                80.0 if highway in {"motorway", "trunk"} else 40.0,
            )
            surface = str(tags.get("surface", "paved")).lower()
            sidewalk = str(tags.get("sidewalk", "none")).lower()
            has_sidewalk = 1.0 if sidewalk not in {"none", "no", "false", ""} else 0.0
            end_node_tag_noexit = str(nodes.get(node_ids[-1], (0, 0, {}))[2].get("noexit", ""))
            is_noexit = str(tags.get("noexit", end_node_tag_noexit)).lower() == "yes"
            end_degree = node_degrees.get(node_ids[-1], 1)

            parsed_ways.append(
                {
                    "osm_way_id": int(way["id"]),
                    "highway": highway,
                    "road_class_rank": ROAD_CLASS_RANK.get(highway, 0.3),
                    "oneway": str(tags.get("oneway", "no")).lower(),
                    "lanes": lanes,
                    "width_m": width_m,
                    "lit_score": _parse_lit_flag(tags),
                    "maxspeed_kmh": maxspeed_kmh,
                    "is_unpaved": 1.0 if surface in UNPAVED_SURFACES else 0.0,
                    "has_sidewalk": has_sidewalk,
                    "access": str(tags.get("access", "yes")).lower(),
                    "motor_vehicle": str(tags.get("motor_vehicle", "yes")).lower(),
                    "is_dead_end": 1.0 if (is_noexit or end_degree <= 1) else 0.0,
                    "avg_node_degree": sum(node_degrees.get(nid, 1) for nid in node_ids)
                    / len(node_ids),
                    "end_node_degree": end_degree,
                    "bearing_deg": round(bearing_deg, 2),
                    "length_m": round(length_m, 2),
                    "centroid_lat": clat,
                    "centroid_lon": clon,
                    "start_lat": coords[0][0],
                    "start_lon": coords[0][1],
                    "end_lat": coords[-1][0],
                    "end_lon": coords[-1][1],
                    "h3_res9": h3.latlng_to_cell(clat, clon, 9),
                    "h3_res10": h3.latlng_to_cell(clat, clon, 10),
                    "coords": coords,
                }
            )

        return OverpassResult(
            ways=parsed_ways,
            node_degrees=node_degrees,
            building_h3_counts=building_h3_counts,
        )
