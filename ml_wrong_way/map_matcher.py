from dataclasses import dataclass

from routing.valhalla_client import ValhallaClient


@dataclass(frozen=True, slots=True)
class GPSPoint:
    lat: float
    lon: float
    heading: float
    speed_kmh: float
    timestamp: int


@dataclass(frozen=True, slots=True)
class MatchedEdge:
    osm_way_id: int
    begin_heading: float
    end_heading: float
    road_class: str


class TrajectoryMapMatcher:
    """Wraps Valhalla /trace_attributes for GPS trajectory snapping."""

    def __init__(self, valhalla_client: ValhallaClient) -> None:
        self._valhalla = valhalla_client

    async def match_trajectory(self, points: list[GPSPoint]) -> list[MatchedEdge]:
        if len(points) < 2:
            return []

        shape = [
            {"lat": p.lat, "lon": p.lon, "time": p.timestamp}
            for p in points
        ]
        raw = await self._valhalla.trace_attributes(shape=shape)
        edges: list[MatchedEdge] = []
        for edge in raw.get("edges", []):
            way_id = edge.get("way_id")
            if way_id is None:
                continue
            edges.append(
                MatchedEdge(
                    osm_way_id=int(way_id),
                    begin_heading=float(edge.get("begin_heading", 0.0)),
                    end_heading=float(edge.get("end_heading", 0.0)),
                    road_class=str(edge.get("road_class", "unknown")),
                )
            )
        return edges
