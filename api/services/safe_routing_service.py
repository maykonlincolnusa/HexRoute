from datetime import UTC, datetime
from typing import Any

from shapely.geometry import Polygon

from api.repositories.constraints_repo import ConstraintsRepository
from api.schemas.routing import RouteRequest, RouteResponse, SafetySummary
from routing.costing import compute_composite_cost, get_profile_weights
from routing.spatial import (
    build_corridor_bbox,
    decode_polyline6,
    h3_to_polygon_ring,
    merge_and_cap_exclude_polygons,
    route_points_to_h3,
)
from routing.valhalla_client import ValhallaClient, ValhallaNoPathError


class SafeRoutingService:
    """Orchestrates spatial constraints, C(e, t) costing, and Valhalla route queries."""

    def __init__(
        self,
        repo: ConstraintsRepository,
        valhalla_client: ValhallaClient,
        max_exclude_polygons: int = 25,
        h3_res: int = 9,
    ) -> None:
        self._repo = repo
        self._valhalla = valhalla_client
        self._max_exclude_polygons = max_exclude_polygons
        self._h3_res = h3_res

    async def calculate_safe_route(self, request: RouteRequest) -> RouteResponse:
        departure = request.departure_time or datetime.now(UTC)
        time_bucket = departure.hour
        weights = get_profile_weights(request.profile, request.max_risk_threshold)

        bbox = build_corridor_bbox(
            origin_lat=request.origin.lat,
            origin_lon=request.origin.lon,
            dest_lat=request.destination.lat,
            dest_lon=request.destination.lon,
        )
        constraints = await self._repo.fetch_corridor_constraints(
            bbox=bbox,
            time_bucket=time_bucket,
            risk_threshold=weights.risk_exclude_threshold,
            now=departure,
        )

        risk_polys = [
            Polygon(h3_to_polygon_ring(h3_idx)) for h3_idx in constraints.high_risk_h3
        ]
        all_exclude_geoms = [*constraints.hard_block_geoms, *risk_polys]
        exclude_polygons = merge_and_cap_exclude_polygons(
            all_exclude_geoms,
            max_polygons=self._max_exclude_polygons,
        )

        origin_tuple = (request.origin.lat, request.origin.lon)
        dest_tuple = (request.destination.lat, request.destination.lon)
        degraded_mode = False
        warnings: list[str] = []
        excluded_risk_count = len(constraints.high_risk_h3)

        try:
            valhalla_resp = await self._valhalla.route(
                origin=origin_tuple,
                destination=dest_tuple,
                costing_options=weights.costing_options,
                exclude_polygons=exclude_polygons or None,
                exclude_locations=constraints.wrong_way_points or None,
            )
        except ValhallaNoPathError:
            if not risk_polys:
                raise
            degraded_mode = True
            excluded_risk_count = 0
            warnings.append(
                "No path found with soft risk exclusions; relaxed risk hexagons while "
                "keeping hard blocks and confirmed wrong-way flags."
            )
            hard_only_polygons = merge_and_cap_exclude_polygons(
                constraints.hard_block_geoms,
                max_polygons=self._max_exclude_polygons,
            )
            valhalla_resp = await self._valhalla.route(
                origin=origin_tuple,
                destination=dest_tuple,
                costing_options=weights.costing_options,
                exclude_polygons=hard_only_polygons or None,
                exclude_locations=constraints.wrong_way_points or None,
            )

        distance_km, duration_s, coords_lat_lon = self._extract_trip_geometry(valhalla_resp)
        h3_cells = route_points_to_h3(coords_lat_lon, res=self._h3_res)
        cell_scores = await self._repo.get_risk_scores_for_h3(h3_cells, time_bucket)

        route_risk_values = [cell_scores.get(cell, 0.0) for cell in h3_cells]
        avg_risk = (
            round(sum(route_risk_values) / len(route_risk_values), 4)
            if route_risk_values
            else 0.0
        )
        max_risk = round(max(route_risk_values), 4) if route_risk_values else 0.0
        wrong_way_error = 0.0 if not degraded_mode else 0.0
        composite_cost = compute_composite_cost(
            travel_time_s=duration_s,
            avg_risk=avg_risk,
            wrong_way_error=wrong_way_error,
            alpha=weights.alpha,
            beta=weights.beta,
        )

        return RouteResponse(
            distance_km=round(distance_km, 3),
            duration_seconds=round(duration_s, 1),
            geometry={
                "type": "LineString",
                "coordinates": [[round(lon, 6), round(lat, 6)] for lat, lon in coords_lat_lon],
            },
            h3_cells=h3_cells,
            safety_summary=SafetySummary(
                profile=request.profile,
                alpha=weights.alpha,
                beta=weights.beta,
                time_bucket=time_bucket,
                composite_cost=composite_cost,
                avg_route_risk=avg_risk,
                max_route_risk=max_risk,
                hard_blocks_applied=len(constraints.hard_block_geoms),
                risk_hexagons_excluded=excluded_risk_count,
                wrong_way_flags_avoided=len(constraints.wrong_way_points),
                degraded_mode=degraded_mode,
                warnings=warnings,
            ),
            cache_hit=constraints.cache_hit,
        )

    @staticmethod
    def _extract_trip_geometry(
        valhalla_resp: dict[str, Any],
    ) -> tuple[float, float, list[tuple[float, float]]]:
        trip = valhalla_resp["trip"]
        summary = trip["summary"]
        distance_km = float(summary["length"])
        duration_s = float(summary["time"])

        coords: list[tuple[float, float]] = []
        for leg in trip.get("legs", []):
            leg_points = decode_polyline6(leg["shape"])
            if coords and leg_points and coords[-1] == leg_points[0]:
                coords.extend(leg_points[1:])
            else:
                coords.extend(leg_points)

        return distance_km, duration_s, coords
