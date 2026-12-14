from typing import Any

import h3
import httpx
from fastapi import FastAPI
from shapely.geometry import box

from api.dependencies import get_safe_routing_service
from api.repositories.constraints_repo import CorridorConstraints
from api.routers import health_router, route_router
from api.services.safe_routing_service import SafeRoutingService
from routing.valhalla_client import ValhallaNoPathError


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


class FakeConstraintsRepo:
    def __init__(self, constraints: CorridorConstraints, h3_scores: dict[str, float]) -> None:
        self._constraints = constraints
        self._h3_scores = h3_scores

    async def fetch_corridor_constraints(self, **kwargs: Any) -> CorridorConstraints:
        return self._constraints

    async def get_risk_scores_for_h3(
        self, h3_indices: list[str], time_bucket: int
    ) -> dict[str, float]:
        return {c: self._h3_scores[c] for c in h3_indices if c in self._h3_scores}


class FakeValhallaClient:
    def __init__(self, fail_when_polygons_gt: int | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._fail_when_polygons_gt = fail_when_polygons_gt

    async def route(
        self,
        origin: tuple[float, float],
        destination: tuple[float, float],
        costing_options: dict[str, Any],
        exclude_polygons: list[list[list[float]]] | None = None,
        exclude_locations: list[dict[str, float]] | None = None,
        alternates: int = 0,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "origin": origin,
                "destination": destination,
                "exclude_polygons": exclude_polygons,
                "exclude_locations": exclude_locations,
            }
        )
        if (
            self._fail_when_polygons_gt is not None
            and exclude_polygons is not None
            and len(exclude_polygons) > self._fail_when_polygons_gt
        ):
            raise ValhallaNoPathError("[171] No suitable edges near location")

        shape = _encode_polyline6([origin, (42.5075, 1.5280), destination])
        return {
            "trip": {
                "summary": {"length": 1.42, "time": 180.0},
                "legs": [{"shape": shape}],
            }
        }


def _build_test_app(repo: FakeConstraintsRepo, valhalla: FakeValhallaClient) -> FastAPI:
    app = FastAPI()
    app.include_router(health_router)
    app.include_router(route_router)
    service = SafeRoutingService(repo=repo, valhalla_client=valhalla)  # type: ignore[arg-type]
    app.dependency_overrides[get_safe_routing_service] = lambda: service
    return app


async def test_post_route_applies_exclusions_and_returns_safety_summary():
    risk_cell = h3.latlng_to_cell(42.5100, 1.5200, 9)
    route_cell = h3.latlng_to_cell(42.5075, 1.5280, 9)
    constraints = CorridorConstraints(
        hard_block_geoms=[box(1.522, 42.505, 1.524, 42.507)],
        high_risk_h3={risk_cell: 0.85},
        wrong_way_points=[{"lat": 42.5069, "lon": 1.5250}],
        cache_hit=True,
    )
    repo = FakeConstraintsRepo(constraints=constraints, h3_scores={route_cell: 0.2})
    valhalla = FakeValhallaClient()
    app = _build_test_app(repo, valhalla)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/v1/route",
            json={
                "origin": {"lat": 42.5063, "lon": 1.5218},
                "destination": {"lat": 42.5089, "lon": 1.5345},
                "departure_time": "2026-12-14T22:15:00Z",
                "profile": "safe",
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["distance_km"] == 1.42
    assert data["duration_seconds"] == 180.0
    assert data["geometry"]["type"] == "LineString"
    assert data["cache_hit"] is True

    summary = data["safety_summary"]
    assert summary["profile"] == "safe"
    assert summary["time_bucket"] == 22
    assert summary["hard_blocks_applied"] == 1
    assert summary["risk_hexagons_excluded"] == 1
    assert summary["wrong_way_flags_avoided"] == 1
    assert summary["degraded_mode"] is False
    assert summary["avg_route_risk"] > 0.0
    assert len(valhalla.calls[0]["exclude_polygons"]) == 2
    assert valhalla.calls[0]["exclude_locations"] == [{"lat": 42.5069, "lon": 1.5250}]


async def test_post_route_degraded_mode_relaxes_soft_risk_only():
    risk_cell = h3.latlng_to_cell(42.5100, 1.5200, 9)
    constraints = CorridorConstraints(
        hard_block_geoms=[box(1.522, 42.505, 1.524, 42.507)],
        high_risk_h3={risk_cell: 0.9},
        wrong_way_points=[{"lat": 42.5069, "lon": 1.5250}],
    )
    repo = FakeConstraintsRepo(constraints=constraints, h3_scores={})
    valhalla = FakeValhallaClient(fail_when_polygons_gt=1)
    app = _build_test_app(repo, valhalla)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/v1/route",
            json={
                "origin": {"lat": 42.5063, "lon": 1.5218},
                "destination": {"lat": 42.5089, "lon": 1.5345},
                "profile": "safe",
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert len(valhalla.calls) == 2
    assert len(valhalla.calls[1]["exclude_polygons"]) == 1
    assert valhalla.calls[1]["exclude_locations"] == [{"lat": 42.5069, "lon": 1.5250}]
    assert data["safety_summary"]["degraded_mode"] is True
    assert data["safety_summary"]["risk_hexagons_excluded"] == 0
    assert len(data["safety_summary"]["warnings"]) == 1


async def test_post_route_validates_coordinates():
    repo = FakeConstraintsRepo(constraints=CorridorConstraints(), h3_scores={})
    valhalla = FakeValhallaClient()
    app = _build_test_app(repo, valhalla)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/v1/route",
            json={
                "origin": {"lat": 95.0, "lon": 1.5218},
                "destination": {"lat": 42.5089, "lon": 1.5345},
            },
        )

    assert resp.status_code == 422
