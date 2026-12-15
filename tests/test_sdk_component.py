import h3
import httpx
from fastapi import FastAPI
from shapely.geometry import box

from api.routers import guardrails_router
from api.routers.guardrails import get_safety_component
from hexroute_sdk import (
    CandidateRoute,
    EngineAdapters,
    HexRouteSafetyComponent,
    PlatformPreset,
)


def test_sdk_audit_candidates_vetoes_traps_and_ranks_safest():
    # Two alternative routes in Brooklyn/Manhattan area
    # Route A passes through a confirmed wrong-way cell and a hard-block polygon
    trap_lat, trap_lon = 40.7550, -73.9860
    safe_lat, safe_lon = 40.7505, -73.9800

    trap_c9 = h3.latlng_to_cell(trap_lat, trap_lon, 9)
    trap_c10 = h3.latlng_to_cell(trap_lat, trap_lon, 10)
    safe_c9 = h3.latlng_to_cell(safe_lat, safe_lon, 9)

    comp = HexRouteSafetyComponent(
        models_dir=None,
        h3_risk_lookup={(trap_c9, 22): 0.88, (safe_c9, 22): 0.14},
        wrong_way_h3_res10={trap_c10},
        wrong_way_points=[{"lat": trap_lat, "lon": trap_lon}],
        hard_block_polygons=[box(-73.987, 40.754, -73.985, 40.756)],
    )

    candidates = [
        CandidateRoute(
            route_id="shortcut_fast",
            provider="naive_gps",
            coordinates=[(-73.990, 40.752), (trap_lon, trap_lat), (-73.978, 40.758)],
            duration_seconds=180.0,
            distance_km=1.2,
        ),
        CandidateRoute(
            route_id="arterial_safe",
            provider="valhalla",
            coordinates=[(-73.990, 40.752), (safe_lon, safe_lat), (-73.978, 40.758)],
            duration_seconds=215.0,
            distance_km=1.45,
        ),
    ]

    results = comp.audit_candidates(candidates, time_bucket=22, preset=PlatformPreset.RIDE_HAILING)
    assert len(results) == 2
    assert results[0].route_id == "arterial_safe"
    assert results[0].recommended_rank == 1
    assert results[0].approved is True

    vetoed = results[1]
    assert vetoed.route_id == "shortcut_fast"
    assert vetoed.approved is False
    alert_types = {a.alert_type for a in vetoed.alerts}
    assert "wrong_way_trap" in alert_types
    assert "hard_block_violation" in alert_types


def test_sdk_safe_pin_snapping_relocates_to_low_risk_neighbor():
    center_lat, center_lon = -23.5505, -46.6333
    orig_c9 = h3.latlng_to_cell(center_lat, center_lon, 9)
    neighbors = [c for c in h3.grid_disk(orig_c9, 1) if c != orig_c9]

    risk_map = {(orig_c9, 22): 0.89}
    for idx, nbr in enumerate(neighbors):
        risk_map[(nbr, 22)] = 0.12 if idx == 0 else 0.70

    comp = HexRouteSafetyComponent(models_dir=None, h3_risk_lookup=risk_map)
    pin = comp.snap_safe_pin(
        center_lat,
        center_lon,
        time_bucket=22,
        max_walk_m=500.0,
        preset=PlatformPreset.RIDE_HAILING,
    )
    assert pin.snapped is True
    assert pin.safe_h3 == neighbors[0]
    assert pin.safe_risk < pin.original_risk
    assert pin.walk_distance_m > 0.0


def test_engine_adapters_export_all_four_formats():
    poly = box(-46.64, -23.56, -46.63, -23.55)
    pts = [{"lat": -23.555, "lon": -46.635}]

    v = EngineAdapters.to_valhalla([poly], pts)
    assert v["engine"] == "valhalla"
    assert len(v["exclude_polygons"]) == 1

    gh = EngineAdapters.to_graphhopper_custom_model([poly], {"89a8100c3ffffff": 0.9})
    assert gh["engine"] == "graphhopper_custom_model"
    assert len(gh["custom_model"]["areas"]["features"]) == 1

    waze = EngineAdapters.to_waze_cifs_feed(pts, [poly])
    assert waze["engine"] == "waze_cifs"
    assert len(waze["incidents"]) == 2

    gmaps = EngineAdapters.to_google_routes_modifiers([poly])
    assert gmaps["engine"] == "google_routes_v2"
    assert len(gmaps["hexroutePostAuditConfig"]["avoid_polygons_lon_lat"]) == 1


async def test_guardrails_fastapi_endpoints():
    trap_lat, trap_lon = 40.7550, -73.9860
    trap_c9 = h3.latlng_to_cell(trap_lat, trap_lon, 9)
    trap_c10 = h3.latlng_to_cell(trap_lat, trap_lon, 10)
    safe_c9 = h3.latlng_to_cell(40.7505, -73.9800, 9)

    comp = HexRouteSafetyComponent(
        models_dir=None,
        h3_risk_lookup={(trap_c9, 22): 0.90, (safe_c9, 22): 0.15},
        wrong_way_h3_res10={trap_c10},
        wrong_way_points=[{"lat": trap_lat, "lon": trap_lon}],
    )
    app = FastAPI()
    app.include_router(guardrails_router)
    app.dependency_overrides[get_safety_component] = lambda: comp

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        audit_resp = await client.post(
            "/v1/guardrails/audit-routes",
            json={
                "time_bucket": 22,
                "preset": "uber_99_didi",
                "candidates": [
                    {
                        "route_id": "bad_route",
                        "coordinates": [[-73.99, 40.752], [trap_lon, trap_lat]],
                        "duration_seconds": 150.0,
                        "distance_km": 1.0,
                    },
                    {
                        "route_id": "good_route",
                        "coordinates": [[-73.99, 40.752], [-73.9800, 40.7505]],
                        "duration_seconds": 180.0,
                        "distance_km": 1.2,
                    },
                ],
            },
        )
        assert audit_resp.status_code == 200
        assert audit_resp.json()["recommended_route_id"] == "good_route"

        pin_resp = await client.post(
            "/v1/guardrails/safe-pin",
            json={"lat": trap_lat, "lon": trap_lon, "time_bucket": 22, "max_walk_m": 500.0},
        )
        assert pin_resp.status_code == 200
        assert pin_resp.json()["snapped"] is True

        export_resp = await client.get("/v1/guardrails/export/waze_cifs?time_bucket=22")
        assert export_resp.status_code == 200
        assert export_resp.json()["engine"] == "waze_cifs"
