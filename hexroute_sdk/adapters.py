from datetime import UTC, datetime
from typing import Any

from shapely.geometry import MultiPolygon, Polygon

from hexroute_sdk.models import PlatformPreset, get_preset_config
from routing.costing import RoutingProfile, get_profile_weights
from routing.spatial import merge_and_cap_exclude_polygons


class EngineAdapters:
    """Translates HexRoute spatial risk & wrong-way guardrails into external engine schemas."""

    @staticmethod
    def to_valhalla(
        avoid_polygons: list[Polygon | MultiPolygon],
        avoid_points: list[dict[str, float]],
        preset: PlatformPreset = PlatformPreset.RIDE_HAILING,
        max_polygons: int = 25,
    ) -> dict[str, Any]:
        profile = (
            RoutingProfile.SAFE
            if preset in {PlatformPreset.RIDE_HAILING, PlatformPreset.AUTONOMOUS_FLEET}
            else RoutingProfile.BALANCED
        )
        weights = get_profile_weights(profile)
        return {
            "engine": "valhalla",
            "costing": "auto",
            "costing_options": weights.costing_options,
            "exclude_polygons": merge_and_cap_exclude_polygons(
                avoid_polygons, max_polygons=max_polygons
            ),
            "exclude_locations": avoid_points[:50],
        }

    @staticmethod
    def to_graphhopper_custom_model(
        avoid_polygons: list[Polygon | MultiPolygon],
        high_risk_h3: dict[str, float],
        preset: PlatformPreset = PlatformPreset.EUROPEAN_MOBILITY,
        max_polygons: int = 25,
    ) -> dict[str, Any]:
        """Generate GraphHopper / OSRM-compatible custom_model JSON with GeoJSON areas."""
        cfg = get_preset_config(preset)
        rings = merge_and_cap_exclude_polygons(avoid_polygons, max_polygons=max_polygons)
        areas: dict[str, Any] = {}
        priority_rules: list[dict[str, Any]] = [
            {"if": "road_class == TRACK || road_class == STEPS", "multiply_by": "0.0"},
            {"if": "road_environment == TUNNEL && surface == UNPAVED", "multiply_by": "0.2"},
        ]

        for idx, ring in enumerate(rings):
            area_id = f"hexroute_avoid_{idx}"
            areas[area_id] = {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {"source": "hexroute"},
            }
            priority_rules.append(
                {
                    "if": f"in_{area_id}",
                    "multiply_by": "0.0" if cfg.alpha >= 3.0 else "0.15",
                }
            )

        return {
            "engine": "graphhopper_custom_model",
            "preset": preset.value,
            "high_risk_cells_count": len(high_risk_h3),
            "custom_model": {
                "priority": priority_rules,
                "areas": {"type": "FeatureCollection", "features": list(areas.values())},
            },
        }

    @staticmethod
    def to_waze_cifs_feed(
        wrong_way_points: list[dict[str, float]],
        hard_block_polygons: list[Polygon | MultiPolygon],
    ) -> dict[str, Any]:
        """Export Waze CCP / CIFS (Common Incident Feed Specification) JSON incidents."""
        now_iso = datetime.now(UTC).isoformat()
        incidents: list[dict[str, Any]] = []

        for idx, pt in enumerate(wrong_way_points[:100]):
            lat = float(pt["lat"])
            lon = float(pt["lon"])
            incidents.append(
                {
                    "id": f"hexroute-ww-{idx}",
                    "type": "HAZARD",
                    "subtype": "WRONG_WAY_MAP_ERROR",
                    "description": (
                        "HexRoute detected directional GPS divergence vs OSM oneway tag."
                    ),
                    "location": {"polyline": f"{lat:.6f} {lon:.6f} {lat:.6f} {lon:.6f}"},
                    "direction": "ONE_DIRECTION",
                    "creationtime": now_iso,
                }
            )

        for idx, geom in enumerate(hard_block_polygons[:50]):
            c = geom.centroid
            incidents.append(
                {
                    "id": f"hexroute-hb-{idx}",
                    "type": "ROAD_CLOSED",
                    "subtype": "HEXROUTE_HARD_BLOCK",
                    "description": "Hard exclusion zone flagged by HexRoute safety component.",
                    "location": {"polyline": f"{c.y:.6f} {c.x:.6f} {c.y:.6f} {c.x:.6f}"},
                    "direction": "BOTH_DIRECTIONS",
                    "creationtime": now_iso,
                }
            )

        return {
            "engine": "waze_cifs",
            "schema_version": "2.0",
            "generated_at": now_iso,
            "incidents": incidents,
        }

    @staticmethod
    def to_google_routes_modifiers(
        avoid_polygons: list[Polygon | MultiPolygon],
        preset: PlatformPreset = PlatformPreset.CONSUMER_GPS,
    ) -> dict[str, Any]:
        """Export Google Routes API v2 routeModifiers + GeoJSON exclusion contract."""
        cfg = get_preset_config(preset)
        rings = merge_and_cap_exclude_polygons(avoid_polygons, max_polygons=25)
        return {
            "engine": "google_routes_v2",
            "preset": preset.value,
            "travelMode": "DRIVE",
            "routingPreference": "TRAFFIC_AWARE_OPTIMAL",
            "routeModifiers": {
                "avoidFerries": True,
                "avoidHighways": False,
                "avoidIndoor": True,
            },
            "hexroutePostAuditConfig": {
                "alpha": cfg.alpha,
                "beta": cfg.beta,
                "risk_veto_threshold": cfg.risk_veto_threshold,
                "avoid_polygons_lon_lat": rings,
            },
        }
