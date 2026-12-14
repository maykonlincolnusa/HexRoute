import math
from typing import Any

import h3
import numpy as np
import pandas as pd

from data_pipeline.extractors.base import haversine_meters
from ml_risk.features import RISK_FEATURE_COLUMNS
from ml_wrong_way.detector import angular_diff_deg


def build_h3_structural_table(
    ways: list[dict[str, Any]],
    building_h3_counts: dict[str, int] | None = None,
    elevations_by_h3: dict[str, float] | None = None,
    osmose_issues: list[dict[str, Any]] | None = None,
    osm_notes: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Aggregate location-agnostic road morphology and H3 k-ring neighbor features."""
    building_h3_counts = building_h3_counts or {}
    elevations_by_h3 = elevations_by_h3 or {}
    osmose_issues = osmose_issues or []
    osm_notes = osm_notes or []

    if not ways:
        return pd.DataFrame(
            columns=[
                "h3_index",
                "h3_res",
                "spatial_block_h3_res6",
                "centroid_lat",
                "centroid_lon",
                "way_count",
                "total_length_m",
                *RISK_FEATURE_COLUMNS[:16],
                "osmose_issue_density",
                "osm_note_hazard_score",
                "nbr_avg_osmose_density",
            ]
        )

    ways_df = pd.DataFrame(ways)
    ways_df["is_oneway"] = ways_df["oneway"].isin(["yes", "1", "true", "-1"]).astype(float)

    osmose_by_h3: dict[str, float] = {}
    for issue in osmose_issues:
        cell = str(issue.get("h3_res9", ""))
        if cell:
            osmose_by_h3[cell] = osmose_by_h3.get(cell, 0.0) + float(
                issue.get("severity_weight", 0.5)
            )

    notes_by_h3: dict[str, float] = {}
    for note in osm_notes:
        cell = str(note.get("h3_res9", ""))
        if cell:
            notes_by_h3[cell] = max(
                notes_by_h3.get(cell, 0.0), float(note.get("hazard_score", 0.2))
            )

    rows: list[dict[str, Any]] = []
    for cell, group in ways_df.groupby("h3_res9"):
        cell_str = str(cell)
        lat, lon = h3.cell_to_latlng(cell_str)
        way_count = len(group)
        b_count = building_h3_counts.get(cell_str, 0)
        # H3 res 9 area is ~0.105 km^2; normalize buildings per 100 buildings/hex
        building_density = min(1.0, b_count / 100.0)
        osmose_density = min(1.0, osmose_by_h3.get(cell_str, 0.0) / 5.0)
        note_hazard = min(1.0, notes_by_h3.get(cell_str, 0.0))

        rows.append(
            {
                "h3_index": cell_str,
                "h3_res": 9,
                "spatial_block_h3_res6": h3.cell_to_parent(cell_str, 6),
                "centroid_lat": round(lat, 6),
                "centroid_lon": round(lon, 6),
                "way_count": int(way_count),
                "total_length_m": round(float(group["length_m"].sum()), 2),
                "road_class_rank": round(float(group["road_class_rank"].mean()), 4),
                "lane_count": round(float(group["lanes"].mean()), 4),
                "estimated_width_m": round(float(group["width_m"].mean()), 4),
                "has_lighting_ratio": round(float(group["lit_score"].mean()), 4),
                "dead_end_density": round(float(group["is_dead_end"].mean()), 4),
                "intersection_degree": round(float(group["avg_node_degree"].mean()), 4),
                "speed_limit_kmh": round(float(group["maxspeed_kmh"].mean()), 4),
                "sidewalk_ratio": round(float(group["has_sidewalk"].mean()), 4),
                "building_density": round(building_density, 4),
                "unpaved_ratio": round(float(group["is_unpaved"].mean()), 4),
                "oneway_ratio": round(float(group["is_oneway"].mean()), 4),
                "terrain_slope_proxy": 0.0,
                "osmose_issue_density": round(osmose_density, 4),
                "osm_note_hazard_score": round(note_hazard, 4),
            }
        )

    df = pd.DataFrame(rows)
    lookup = df.set_index("h3_index").to_dict(orient="index")

    # Compute elevation gradient proxy and H3 k=1 ring neighborhood aggregations
    slope_proxies: list[float] = []
    nbr_lighting: list[float] = []
    nbr_dead_end: list[float] = []
    nbr_road_rank: list[float] = []
    nbr_unpaved: list[float] = []
    nbr_osmose: list[float] = []

    for row in rows:
        cell_str = row["h3_index"]
        ring = [c for c in h3.grid_disk(cell_str, 1) if c != cell_str]
        cell_elev = elevations_by_h3.get(cell_str)

        if cell_elev is not None:
            nbr_elevs = [elevations_by_h3[c] for c in ring if c in elevations_by_h3]
            if nbr_elevs:
                max_diff = max(abs(cell_elev - e) for e in nbr_elevs)
                # H3 res 9 center-to-center distance ~350m
                slope_proxies.append(round(min(1.0, (max_diff / 350.0) / 0.20), 4))
            else:
                slope_proxies.append(0.0)
        else:
            slope_proxies.append(0.0)

        present_nbrs = [lookup[c] for c in ring if c in lookup]
        if present_nbrs:
            nbr_lighting.append(
                round(sum(n["has_lighting_ratio"] for n in present_nbrs) / len(present_nbrs), 4)
            )
            nbr_dead_end.append(
                round(sum(n["dead_end_density"] for n in present_nbrs) / len(present_nbrs), 4)
            )
            nbr_road_rank.append(
                round(sum(n["road_class_rank"] for n in present_nbrs) / len(present_nbrs), 4)
            )
            nbr_unpaved.append(
                round(sum(n["unpaved_ratio"] for n in present_nbrs) / len(present_nbrs), 4)
            )
            nbr_osmose.append(
                round(sum(n["osmose_issue_density"] for n in present_nbrs) / len(present_nbrs), 4)
            )
        else:
            nbr_lighting.append(row["has_lighting_ratio"])
            nbr_dead_end.append(row["dead_end_density"])
            nbr_road_rank.append(row["road_class_rank"])
            nbr_unpaved.append(row["unpaved_ratio"])
            nbr_osmose.append(row["osmose_issue_density"])

    df["terrain_slope_proxy"] = slope_proxies
    df["nbr_avg_lighting_ratio"] = nbr_lighting
    df["nbr_avg_dead_end_density"] = nbr_dead_end
    df["nbr_avg_road_class_rank"] = nbr_road_rank
    df["nbr_avg_unpaved_ratio"] = nbr_unpaved
    df["nbr_avg_osmose_density"] = nbr_osmose
    return df


def build_risk_training_dataset(
    structural_df: pd.DataFrame,
    weather_records: list[dict[str, Any]] | None = None,
    crash_records: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Cross H3 structural cells with 24h buckets + leak-free external supervision targets."""
    if structural_df.empty:
        return pd.DataFrame(
            columns=[
                "h3_index",
                "spatial_block_h3_res6",
                "time_bucket",
                *RISK_FEATURE_COLUMNS,
                "osmose_issue_density",
                "osm_note_hazard_score",
                "crash_severity_density",
                "label_source",
                "structural_score",
                "dynamic_score",
                "risk_label",
                "high_risk_label",
            ]
        )

    weather_by_hour: dict[int, float] = {}
    for rec in weather_records or []:
        hr = int(rec["time_bucket"]) % 24
        weather_by_hour[hr] = max(
            weather_by_hour.get(hr, 0.0), float(rec.get("weather_risk_factor", 0.0))
        )

    crash_by_cell_hour: dict[tuple[str, int], float] = {}
    has_crashes = bool(crash_records)
    if crash_records:
        for cr in crash_records:
            key = (str(cr["h3_res9"]), int(cr["time_bucket"]) % 24)
            crash_by_cell_hour[key] = crash_by_cell_hour.get(key, 0.0) + float(
                cr.get("severity_weight", 1.0)
            )
    max_crash_log = math.log1p(max(crash_by_cell_hour.values(), default=1.0))

    expanded_frames: list[pd.DataFrame] = []
    for hour in range(24):
        frame = structural_df.copy()
        angle = 2.0 * math.pi * (hour / 24.0)
        is_night = 1.0 if (hour >= 20 or hour <= 5) else 0.0
        weather_risk = weather_by_hour.get(hour, 0.05)

        frame["time_bucket"] = hour
        frame["hour_sin"] = round(math.sin(angle), 4)
        frame["hour_cos"] = round(math.cos(angle), 4)
        frame["is_night"] = is_night
        frame["weather_risk_factor"] = round(weather_risk, 4)

        crash_densities = [
            round(
                math.log1p(crash_by_cell_hour.get((str(cell), hour), 0.0)) / max_crash_log,
                4,
            )
            if max_crash_log > 0.0
            else 0.0
            for cell in frame["h3_index"]
        ]
        frame["crash_severity_density"] = crash_densities

        # Purely external, leak-free targets (OSM road morphology X is NOT inside y)
        external_qa = (
            0.55 * frame["osmose_issue_density"]
            + 0.25 * frame["nbr_avg_osmose_density"]
            + 0.20 * frame["osm_note_hazard_score"]
        ).clip(0.0, 1.0)

        if has_crashes:
            frame["label_source"] = "open_crashes"
            risk_label = (
                0.75 * frame["crash_severity_density"]
                + 0.15 * frame["osmose_issue_density"]
                + 0.10 * frame["osm_note_hazard_score"]
            ).clip(0.0, 1.0)
        else:
            frame["label_source"] = "external_qa_crowd"
            night_weather_amp = 1.0 + 0.25 * is_night + 0.25 * weather_risk
            risk_label = (external_qa * night_weather_amp).clip(0.0, 1.0)

        frame["structural_score"] = external_qa.round(4)
        frame["dynamic_score"] = (
            frame["crash_severity_density"] if has_crashes else external_qa
        ).round(4)
        frame["risk_label"] = risk_label.round(4)
        frame["high_risk_label"] = (risk_label >= 0.45).astype(int)
        expanded_frames.append(frame)

    return pd.concat(expanded_frames, ignore_index=True)


def build_wrong_way_sequences(
    ways: list[dict[str, Any]],
    gps_points: list[dict[str, Any]],
    osmose_issues: list[dict[str, Any]] | None = None,
    seq_len: int = 16,
) -> pd.DataFrame:
    """Build fixed-length sequence windows per oneway road for Model B (WrongWaySeqNet)."""
    columns = [
        "osm_way_id",
        "h3_index",
        "osm_oneway_tag",
        "sample_count",
        "conflict_ratio",
        "has_osmose_oneway_issue",
        "is_dead_end_oneway",
        "sequence_features",
        "label_wrong_way",
    ]
    if not ways or not gps_points:
        return pd.DataFrame(columns=columns)

    oneway_issues_h3 = {
        str(i.get("h3_res10", ""))
        for i in (osmose_issues or [])
        if i.get("is_oneway_issue")
    }

    gps_by_h3_10: dict[str, list[dict[str, Any]]] = {}
    for pt in gps_points:
        if float(pt.get("speed_kmh", 0.0)) < 3.0:
            continue
        cell = str(pt.get("h3_index_res10", ""))
        if cell:
            gps_by_h3_10.setdefault(cell, []).append(pt)

    records: list[dict[str, Any]] = []
    for way in ways:
        oneway = str(way.get("oneway", "no")).lower()
        if oneway not in {"yes", "1", "true", "-1"}:
            continue

        h3_10 = str(way.get("h3_res10", ""))
        candidates = gps_by_h3_10.get(h3_10, [])
        if len(candidates) < 3:
            continue

        clat, clon = float(way["centroid_lat"]), float(way["centroid_lon"])
        matched = [
            pt
            for pt in candidates
            if haversine_meters(clat, clon, float(pt["lat"]), float(pt["lon"])) <= 80.0
        ]
        if len(matched) < 3:
            continue

        expected_bearing = (
            (float(way["bearing_deg"]) + 180.0) % 360.0
            if oneway == "-1"
            else float(way["bearing_deg"]) % 360.0
        )

        seq_rows: list[list[float]] = []
        conflict_count = 0
        for pt in matched[:seq_len]:
            heading = float(pt["heading"])
            speed_norm = min(1.0, float(pt["speed_kmh"]) / 100.0)
            diff = angular_diff_deg(heading, expected_bearing)
            if diff >= 135.0:
                conflict_count += 1
            diff_rad = math.radians(diff)
            seq_rows.append(
                [
                    round(math.cos(diff_rad), 4),
                    round(math.sin(diff_rad), 4),
                    round(diff / 180.0, 4),
                    round(speed_norm, 4),
                    1.0 if way.get("is_dead_end", 0.0) >= 0.5 else 0.0,
                    1.0 if h3_10 in oneway_issues_h3 else 0.0,
                ]
            )

        while len(seq_rows) < seq_len:
            seq_rows.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        conflict_ratio = conflict_count / len(matched[:seq_len])
        has_osmose_flag = h3_10 in oneway_issues_h3
        is_dead_end_oneway = bool(way.get("is_dead_end", 0.0) >= 0.5)
        label = int(
            (conflict_ratio >= 0.65 and len(matched) >= 5)
            or (conflict_ratio >= 0.45 and has_osmose_flag)
        )

        records.append(
            {
                "osm_way_id": int(way["osm_way_id"]),
                "h3_index": str(way["h3_res9"]),
                "osm_oneway_tag": oneway,
                "sample_count": len(matched),
                "conflict_ratio": round(conflict_ratio, 4),
                "has_osmose_oneway_issue": has_osmose_flag,
                "is_dead_end_oneway": is_dead_end_oneway,
                "sequence_features": np.array(seq_rows, dtype=np.float32).flatten().tolist(),
                "label_wrong_way": label,
            }
        )

    return pd.DataFrame(records, columns=columns)
