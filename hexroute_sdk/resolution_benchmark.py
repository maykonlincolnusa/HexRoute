import argparse
import heapq
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import h3
import numpy as np
import pandas as pd

from hexroute_sdk.component import HexRouteSafetyComponent
from hexroute_sdk.models import PlatformPreset, get_preset_config
from ml_wrong_way.topology_auditor import NON_CAR_HIGHWAYS, RESTRICTED_ACCESS_VALUES
from routing.spatial import h3_to_polygon_ring


def _node_key(lat: float, lon: float) -> tuple[float, float]:
    # ~11m spatial tolerance snaps adjacent OSM way endpoints into real street intersections
    return (round(lat, 4), round(lon, 4))


def _build_city_graph(
    ways_df: pd.DataFrame,
    wrong_way_ids: set[int],
    h3_risk_map: dict[str, float],
) -> tuple[dict[tuple[float, float], list[dict[str, Any]]], list[tuple[float, float]]]:
    """Build drivable street adjacency graph from Bronze OSM ways with empirical traps."""
    adj: dict[tuple[float, float], list[dict[str, Any]]] = defaultdict(list)

    for w in ways_df.to_dict(orient="records"):
        highway = str(w.get("highway", "")).lower()
        access = str(w.get("access", "yes")).lower()
        motor_vehicle = str(w.get("motor_vehicle", "yes")).lower()
        if highway in NON_CAR_HIGHWAYS:
            continue

        u = _node_key(float(w["start_lat"]), float(w["start_lon"]))
        v = _node_key(float(w["end_lat"]), float(w["end_lon"]))
        if u == v:
            continue

        way_id = int(w["osm_way_id"])
        length_m = max(10.0, float(w.get("length_m", 50.0)))
        speed_kmh = max(10.0, min(110.0, float(w.get("maxspeed_kmh", 40.0))))
        travel_time_s = length_m / (speed_kmh / 3.6)

        h3_9 = str(w["h3_res9"])
        risk = float(h3_risk_map.get(h3_9, 0.15))
        oneway = str(w.get("oneway", "no")).lower()

        is_invalid_access = (
            access in RESTRICTED_ACCESS_VALUES
            or motor_vehicle in RESTRICTED_ACCESS_VALUES
        )
        is_trap = (way_id in wrong_way_ids) or is_invalid_access

        edge_common = {
            "way_id": way_id,
            "h3_res9": h3_9,
            "length_m": length_m,
            "travel_time_s": travel_time_s,
            "risk": risk,
            "is_trap": is_trap,
        }

        if oneway in {"yes", "1", "true"}:
            adj[u].append({**edge_common, "to": v})
        elif oneway == "-1":
            adj[v].append({**edge_common, "to": u})
        else:
            adj[u].append({**edge_common, "to": v})
            adj[v].append({**edge_common, "to": u})

    undirected: dict[tuple[float, float], set[tuple[float, float]]] = defaultdict(set)
    for u, edges in adj.items():
        for e in edges:
            v = e["to"]
            undirected[u].add(v)
            undirected[v].add(u)

    visited: set[tuple[float, float]] = set()
    best_comp: list[tuple[float, float]] = []
    for start in undirected:
        if start in visited:
            continue
        comp: list[tuple[float, float]] = []
        q = deque([start])
        visited.add(start)
        while q:
            curr = q.popleft()
            comp.append(curr)
            for nxt in undirected[curr]:
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        if len(comp) > len(best_comp):
            best_comp = comp

    best_comp.sort()
    return adj, best_comp


def _dijkstra(
    adj: dict[tuple[float, float], list[dict[str, Any]]],
    start: tuple[float, float],
    goal: tuple[float, float],
    *,
    alpha: float,
    beta: float,
    high_risk_threshold: float,
    avoid_traps: bool,
    exclude_high_risk: bool = False,
) -> dict[str, Any] | None:
    pq: list[tuple[float, tuple[float, float]]] = [(0.0, start)]
    dist: dict[tuple[float, float], float] = {start: 0.0}
    prev: dict[tuple[float, float], tuple[tuple[float, float], dict[str, Any]]] = {}

    while pq:
        cost, u = heapq.heappop(pq)
        if cost > dist.get(u, float("inf")):
            continue
        if u == goal:
            break
        for edge in adj.get(u, []):
            v = edge["to"]
            if avoid_traps and edge["is_trap"] and u != start and v != goal:
                continue
            if (
                exclude_high_risk
                and edge["risk"] >= high_risk_threshold
                and u != start
                and v != goal
            ):
                continue

            t_s = edge["travel_time_s"]
            r = edge["risk"]
            trap_pen = 600.0 * beta if edge["is_trap"] else 0.0
            risk_pen = (60.0 * alpha * r if r >= high_risk_threshold else 0.0) + alpha * r * t_s
            step_cost = t_s + risk_pen + trap_pen

            nxt_cost = cost + step_cost
            if nxt_cost < dist.get(v, float("inf")):
                dist[v] = nxt_cost
                prev[v] = (u, edge)
                heapq.heappush(pq, (nxt_cost, v))

    if goal not in prev:
        return None

    nodes: list[tuple[float, float]] = [goal]
    edges_used: list[dict[str, Any]] = []
    curr = goal
    while curr != start:
        p_node, edge = prev[curr]
        edges_used.append(edge)
        nodes.append(p_node)
        curr = p_node
    nodes.reverse()
    edges_used.reverse()

    total_time = sum(e["travel_time_s"] for e in edges_used)
    total_len = sum(e["length_m"] for e in edges_used)
    risks = [e["risk"] for e in edges_used]
    return {
        "nodes": nodes,
        "edges": edges_used,
        "travel_time_s": total_time,
        "distance_m": total_len,
        "max_risk": max(risks) if risks else 0.0,
        "avg_risk": sum(risks) / len(risks) if risks else 0.0,
        "entered_high_risk": any(r >= high_risk_threshold for r in risks),
        "hit_trap": any(e["is_trap"] for e in edges_used),
    }


def run_resolution_benchmark(
    warehouse_dir: str | Path = "data/warehouse",
    models_dir: str | Path = "models",
    output_path: str | Path = "models/problem_resolution_report.json",
    *,
    time_bucket: int = 22,
    trips_per_city: int = 45,
) -> dict[str, Any]:
    """Quantify Before (Naive Fastest GPS) vs After (HexRoute) across all global cities."""
    wh_dir = Path(warehouse_dir)
    gold_multi = wh_dir / "gold" / "multi_region" / "gold_risk_training_features.parquet"
    component = HexRouteSafetyComponent.from_gold_parquet(gold_multi, models_dir=models_dir)
    cfg = get_preset_config(PlatformPreset.RIDE_HAILING)

    gold_df = pd.read_parquet(gold_multi)
    regions = sorted(gold_df["region"].unique().tolist())

    total_trips = 0
    baseline_high_risk_hits = 0
    hexroute_high_risk_hits = 0
    baseline_trap_hits = 0
    hexroute_trap_hits = 0
    baseline_peak_risks: list[float] = []
    hexroute_peak_risks: list[float] = []
    baseline_avg_risks: list[float] = []
    hexroute_avg_risks: list[float] = []
    baseline_times: list[float] = []
    hexroute_times: list[float] = []

    pin_unsafe_total = 0
    pin_snapped_count = 0
    pin_orig_risks: list[float] = []
    pin_safe_risks: list[float] = []
    pin_walks_m: list[float] = []

    per_city_stats: dict[str, dict[str, Any]] = {}
    featured_showcase: dict[str, Any] | None = None
    best_showcase_score = -1.0

    for region in regions:
        ways_path = wh_dir / "bronze" / region / "osm_ways.parquet"
        ww_path = wh_dir / "gold" / region / "gold_wrong_way_sequences.parquet"
        if not ways_path.exists():
            continue

        ways_df = pd.read_parquet(ways_path)
        ways_records = ways_df.to_dict(orient="records")

        wrong_way_ids: set[int] = set()
        if ww_path.exists():
            ww_df = pd.read_parquet(ww_path)
            if not ww_df.empty:
                wrong_way_ids = {
                    int(w_id)
                    for w_id in ww_df.loc[ww_df["label_wrong_way"] == 1, "osm_way_id"].tolist()
                }

        city_cells = gold_df.loc[
            (gold_df["region"] == region) & (gold_df["time_bucket"] == time_bucket),
            "h3_index",
        ].unique().tolist()
        h3_risk_map, _ = component._score_h3_cells(city_cells, time_bucket=time_bucket)

        # Flag the top-25% riskiest H3 cells in each city (min 0.55) as high-risk zones
        risk_values = sorted(h3_risk_map.values())
        city_hr_thresh = max(0.55, float(np.percentile(risk_values, 75))) if risk_values else 0.72

        # Evaluate Safe Pickup Pin Snapping across unsafe H3 cells in this city
        for cell in city_cells:
            r_val = h3_risk_map.get(cell, 0.0)
            if r_val >= city_hr_thresh:
                clat, clon = h3.cell_to_latlng(cell)
                pin_res = component.snap_safe_pin(
                    clat,
                    clon,
                    time_bucket=time_bucket,
                    max_walk_m=380.0,
                    preset=PlatformPreset.RIDE_HAILING,
                )
                pin_unsafe_total += 1
                if pin_res.snapped:
                    pin_snapped_count += 1
                    pin_orig_risks.append(pin_res.original_risk)
                    pin_safe_risks.append(pin_res.safe_risk)
                    pin_walks_m.append(pin_res.walk_distance_m)

        adj, comp_nodes = _build_city_graph(ways_df, wrong_way_ids, h3_risk_map)
        # Sample O-D nodes in low/moderate-risk H3 cells so endpoints aren't trapped
        safe_nodes = [
            n
            for n in comp_nodes
            if h3_risk_map.get(h3.latlng_to_cell(n[0], n[1], 9), 0.15) < city_hr_thresh
        ]
        if len(safe_nodes) < 10:
            safe_nodes = comp_nodes
        if len(safe_nodes) < 10:
            continue

        step = max(1, len(safe_nodes) // (trips_per_city * 2))
        city_trips = 0
        city_base_risk_hits = 0
        city_hex_risk_hits = 0
        city_base_traps = 0
        city_hex_traps = 0

        for idx in range(0, len(safe_nodes) // 2, step):
            if city_trips >= trips_per_city:
                break
            origin = safe_nodes[idx]
            dest = safe_nodes[-(idx + 1)]
            base_res = _dijkstra(
                adj,
                origin,
                dest,
                alpha=0.0,
                beta=0.0,
                high_risk_threshold=city_hr_thresh,
                avoid_traps=False,
            )
            if base_res is None or len(base_res["edges"]) < 3:
                continue

            # Mirror SafeRoutingService: 1) hard-exclude high-risk polygons & traps,
            # 2) fallback to soft risk costing while keeping wrong-way traps excluded
            safe_res = _dijkstra(
                adj,
                origin,
                dest,
                alpha=cfg.alpha,
                beta=cfg.beta,
                high_risk_threshold=city_hr_thresh,
                avoid_traps=True,
                exclude_high_risk=True,
            )
            if safe_res is None:
                safe_res = _dijkstra(
                    adj,
                    origin,
                    dest,
                    alpha=cfg.alpha,
                    beta=cfg.beta,
                    high_risk_threshold=city_hr_thresh,
                    avoid_traps=True,
                    exclude_high_risk=False,
                )
            if safe_res is None:
                safe_res = _dijkstra(
                    adj,
                    origin,
                    dest,
                    alpha=cfg.alpha,
                    beta=cfg.beta,
                    high_risk_threshold=city_hr_thresh,
                    avoid_traps=False,
                    exclude_high_risk=False,
                )
            if safe_res is None:
                continue

            city_trips += 1
            total_trips += 1

            baseline_high_risk_hits += int(base_res["entered_high_risk"])
            hexroute_high_risk_hits += int(safe_res["entered_high_risk"])
            baseline_trap_hits += int(base_res["hit_trap"])
            hexroute_trap_hits += int(safe_res["hit_trap"])

            city_base_risk_hits += int(base_res["entered_high_risk"])
            city_hex_risk_hits += int(safe_res["entered_high_risk"])
            city_base_traps += int(base_res["hit_trap"])
            city_hex_traps += int(safe_res["hit_trap"])

            baseline_peak_risks.append(base_res["max_risk"])
            hexroute_peak_risks.append(safe_res["max_risk"])
            baseline_avg_risks.append(base_res["avg_risk"])
            hexroute_avg_risks.append(safe_res["avg_risk"])
            baseline_times.append(base_res["travel_time_s"])
            hexroute_times.append(safe_res["travel_time_s"])

            improvement = (
                (base_res["max_risk"] - safe_res["max_risk"])
                + (0.45 if base_res["hit_trap"] and not safe_res["hit_trap"] else 0.0)
                + (
                    0.35
                    if base_res["entered_high_risk"] and not safe_res["entered_high_risk"]
                    else 0.0
                )
            )
            if improvement > best_showcase_score and len(base_res["nodes"]) >= 4:
                best_showcase_score = improvement
                bg_segments = [
                    [
                        [float(w["start_lon"]), float(w["start_lat"])],
                        [float(w["end_lon"]), float(w["end_lat"])],
                    ]
                    for w in ways_records[:900]
                ]
                trap_points = [
                    [float(w["centroid_lon"]), float(w["centroid_lat"])]
                    for w in ways_records
                    if int(w["osm_way_id"]) in wrong_way_ids
                    or str(w.get("access", "yes")).lower() in RESTRICTED_ACCESS_VALUES
                    or str(w.get("motor_vehicle", "yes")).lower() in RESTRICTED_ACCESS_VALUES
                ]
                hex_polys = [
                    {
                        "h3_index": c,
                        "risk": round(float(r), 3),
                        "is_high_risk": r >= city_hr_thresh,
                        "ring": h3_to_polygon_ring(c),
                    }
                    for c, r in h3_risk_map.items()
                ]
                featured_showcase = {
                    "region": region,
                    "city_hr_thresh": round(city_hr_thresh, 3),
                    "origin_lat_lon": [origin[0], origin[1]],
                    "dest_lat_lon": [dest[0], dest[1]],
                    "baseline_path_lon_lat": [[n[1], n[0]] for n in base_res["nodes"]],
                    "hexroute_path_lon_lat": [[n[1], n[0]] for n in safe_res["nodes"]],
                    "baseline_max_risk": round(base_res["max_risk"], 3),
                    "hexroute_max_risk": round(safe_res["max_risk"], 3),
                    "baseline_hit_trap": base_res["hit_trap"],
                    "hexroute_hit_trap": safe_res["hit_trap"],
                    "baseline_time_s": round(base_res["travel_time_s"], 1),
                    "hexroute_time_s": round(safe_res["travel_time_s"], 1),
                    "bg_segments": bg_segments,
                    "trap_points": trap_points,
                    "hexagons": hex_polys,
                }

        per_city_stats[region] = {
            "trips_evaluated": city_trips,
            "city_hr_threshold": round(city_hr_thresh, 3),
            "baseline_high_risk_pct": round(100.0 * city_base_risk_hits / max(1, city_trips), 1),
            "hexroute_high_risk_pct": round(100.0 * city_hex_risk_hits / max(1, city_trips), 1),
            "baseline_trap_pct": round(100.0 * city_base_traps / max(1, city_trips), 1),
            "hexroute_trap_pct": round(100.0 * city_hex_traps / max(1, city_trips), 1),
        }

    base_hr_pct = round(100.0 * baseline_high_risk_hits / max(1, total_trips), 1)
    hex_hr_pct = round(100.0 * hexroute_high_risk_hits / max(1, total_trips), 1)
    base_trap_pct = round(100.0 * baseline_trap_hits / max(1, total_trips), 1)
    hex_trap_pct = round(100.0 * hexroute_trap_hits / max(1, total_trips), 1)
    base_peak = round(100.0 * sum(baseline_peak_risks) / max(1, len(baseline_peak_risks)), 1)
    hex_peak = round(100.0 * sum(hexroute_peak_risks) / max(1, len(hexroute_peak_risks)), 1)
    base_avg = round(100.0 * sum(baseline_avg_risks) / max(1, len(baseline_avg_risks)), 1)
    hex_avg = round(100.0 * sum(hexroute_avg_risks) / max(1, len(hexroute_avg_risks)), 1)

    mean_base_time = sum(baseline_times) / max(1, len(baseline_times))
    mean_hex_time = sum(hexroute_times) / max(1, len(hexroute_times))
    detour_overhead_pct = round(
        100.0 * (mean_hex_time - mean_base_time) / max(1.0, mean_base_time), 1
    )

    pin_orig_pct = round(100.0 * sum(pin_orig_risks) / max(1, len(pin_orig_risks)), 1)
    pin_safe_pct = round(100.0 * sum(pin_safe_risks) / max(1, len(pin_safe_risks)), 1)

    report = {
        "time_bucket": time_bucket,
        "total_trips_evaluated": total_trips,
        "before_vs_after": {
            "baseline_high_risk_trips_pct": base_hr_pct,
            "hexroute_high_risk_trips_pct": hex_hr_pct,
            "high_risk_relative_reduction_pct": round(
                100.0 * (base_hr_pct - hex_hr_pct) / max(0.1, base_hr_pct), 1
            ),
            "baseline_trap_trips_pct": base_trap_pct,
            "hexroute_trap_trips_pct": hex_trap_pct,
            "trap_relative_reduction_pct": round(
                100.0 * (base_trap_pct - hex_trap_pct) / max(0.1, base_trap_pct), 1
            ),
            "baseline_mean_peak_risk_pct": base_peak,
            "hexroute_mean_peak_risk_pct": hex_peak,
            "baseline_mean_avg_risk_pct": base_avg,
            "hexroute_mean_avg_risk_pct": hex_avg,
            "detour_time_overhead_pct": detour_overhead_pct,
            "unsafe_pins_tested": pin_unsafe_total,
            "unsafe_pins_snapped": pin_snapped_count,
            "pin_orig_mean_risk_pct": pin_orig_pct,
            "pin_safe_mean_risk_pct": pin_safe_pct,
            "pin_mean_walk_m": round(sum(pin_walks_m) / max(1, len(pin_walks_m)), 1),
        },
        "per_city": per_city_stats,
        "featured_showcase": featured_showcase,
    }

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 8-city Before-vs-After resolution benchmark")
    parser.add_argument("--warehouse-dir", default="data/warehouse")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--output-path", default="models/problem_resolution_report.json")
    args = parser.parse_args()

    report = run_resolution_benchmark(
        warehouse_dir=args.warehouse_dir,
        models_dir=args.models_dir,
        output_path=args.output_path,
    )
    compact = {k: v for k, v in report.items() if k != "featured_showcase"}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
