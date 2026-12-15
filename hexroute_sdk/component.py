from pathlib import Path
from typing import Any, Literal

import h3
import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiPolygon, Polygon

from data_pipeline.extractors.base import haversine_meters
from hexroute_sdk.adapters import EngineAdapters
from hexroute_sdk.models import (
    CandidateRoute,
    PlatformPreset,
    RouteAuditResult,
    SafePinResult,
    SegmentAlert,
    get_preset_config,
)
from ml_risk.datasets import FeatureScaler
from ml_risk.features import RISK_FEATURE_COLUMNS
from ml_risk.scorer import RiskScorer
from ml_risk.tf_model import load_keras_model, predict_with_uncertainty
from routing.costing import compute_composite_cost
from routing.spatial import h3_to_polygon_ring


class HexRouteSafetyComponent:
    """Embeddable Safe-Routing & Map-Integrity SDK for ride-hailing and navigation apps."""

    def __init__(
        self,
        models_dir: str | Path | None = "models",
        *,
        h3_risk_lookup: dict[tuple[str, int], float] | None = None,
        h3_features_lookup: dict[tuple[str, int], np.ndarray] | None = None,
        wrong_way_h3_res10: set[str] | None = None,
        wrong_way_points: list[dict[str, float]] | None = None,
        hard_block_polygons: list[Polygon | MultiPolygon] | None = None,
    ) -> None:
        self._scorer = RiskScorer(model_path=models_dir)
        self._scaler: FeatureScaler | None = None
        self._keras_model: Any = None
        if models_dir is not None and Path(models_dir).exists():
            self._scorer.load()
            scaler_p = Path(models_dir) / "feature_scaler.json"
            keras_p = Path(models_dir) / "model_a_keras.keras"
            if scaler_p.exists():
                self._scaler = FeatureScaler.load(scaler_p)
            if keras_p.exists():
                self._keras_model = load_keras_model(keras_p)

        self._risk_lookup: dict[tuple[str, int], float] = dict(h3_risk_lookup or {})
        self._features_lookup: dict[tuple[str, int], np.ndarray] = dict(h3_features_lookup or {})
        self._wrong_way_res10: set[str] = set(wrong_way_h3_res10 or set())
        self._wrong_way_points: list[dict[str, float]] = list(wrong_way_points or [])
        self._hard_blocks: list[Polygon | MultiPolygon] = list(hard_block_polygons or [])

    @classmethod
    def from_gold_parquet(
        cls,
        gold_path: str | Path,
        models_dir: str | Path | None = "models",
        *,
        wrong_way_h3_res10: set[str] | None = None,
        hard_block_polygons: list[Polygon | MultiPolygon] | None = None,
    ) -> "HexRouteSafetyComponent":
        """Initialize the component directly from a Gold Feature Store Parquet file."""
        df = pd.read_parquet(gold_path)
        risk_lookup: dict[tuple[str, int], float] = {}
        features_lookup: dict[tuple[str, int], np.ndarray] = {}

        if not df.empty:
            feat_cols = [c for c in RISK_FEATURE_COLUMNS if c in df.columns]
            for row in df.to_dict(orient="records"):
                key = (str(row["h3_index"]), int(row["time_bucket"]))
                risk_lookup[key] = float(row.get("risk_label", 0.0))
                if len(feat_cols) == len(RISK_FEATURE_COLUMNS):
                    features_lookup[key] = np.asarray(
                        [float(row[c]) for c in feat_cols], dtype=np.float32
                    )

        return cls(
            models_dir=models_dir,
            h3_risk_lookup=risk_lookup,
            h3_features_lookup=features_lookup,
            wrong_way_h3_res10=wrong_way_h3_res10,
            hard_block_polygons=hard_block_polygons,
        )

    def register_constraints(
        self,
        *,
        h3_risk_scores: dict[tuple[str, int], float] | None = None,
        wrong_way_h3_res10: set[str] | None = None,
        wrong_way_points: list[dict[str, float]] | None = None,
        hard_block_polygons: list[Polygon | MultiPolygon] | None = None,
    ) -> None:
        if h3_risk_scores:
            self._risk_lookup.update(h3_risk_scores)
        if wrong_way_h3_res10:
            self._wrong_way_res10.update(wrong_way_h3_res10)
        if wrong_way_points:
            self._wrong_way_points.extend(wrong_way_points)
        if hard_block_polygons:
            self._hard_blocks.extend(hard_block_polygons)

    def _score_h3_cells(
        self,
        cells: list[str],
        time_bucket: int,
    ) -> tuple[dict[str, float], dict[str, float]]:
        risks: dict[str, float] = {}
        uncertainties: dict[str, float] = {}
        tb = time_bucket % 24

        feature_cells: list[str] = []
        feature_rows: list[np.ndarray] = []

        for cell in cells:
            key = (cell, tb)
            if key in self._features_lookup and self._scorer.is_loaded:
                feature_cells.append(cell)
                feature_rows.append(self._features_lookup[key])
            else:
                risks[cell] = float(self._risk_lookup.get(key, 0.15))
                uncertainties[cell] = 0.05

        if feature_rows:
            mat = np.stack(feature_rows, axis=0)
            preds = self._scorer.predict_feature_matrix(mat)
            stds = np.full((len(feature_cells),), 0.05, dtype=np.float32)
            if self._keras_model is not None and self._scaler is not None:
                _, stds = predict_with_uncertainty(
                    self._keras_model, self._scaler.transform(mat), mc_samples=8
                )
            for cell, p, u in zip(feature_cells, preds, stds, strict=True):
                risks[cell] = round(float(p), 4)
                uncertainties[cell] = round(float(u), 4)

        return risks, uncertainties

    def audit_candidates(
        self,
        candidates: list[CandidateRoute],
        *,
        time_bucket: int = 22,
        preset: PlatformPreset = PlatformPreset.RIDE_HAILING,
    ) -> list[RouteAuditResult]:
        """Audit candidate routes from any external GPS/ride-hailing router and re-rank safely."""
        cfg = get_preset_config(preset)
        raw_results: list[RouteAuditResult] = []

        for cand in candidates:
            # Candidate coordinates are [lon, lat]
            line = LineString(cand.coordinates)
            alerts: list[SegmentAlert] = []
            hard_violation = False
            wrong_way_hits = 0

            # 1. Hard-block polygon check
            for poly in self._hard_blocks:
                if line.intersects(poly):
                    hard_violation = True
                    c = poly.centroid
                    alerts.append(
                        SegmentAlert(
                            h3_index=h3.latlng_to_cell(c.y, c.x, 9),
                            lat=round(c.y, 6),
                            lon=round(c.x, 6),
                            alert_type="hard_block_violation",
                            severity=1.0,
                            detail="Route crosses an active hard-exclusion zone.",
                        )
                    )

            # 2. Map vertices to H3 res-9 (risk) & res-10 (wrong-way traps)
            cells_res9: list[str] = []
            seen_9: set[str] = set()
            seen_10: set[str] = set()
            for lon, lat in cand.coordinates:
                c9 = h3.latlng_to_cell(lat, lon, 9)
                if c9 not in seen_9:
                    seen_9.add(c9)
                    cells_res9.append(c9)
                c10 = h3.latlng_to_cell(lat, lon, 10)
                if c10 not in seen_10:
                    seen_10.add(c10)
                    if c10 in self._wrong_way_res10:
                        wrong_way_hits += 1
                        alerts.append(
                            SegmentAlert(
                                h3_index=c10,
                                lat=round(lat, 6),
                                lon=round(lon, 6),
                                alert_type="wrong_way_trap",
                                severity=0.95,
                                detail="Route traverses confirmed wrong-way / invalid OSM way.",
                            )
                        )

            risks, uncertainties = self._score_h3_cells(cells_res9, time_bucket=time_bucket)
            risk_vals = [risks[c] for c in cells_res9] or [0.0]
            unc_vals = [uncertainties[c] for c in cells_res9] or [0.0]

            avg_risk = round(sum(risk_vals) / len(risk_vals), 4)
            max_risk = round(max(risk_vals), 4)
            max_unc = round(max(unc_vals), 4)

            for cell in cells_res9:
                r = risks[cell]
                u = uncertainties[cell]
                clat, clon = h3.cell_to_latlng(cell)
                if r >= cfg.risk_veto_threshold:
                    alerts.append(
                        SegmentAlert(
                            h3_index=cell,
                            lat=round(clat, 6),
                            lon=round(clon, 6),
                            alert_type="high_risk_zone",
                            severity=r,
                            detail=(
                                f"H3 cell risk {r:.2f} exceeds preset threshold "
                                f"{cfg.risk_veto_threshold:.2f}."
                            ),
                        )
                    )
                elif u >= cfg.uncertainty_alert_threshold:
                    alerts.append(
                        SegmentAlert(
                            h3_index=cell,
                            lat=round(clat, 6),
                            lon=round(clon, 6),
                            alert_type="high_uncertainty",
                            severity=min(1.0, u * 3.0),
                            detail=f"High epistemic uncertainty ({u:.3f}) via MC Dropout.",
                        )
                    )

            wrong_way_error = 1.0 if wrong_way_hits > 0 else 0.0
            composite_cost = compute_composite_cost(
                travel_time_s=cand.duration_seconds,
                avg_risk=avg_risk,
                wrong_way_error=wrong_way_error,
                alpha=cfg.alpha,
                beta=cfg.beta,
            )

            approved = (
                not hard_violation
                and wrong_way_hits == 0
                and max_risk < cfg.risk_veto_threshold
            )
            penalty = (40.0 * wrong_way_error) + (50.0 if hard_violation else 0.0)
            safety_score = round(
                max(0.0, min(100.0, 100.0 * (1.0 - (0.65 * avg_risk + 0.35 * max_risk)) - penalty)),
                1,
            )

            raw_results.append(
                RouteAuditResult(
                    route_id=cand.route_id,
                    provider=cand.provider,
                    approved=approved,
                    recommended_rank=1,
                    safety_score_0_100=safety_score,
                    composite_cost=composite_cost,
                    avg_risk=avg_risk,
                    max_risk=max_risk,
                    epistemic_uncertainty=max_unc,
                    alerts=alerts,
                )
            )

        # Rank approved routes first by lowest C(e, t), then unapproved by lowest C(e, t)
        ordered = sorted(
            raw_results,
            key=lambda r: (0 if r.approved else 1, r.composite_cost),
        )
        return [
            res.model_copy(update={"recommended_rank": idx + 1})
            for idx, res in enumerate(ordered)
        ]

    def snap_safe_pin(
        self,
        lat: float,
        lon: float,
        *,
        time_bucket: int = 22,
        max_walk_m: float = 280.0,
        preset: PlatformPreset = PlatformPreset.RIDE_HAILING,
    ) -> SafePinResult:
        """Relocate an unsafe pickup/dropoff pin to the safest adjacent H3 cell."""
        cfg = get_preset_config(preset)
        orig_c9 = h3.latlng_to_cell(lat, lon, 9)
        orig_c10 = h3.latlng_to_cell(lat, lon, 10)
        neighbors = [c for c in h3.grid_disk(orig_c9, 1)]
        risks, _ = self._score_h3_cells(neighbors, time_bucket=time_bucket)

        orig_risk = risks.get(orig_c9, 0.15)
        in_wrong_way = orig_c10 in self._wrong_way_res10

        if orig_risk <= cfg.max_risk_for_pickup and not in_wrong_way:
            return SafePinResult(
                original_lat=lat,
                original_lon=lon,
                safe_lat=lat,
                safe_lon=lon,
                snapped=False,
                walk_distance_m=0.0,
                original_h3=orig_c9,
                safe_h3=orig_c9,
                original_risk=round(orig_risk, 4),
                safe_risk=round(orig_risk, 4),
                reason="Original pickup/dropoff location is already within safe threshold.",
            )

        best_cell = orig_c9
        best_risk = orig_risk
        best_lat, best_lon = lat, lon
        best_walk = 0.0

        for nbr in neighbors:
            if nbr == orig_c9:
                continue
            n_lat, n_lon = h3.cell_to_latlng(nbr)
            walk_m = haversine_meters(lat, lon, n_lat, n_lon)
            n_c10 = h3.latlng_to_cell(n_lat, n_lon, 10)
            if walk_m <= max_walk_m and n_c10 not in self._wrong_way_res10:
                n_risk = risks.get(nbr, 0.5)
                if n_risk < best_risk - 0.05 or (in_wrong_way and n_risk <= best_risk):
                    best_cell = nbr
                    best_risk = n_risk
                    best_lat, best_lon = round(n_lat, 6), round(n_lon, 6)
                    best_walk = round(walk_m, 1)

        snapped = best_cell != orig_c9
        reason = (
            f"Snapped {best_walk:.0f}m from high-risk/wrong-way H3 cell ({orig_risk:.2f}) "
            f"to safer neighbor ({best_risk:.2f})."
            if snapped
            else (
                "No safer neighbor found within max walking distance; "
                "kept original pin with warning."
            )
        )
        return SafePinResult(
            original_lat=lat,
            original_lon=lon,
            safe_lat=best_lat,
            safe_lon=best_lon,
            snapped=snapped,
            walk_distance_m=best_walk,
            original_h3=orig_c9,
            safe_h3=best_cell,
            original_risk=round(orig_risk, 4),
            safe_risk=round(best_risk, 4),
            reason=reason,
        )

    def export_guardrails(
        self,
        engine: Literal["valhalla", "graphhopper", "waze_cifs", "google_routes"],
        *,
        time_bucket: int = 22,
        preset: PlatformPreset = PlatformPreset.RIDE_HAILING,
    ) -> dict[str, Any]:
        cfg = get_preset_config(preset)
        high_risk_h3 = {
            cell: score
            for (cell, tb), score in self._risk_lookup.items()
            if tb == (time_bucket % 24) and score >= cfg.risk_veto_threshold
        }
        risk_polys = [Polygon(h3_to_polygon_ring(c)) for c in high_risk_h3]
        all_avoid = [*self._hard_blocks, *risk_polys]

        if engine == "valhalla":
            return EngineAdapters.to_valhalla(all_avoid, self._wrong_way_points, preset=preset)
        if engine == "graphhopper":
            return EngineAdapters.to_graphhopper_custom_model(
                all_avoid, high_risk_h3, preset=preset
            )
        if engine == "waze_cifs":
            return EngineAdapters.to_waze_cifs_feed(self._wrong_way_points, self._hard_blocks)
        return EngineAdapters.to_google_routes_modifiers(all_avoid, preset=preset)
