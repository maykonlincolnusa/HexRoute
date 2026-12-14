import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from ml_wrong_way.tf_sequence_model import load_keras_model
from ml_wrong_way.topology_auditor import TopologyFinding


@dataclass(frozen=True, slots=True)
class WrongWayAssessment:
    osm_way_id: int
    h3_index: str
    osm_oneway_tag: str
    observed_dominant_bearing: float
    conflict_ratio: float
    sample_count: int
    confidence: float
    status: str


def angular_diff_deg(b1: float, b2: float) -> float:
    """Minimum angular difference in degrees [0, 180]."""
    diff = abs((b1 % 360.0) - (b2 % 360.0))
    return min(diff, 360.0 - diff)


def evaluate_way_direction(
    osm_way_id: int,
    h3_index: str,
    osm_oneway_tag: str,
    edge_bearing_deg: float,
    observed_headings: list[float],
    min_samples: int = 10,
    conflict_threshold: float = 0.7,
) -> WrongWayAssessment:
    """Compare observed GPS headings against the expected OSM oneway direction."""
    normalized_tag = osm_oneway_tag.strip().lower()
    if normalized_tag in {"no", "false", "0", ""}:
        return WrongWayAssessment(
            osm_way_id=osm_way_id,
            h3_index=h3_index,
            osm_oneway_tag=osm_oneway_tag,
            observed_dominant_bearing=edge_bearing_deg % 360.0,
            conflict_ratio=0.0,
            sample_count=len(observed_headings),
            confidence=0.0,
            status="dismissed",
        )

    expected_bearing = (
        (edge_bearing_deg + 180.0) % 360.0
        if normalized_tag == "-1"
        else edge_bearing_deg % 360.0
    )

    sample_count = len(observed_headings)
    if sample_count == 0:
        return WrongWayAssessment(
            osm_way_id=osm_way_id,
            h3_index=h3_index,
            osm_oneway_tag=osm_oneway_tag,
            observed_dominant_bearing=expected_bearing,
            conflict_ratio=0.0,
            sample_count=0,
            confidence=0.0,
            status="dismissed",
        )

    opposite_samples = [
        h for h in observed_headings if angular_diff_deg(h, expected_bearing) >= 135.0
    ]
    conflict_ratio = len(opposite_samples) / sample_count
    dominant_bearing = (
        sum(opposite_samples) / len(opposite_samples)
        if opposite_samples
        else expected_bearing
    ) % 360.0

    sample_factor = min(1.0, sample_count / max(1, min_samples))
    confidence = round(conflict_ratio * sample_factor, 4)

    if sample_count >= min_samples and conflict_ratio >= conflict_threshold:
        status = "confirmed"
    elif conflict_ratio >= 0.4 and sample_count >= max(3, min_samples // 3):
        status = "suspected"
    else:
        status = "dismissed"

    return WrongWayAssessment(
        osm_way_id=osm_way_id,
        h3_index=h3_index,
        osm_oneway_tag=osm_oneway_tag,
        observed_dominant_bearing=round(dominant_bearing, 2),
        conflict_ratio=round(conflict_ratio, 4),
        sample_count=sample_count,
        confidence=confidence,
        status=status,
    )


class WrongWayDetectionPipeline:
    """Fuses statistical bearing divergence, topology auditing, and WrongWaySeqNet."""

    def __init__(self, model_path: Path | str | None = None, seq_len: int = 16) -> None:
        self._model_path = Path(model_path) if model_path is not None else None
        self._seq_len = seq_len
        self._keras_model: Any = None

    def load(self) -> None:
        if self._model_path is not None and self._model_path.exists():
            self._keras_model = load_keras_model(self._model_path)

    def assess_way(
        self,
        *,
        osm_way_id: int,
        h3_index: str,
        osm_oneway_tag: str,
        edge_bearing_deg: float,
        observed_headings: list[float],
        observed_speeds_kmh: list[float] | None = None,
        topology_findings: list[TopologyFinding] | None = None,
        has_osmose_oneway_issue: bool = False,
        min_samples: int = 10,
    ) -> WrongWayAssessment:
        stat = evaluate_way_direction(
            osm_way_id=osm_way_id,
            h3_index=h3_index,
            osm_oneway_tag=osm_oneway_tag,
            edge_bearing_deg=edge_bearing_deg,
            observed_headings=observed_headings,
            min_samples=min_samples,
        )
        normalized_tag = osm_oneway_tag.strip().lower()
        if normalized_tag in {"no", "false", "0", ""}:
            return stat

        topo_boost = max((f.severity for f in (topology_findings or [])), default=0.0) * 0.25
        nn_prob = stat.confidence

        if self._keras_model is not None and observed_headings:
            expected_bearing = (
                (edge_bearing_deg + 180.0) % 360.0
                if normalized_tag == "-1"
                else edge_bearing_deg % 360.0
            )
            speeds = observed_speeds_kmh or [40.0] * len(observed_headings)
            is_dead_end = 1.0 if any(
                f.issue_type == "oneway_dead_end_trap" for f in (topology_findings or [])
            ) else 0.0
            seq = np.zeros((1, self._seq_len, 6), dtype=np.float32)
            for idx, (hdg, spd) in enumerate(
                zip(observed_headings[: self._seq_len], speeds[: self._seq_len], strict=True)
            ):
                diff = angular_diff_deg(hdg, expected_bearing)
                diff_rad = math.radians(diff)
                seq[0, idx] = [
                    math.cos(diff_rad),
                    math.sin(diff_rad),
                    diff / 180.0,
                    min(1.0, spd / 100.0),
                    is_dead_end,
                    1.0 if has_osmose_oneway_issue else 0.0,
                ]
            nn_prob = float(self._keras_model.predict(seq, verbose=0).reshape(-1)[0])

        fused_conf = round(min(1.0, 0.45 * stat.confidence + 0.40 * nn_prob + topo_boost), 4)
        if fused_conf >= 0.72 and (stat.sample_count >= min_samples or topo_boost > 0.15):
            status = "confirmed"
        elif fused_conf >= 0.42:
            status = "suspected"
        else:
            status = "dismissed"

        return WrongWayAssessment(
            osm_way_id=stat.osm_way_id,
            h3_index=stat.h3_index,
            osm_oneway_tag=stat.osm_oneway_tag,
            observed_dominant_bearing=stat.observed_dominant_bearing,
            conflict_ratio=stat.conflict_ratio,
            sample_count=stat.sample_count,
            confidence=fused_conf,
            status=status,
        )
