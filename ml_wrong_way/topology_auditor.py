from dataclasses import dataclass
from typing import Any

NON_CAR_HIGHWAYS = {"footway", "steps", "pedestrian", "cycleway", "bridleway", "corridor"}
RESTRICTED_ACCESS_VALUES = {"no", "private", "agricultural", "forestry"}


@dataclass(frozen=True, slots=True)
class TopologyFinding:
    osm_way_id: int
    h3_index: str
    issue_type: str
    severity: float
    detail: str


class TopologyAuditor:
    """Audits OSM road graph topology for invalid car access, oneway sinks, and Osmose QA."""

    @staticmethod
    def audit_ways(
        ways: list[dict[str, Any]],
        osmose_issues: list[dict[str, Any]] | None = None,
    ) -> list[TopologyFinding]:
        findings: list[TopologyFinding] = []
        osmose_by_h3: dict[str, list[dict[str, Any]]] = {}
        for issue in osmose_issues or []:
            cell = str(issue.get("h3_res9", ""))
            if cell:
                osmose_by_h3.setdefault(cell, []).append(issue)

        for way in ways:
            way_id = int(way["osm_way_id"])
            h3_idx = str(way.get("h3_res9", ""))
            highway = str(way.get("highway", "")).lower()
            oneway = str(way.get("oneway", "no")).lower()
            access = str(way.get("access", "yes")).lower()
            motor_vehicle = str(way.get("motor_vehicle", "yes")).lower()

            # 1. Oneway sink / trap ending at degree-1 dead-end node
            if oneway in {"yes", "1", "true", "-1"} and float(way.get("is_dead_end", 0.0)) >= 0.5:
                findings.append(
                    TopologyFinding(
                        osm_way_id=way_id,
                        h3_index=h3_idx,
                        issue_type="oneway_dead_end_trap",
                        severity=0.85,
                        detail=f"Oneway ({oneway}) highway={highway} terminates at degree-1 node.",
                    )
                )

            # 2. Non-drivable highway with conflicting motor/oneway attributes
            if highway in NON_CAR_HIGHWAYS and (
                oneway in {"yes", "1", "true", "-1"} or motor_vehicle == "yes"
            ):
                findings.append(
                    TopologyFinding(
                        osm_way_id=way_id,
                        h3_index=h3_idx,
                        issue_type="invalid_car_access_tag",
                        severity=0.90,
                        detail=f"Non-car highway={highway} carries car-like oneway/access tags.",
                    )
                )

            # 3. Restricted road flagged alongside high-speed or trunk class
            if (
                access in RESTRICTED_ACCESS_VALUES or motor_vehicle in RESTRICTED_ACCESS_VALUES
            ) and highway in {"primary", "secondary", "tertiary", "trunk"}:
                findings.append(
                    TopologyFinding(
                        osm_way_id=way_id,
                        h3_index=h3_idx,
                        issue_type="restricted_arterial_conflict",
                        severity=0.75,
                        detail=f"Arterial highway={highway} has restricted access={access}.",
                    )
                )

            # 4. Osmose QA oneway/routing issue overlap
            for issue in osmose_by_h3.get(h3_idx, []):
                if issue.get("is_oneway_issue"):
                    findings.append(
                        TopologyFinding(
                            osm_way_id=way_id,
                            h3_index=h3_idx,
                            issue_type="osmose_oneway_qa",
                            severity=float(issue.get("severity_weight", 0.7)),
                            detail=str(issue.get("title") or f"Osmose item={issue.get('item')}"),
                        )
                    )
                    break

        return findings
