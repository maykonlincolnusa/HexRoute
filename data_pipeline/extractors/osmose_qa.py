from typing import Any

import h3
import httpx

from data_pipeline.extractors.base import BBox, fetch_with_retry

# Osmose item families relevant to routing, connectivity, oneway, and highway defects
ROUTING_OSMOSE_ITEMS = {
    1070, 1080, 1090, 1100, 1110, 1120, 1140, 1170, 1180, 1210, 1230,
    2030, 2060, 2080, 2090, 2110, 2130, 3010, 3032, 3130, 3160, 3230, 4010, 4090, 7040, 7130,
}
ONEWAY_OSMOSE_ITEMS = {1070, 1170, 2030, 2090, 3032, 4090}
SEVERITY_WEIGHTS = {1: 1.0, 2: 0.65, 3: 0.35}


class OsmoseExtractor:
    """Extracts OpenStreetMap QA routing and geometry issues from Osmose API v0.3."""

    def __init__(
        self,
        base_url: str = "https://osmose.openstreetmap.fr/api/0.3/issues",
        timeout: float = 20.0,
    ) -> None:
        self._base_url = base_url
        self._timeout = timeout

    async def extract(self, bbox: BBox, limit: int = 500) -> list[dict[str, Any]]:
        params = {
            "bbox": bbox.as_osm_bbox(),
            "status": "open",
            "level": "1,2,3",
            "limit": min(limit, 500),
        }
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await fetch_with_retry(client, "GET", self._base_url, params=params)
            payload = resp.json()
        return self.parse_issues(payload)

    @staticmethod
    def parse_issues(payload: dict[str, Any]) -> list[dict[str, Any]]:
        raw_issues = payload.get("issues", [])
        parsed: list[dict[str, Any]] = []

        for issue in raw_issues:
            if isinstance(issue, dict):
                lat = float(issue["lat"])
                lon = float(issue["lon"])
                item = int(issue.get("item", 0))
                issue_class = int(issue.get("class", 0))
                level = int(issue.get("level", 3))
                title = str(issue.get("title") or issue.get("subtitle") or "")
                issue_id = str(issue.get("id", f"{item}_{issue_class}_{lat}_{lon}"))
            elif isinstance(issue, list) and len(issue) >= 5:
                lat = float(issue[0])
                lon = float(issue[1])
                item = int(issue[2])
                issue_class = int(issue[3])
                level = int(issue[4]) if len(issue) > 4 else 3
                title = ""
                issue_id = f"{item}_{issue_class}_{lat}_{lon}"
            else:
                continue

            lowered_title = title.lower()
            is_oneway = item in ONEWAY_OSMOSE_ITEMS or "oneway" in lowered_title
            is_routing = item in ROUTING_OSMOSE_ITEMS or is_oneway or "highway" in lowered_title

            parsed.append(
                {
                    "issue_id": issue_id,
                    "lat": lat,
                    "lon": lon,
                    "item": item,
                    "issue_class": issue_class,
                    "level": level,
                    "severity_weight": SEVERITY_WEIGHTS.get(level, 0.35),
                    "is_routing_issue": is_routing,
                    "is_oneway_issue": is_oneway,
                    "title": title,
                    "h3_res9": h3.latlng_to_cell(lat, lon, 9),
                    "h3_res10": h3.latlng_to_cell(lat, lon, 10),
                }
            )
        return parsed
