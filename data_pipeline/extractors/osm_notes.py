import re
from typing import Any

import h3
import httpx

from data_pipeline.extractors.base import BBox, fetch_with_retry

_ONEWAY_RE = re.compile(
    r"\b(one[\s-]?way|contram[aã]o|m[aã]o\s*[uú]nica|sentido\s*[uú]nico|wrong[\s-]?way)\b",
    re.IGNORECASE,
)
_BLOCKED_RE = re.compile(
    r"\b(closed|blocked|dead[\s-]?end|interditad[ao]|fechad[ao]|sem\s*sa[ií]da|barricade)\b",
    re.IGNORECASE,
)
_HAZARD_RE = re.compile(
    r"\b(danger|unsafe|flood|construction|obra|alagamento|perigo|assalto|buraco|pothole)\b",
    re.IGNORECASE,
)


class OsmNotesExtractor:
    """Extracts multilingual crowdsourced map/safety notes from OSM Notes API v0.6."""

    def __init__(
        self,
        base_url: str = "https://api.openstreetmap.org/api/0.6/notes.json",
        timeout: float = 20.0,
    ) -> None:
        self._base_url = base_url
        self._timeout = timeout

    async def extract(self, bbox: BBox, limit: int = 200, closed: int = 0) -> list[dict[str, Any]]:
        params = {
            "bbox": bbox.as_osm_bbox(),
            "limit": min(limit, 500),
            "closed": closed,
        }
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await fetch_with_retry(client, "GET", self._base_url, params=params)
            payload = resp.json()
        return self.parse_notes(payload)

    @staticmethod
    def parse_notes(payload: dict[str, Any]) -> list[dict[str, Any]]:
        features = payload.get("features", [])
        notes: list[dict[str, Any]] = []

        for feat in features:
            geom = feat.get("geometry", {})
            coords = geom.get("coordinates", [])
            if len(coords) < 2:
                continue
            lon, lat = float(coords[0]), float(coords[1])
            props = feat.get("properties", {})
            comments = props.get("comments", [])
            full_text = " ".join(str(c.get("text", "")) for c in comments).strip()

            oneway_hint = bool(_ONEWAY_RE.search(full_text))
            blocked_hint = bool(_BLOCKED_RE.search(full_text))
            hazard_hint = bool(_HAZARD_RE.search(full_text))

            if oneway_hint:
                category = "oneway_error"
                hazard_score = 0.85
            elif blocked_hint:
                category = "road_blocked"
                hazard_score = 0.8
            elif hazard_hint:
                category = "hazard_or_construction"
                hazard_score = 0.65
            else:
                category = "general_note"
                hazard_score = 0.2

            notes.append(
                {
                    "note_id": int(props.get("id", 0)),
                    "lat": lat,
                    "lon": lon,
                    "status": str(props.get("status", "open")),
                    "date_created": str(props.get("date_created", "")),
                    "category": category,
                    "oneway_hint": oneway_hint,
                    "blocked_hint": blocked_hint,
                    "hazard_score": hazard_score,
                    "text": full_text[:500],
                    "h3_res9": h3.latlng_to_cell(lat, lon, 9),
                    "h3_res10": h3.latlng_to_cell(lat, lon, 10),
                }
            )
        return notes
