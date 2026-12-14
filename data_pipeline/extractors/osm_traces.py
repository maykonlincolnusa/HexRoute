import uuid
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from typing import Any

import h3
import httpx

from data_pipeline.extractors.base import (
    BBox,
    fetch_with_retry,
    forward_azimuth_deg,
    haversine_meters,
)


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_iso_timestamp(raw: str | None, fallback_epoch: int) -> datetime:
    if not raw:
        return datetime.fromtimestamp(fallback_epoch, tz=UTC)
    cleaned = raw.replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


class OsmTracesExtractor:
    """Extracts public anonymized GPS trackpoints from OSM API v0.6 GPX endpoint."""

    def __init__(
        self,
        base_url: str = "https://api.openstreetmap.org/api/0.6/trackpoints",
        timeout: float = 20.0,
    ) -> None:
        self._base_url = base_url
        self._timeout = timeout

    async def extract(self, bbox: BBox, max_pages: int = 2) -> list[dict[str, Any]]:
        points: list[dict[str, Any]] = []
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            for page in range(max_pages):
                params = {"bbox": bbox.as_osm_bbox(), "page": page}
                resp = await fetch_with_retry(client, "GET", self._base_url, params=params)
                page_points = self.parse_gpx(resp.text, page_seed=f"{bbox.as_osm_bbox()}:{page}")
                if not page_points:
                    break
                points.extend(page_points)
        return points

    @staticmethod
    def parse_gpx(gpx_xml: str, page_seed: str = "gpx") -> list[dict[str, Any]]:
        if not gpx_xml.strip():
            return []

        root = ET.fromstring(gpx_xml)
        records: list[dict[str, Any]] = []
        seg_idx = 0

        # Handle both structured <trk>/<trkseg>/<trkpt> and loose <trkpt> collections
        segments: list[list[ET.Element]] = []
        for elem in root.iter():
            if _local_tag(elem.tag) == "trkseg":
                pts = [c for c in elem if _local_tag(c.tag) == "trkpt"]
                if pts:
                    segments.append(pts)

        if not segments:
            loose = [el for el in root.iter() if _local_tag(el.tag) == "trkpt"]
            if loose:
                segments.append(loose)

        for pts in segments:
            seg_idx += 1
            trip_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"hexroute:{page_seed}:{seg_idx}"))
            prev_lat: float | None = None
            prev_lon: float | None = None
            prev_dt: datetime | None = None

            for idx, trkpt in enumerate(pts):
                lat_raw = trkpt.attrib.get("lat")
                lon_raw = trkpt.attrib.get("lon")
                if lat_raw is None or lon_raw is None:
                    continue
                lat = float(lat_raw)
                lon = float(lon_raw)

                time_text: str | None = None
                for child in trkpt:
                    if _local_tag(child.tag) == "time" and child.text:
                        time_text = child.text.strip()
                        break

                dt = _parse_iso_timestamp(time_text, fallback_epoch=1_700_000_000 + idx * 5)

                heading = 0.0
                speed_kmh = 0.0
                if prev_lat is not None and prev_lon is not None and prev_dt is not None:
                    dist_m = haversine_meters(prev_lat, prev_lon, lat, lon)
                    dt_s = max(1.0, (dt - prev_dt).total_seconds())
                    # Only treat consecutive nearby points (< 500 m) as contiguous vehicle motion
                    if 1.0 <= dist_m <= 500.0 and dt_s <= 120.0:
                        heading = forward_azimuth_deg(prev_lat, prev_lon, lat, lon)
                        speed_kmh = min(160.0, (dist_m / dt_s) * 3.6)

                records.append(
                    {
                        "trip_id": trip_id,
                        "recorded_at": dt.isoformat(),
                        "lat": lat,
                        "lon": lon,
                        "heading": round(heading, 2),
                        "speed_kmh": round(speed_kmh, 2),
                        "h3_index_res10": h3.latlng_to_cell(lat, lon, 10),
                    }
                )
                prev_lat, prev_lon, prev_dt = lat, lon, dt

        return records
