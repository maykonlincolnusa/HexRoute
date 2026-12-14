import ssl
from typing import Any

import certifi
import h3
import httpx

from data_pipeline.extractors.base import BBox, fetch_with_retry

# Bounding box covering NYC 5 boroughs for location-agnostic conditional activation
_NYC_MIN_LAT, _NYC_MAX_LAT = 40.48, 40.92
_NYC_MIN_LON, _NYC_MAX_LON = -74.26, -73.70


class NYCCrashesExtractor:
    """Extracts real Motor Vehicle Collisions from NYC Open Data Socrata API (keyless)."""

    def __init__(
        self,
        base_url: str = "https://data.cityofnewyork.us/resource/h9gi-nx95.json",
        timeout: float = 20.0,
    ) -> None:
        self._base_url = base_url
        self._timeout = timeout

    @staticmethod
    def overlaps_nyc(bbox: BBox) -> bool:
        return not (
            bbox.max_lat < _NYC_MIN_LAT
            or bbox.min_lat > _NYC_MAX_LAT
            or bbox.max_lon < _NYC_MIN_LON
            or bbox.min_lon > _NYC_MAX_LON
        )

    async def extract(
        self,
        bbox: BBox,
        since_date: str = "2024-01-01T00:00:00",
        limit: int = 2000,
    ) -> list[dict[str, Any]]:
        if not self.overlaps_nyc(bbox):
            return []

        # Socrata within_box order: (column, north_lat, west_lon, south_lat, east_lon)
        where_clause = (
            f"within_box(location, {bbox.max_lat}, {bbox.min_lon}, "
            f"{bbox.min_lat}, {bbox.max_lon}) AND crash_date >= '{since_date}'"
        )
        params = {
            "$where": where_clause,
            "$limit": min(limit, 5000),
            "$order": "crash_date DESC",
        }
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        async with httpx.AsyncClient(timeout=self._timeout, verify=ssl_ctx) as client:
            resp = await fetch_with_retry(client, "GET", self._base_url, params=params)
            rows = resp.json()
        return self.parse_crashes(rows if isinstance(rows, list) else [])

    @staticmethod
    def parse_crashes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        crashes: list[dict[str, Any]] = []
        for row in rows:
            lat_raw = row.get("latitude")
            lon_raw = row.get("longitude")
            if lat_raw is None or lon_raw is None:
                continue
            try:
                lat = float(lat_raw)
                lon = float(lon_raw)
            except (TypeError, ValueError):
                continue
            if lat == 0.0 and lon == 0.0:
                continue

            crash_time = str(row.get("crash_time", "12:00"))
            try:
                hour = int(crash_time.split(":")[0]) % 24
            except (ValueError, IndexError):
                hour = 12

            injured = int(float(row.get("number_of_persons_injured") or 0))
            killed = int(float(row.get("number_of_persons_killed") or 0))
            severity_weight = 1.0 + 2.0 * injured + 5.0 * killed

            crashes.append(
                {
                    "collision_id": str(row.get("collision_id", "")),
                    "lat": lat,
                    "lon": lon,
                    "time_bucket": hour,
                    "persons_injured": injured,
                    "persons_killed": killed,
                    "severity_weight": severity_weight,
                    "h3_res9": h3.latlng_to_cell(lat, lon, 9),
                    "h3_res10": h3.latlng_to_cell(lat, lon, 10),
                }
            )
        return crashes
