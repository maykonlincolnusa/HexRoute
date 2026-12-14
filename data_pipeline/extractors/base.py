import asyncio
import math
from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_USER_AGENT = "HexRoute-ETL/0.2 (+https://github.com/hexroute)"


class ExtractorError(Exception):
    """Raised when an upstream open API fails after retries."""


@dataclass(frozen=True, slots=True)
class BBox:
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float

    def as_osm_bbox(self) -> str:
        """min_lon,min_lat,max_lon,max_lat (used by OSM 0.6 & Osmose)."""
        return f"{self.min_lon},{self.min_lat},{self.max_lon},{self.max_lat}"

    def as_overpass_bbox(self) -> str:
        """south,west,north,east (min_lat,min_lon,max_lat,max_lon)."""
        return f"{self.min_lat},{self.min_lon},{self.max_lat},{self.max_lon}"

    @property
    def center(self) -> tuple[float, float]:
        return (
            (self.min_lat + self.max_lat) / 2.0,
            (self.min_lon + self.max_lon) / 2.0,
        )


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def forward_azimuth_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    x = math.sin(dlam) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    bearing = math.degrees(math.atan2(x, y))
    return (bearing + 360.0) % 360.0


async def fetch_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
) -> httpx.Response:
    merged_headers = {"User-Agent": DEFAULT_USER_AGENT}
    if headers:
        merged_headers.update(headers)

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = await client.request(
                method=method,
                url=url,
                params=params,
                data=data,
                headers=merged_headers,
            )
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < max_retries - 1:
                await asyncio.sleep(backoff_seconds * (2**attempt))
                continue
            resp.raise_for_status()
            return resp
        except httpx.HTTPError as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                await asyncio.sleep(backoff_seconds * (2**attempt))
            else:
                break

    raise ExtractorError(f"{method} {url} failed after {max_retries} attempts: {last_exc}")
