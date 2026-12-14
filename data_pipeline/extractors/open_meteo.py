from datetime import datetime
from typing import Any

import httpx

from data_pipeline.extractors.base import fetch_with_retry


def _compute_weather_risk(
    precipitation_mm: float,
    visibility_m: float,
    wind_speed_kmh: float,
) -> float:
    precip_term = min(1.0, precipitation_mm / 15.0)
    vis_term = min(1.0, max(0.0, (5000.0 - visibility_m) / 5000.0))
    wind_term = min(1.0, max(0.0, (wind_speed_kmh - 25.0) / 55.0))
    return round(min(1.0, 0.5 * precip_term + 0.35 * vis_term + 0.15 * wind_term), 4)


class OpenMeteoExtractor:
    """Extracts hourly weather risk and DEM terrain elevation (no API key required)."""

    def __init__(
        self,
        forecast_url: str = "https://api.open-meteo.com/v1/forecast",
        elevation_url: str = "https://api.open-meteo.com/v1/elevation",
        timeout: float = 15.0,
    ) -> None:
        self._forecast_url = forecast_url
        self._elevation_url = elevation_url
        self._timeout = timeout

    async def extract_hourly_weather(
        self,
        lat: float,
        lon: float,
        forecast_days: int = 1,
    ) -> list[dict[str, Any]]:
        params = {
            "latitude": round(lat, 5),
            "longitude": round(lon, 5),
            "hourly": "precipitation,visibility,wind_speed_10m,weather_code,is_day",
            "forecast_days": forecast_days,
            "timezone": "UTC",
        }
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await fetch_with_retry(client, "GET", self._forecast_url, params=params)
            payload = resp.json()
        return self.parse_hourly_weather(payload)

    @staticmethod
    def parse_hourly_weather(payload: dict[str, Any]) -> list[dict[str, Any]]:
        hourly = payload.get("hourly", {})
        times = hourly.get("time", [])
        precip = hourly.get("precipitation", [])
        vis = hourly.get("visibility", [])
        wind = hourly.get("wind_speed_10m", [])
        codes = hourly.get("weather_code", [])
        is_day_list = hourly.get("is_day", [])

        records: list[dict[str, Any]] = []
        for idx, ts in enumerate(times):
            dt = datetime.fromisoformat(ts)
            p_val = float(precip[idx]) if idx < len(precip) and precip[idx] is not None else 0.0
            v_val = float(vis[idx]) if idx < len(vis) and vis[idx] is not None else 10000.0
            w_val = float(wind[idx]) if idx < len(wind) and wind[idx] is not None else 0.0
            c_val = int(codes[idx]) if idx < len(codes) and codes[idx] is not None else 0
            day_val = (
                int(is_day_list[idx])
                if idx < len(is_day_list) and is_day_list[idx] is not None
                else 1
            )

            records.append(
                {
                    "timestamp": ts,
                    "time_bucket": dt.hour,
                    "precipitation_mm": p_val,
                    "visibility_m": v_val,
                    "wind_speed_kmh": w_val,
                    "weather_code": c_val,
                    "is_day": day_val,
                    "weather_risk_factor": _compute_weather_risk(p_val, v_val, w_val),
                }
            )
        return records

    async def extract_elevations(
        self,
        coords: list[tuple[float, float]],
    ) -> list[float]:
        if not coords:
            return []

        elevations: list[float] = []
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            for i in range(0, len(coords), 100):
                chunk = coords[i : i + 100]
                params = {
                    "latitude": ",".join(f"{lat:.5f}" for lat, _ in chunk),
                    "longitude": ",".join(f"{lon:.5f}" for _, lon in chunk),
                }
                resp = await fetch_with_retry(
                    client, "GET", self._elevation_url, params=params
                )
                elevations.extend(self.parse_elevations(resp.json()))
        return elevations

    @staticmethod
    def parse_elevations(payload: dict[str, Any]) -> list[float]:
        return [float(e) if e is not None else 0.0 for e in payload.get("elevation", [])]
