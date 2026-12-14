from typing import Any

import httpx


class ValhallaError(Exception):
    """Raised when Valhalla returns an unexpected HTTP or payload error."""


class ValhallaNoPathError(ValhallaError):
    """Raised when Valhalla cannot find a valid path under active exclusions."""


class ValhallaClient:
    def __init__(self, base_url: str, timeout: float = 15.0) -> None:
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def health(self) -> bool:
        try:
            response = await self._client.get("/status", timeout=3.0)
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    async def route(
        self,
        origin: tuple[float, float],
        destination: tuple[float, float],
        costing_options: dict[str, Any],
        exclude_polygons: list[list[list[float]]] | None = None,
        exclude_locations: list[dict[str, float]] | None = None,
        alternates: int = 0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "locations": [
                {"lat": origin[0], "lon": origin[1]},
                {"lat": destination[0], "lon": destination[1]},
            ],
            "costing": "auto",
            "costing_options": costing_options,
            "units": "kilometers",
        }
        if exclude_polygons:
            payload["exclude_polygons"] = exclude_polygons
        if exclude_locations:
            payload["exclude_locations"] = exclude_locations
        if alternates > 0:
            payload["alternates"] = alternates

        try:
            response = await self._client.post("/route", json=payload)
        except httpx.HTTPError as exc:
            raise ValhallaError(f"Valhalla request failed: {exc}") from exc

        if response.status_code >= 400:
            detail = self._extract_error_detail(response)
            if self._is_no_path_error(response.status_code, detail):
                raise ValhallaNoPathError(detail)
            raise ValhallaError(f"Valhalla HTTP {response.status_code}: {detail}")

        return response.json()

    async def trace_attributes(
        self,
        shape: list[dict[str, Any]],
        costing: str = "auto",
    ) -> dict[str, Any]:
        payload = {
            "shape": shape,
            "costing": costing,
            "shape_match": "map_snap",
            "filters": {
                "attributes": [
                    "edge.way_id",
                    "edge.names",
                    "edge.speed",
                    "edge.road_class",
                    "edge.begin_heading",
                    "edge.end_heading",
                    "matched.point",
                    "matched.edge_index",
                ],
                "action": "include",
            },
        }
        try:
            response = await self._client.post("/trace_attributes", json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as exc:
            raise ValhallaError(f"Valhalla trace_attributes failed: {exc}") from exc

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        try:
            data = response.json()
            code = data.get("error_code", "")
            msg = data.get("error", response.text)
            return f"[{code}] {msg}".strip()
        except ValueError:
            return response.text

    @staticmethod
    def _is_no_path_error(status_code: int, detail: str) -> bool:
        if status_code != 400:
            return False
        lowered = detail.lower()
        return "[171]" in detail or "[442]" in detail or "no path" in lowered
