from dataclasses import dataclass
from typing import Any, Protocol

import h3

from data_pipeline.extractors.base import BBox
from data_pipeline.extractors.open_meteo import OpenMeteoExtractor
from data_pipeline.extractors.osm_notes import OsmNotesExtractor


@dataclass(frozen=True, slots=True)
class DynamicSignal:
    """Pluggable dynamic risk signal indexed to an H3 cell and hour bucket."""

    h3_index: str
    time_bucket: int
    source: str
    intensity: float  # normalized [0.0, 1.0]
    confidence: float  # normalized [0.0, 1.0]


class DynamicSignalProvider(Protocol):
    async def fetch_signals(
        self,
        h3_indices: list[str],
        time_bucket: int,
    ) -> list[DynamicSignal]: ...


class OpenMeteoSignalProvider:
    """Dynamic weather risk provider backed by Open-Meteo hourly forecasts."""

    def __init__(self, extractor: OpenMeteoExtractor | None = None) -> None:
        self._extractor = extractor or OpenMeteoExtractor()

    async def fetch_signals(
        self,
        h3_indices: list[str],
        time_bucket: int,
    ) -> list[DynamicSignal]:
        if not h3_indices:
            return []
        lat, lon = h3.cell_to_latlng(h3_indices[0])
        records = await self._extractor.extract_hourly_weather(lat, lon, forecast_days=1)
        matching = [r for r in records if int(r["time_bucket"]) == (time_bucket % 24)]
        risk = float(matching[0]["weather_risk_factor"]) if matching else 0.0
        return [
            DynamicSignal(
                h3_index=cell,
                time_bucket=time_bucket % 24,
                source="open_meteo",
                intensity=risk,
                confidence=0.75,
            )
            for cell in h3_indices
        ]


class OsmNotesSignalProvider:
    """Dynamic crowdsourced hazard signal provider backed by OSM Notes v0.6."""

    def __init__(self, extractor: OsmNotesExtractor | None = None) -> None:
        self._extractor = extractor or OsmNotesExtractor()

    async def fetch_signals(
        self,
        h3_indices: list[str],
        time_bucket: int,
    ) -> list[DynamicSignal]:
        if not h3_indices:
            return []
        coords = [h3.cell_to_latlng(c) for c in h3_indices]
        lats = [p[0] for p in coords]
        lons = [p[1] for p in coords]
        bbox = BBox(
            min_lon=min(lons) - 0.01,
            min_lat=min(lats) - 0.01,
            max_lon=max(lons) + 0.01,
            max_lat=max(lats) + 0.01,
        )
        notes: list[dict[str, Any]] = await self._extractor.extract(bbox, limit=100)
        wanted = set(h3_indices)
        signals: list[DynamicSignal] = []
        for note in notes:
            cell = str(note.get("h3_res9", ""))
            if cell in wanted:
                signals.append(
                    DynamicSignal(
                        h3_index=cell,
                        time_bucket=time_bucket % 24,
                        source="osm_notes",
                        intensity=float(note.get("hazard_score", 0.3)),
                        confidence=0.8,
                    )
                )
        return signals


class CompositeDynamicLayer:
    """Aggregates multiple dynamic signal providers into a bounded H3 score."""

    def __init__(self, providers: list[DynamicSignalProvider] | None = None) -> None:
        self._providers = providers or []

    async def score_cells(
        self,
        h3_indices: list[str],
        time_bucket: int,
    ) -> dict[str, float]:
        if not self._providers or not h3_indices:
            return {}

        weighted_sums: dict[str, float] = {}
        weight_totals: dict[str, float] = {}

        for provider in self._providers:
            signals = await provider.fetch_signals(h3_indices, time_bucket)
            for sig in signals:
                w = max(0.0, min(1.0, sig.confidence))
                val = max(0.0, min(1.0, sig.intensity))
                weighted_sums[sig.h3_index] = weighted_sums.get(sig.h3_index, 0.0) + val * w
                weight_totals[sig.h3_index] = weight_totals.get(sig.h3_index, 0.0) + w

        return {
            cell: round(min(1.0, weighted_sums[cell] / weight_totals[cell]), 4)
            for cell in weighted_sums
            if weight_totals[cell] > 0.0
        }
