import math
from dataclasses import dataclass

# Ordered 20 leak-free, location-agnostic features shared across ETL, LightGBM, PyTorch, and serving
# (External QA / crash / crowd signals are strictly reserved for target labels y, never inputs X)
RISK_FEATURE_COLUMNS: tuple[str, ...] = (
    "road_class_rank",
    "lane_count",
    "estimated_width_m",
    "has_lighting_ratio",
    "dead_end_density",
    "intersection_degree",
    "speed_limit_kmh",
    "sidewalk_ratio",
    "building_density",
    "unpaved_ratio",
    "oneway_ratio",
    "terrain_slope_proxy",
    "nbr_avg_lighting_ratio",
    "nbr_avg_dead_end_density",
    "nbr_avg_road_class_rank",
    "nbr_avg_unpaved_ratio",
    "hour_sin",
    "hour_cos",
    "is_night",
    "weather_risk_factor",
)


@dataclass(frozen=True, slots=True)
class StructuralFeatures:
    """Location-agnostic OSM road morphology features per H3 cell."""

    h3_index: str
    road_class_rank: float
    lane_count: float
    estimated_width_m: float
    has_lighting_ratio: float
    dead_end_density: float
    intersection_degree: float
    speed_limit_kmh: float
    sidewalk_ratio: float
    building_density: float

    def to_feature_vector(self) -> list[float]:
        return [
            self.road_class_rank,
            self.lane_count,
            self.estimated_width_m,
            self.has_lighting_ratio,
            self.dead_end_density,
            self.intersection_degree,
            self.speed_limit_kmh,
            self.sidewalk_ratio,
            self.building_density,
        ]

    def to_full_vector(
        self,
        time_bucket: int = 12,
        weather_risk_factor: float = 0.05,
        unpaved_ratio: float = 0.0,
        oneway_ratio: float = 0.0,
        terrain_slope_proxy: float = 0.0,
    ) -> list[float]:
        angle = 2.0 * math.pi * ((time_bucket % 24) / 24.0)
        is_night = 1.0 if (time_bucket >= 20 or time_bucket <= 5) else 0.0
        return [
            *self.to_feature_vector(),
            unpaved_ratio,
            oneway_ratio,
            terrain_slope_proxy,
            self.has_lighting_ratio,
            self.dead_end_density,
            self.road_class_rank,
            unpaved_ratio,
            math.sin(angle),
            math.cos(angle),
            is_night,
            weather_risk_factor,
        ]
