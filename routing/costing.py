from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class RoutingProfile(StrEnum):
    SAFE = "safe"
    BALANCED = "balanced"
    FAST = "fast"


@dataclass(frozen=True, slots=True)
class ProfileWeights:
    alpha: float
    beta: float
    risk_exclude_threshold: float
    costing_options: dict[str, Any]


_PROFILE_CONFIG: dict[RoutingProfile, ProfileWeights] = {
    RoutingProfile.SAFE: ProfileWeights(
        alpha=3.0,
        beta=5.0,
        risk_exclude_threshold=0.65,
        costing_options={
            "auto": {
                "use_highways": 0.95,
                "use_tolls": 0.6,
                "use_living_streets": 0.05,
                "use_tracks": 0.0,
                "alley_factor": 6.0,
                "service_penalty": 45.0,
                "maneuver_penalty": 12.0,
                "country_crossing_penalty": 600.0,
                "exclude_unpaved": True,
            }
        },
    ),
    RoutingProfile.BALANCED: ProfileWeights(
        alpha=1.5,
        beta=3.5,
        risk_exclude_threshold=0.80,
        costing_options={
            "auto": {
                "use_highways": 1.0,
                "use_tolls": 0.75,
                "use_living_streets": 0.25,
                "use_tracks": 0.05,
                "alley_factor": 3.0,
                "service_penalty": 25.0,
                "maneuver_penalty": 8.0,
                "exclude_unpaved": True,
            }
        },
    ),
    RoutingProfile.FAST: ProfileWeights(
        alpha=0.4,
        beta=2.0,
        risk_exclude_threshold=0.92,
        costing_options={
            "auto": {
                "use_highways": 1.0,
                "use_tolls": 1.0,
                "use_living_streets": 0.5,
                "use_tracks": 0.1,
                "alley_factor": 1.5,
                "service_penalty": 15.0,
                "maneuver_penalty": 5.0,
                "exclude_unpaved": False,
            }
        },
    ),
}


def get_profile_weights(
    profile: RoutingProfile,
    max_risk_threshold: float | None = None,
) -> ProfileWeights:
    base = _PROFILE_CONFIG[profile]
    if max_risk_threshold is None:
        return base
    return ProfileWeights(
        alpha=base.alpha,
        beta=base.beta,
        risk_exclude_threshold=max_risk_threshold,
        costing_options=base.costing_options,
    )


def compute_composite_cost(
    travel_time_s: float,
    avg_risk: float,
    wrong_way_error: float,
    alpha: float,
    beta: float,
) -> float:
    """Compute C(e, t) = Tempo + alpha * Risco * Tempo + beta * ErroVia * 300."""
    return round(
        travel_time_s + alpha * avg_risk * travel_time_s + beta * wrong_way_error * 300.0,
        2,
    )
