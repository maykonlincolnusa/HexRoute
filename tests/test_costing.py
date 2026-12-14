from routing.costing import RoutingProfile, compute_composite_cost, get_profile_weights


def test_profile_weights_ordering():
    safe = get_profile_weights(RoutingProfile.SAFE)
    balanced = get_profile_weights(RoutingProfile.BALANCED)
    fast = get_profile_weights(RoutingProfile.FAST)

    assert safe.alpha > balanced.alpha > fast.alpha
    assert safe.beta > balanced.beta > fast.beta
    assert (
        safe.risk_exclude_threshold
        < balanced.risk_exclude_threshold
        < fast.risk_exclude_threshold
    )
    assert safe.costing_options["auto"]["use_tracks"] == 0.0
    assert (
        safe.costing_options["auto"]["alley_factor"]
        > fast.costing_options["auto"]["alley_factor"]
    )


def test_profile_weights_threshold_override():
    custom = get_profile_weights(RoutingProfile.SAFE, max_risk_threshold=0.5)
    assert custom.risk_exclude_threshold == 0.5
    assert custom.alpha == 3.0


def test_compute_composite_cost():
    cost = compute_composite_cost(
        travel_time_s=600.0,
        avg_risk=0.25,
        wrong_way_error=0.0,
        alpha=3.0,
        beta=5.0,
    )
    # 600 + 3.0 * 0.25 * 600 = 1050.0
    assert cost == 1050.0

    cost_with_wrong_way = compute_composite_cost(
        travel_time_s=600.0,
        avg_risk=0.0,
        wrong_way_error=1.0,
        alpha=3.0,
        beta=5.0,
    )
    # 600 + 5.0 * 1.0 * 300 = 2100.0
    assert cost_with_wrong_way == 2100.0
