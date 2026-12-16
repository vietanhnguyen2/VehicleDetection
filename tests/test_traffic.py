"""Unit tests for planning one signal cycle from average vehicle counts."""

from __future__ import annotations

import pytest

from src.traffic import SignalTiming, green_duration, phase_demand, plan_cycle, timing_from_dict

TIMING = SignalTiming(min_green=10, max_green=30, sec_per_vehicle=2, yellow=3, all_red=1)


def _avg(n: float = 0, s: float = 0, e: float = 0, w: float = 0) -> dict[str, float]:
    return {"north": n, "south": s, "east": e, "west": w}


def test_green_duration_scales_with_demand_and_is_capped() -> None:
    assert green_duration(0, TIMING) == 10
    assert green_duration(5, TIMING) == 20
    assert green_duration(100, TIMING) == 30


def test_green_duration_rounds_fractional_demand_to_whole_seconds() -> None:
    assert green_duration(2.3, TIMING) == 15  # 10 + 4.6 -> 15
    assert green_duration(1.25, TIMING) == 13  # 12.5 rounds up, not to even
    assert isinstance(green_duration(2.3, TIMING), int)


def test_phase_demand_uses_busier_approach() -> None:
    assert phase_demand(_avg(n=3.5, s=7.2), "NS") == 7.2
    assert phase_demand(_avg(e=2), "EW") == 2


def test_plan_cycle_orders_phases_and_sums_length() -> None:
    plan = plan_cycle(_avg(n=5, s=1, e=2, w=8), TIMING)
    ns, ew = plan["phases"]
    assert (ns["phase"], ns["demand"], ns["green"]) == ("NS", 5, 20)
    assert (ew["phase"], ew["demand"], ew["green"]) == ("EW", 8, 26)
    assert plan["cycle_length"] == (20 + 3 + 1) + (26 + 3 + 1)


def test_busier_phase_gets_longer_green() -> None:
    plan = plan_cycle(_avg(n=1, e=6), TIMING)
    assert plan["phases"][1]["green"] > plan["phases"][0]["green"]


def test_empty_approaches_get_minimum_green() -> None:
    plan = plan_cycle({}, TIMING)
    assert [p["green"] for p in plan["phases"]] == [10, 10]


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(ValueError):
        SignalTiming(min_green=10, max_green=5)
    with pytest.raises(ValueError):
        timing_from_dict({"bogus": 1})
    with pytest.raises(ValueError):
        green_duration(-1, TIMING)
