"""Plan one signal cycle from the average vehicle count of each approach.

Phases: NS (north + south green together) then EW (east + west green together).
Each phase runs green -> yellow -> all-red. Green length grows with the phase's
demand (its busier approach), between a minimum and a maximum green.

Demand is the average number of vehicles the detector sees per frame in each
camera view. It is a proxy for demand, not a measured queue length or crossing count.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

DIRECTIONS: tuple[str, ...] = ("north", "south", "east", "west")
PHASES: dict[str, tuple[str, str]] = {"NS": ("north", "south"), "EW": ("east", "west")}


@dataclass(frozen=True)
class SignalTiming:
    """Signal timing parameters in seconds."""

    min_green: float = 10.0
    max_green: float = 60.0
    sec_per_vehicle: float = 2.0
    yellow: float = 3.0
    all_red: float = 1.0

    def __post_init__(self) -> None:
        # Reject timings that would give an empty or negative interval
        if self.min_green <= 0 or self.yellow <= 0 or self.all_red < 0:
            raise ValueError("min_green and yellow must be > 0, all_red must be >= 0")
        if self.max_green < self.min_green:
            raise ValueError("max_green must be >= min_green")
        if self.sec_per_vehicle < 0:
            raise ValueError("sec_per_vehicle must be >= 0")


def phase_demand(avg_counts: Mapping[str, float], phase: str) -> float:
    """Demand of a phase = the busier of its two approaches (both move together)."""
    return max(float(avg_counts.get(d, 0.0)) for d in PHASES[phase])


def green_duration(demand: float, timing: SignalTiming) -> int:
    """Minimum green plus a per-vehicle extension, capped at maximum green, in whole seconds."""
    if demand < 0:
        raise ValueError("demand must be >= 0")
    # Half-up rounding (Python's round() would send 12.5 to 12)
    return int(min(timing.max_green, timing.min_green + timing.sec_per_vehicle * demand) + 0.5)


def plan_cycle(avg_counts: Mapping[str, float], timing: SignalTiming | None = None) -> dict:
    """Return the next cycle: one entry per phase (NS first) plus the total length."""
    timing = timing or SignalTiming()
    phases = []
    for name, approaches in PHASES.items():
        demand = phase_demand(avg_counts, name)
        phases.append(
            {
                "phase": name,
                "approaches": list(approaches),
                "demand": round(demand, 2),
                "green": green_duration(demand, timing),
                "yellow": timing.yellow,
                "all_red": timing.all_red,
            }
        )
    length = sum(p["green"] + p["yellow"] + p["all_red"] for p in phases)
    return {"phases": phases, "cycle_length": length, "timing": asdict(timing)}


def timing_from_dict(data: Mapping[str, float] | None) -> SignalTiming:
    """Build SignalTiming from a (possibly partial) dict, rejecting unknown keys."""
    data = dict(data or {})
    unknown = set(data) - set(asdict(SignalTiming()))
    if unknown:
        raise ValueError(f"Unknown timing key(s): {sorted(unknown)}")
    return SignalTiming(**{k: float(v) for k, v in data.items()})
