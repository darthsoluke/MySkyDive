"""Perception fidelity modes and ground-truth isolation helpers."""

from enum import Enum


class PerceptionMode(str, Enum):
    """Controls what state information may enter planners and low-level executors."""

    SIM_TRUTH = "SIM_TRUTH"
    SIM_SENSOR = "SIM_SENSOR"
    SIM_VISION = "SIM_VISION"


def parse_mode(value) -> PerceptionMode:
    if isinstance(value, PerceptionMode):
        return value
    if isinstance(value, str):
        return PerceptionMode(value.strip().upper())
    raise ValueError(f"Unsupported perception mode: {value!r}")


def poison_catalog(rows, offset_mm=(500.0, -500.0, 250.0)):
    """Return a copy of simulator catalog rows with ground-truth coordinates corrupted.

    Used by anti-cheat tests to prove SIM_VISION perception and execution do not
    depend on simulator object coordinates.
    """
    ox, oy, oz = (float(v) for v in offset_mm)
    corrupted = []
    for row in rows:
        item = dict(row)
        if "position_mm" in item and isinstance(item["position_mm"], (list, tuple)):
            p = item["position_mm"]
            if len(p) == 3:
                item["position_mm"] = [p[0] + ox, p[1] + oy, p[2] + oz]
        if "home_mm" in item and isinstance(item["home_mm"], (list, tuple)):
            p = item["home_mm"]
            if len(p) == 3:
                item["home_mm"] = [p[0] + ox, p[1] + oy, p[2] + oz]
        corrupted.append(item)
    return corrupted
