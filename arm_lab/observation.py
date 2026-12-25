"""Detached, immutable observations. No model or renderer references cross the boundary."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

import numpy as np
from execution import State
from physical_render import PhysicalSceneSnapshot


class ObservationSource(StrEnum):
    SIM_TRUTH = "SIM_TRUTH"
    SIM_VISION = "SIM_VISION"
    SHADOW = "SHADOW"
    HARDWARE = "HARDWARE"


def freeze(x):
    if isinstance(x, np.ndarray):
        return np.frombuffer(x.tobytes(), dtype=x.dtype).reshape(x.shape)
    if isinstance(x, dict):
        return MappingProxyType({k: freeze(v) for k, v in x.items()})
    if isinstance(x, (tuple, list)):
        return tuple(freeze(y) for y in x)
    return x


def thaw(x):
    if isinstance(x, Mapping):
        return {k: thaw(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return [thaw(y) for y in x]
    return x


@dataclass(frozen=True, slots=True)
class HandGrasp:
    arm: str
    object_id: str | None
    phase: str
    stable: bool
    contacts: int
    load_n: float
    support_n: float
    slip_risk: float
    lost_ticks: int


@dataclass(frozen=True, slots=True)
class GraspState:
    object_id: str | None
    source: str
    contacts: int
    lost_ticks: int
    releasing: bool
    stable: bool
    left: HandGrasp | None = None
    right: HandGrasp | None = None
    owners: tuple[str, ...] = ()
    transfer_phase: str | None = None
    revision: int = 0


@dataclass(frozen=True, slots=True)
class ExecutionState:
    state: State
    action_id: int
    active_action: Mapping | None
    progress: float
    route_mm: tuple
    route_index: int
    recovery_required: bool
    paused: bool
    error: str | None
    remaining_s: float = 0.0
    expected: Mapping | None = None


@dataclass(frozen=True, slots=True)
class ObservationSnapshot:
    session_id: str
    epoch: int
    seq: int
    monotonic_ns: int
    sim_time_ns: int
    scene_revision: int
    robot: Mapping
    grasp: GraspState
    execution: ExecutionState
    objects: tuple
    measurements: tuple
    poses: np.ndarray
    garment: np.ndarray | None
    visual: Mapping
    obstacles: np.ndarray
    frame_ref: int | None
    mounts: Mapping
    revisions: Mapping
    tray_revision: int
    physical_scene: PhysicalSceneSnapshot
    source: ObservationSource = ObservationSource.SIM_TRUTH

    @classmethod
    def decode(cls, data):
        packet = {k: freeze(v) for k, v in data.items()}
        packet["execution"] = ExecutionState(**packet["execution"])
        return cls(**packet)
