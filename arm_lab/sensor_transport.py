"""The renderer receives geometry only. Consumers receive calibrated pixels only."""

import time
from dataclasses import dataclass
from threading import Condition

import numpy as np
from physical_render import PhysicalSceneSnapshot
from sensor_camera import SensorCamera


@dataclass(frozen=True, slots=True)
class RenderInput:
    seq: int
    capture_ns: int
    mounts: dict
    poses: np.ndarray
    garment: np.ndarray | None
    mode: str | None
    visual: dict
    measuring: str | None
    revision: int
    physical_scene: PhysicalSceneSnapshot

    @classmethod
    def from_snapshot(cls, s):
        return cls(
            s.seq,
            s.monotonic_ns,
            dict(s.mounts),
            s.poses,
            s.garment,
            s.robot["dex"]["mode"],
            dict(s.visual),
            s.robot["measuring"],
            s.tray_revision,
            s.physical_scene,
        )


@dataclass(frozen=True, slots=True)
class SensorFramePacket:
    frame_seq: int
    capture_ns: int
    processing_ns: int
    cameras: dict[str, SensorCamera]
    rgba: dict[str, np.ndarray]
    depth: np.ndarray
    valid: np.ndarray
    revision: int
    render_ns: int
    gpu_ns: int

    @property
    def calibration_id(self):
        return self.cameras["head"].calibration_id

    @property
    def age_ms(self):
        return (time.monotonic_ns() - self.capture_ns) / 1e6


class Latest:
    def __init__(self):
        self.cv = Condition()
        self.value = None
        self.closed = False
        self.dropped = 0

    def put(self, item):
        with self.cv:
            if self.value is not None:
                self.dropped += 1
            self.value = item
            self.cv.notify_all()

    def take(self, timeout=None):
        with self.cv:
            self.cv.wait_for(lambda: self.value is not None or self.closed, timeout)
            item, self.value = self.value, None
            return item

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()
