"""Active visual search and pure-vision closed-loop retrieval."""

import time

from articulated import DRAWER
from memory_store import MemoryStore
from test_robot_runtime import wait
from world_model import TrackedObject, WorldModel


def _wait_idle(backend, timeout=40.0):
    snap = wait(backend, lambda s: not s.robot["busy"], timeout=timeout)
    if snap.execution.error:
        raise ValueError(snap.execution.error)
    return snap


def _proprio(snap) -> dict:
    return {
        "held": snap.grasp.object_id,
        "owners": snap.grasp.owners,
        "tcp_mm": snap.robot["tcp_mm"],
        "left_tcp_mm": snap.robot["left_tcp_mm"],
        "mechanisms": snap.robot.get("mechanisms", {}),
    }


class ActiveSearch:
    """Locate occluded or relocated targets via active gaze sweeps and drawer opening."""

    def __init__(self, backend, sensor, world: WorldModel, memory: MemoryStore | None = None):
        self.backend = backend
        self.sensor = sensor
        self.world = world
        self.memory = memory

    def observe(
        self, head_yaw: float, head_pitch: float, *, waist: float | None = None, settle_s: float = 0.25
    ):
        head_pitch = min(60.0, max(-20.0, float(head_pitch)))
        head_yaw = min(90.0, max(-90.0, float(head_yaw)))
        if waist is not None:
            self.backend.start(
                [
                    {
                        "op": "body",
                        "waist": float(waist),
                        "head_yaw": head_yaw,
                        "head_pitch": head_pitch,
                        "duration": 1.0,
                    }
                ]
            )
            _wait_idle(self.backend, timeout=20.0)
        else:
            self.backend.steer({"op": "gaze", "head_yaw": head_yaw, "head_pitch": head_pitch})
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                body = self.backend.latest().robot["body"]
                if (
                    abs(body["head_pitch"] - head_pitch) < 1.0
                    and abs(body["head_yaw"] - head_yaw) < 1.0
                ):
                    break
                time.sleep(0.04)
        time.sleep(settle_s)
        min_capture_ns = self.backend.latest().monotonic_ns
        frame = self.sensor.next_frame(timeout=5.0)
        while frame.capture_ns < min_capture_ns:
            frame = self.sensor.next_frame(timeout=5.0)
        detections = self.world.ingest_frame(frame, proprioception=_proprio(self.backend.latest()))
        if self.memory is not None:
            self.memory.save_world(self.world)
        return frame, detections

    def sweep(self, target_label: str, viewpoints=None, *, waist: float | None = None) -> TrackedObject | None:
        if viewpoints is None:
            viewpoints = (
                (0.0, 60.0),
                (-22.0, 58.0),
                (22.0, 58.0),
                (0.0, 50.0),
            )
        for i, (yaw, pitch) in enumerate(viewpoints):
            self.observe(yaw, pitch, waist=waist if i == 0 else None)
            trk = self.world.get(target_label)
            if trk is not None and trk.visibility == "visible":
                return trk
        return None

    def find_and_retrieve(self, target_label: str) -> TrackedObject:
        """Locate target purely from ego RGB-D + memory, open drawer if remembered inside,
        then execute a pure-vision pick using ONLY the visually estimated 3D pose.
        """
        trk = self.world.get(target_label)
        if trk is not None and trk.contained_in == DRAWER:
            mech = self.backend.latest().robot.get("mechanisms", {}).get(DRAWER, {})
            if mech.get("position_mm", 0.0) < 245.0:
                self.backend.start([{"op": "slide", "object": DRAWER, "distance_mm": 275.0}])
                _wait_idle(self.backend)
            found = self.sweep(target_label, viewpoints=((0.0, 55.0), (-15.0, 55.0), (15.0, 55.0)))
        else:
            found = self.sweep(target_label, waist=15.0)

        if found is None:
            if self.memory is not None:
                self.memory.record_failure(
                    "active_search", target_label, "Reobserve", "视觉搜索未发现目标"
                )
            raise ValueError(f"SIM_VISION: 主动搜索未找到 {target_label}")

        # Execute pick strictly with the visually estimated 3D pose (zero ground-truth lookup).
        self.backend.start(
            [
                {
                    "op": "pick",
                    "object": target_label,
                    "perceived_mm": list(found.pose_mm),
                }
            ]
        )
        snap = _wait_idle(self.backend)
        self.world.ingest_proprioception(_proprio(snap), seq=snap.seq)
        if self.memory is not None:
            self.memory.save_world(self.world)
        return self.world.get(target_label) or found
