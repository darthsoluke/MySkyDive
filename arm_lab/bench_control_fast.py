"""End-to-end acceptance using the production worker and its original wall-clock metrics."""

import argparse
import json
import time
from contextlib import nullcontext

from execution import State
from robot_backend import SimulationBackend
from sensor_runtime import SensorClient
from test_robot_runtime import wait
from visual_servo import VisualServo


def bench():
    reports = {}
    with SimulationBackend() as b:
        info = b.control_info()
        print(json.dumps(info), flush=True)

        def pick():
            b.reset()
            b.start([{"op": "pick", "object": "bottle"}])
            wait(b, lambda s: s.execution.state == State.HOLDING)
            b.metrics(True)

        def report(name, owner="right", frames=None):
            stats = b.metrics(True)
            snap = b.latest()
            if (
                snap.execution.error
                or snap.grasp.owners != (owner,)
                or not snap.grasp.stable
                or any(e.kind == "grasp_lost" for e in b.poll_events())
            ):
                raise RuntimeError((snap.execution, snap.grasp))
            if stats["compute_ms"]["count"] < 1000:
                raise RuntimeError("short sample")
            reports[name] = stats
            print(json.dumps(dict(scene=name, frames=frames, **stats)), flush=True)

        pick()
        time.sleep(3)
        report("holding")
        for vision in (False, True):
            with SensorClient(b) if vision else nullcontext() as d:
                if d:
                    d.servo = VisualServo()
                pick()
                if d:
                    d.next_frame()
                b.metrics(True)
                b.start([{"op": "drive", "x": 60, "y": 0}])
                for cmd in (
                    {"op": "hold", "arm": "right"},
                    {"op": "reach", "arm": "left", "x": 480, "y": -80, "z": 165, "duration": 1.8},
                    {"op": "gaze", "head_pitch": 55},
                ):
                    result = b.steer(cmd)
                    if not result.accepted:
                        raise RuntimeError(result.reason)
                start = time.monotonic()
                frames = 0
                if d:
                    while time.monotonic() - start < 2.5:
                        d.next_frame()
                        frames += 1
                        if b.latest().grasp.object_id != "bottle":
                            raise RuntimeError("lost grasp")
                    if frames < 10:
                        raise RuntimeError("sensor stalled")
                else:
                    time.sleep(2.5)
                report("dual+vision" if d else "dual", frames=frames)
                state = b.latest().robot
                if (
                    abs(state["body"]["x"] - 60) > 0.1
                    or abs(state["body"]["head_pitch"] - 55) > 0.1
                    or max(abs(x - y) for x, y in zip(state["left_tcp_mm"], (480, -80, 165))) > 2
                ):
                    raise RuntimeError("missed target")
        pick()
        b.start([{"op": "handoff", "object": "bottle", "from": "right", "to": "left"}])
        wait(b, lambda s: not s.robot["busy"], 40)
        report("handoff", "left")
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    result = bench()
    if args.strict:
        missed = [
            key
            for key, v in result.items()
            if v["compute_ms"]["p99"] > 1.5 or v["loop_ms"]["p99"] > 2.0
        ]
        if missed:
            raise SystemExit("P99 exceeded: " + ", ".join(missed))
