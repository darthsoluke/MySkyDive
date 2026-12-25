"""Closed-loop RGB-D tests. Only the assertions may read the simulator oracle."""

import time
import unittest
from dataclasses import replace

import numpy as np
from execution import ExecutionCommand, State
from robot_backend import SimulationBackend
from sensor_runtime import SensorClient
from test_robot_runtime import wait
from visual_servo import TARGET, VisualServo


class FalseCatalog(SimulationBackend):
    # Poison every incoming object catalog, including all frames during motion.
    @property
    def packet(self):
        return self._packet

    @packet.setter
    def packet(self, value):
        if value:
            obj = next(o for o in value["objects"] if o["id"] == TARGET)
            obj["position_mm"] = [-35, -205, 6]
        self._packet = value


class ServoTests(unittest.TestCase):
    def test_moves(self):
        with SimulationBackend() as b, SensorClient(b) as d:
            d.follow()
            wait(b, lambda s: np.linalg.norm(np.asarray(s.robot["tcp_mm"]) - [85, -205, 116]) < 1.5)
            rng = np.random.default_rng(20261225)
            latency = []
            errors = []
            for i in range(100):
                s = b.latest()
                start = np.array(s.robot["tcp_mm"][:2])
                xy = np.array(s.visual[TARGET][0][:2])
                while True:
                    end = rng.uniform([48, -205], [105, -155])
                    distance = np.linalg.norm(end - xy)
                    if 14 < distance < 32:
                        break
                direction = (end - xy) / distance
                result = b.external_target([*end, 6])
                self.assertTrue(result.accepted, result.reason)
                seen = corrected = None
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    d.next_frame()
                    o = d.observation
                    s = b.latest()
                    self.assertEqual(
                        s.execution.state, State.EXECUTING, (i, s.execution, d.servo.ids)
                    )
                    tcp = np.array(s.robot["tcp_mm"])
                    actual = np.array(s.visual[TARGET][0][:2])
                    if seen is None and o.valid and (o.position_mm[:2] - xy) @ direction > 1:
                        seen = o.capture_ns
                    if (
                        seen
                        and not corrected
                        and (tcp[:2] - start) @ direction > 0.8
                        and np.array(s.robot["tcp_velocity_mm_s"][:2]) @ direction > 5
                    ):
                        corrected = s.monotonic_ns
                        latency.append((corrected - seen) / 1e6)
                    if (
                        corrected
                        and np.linalg.norm(actual - end) < 1
                        and np.linalg.norm(s.robot["tcp_velocity_mm_s"]) < 5
                    ):
                        errors.append(np.linalg.norm(tcp - np.r_[actual, 116]))
                        break
                else:
                    self.fail((i, seen, corrected, actual, end, tcp, s.execution))
            p95 = np.percentile(latency, 95)
            err = np.percentile(errors, 95)
            print("100 drags P95 response ms / TCP mm", p95, err, b.metrics(), flush=True)
            self.assertEqual(len(latency), 100)
            self.assertLess(p95, 150)
            self.assertLessEqual(err, 8)

    def test_stall(self):
        with SimulationBackend() as b, SensorClient(b) as d:
            b.start(
                [{"op": "pick", "object": "bottle"}, {"op": "reach", "x": 0, "y": -100, "z": 140}]
            )
            wait(b, lambda s: s.execution.state == State.HOLDING)
            d.follow()
            wait(
                b,
                lambda s: (
                    s.execution.state == State.EXECUTING
                    and np.linalg.norm(s.robot["tcp_velocity_mm_s"]) > 25
                ),
            )
            b.metrics(True)
            d.stall(2)
            held = wait(b, lambda s: s.execution.state == State.HOLDING, 0.6)
            time.sleep(1.85)
            now = b.latest()
            self.assertTrue(now.grasp.stable)
            self.assertEqual(now.grasp.object_id, "bottle")
            self.assertEqual(now.execution.state, State.HOLDING)
            self.assertGreater(now.sim_time_ns - held.sim_time_ns, 1_800_000_000)
            events = [e.kind for e in b.poll_events()]
            self.assertIn("tracking_lost", events)
            self.assertNotIn("grasp_lost", events)
            m = b.metrics()
            print("2s stall", m, flush=True)
            self.assertLessEqual(m["compute_ms"]["p99"], 2)
            d.next_frame()
            d.next_frame()
            self.assertEqual(b.latest().execution.state, State.HOLDING)
            self.assertTrue(b.external_target([60, -180, 6]).accepted)
            result = b.submit(
                ExecutionCommand(
                    ({"op": "request_release", "target_id": TARGET},),
                    b.latest().epoch + 1,
                    "local",
                    2,
                )
            )
            self.assertFalse(result.accepted)
            wait(b, lambda s: not s.robot["busy"])
            self.assertIn("release_denied", [e.kind for e in b.poll_events()])
            self.assertEqual(b.latest().grasp.object_id, "bottle")

    def test_false_catalog_and_occlusion(self):
        with FalseCatalog() as b, SensorClient(b) as d:
            d.follow()
            wait(b, lambda s: np.linalg.norm(np.array(s.robot["tcp_mm"]) - [85, -205, 116]) < 2)
            self.assertEqual(
                next(o for o in b.latest().objects if o["id"] == TARGET)["position_mm"][0], -35
            )
            f = d.next_frame()
            obs = VisualServo().measure(f)
            self.assertTrue(obs.valid)
            self.assertLess(np.linalg.norm(np.array(obs.position_mm) - [85, -205, 6]), 2)
            masked = replace(f, rgba={"head": np.zeros_like(f.rgba["head"])})
            self.assertFalse(VisualServo().measure(masked).valid)
            self.assertTrue(b.steer({"op": "gaze", "head_pitch": 5}).accepted)
            wait(b, lambda s: s.execution.state == State.HOLDING)
            self.assertIn("tracking_lost", [e.kind for e in b.poll_events()])

    def test_occluded_bottle(self):
        with SimulationBackend() as b, SensorClient(b) as d:
            b.start([{"op": "pick", "object": "bottle"}])
            wait(b, lambda s: s.execution.state == State.HOLDING)
            self.assertTrue(b.steer({"op": "gaze", "head_pitch": 5}).accepted)
            wait(b, lambda s: s.robot["body"]["head_pitch"] == 5)
            d.servo = VisualServo()
            d.next_frame()
            d.next_frame()
            self.assertFalse(d.observation.valid)
            result = b.submit(
                ExecutionCommand(
                    ({"op": "request_release", "target_id": TARGET},),
                    b.latest().epoch + 1,
                    "local",
                    2,
                )
            )
            self.assertFalse(result.accepted)
            self.assertIn("release_denied", [e.kind for e in b.poll_events()])
            self.assertEqual(b.latest().grasp.object_id, "bottle")


if __name__ == "__main__":
    unittest.main()
