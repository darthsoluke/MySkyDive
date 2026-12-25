"""Exercise the native 500 Hz C worker and independent arm ownership."""

import time
import unittest

import numpy as np
from action_constraints import TargetObservation
from execution import State
from robot_backend import SimulationBackend
from sensor_runtime import SensorClient
from test_robot_runtime import wait
from test_whole_body_control import SIDES, finish, steer, tcp
from visual_servo import VisualServo
from wet_cell import WetCell


class Bimanual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = WetCell()

    def setUp(self):
        self.cell.reset()

    def steering(self, op, side, **params):
        c = self.cell
        old = c.d.qpos.copy()
        before = c.skills.arbiter.revisions.copy()
        reply = steer(c, op, arm=side, **params)
        self.assertTrue(reply.accepted, (side, op, reply.reason))
        np.testing.assert_array_equal(old, c.d.qpos)
        for arm in SIDES:
            group = arm + "_arm"
            if arm == side:
                self.assertGreater(c.skills.arbiter.revision(group), before.get(group, 0))
            else:
                self.assertEqual(c.skills.arbiter.revision(group), before.get(group, 0))

    def step(self, n):
        c = self.cell
        points = np.array([tcp(c, s) for s in SIDES])
        for i in range(n):
            c.step_control()
            self.assertIsNone(c.error)
            next_points = np.array([tcp(c, s) for s in SIDES])
            self.assertLess(np.linalg.norm(next_points - points, axis=1).max(), 3)
            points = next_points
            if i % 4 == 0:
                self.assertGreater(c.collision.clearance(c), 0.0)

    def test_tracking_loss_local_to_one_arm(self):
        c = self.cell
        for side, other in (("right", "left"), ("left", "right")):
            c.reset()
            fixed = tcp(c, other)
            self.steering("hold", other)
            goal = tcp(c, side) + [-34 if side == "left" else 34, -15, 12]
            for i in range(60):
                c.observe_target(
                    TargetObservation(
                        "marker", 4, i, time.monotonic_ns(), tuple(goal), (0.0, 0.0, 0.0)
                    )
                )
                if i == 0:
                    self.steering("track", side, target_id="marker", target_revision=4)
                c.advance(10)
            self.assertLess(np.linalg.norm(tcp(c, side) - goal), 2)
            rev = c.skills.arbiter.revision(other + "_arm")
            c.observe_target(
                TargetObservation(
                    "marker", 4, 61, time.monotonic_ns() - 110_000_000, tuple(goal), (0.0, 0.0, 0.0)
                )
            )
            c.advance(5)
            self.assertIsNone(c.error)
            self.assertEqual(c.skills.arm_state()[side]["op"], "hold")
            self.assertIn("tracking_lost", [e.kind for e in c.drain_events()])
            self.assertEqual(c.skills.arbiter.revision(other + "_arm"), rev)
            np.testing.assert_allclose(tcp(c, other), fixed, atol=0.5)

    def test_seeded_pairs(self):
        c = self.cell
        rng = np.random.default_rng(7026)
        errors = []
        for _ in range(8):
            goals = {}
            for side in SIDES:
                goal = rng.uniform([-30, -100, 140], [70, -20, 185])
                if side == "left":
                    goal[0] = 500 - goal[0]
                goals[side] = goal
                self.steering("reach", side, **dict(zip("xyz", goal)), duration=1.2)
            self.step(150)
            for side in SIDES:
                delta = rng.uniform(-6, 6, 3)
                self.steering(
                    "amend", side, delta_position_mm=delta.tolist(), reference_frame="world"
                )
                goals[side] += delta
                self.steering("slow", side, speed_scale=0.8)
            self.step(850)
            for side in SIDES:
                errors.append(np.linalg.norm(tcp(c, side) - goals[side]))
        print("16 synchronized endpoints, max mm", max(errors))
        self.assertLess(max(errors), 2.0)

    def test_stop_before_first_step(self):
        c = self.cell
        for side in SIDES:
            c.reset()
            initial = tcp(c, side)
            goal = initial + [(-45 if side == "left" else 45), -20, 0]
            c.start(
                [
                    {"op": "reach", "arm": side, **dict(zip("xyz", goal))},
                    {"op": "wait", "seconds": 1.0},
                ]
            )
            self.assertTrue(c.busy)
            self.steering("stop", side)
            c.advance(500)
            self.assertFalse(c.busy)
            self.assertIsNone(c.error)
            np.testing.assert_allclose(tcp(c, side), initial, atol=0.1)
            events = [e.kind for e in c.drain_events()]
            self.assertNotIn("action_finished", events)
            self.assertIn("action_failed", events)

    def test_braking_and_stop(self):
        c = self.cell
        for side, other in (("left", "right"), ("right", "left")):
            c.reset()
            goals = {"left": [475, -80, 155], "right": [55, -90, 150]}
            for s in SIDES:
                self.steering("reach", s, **dict(zip("xyz", goals[s])), duration=1.6)
            self.step(180)
            old = c.skills.envelope({"op": "amend", "arm": side, "delta_position_mm": [1, 0, 0]})
            self.steering("hold", side)
            self.assertFalse(c.steer(old).accepted)
            self.step(150)
            settled = tcp(c, side)
            self.step(640)
            self.assertGreater(np.linalg.norm(settled - goals[side]), 15.0)
            self.assertLess(np.linalg.norm(tcp(c, side) - settled), 1.0)
            self.assertLess(np.linalg.norm(tcp(c, other) - goals[other]), 2.0)
            self.steering("cancel", side)
            self.assertNotIn(side + "_arm", c.skills.arbiter.locks)
            self.steering("reach", side, **dict(zip("xyz", goals[side])), duration=1.0)
            self.step(50)
            tick = c.seq
            self.steering("stop", side)
            self.assertLessEqual(c.seq - tick, 2)
            self.assertNotIn(side + "_arm", c.skills.arbiter.locks)
            self.assertIn(other + "_arm", c.skills.arbiter.locks)
            self.assertTrue(steer(c, "stop").accepted)
            self.assertFalse(c.skills.arbiter.locks)

    def test_stop_with_bottle(self):
        c = self.cell
        c.start([{"op": "pick", "object": "bottle"}])
        finish(c)
        self.steering("hold", "right")
        self.steering("move", "left", x=470, y=-85, z=160, duration=1.6)
        self.step(150)
        tick = c.seq
        self.assertTrue(steer(c, "stop").accepted)
        self.assertLessEqual(c.seq - tick, 2)
        self.step(300)
        self.assertEqual(c.phase, State.STOPPED)
        self.assertEqual(c.held, "bottle")
        self.assertTrue(c.grasp().stable)

    def test_concurrent_worker(self):
        with SimulationBackend() as b, SensorClient(b) as d:
            d.servo = VisualServo()
            b.start([{"op": "pick", "object": "bottle"}])
            snap = wait(b, lambda f: f.execution.state == State.HOLDING)
            fixed = np.array(snap.robot["tcp_mm"])
            earliest = d.next_frame().frame_seq
            b.metrics(True)
            b.start([{"op": "drive", "x": 60, "y": 0}])
            for action in [
                {"op": "hold", "arm": "right"},
                {"op": "reach", "arm": "left", "x": 480, "y": -80, "z": 165, "duration": 1.8},
                {"op": "gaze", "head_pitch": 55},
            ]:
                result = b.steer(action)
                self.assertTrue(result.accepted, result.reason)
            start = time.monotonic()
            frames = 0
            drift = []
            while time.monotonic() - start < 2.5:
                frame = d.next_frame()
                self.assertGreater(frame.frame_seq, earliest)
                frames += 1
                now = b.latest()
                self.assertEqual(now.grasp.object_id, "bottle")
                self.assertIsNone(now.execution.error)
                drift.append(np.linalg.norm(fixed - now.robot["tcp_mm"]))
            metrics = b.metrics()
            print(
                "Dual TCP + carry + drive + gaze + D",
                frames,
                "frames, worst drift",
                max(drift),
                "mm",
                metrics,
                flush=True,
            )
            self.assertGreater(frames, 10)
            self.assertGreater(metrics["compute_ms"]["count"], 1000)
            self.assertLessEqual(metrics["compute_ms"]["p99"], 2.0)
            self.assertLess(max(drift), 6.0)
            self.assertAlmostEqual(now.robot["body"]["x"], 60, delta=0.1)
            self.assertAlmostEqual(now.robot["body"]["head_pitch"], 55, delta=0.1)
            np.testing.assert_allclose(now.robot["left_tcp_mm"], [480, -80, 165], atol=2.0)
            self.assertNotIn("grasp_lost", [e.kind for e in b.poll_events()])


if __name__ == "__main__":
    unittest.main()
