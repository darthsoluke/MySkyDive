import time
import unittest

import numpy as np
from action_constraints import TargetObservation
from execution import ExecutionCommand
from tracking_tray import TRAY
from wet_cell import WetCell


def observe(c, seq, **options):
    args = {
        "target_id": TRAY,
        "revision": c.tray.revision,
        "frame_seq": seq,
        "capture_ns": time.monotonic_ns(),
        "position_mm": (*c.tray.xy, 6.0),
        "velocity_mm_s": (0.0, 0.0, 0.0),
    }
    return c.observe_target(TargetObservation(**(args | options)))


def approach_tray(c):
    c.start([{"op": "pick", "object": "bottle"}])
    while c.busy:
        c.advance(10)
    for i in range(3):
        observe(c, i)
    c.start([{"op": "transfer", "object": "bottle", "target": TRAY}])
    for i in range(3, 2600):
        if i % 8 == 0:
            observe(c, 2 + i // 8)
        c.step_control()
        if c.tray.supports(c) and c.held:
            return
    raise AssertionError(c.status)


class Limits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = WetCell()

    def setUp(self):
        self.c.reset()

    def test_body_drive_block_and_sweep(self):
        c = self.c
        before = c.body_axes.copy()
        for op in ("drive", "body"):
            step = {"op": op, "x": 0, "y": -600}
            self.assertFalse(c.submit(ExecutionCommand((step,), c.epoch + 1)).accepted)
            c.start([step])
            self.assertTrue(c.error)
            c.advance(10)
            np.testing.assert_array_equal(c.body_axes, before)
        c.start([{"op": "body", "x": 0, "y": -2000}])
        self.assertTrue(c.error)
        np.testing.assert_array_equal(c.body_axes, before)

    def test_invalid(self):
        for a in [
            {"op": "body", "x": float("nan")},
            {"op": "body", "yaw": 180, "duration": 0.01},
            {"op": "drive", "x": 100, "duration": 0.01},
            {"op": "joints", "angles": [900] * 7},
            {"op": "joints", "angles": [0] * 7, "duration": 0.01},
            {"op": "body", "lift": 600},
            {"op": "move", "x": 10000, "y": 0, "z": 1},
            {"op": "move", "x": 0, "y": 0, "z": -20},
            {"op": "hand", "arm": "right", "angles": [500] * 22},
            {"op": "throw", "object": "jar", "speed": 2000},
        ]:
            self.assertFalse(self.c.submit(ExecutionCommand((a,), self.c.epoch + 1)).accepted, a)

    def test_stale_and_unstable(self):
        c = self.c
        approach_tray(c)
        for i, opts in enumerate(
            [
                {"capture_ns": time.monotonic_ns() - 120_000_000},
                {"target_id": "other"},
                {"velocity_mm_s": (16, 0, 0)},
                {"occupied": True},
                {"support": False},
                {"position_mm": (0, -170, 6)},
                {"revision": 999},
            ]
        ):
            for j in range(3):
                observe(c, 10000 + 10 * i + j, **opts)
            with self.assertRaises(ValueError):
                c.guard.release.check(c)
        for i in range(2):
            observe(c, 20000 + i)
        with self.assertRaises(ValueError):
            c.guard.release.check(c)
        observe(c, 20002)
        c.guard.release.check(c)

    def test_remove_before_release(self):
        c = self.c
        approach_tray(c)
        opening = c.hands["right"].gap_mm
        r = c.steer(
            c.skills.envelope(
                {"op": "external_target", "object": TRAY, "target_mm": [-110, -160, 6]}
            )
        )
        self.assertTrue(r.accepted)
        for _ in range(200):
            c.step_control()
            self.assertLessEqual(c.hands["right"].gap_mm, opening)
            self.assertFalse(c.releasing)
            self.assertEqual(c.held, "bottle")
        self.assertIn("release_denied", [e.kind for e in c.drain_events()])

    def test_support(self):
        c = self.c
        approach_tray(c)
        for i in range(2500):
            if not c.busy:
                break
            if i % 8 == 0:
                observe(c, c.guard.release.observation.frame_seq + 1)
            c.step_control()
        self.assertIsNone(c.error)
        self.assertIsNone(c.held)
        self.assertEqual(c.tray.supports(c), {"bottle"})
        self.assertAlmostEqual(c.position("bottle")[2], 45, delta=0.5)


if __name__ == "__main__":
    unittest.main()
