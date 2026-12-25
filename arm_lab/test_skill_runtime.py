import time
import unittest

import numpy as np
from action_constraints import TargetObservation
from execution import State
from robot_backend import SimulationBackend
from skill_runtime import reference
from tracking_tray import TRAY
from wet_cell import WetCell


class Skills(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = WetCell()

    def setUp(self):
        self.c.reset()

    def test_continuity(self):
        c = self.c
        c.start([{"op": "pick", "object": "bottle"}])
        while c.busy:
            c.advance(4)
        c.start([{"op": "reach", "x": -110, "y": -40, "z": 150, "duration": 3}])
        rng = np.random.default_rng(411)
        c.advance(30)
        hand = c.jmap.side("right").hand
        for i in range(200):
            before = c.d.qpos.copy()
            servo = c.d.ctrl[hand.ctrl].copy()
            old = c.skills.active
            k = c.skills.arbiter.revision("motion")
            action = (
                {"op": "amend", "delta_position_mm": rng.uniform(-1, 1, 3).tolist()}
                if i < 100
                else {"op": "slow", "speed_scale": float(rng.uniform(0.45, 0.96))}
            )
            result = c.steer(c.skills.envelope(action))
            self.assertTrue(result.accepted, result.reason)
            self.assertEqual(c.skills.arbiter.revision("motion"), k + 1)
            for attr in ("x", "v", "a"):
                np.testing.assert_array_equal(getattr(old, attr), getattr(c.skills.active, attr))
            np.testing.assert_array_equal(before, c.d.qpos)
            np.testing.assert_array_equal(servo, c.d.ctrl[hand.ctrl])
            c.advance(3)
            self.assertEqual(c.grasp().owners, ("right",))
            self.assertFalse(c.grasp().releasing)
            self.assertGreaterEqual(c.grasp().right.contacts, 2)
            self.assertEqual(c.held, "bottle")
        self.assertTrue(c.steer(c.skills.envelope({"op": "hold"})).accepted)
        c.advance(120)
        self.assertEqual(c.phase, State.HOLDING)
        self.assertEqual(c.held, "bottle")

    def test_drive(self):
        c = self.c
        c.start([{"op": "drive", "x": 950, "y": 150}])
        c.advance(130)
        self.assertTrue(
            c.steer(c.skills.envelope({"op": "amend", "delta_position_mm": [0, 20, 0]})).accepted
        )
        new = c.skills.active.goal.copy()
        while c.busy:
            c.advance(5)
        np.testing.assert_allclose(c.body_axes[:2], new, atol=0.001)
        c.start([{"op": "drive", "x": 950, "y": 150}])
        c.advance(100)
        seq = c.seq
        self.assertTrue(c.steer(c.skills.envelope({"op": "stop"})).accepted)
        self.assertLessEqual(c.seq - seq, 2)
        axes = c.body_axes.copy()
        c.advance(100)
        np.testing.assert_array_equal(axes, c.body_axes)

    def test_reference_and_track(self):
        c = self.c
        obs = TargetObservation("marker", 5, 1, time.monotonic_ns(), (50, -80, 160), (0, 0, 0))
        c.observe_target(obs)
        for f in ("robot_base", "world", "head_camera", "left_wrist", "right_wrist", "object"):
            r = reference(c, f, "marker")
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-6)
            self.assertAlmostEqual(np.linalg.det(r), 1)
        c.start([{"op": "track", "target_id": "marker", "target_revision": 5}])
        c.advance(2)
        self.assertTrue(c.busy)
        self.assertFalse(
            c.steer(
                c.skills.envelope({"op": "amend", "target_id": "marker", "target_revision": 4})
            ).accepted
        )
        self.assertTrue(
            c.steer(
                c.skills.envelope({"op": "amend", "target_id": "marker", "target_revision": 5})
            ).accepted
        )
        c.observe_target(
            TargetObservation(
                "marker", 5, 2, time.monotonic_ns() - 110_000_000, (50, -80, 160), (0, 0, 0)
            )
        )
        c.step_control()
        self.assertFalse(c.busy)

    def test_drag(self):
        c = self.c
        before = c.d.qpos.copy()

        def drag(x, y):
            return c.steer(
                c.skills.envelope({"op": "external_target", "object": TRAY, "target_mm": [x, y, 6]})
            )

        self.assertFalse(drag(160, -170).accepted)
        self.assertTrue(drag(-110, -90).accepted)
        np.testing.assert_array_equal(before, c.d.qpos)
        for _ in range(1300):
            c.step_control()
            self.assertLessEqual(np.linalg.norm(c.tray.force), 1.5001)
            self.assertLessEqual(np.linalg.norm(c.tray.velocity), 125.01)
        np.testing.assert_allclose(c.tray.xy, [-110, -90], atol=1.0)
        self.assertGreater(c.tray.revision, 0)

    def test_process_control(self):
        with SimulationBackend() as b:
            f = b.latest()
            for name in ("head_link2", "arm_l_end_link", "arm_r_end_link"):
                pos, rot = f.mounts[name]
                self.assertFalse(pos.flags.writeable)
                self.assertAlmostEqual(np.linalg.det(rot), 1)
            b.start([{"op": "drive", "x": 950, "y": 150}])
            time.sleep(0.15)
            self.assertTrue(b.steer({"op": "gaze", "head_pitch": 55}).accepted)
            self.assertTrue(b.steer({"op": "slow", "speed_scale": 0.6}).accepted)
            self.assertTrue(b.external_target([20, -145, 6]).accepted)
            time.sleep(0.3)
            obs = b.latest()
            self.assertGreater(obs.robot["body"]["head_pitch"], 22)
            self.assertGreater(obs.robot["body"]["x"], 0)
            self.assertEqual(obs.tray_revision, 1)


if __name__ == "__main__":
    unittest.main()
