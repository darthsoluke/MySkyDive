"""Whole body integration, measured in table coordinates from native MuJoCo sites."""

import unittest

import mujoco as mj
import numpy as np
from free_motion import _orientation
from wet_cell import WetCell

SIDES = ("right", "left")


def tcp(c, side):
    return 1000 * c.d.site(c.jmap.side(side).tcp_site).xpos


def steer(c, op, **params):
    return c.steer(c.skills.envelope({"op": op, **params}))


def finish(c, limit=4000):
    for _ in range(limit):
        if not c.busy:
            break
        c.step_control()
    if c.error or c.busy:
        raise AssertionError((c.error, c.status))


class WholeBody(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = WetCell()

    def setUp(self):
        self.c = self.cell
        self.c.reset()

    def test_jacobian_all_columns(self):
        c = self.c
        c.body_axes[:5] = [15, 20, 12, 320, 5]
        c.mount()
        mj.mj_forward(c.m, c.d)
        axes = c.body_axes.copy()
        joints = np.concatenate([c.jmap.side(s).arm.qpos for s in SIDES])
        q = c.d.qpos[joints]
        scale = np.array([1000, 1000, 180 / np.pi, 1000, 180 / np.pi])
        h = 1.0e-6
        for side in SIDES:
            site = c.d.site(c.jmap.side(side).tcp_site)
            analytic = c.wbc.jacobian(c, side).copy()
            self.assertEqual(analytic.shape, (6, 19))
            reference = site.xmat.reshape(3, 3).copy()
            numeric = np.empty_like(analytic)
            for j, direction in enumerate(np.eye(19)):
                pair = []
                for sign in (1, -1):
                    delta = sign * h * direction
                    c.body_axes[:5] = axes[:5] + delta[:5] * scale
                    c.d.qpos[joints] = q + delta[5:]
                    c.mount()
                    mj.mj_forward(c.m, c.d)
                    pair.append((site.xpos.copy(), site.xmat.reshape(3, 3).copy()))
                (x, r), (y, s) = pair
                omega = (r - s) @ reference.T
                numeric[:, j] = np.r_[x - y, omega[2, 1], omega[0, 2], omega[1, 0]] / (2 * h)
            c.body_axes[:] = axes
            c.d.qpos[joints] = q
            c.mount()
            mj.mj_forward(c.m, c.d)
            print(side, "Jacobian maximum error", np.max(abs(analytic - numeric)))
            np.testing.assert_allclose(analytic, numeric, atol=1e-5)

    def test_both_sides_cartesian(self):
        c = self.c
        for side, other, delta in (("left", "right", -55), ("right", "left", 45)):
            c.reset()
            initial = c.d.site(c.jmap.side(side).tcp_site).xmat.reshape(3, 3).copy()
            fixed = tcp(c, other)
            for op, angles in (("reach", [0, 0, 6]), ("move", [3, -2, -8])):
                goal = tcp(c, side) + [delta, -25, 8]
                c.start(
                    [
                        {
                            "op": op,
                            "arm": side,
                            **dict(zip("xyz", goal)),
                            **dict(zip(("roll", "pitch", "yaw"), angles)),
                            "duration": 1.2,
                        }
                    ]
                )
                finish(c)
                c.advance(120)
                rot = c.d.site(c.jmap.side(side).tcp_site).xmat.reshape(3, 3)
                error = rot @ (_orientation(angles) @ initial).T
                deg = np.degrees(np.arccos(np.clip((error.trace() - 1) / 2, -1, 1)))
                distance = np.linalg.norm(tcp(c, side) - goal)
                print(side, op, "TCP mm, deg", distance, deg)
                self.assertLess(distance, 2.0)
                self.assertLess(deg, 1.0)
                np.testing.assert_allclose(tcp(c, other), fixed, atol=0.5)

    def test_carry_gaze_and_drive(self):
        c = self.c
        c.start([{"op": "pick", "object": "bottle"}])
        finish(c)
        fixed = tcp(c, "right")
        goal = tcp(c, "left") + [-60, -35, 15]
        c.start([{"op": "drive", "x": 45, "y": 0}])
        for command in [
            {"op": "hold", "arm": "right"},
            {"op": "reach", "arm": "left", **dict(zip("xyz", goal)), "duration": 1.25},
            {"op": "gaze", "head_pitch": 52},
        ]:
            result = steer(c, **command)
            self.assertTrue(result.accepted, result.reason)
        locks = c.skills.arbiter.locks
        self.assertTrue(
            {"base", "head", "right_hand", "left_arm", "right_arm"} <= locks.keys(), locks
        )
        drift = 0
        for _ in range(950):
            c.step_control()
            self.assertIsNone(c.error)
            self.assertEqual(c.held, "bottle")
            drift = max(drift, np.linalg.norm(tcp(c, "right") - fixed))
        print("Peak world TCP drift mm", drift)
        self.assertLess(drift, 6)
        self.assertLess(np.linalg.norm(tcp(c, "left") - goal), 2.0)
        self.assertLess(np.linalg.norm(tcp(c, "right") - fixed), 2.0)
        np.testing.assert_allclose(c.body_axes[[0, 6]], [45, 52], atol=0.1)
        self.assertNotIn("grasp_lost", [e.kind for e in c.drain_events()])

    def test_collision(self):
        c = self.c
        for side in SIDES:
            before = c.d.qpos.copy()
            r = steer(c, "move", arm=side, x=float(tcp(c, side)[0]), y=-80, z=-10)
            self.assertFalse(r.accepted)
            np.testing.assert_array_equal(before, c.d.qpos)
        goal = {"x": 194, "y": -50, "z": 170, "duration": 1.4}
        first = steer(c, "reach", arm="right", **goal)
        self.assertTrue(first.accepted, first.reason)
        second = steer(c, "reach", arm="left", **goal)
        minimum = np.inf
        for _ in range(1100):
            c.step_control()
            minimum = min(minimum, c.collision.clearance(c))
        print("Convergence accepted", second.accepted, "minimum clearance mm", minimum * 1000)
        self.assertGreater(minimum, 0)
        self.assertGreater(np.linalg.norm(tcp(c, "left") - tcp(c, "right")), 70)

    def test_motor_rate_limits_and_environment(self):
        c = self.cell
        # TCP above the plane, but the downward fingertips would intersect it.
        for side in SIDES:
            result = steer(c, "reach", arm=side, x=float(tcp(c, side)[0]), y=-55, z=1)
            self.assertFalse(result.accepted)
        self.assertTrue(steer(c, "move", arm="right", x=85, y=-100, z=170, duration=1.2).accepted)
        previous = c.wbc.acceleration.copy()
        for i in range(750):
            if i == 240:
                self.assertTrue(
                    steer(c, "amend", arm="right", delta_position_mm=[0, 10, 0]).accepted
                )
            c.step_control()
            self.assertIsNone(c.error)
            w = c.wbc
            self.assertLessEqual(abs(w.velocity[5:]).max(), w.vmax + 1e-6)
            self.assertLessEqual(abs(w.acceleration[5:]).max(), w.amax + 1e-6)
            self.assertLessEqual(abs(w.acceleration[5:] - previous[5:]).max() / w.dt, w.jmax + 1e-5)
            previous = w.acceleration.copy()

    def test_explicit_turns(self):
        c = self.cell
        for side in SIDES:
            c.reset()
            start = tcp(c, side)
            c.start([{"op": "move", "arm": side, **dict(zip("xyz", start)), "yaw": 720}])
            history = []
            for _ in range(5500):
                history.append(c.wbc.pose(c, side)[5])
                if not c.busy:
                    break
                c.step_control()
            self.assertFalse(c.busy)
            self.assertIsNone(c.error)
            angle = np.degrees(np.unwrap(np.radians(history)))
            self.assertAlmostEqual(angle[-1] - angle[0], 720, delta=1)
            np.testing.assert_allclose(tcp(c, side), start, atol=1.0)

    def test_two_turns(self):
        c = self.c
        start = tcp(c, "right")
        c.start([{"op": "move", **dict(zip("xyz", start)), "yaw": 720}])
        history = []
        for _ in range(4000):
            history.append(c.motion_state()["orientation_deg"][2])
            if not c.busy:
                break
            c.step_control()
        self.assertFalse(c.busy)
        self.assertIsNone(c.error)
        angle = np.degrees(np.unwrap(np.radians(history)))
        self.assertAlmostEqual(angle[-1] - angle[0], 720, delta=1)
        np.testing.assert_allclose(tcp(c, "right"), start, atol=1)


if __name__ == "__main__":
    unittest.main()
