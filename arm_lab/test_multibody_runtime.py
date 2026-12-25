"""Physical dry-station collision and wall-clock checks in the actual C process."""

import time
import unittest
from dataclasses import replace

import mujoco as mj
import numpy as np
from collision_guard import ContactPermission
from execution import State
from free_motion import _smooth
from mobility import BASE, NavigationFootprint, _Floor
from robot_backend import SimulationBackend
from sharpa_control import pinch
from test_robot_runtime import wait
from wet_cell import WetCell


class DryStationTests(unittest.TestCase):
    def setUp(self):
        self.c = WetCell()

    def test_passive_body_jacobians(self):
        c = self.c
        for name in (
            "marker",
            "oven_2_door",
            "dry_bench_4_top",
            "button",
            "dial",
            "trolley",
            "axle_0",
        ):
            b = c.d.body(name)
            self.assertFalse(c.wbc._point(c, b.id, b.xpos).any(), name)
        arm = c.jmap.side("right")
        np.testing.assert_allclose(
            c.wbc._point(c, arm.wrist_body, c.d.site(arm.tcp_site).xpos),
            c.wbc.jacobian(c, "right")[:3],
            atol=1e-9,
        )

    def test_navigation_and_pull(self):
        c = self.c
        m, d = c.m, c.d
        # Initialise only the robot, at a feasible stance in front of the drawer.
        base = np.array([-1810.0, -278.0])
        self.assertTrue(_Floor(c.obstacles, BASE).clear(base))
        c.body_axes[:5] = [*list(base - BASE), -90, 180, 25]
        c.mount()
        arm = c.jmap.side("right")

        def solve(x, z):
            return c.wbc.solve(c, "right", np.array([x, -107, z, 0.0, 0.0, -90]))

        fingers = pinch(14)
        fingers[5:9] = np.radians([27, 0, 15, 4])
        c.hands["right"].ctrl = fingers
        d.qpos[arm.hand.qpos] = c.hands["right"].ctrl
        d.qpos[arm.arm.qpos] = d.ctrl[arm.arm.ctrl] = solve(-2492, 105)
        mj.mj_forward(m, d)
        c.advance(100)
        guard = c.collision
        guard.check(c, "right", solve(-2492, 25))
        # The actual counter still blocks a sweep through solid material.
        with self.assertRaises(ValueError):
            guard.check(c, "right", solve(-2590, 125))
        permit = ContactPermission(
            "right",
            ("right_index_DP",),
            "dry_bench_4_top",
            "handle",
            (1.0, 0.0, 0.0),
            8.0,
            c.seq + 1500,
        )
        with self.assertRaises(ValueError):
            guard.authorize(c, replace(permit, target_part="pull"))
        with self.assertRaises(ValueError):
            guard.authorize(c, replace(permit, arm="left"))
        guard.authorize(c, permit)
        guard._pairs(c)
        pairs = set(zip(*guard.pairs["right"]))
        finger = m.geom("right_index_DP").id
        self.assertNotIn((finger, m.geom("handle").id), pairs)
        self.assertIn((finger, m.geom("face").id), pairs)
        self.assertIn((m.geom("right_thumb_DP").id, m.geom("handle").id), pairs)
        stop = np.array([-2050.0, -65.0])
        self.assertTrue(_Floor(c.obstacles, base).clear(stop))
        initial = c.scene_revision
        self.assertTrue(any(isinstance(box, NavigationFootprint) for box in c.obstacles))
        for i in range(250):
            d.ctrl[arm.arm.ctrl] = solve(-2492, 105 - 80 * _smooth((i + 1) / 250))
            c.step_control()
        for i in range(1000):
            d.ctrl[arm.arm.ctrl] = solve(-2492 + 285 * _smooth((i + 1) / 1000), 25)
            c.step_control()
        self.assertIsNone(c.error)
        self.assertGreater(d.joint("drawer_x").qpos[0], 0.25)
        self.assertGreater(c.scene_revision, initial)
        self.assertFalse(_Floor(c.obstacles, base).clear(stop))
        self.assertTrue(_Floor(c.obstacles, base).clear(base))
        c.advance(250)
        self.assertNotIn("right", guard.allowed)


class ProcessTests(unittest.TestCase):
    def test_control_and_handoff(self):
        with SimulationBackend() as b:
            inventory = tuple(row["id"] for row in b.latest().objects)
            self.assertIn("marker", inventory)

            def pick():
                b.start([{"op": "pick", "object": "bottle"}])
                snap = wait(b, lambda s: s.execution.state == State.HOLDING)
                self.assertEqual(snap.grasp.owners, ("right",))
                self.assertIsNotNone(snap.physical_scene)
                self.assertEqual(tuple(row["id"] for row in snap.objects), inventory)
                self.assertTrue(next(row for row in snap.objects if row["id"] == "bottle")["held"])
                b.metrics(True)

            def report(label, owner):
                stats = b.metrics(True)
                print(label, stats, flush=True)
                self.assertGreater(stats["compute_ms"]["count"], 800)
                self.assertLessEqual(stats["compute_ms"]["p99"], 2)
                snap = b.latest()
                self.assertIsNone(snap.execution.error)
                self.assertEqual(snap.grasp.owners, (owner,))
                self.assertTrue(snap.grasp.stable)
                self.assertNotIn("grasp_lost", [e.kind for e in b.poll_events()])

            pick()
            time.sleep(2)
            report("M6 holding", "right")
            b.start([{"op": "drive", "x": 60, "y": 0}])
            for command in (
                {"op": "hold", "arm": "right"},
                {"op": "reach", "arm": "left", "x": 480, "y": -80, "z": 165, "duration": 1.8},
                {"op": "gaze", "head_pitch": 55},
            ):
                result = b.steer(command)
                self.assertTrue(result.accepted, result.reason)
            time.sleep(2.5)
            report("M6 concurrent", "right")
            np.testing.assert_allclose(b.latest().robot["left_tcp_mm"], [480, -80, 165], atol=2.0)
            b.reset()
            pick()
            b.start([{"op": "handoff", "object": "bottle", "from": "right", "to": "left"}])
            wait(b, lambda s: not s.robot["busy"], 40)
            report("M6 handoff", "left")


if __name__ == "__main__":
    unittest.main()
