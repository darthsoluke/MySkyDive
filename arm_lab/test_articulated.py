"""Move only Wave position actuators after initial setup, never furniture joints."""

import unittest

import mujoco as mj
import numpy as np
from articulated import CART, DOOR, DRAWER
from free_motion import _smooth
from g1 import rz
from mobility import BASE
from sharpa_control import pinch
from wet_cell import WetCell


class Mechanisms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = WetCell()

    def park(self, base, start, lift=400, waist=0):
        c = self.cell
        c.reset()
        c.body_axes[:5] = [*list(base - BASE), -90, lift, waist]
        c.mount()
        self.a = c.jmap.side("right")
        self.idx = self.a.arm.ctrl
        c.d.qpos[self.a.arm.qpos] = c.d.ctrl[self.idx] = self.solve(start)
        pose = pinch(14)
        pose[5:9] = np.radians([27, 0, 15, 4])
        h = self.a.hand
        c.d.qpos[h.qpos] = c.d.ctrl[h.ctrl] = np.clip(pose, *c.m.actuator_ctrlrange[h.ctrl].T)
        mj.mj_forward(c.m, c.d)
        c.advance(150)
        return c

    def solve(self, point):
        return self.cell.wbc.solve(self.cell, "right", np.r_[point, 0.0, 0.0, -90.0])

    def tick(self, point):
        c = self.cell
        c.d.ctrl[self.idx] = self.solve(point)
        c.step_control()
        if c.error:
            self.fail(c.error)

    def test_patch_aggregation(self):
        c = self.cell
        c.reset()
        self.assertTrue(c.contacts.touching(DRAWER, "marker"))
        c.advance(150)
        graph = c.contacts
        edges = graph.between(DRAWER, "marker")
        self.assertEqual(len(edges), 1)
        edge = edges[0]
        self.assertEqual((edge.geom_a, edge.geom_b), ("bottom", "marker_grip"))
        self.assertGreater(edge.points, 1)
        self.assertGreater(edge.age_ticks, 100)
        mass = c.m.body_mass[c.m.body("marker").id]
        self.assertAlmostEqual(edge.force_n[2], mass * 9.81, delta=0.002)
        reverse = graph.between("marker", DRAWER)[0]
        np.testing.assert_allclose(reverse.force_n, -np.asarray(edge.force_n), atol=1e-9)
        np.testing.assert_allclose(edge.impulse_ns, np.array(edge.force_n) * c.m.opt.timestep)
        self.assertEqual(len(graph.edges), len({(e.geom_a, e.geom_b) for e in graph.edges}))

    def test_drawer_friction(self):
        def pull(distance=115, height=25):
            p = np.array([-2492.0, -107.0, height + 80])
            c = self.park(np.array([-1810.0, -278.0]), p, 180, 25)
            start = c.d.body("marker").xpos[0]
            revision = c.contacts.contact_revision
            old = c.mechanisms.footprints()[0]
            touched = False
            for goal, n in (
                (p - [0, 0, 80], 250),
                (p + [distance, 0, -80], 650),
                (p + [distance, 0, 20], 220),
            ):
                for i in range(n):
                    self.tick(p + (goal - p) * _smooth((i + 1) / n))
                    if not touched and c.contacts.touching("right_index_DP", DRAWER):
                        finger = c.contacts.between("right_index_DP", DRAWER)
                        floor = c.contacts.between(DRAWER, "marker")
                        touched = any(
                            edge.geom_b == "handle" and edge.force_n[0] > 0 for edge in finger
                        ) and bool(floor)
                p = goal
            c.advance(200)
            travel = c.mechanisms.state()[DRAWER]["position_mm"]
            if distance and height == 25:
                self.assertTrue(touched)
                self.assertGreater(c.contacts.contact_revision, revision)
                self.assertGreater(c.mechanisms.mechanism_revision, 0)
                self.assertAlmostEqual(c.mechanisms.footprints()[0][2] - old[2], travel, delta=1)
            return travel, 1000 * (c.d.body("marker").xpos[0] - start)

        m = self.cell.m
        ids = [m.geom(name).id for name in ("bottom", "marker_grip")]
        original = m.geom_friction[ids].copy()
        try:
            normal, carried = pull()
            self.assertGreater(normal, 90)
            self.assertAlmostEqual(carried, normal, delta=2)
            miss, _ = pull(height=75)
            self.assertLess(abs(miss), 1)
            m.geom_friction[ids, 0] = 0.0001
            low, slipped = pull()
            print("drawer / marker mm, normal vs low friction", normal, carried, low, slipped)
            self.assertAlmostEqual(low, normal, delta=2)
            self.assertLess(abs(slipped), 5)
        finally:
            m.geom_friction[ids] = original

    def test_button(self):
        c = self.park(np.array([-2100.0, -123.0]), [-2615, 48, 300])
        a = c.mechanisms
        rest = a.state()["button"]["position_mm"]
        self.assertAlmostEqual(rest, 0.018 * 9.81 / 0.55, delta=0.01)
        for cycle in (1, 2):
            max_stroke = 0.0
            for i in range(480):
                t = min(1.0, i / 200, (479 - i) / 200)
                self.tick([-2615, 48, 300 - 41 * _smooth(t)])
                stroke = a.state()["button"]["position_mm"]
                max_stroke = max(stroke, max_stroke)
                if stroke >= 5:
                    self.assertTrue(a.pressed)
                if stroke <= 1.5:
                    self.assertFalse(a.pressed)
                if i == 250:
                    self.assertTrue(c.contacts.touching("right_index_DP", "button"))
            self.assertGreater(max_stroke, 5.0)
            self.assertLess(max_stroke, 8.5)
            self.assertEqual(a.activations, cycle)
            self.assertEqual(a.power, cycle == 1)
            self.assertFalse(a.pressed)

    def test_hinge(self):
        def point(a, h):
            return ([-2615, 1105, 430] + rz(a) @ [81, -555, 0]) + [30.3, -40.0, 34 + h]

        c = self.park(np.array([-1990.0, 337.0]), point(0, 65), 550)
        for phase, n in enumerate((200, 950, 220)):
            for i in range(n):
                u = _smooth((i + 1) / n)
                self.tick(point((0, 0.35 * u, 0.35)[phase], (65 * (1 - u), 0, 65 * u)[phase]))
        c.advance(120)
        angle = c.mechanisms.state()[DOOR]["angle_deg"]
        self.assertGreater(angle, 20)
        self.assertLess(angle, 25)
        self.assertAlmostEqual(angle, np.degrees(c.d.joint("door_z").qpos[0]))

    def test_dial(self):
        def point(a, h):
            return [-2635.7, 165.6, 284 + h] + rz(a) @ [22, 0, 0]

        c = self.park(np.array([-2100.0, -8.0]), point(-1.08, 50))
        for phase, n in enumerate((180, 600, 180)):
            for i in range(n):
                u = _smooth((i + 1) / n)
                self.tick(
                    point((-1.08, -1.08 + 1.86 * u, 0.78)[phase], (50 * (1 - u), 0, 50 * u)[phase])
                )
        c.advance(100)
        angle = c.mechanisms.state()["dial"]["angle_deg"]
        self.assertGreater(angle, 65)
        self.assertLess(angle, 90)
        self.assertAlmostEqual(angle, np.degrees(c.d.joint("dial_z").qpos[0]))

    def test_trolley(self):
        start = np.array([-2654.7, -1400.0, 302.0])
        c = self.park(np.array([-2100.0, -1510.0]), start, 390)
        touched = False
        for phase, n in enumerate((230, 580, 190)):
            for i in range(n):
                u = _smooth((i + 1) / n)
                self.tick(
                    start + [0, (0, 165 * u, 165)[phase], (-70 * u, -70, -70 * (1 - u))[phase]]
                )
                touched |= c.contacts.touching("right_index_MP", CART)
        c.advance(200)
        state = c.mechanisms.state()[CART]
        print("travel and wheel mm", state)
        self.assertTrue(touched)
        self.assertGreater(state["position_mm"], 100)
        self.assertLess(state["position_mm"], 170.5)
        self.assertTrue(state["rolling_consistent"])
        self.assertLess(state["rolling_error_mm"], 2)


if __name__ == "__main__":
    unittest.main()
