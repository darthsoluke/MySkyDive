"""Cross-check fast tactile observations with MuJoCo's scalar contact API."""

import unittest

import mujoco as mj
import numpy as np
from joint_map import FINGERS
from wet_cell import WetCell


class TactileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = WetCell()

    def test_empty_tare(self):
        c = self.cell
        c.reset()
        for _ in range(200):
            c.step_control()
        for side, t in c.touch.items():
            self.assertGreater(np.linalg.norm(t.raw[:3]), 10)
            self.assertLessEqual(np.linalg.norm(t.wrench[:3]), 0.1)
            self.assertLessEqual(np.linalg.norm(t.wrench[3:]), 0.01)
            self.assertFalse(t.opposed)
            print(side, "empty tare N/Nm", t.wrench.round(5))

    def test_lifted_load(self):
        c = self.cell
        for key in ("bottle", "jar", "cube"):
            with self.subTest(key=key):
                c.reset()
                c.start([{"op": "pick", "object": key}])
                for _ in range(5000):
                    if not c.busy:
                        break
                    c.step_control()
                self.assertFalse(c.busy)
                self.assertEqual(c.held, key, c.error)
                t = c.touch["right"]
                self.assertTrue(t.opposed)
                self.assertEqual(t.key, key)
                theoretical = c.m.body_mass[c.bodies[key].id] * np.linalg.norm(c.m.opt.gravity)
                measured = []
                for _ in range(200):
                    c.step_control()
                    measured.append([t.wrench[2], t.support])
                print(
                    key, "weight, wrist, finger support N", theoretical, *np.mean(measured, axis=0)
                )
                np.testing.assert_allclose(np.mean(measured, axis=0), theoretical, rtol=0.05)
                self.assertEqual(c.held, key)
                self.check_contacts(c, t)

    def check_contacts(self, c, t):
        count = 0
        w = np.zeros(6)
        total = np.zeros((5, 3))
        xyz = np.zeros_like(total)
        torque = np.zeros(c.m.nv)
        jac = np.zeros((3, c.m.nv))
        for i, contact in enumerate(c.d.contact):
            a, b = contact.geom
            if c._geom_item.get(a) == t.key:
                g, sign = b, -1
            elif c._geom_item.get(b) == t.key:
                g, sign = a, 1
            else:
                continue
            mj.mj_contactForce(c.m, c.d, i, w)
            if w[0] <= 0:
                continue
            count += 1
            name = c.m.geom(g).name
            side, finger, part = name.split("_", 2)
            self.assertEqual(side, "right")
            j = FINGERS.index(finger)
            kind = {"elastomer": 0, "DP": 1}.get(part, 2)
            total[j, kind] += w[0]
            xyz[j] += sign * (w[:3] @ contact.frame.reshape(3, 3))
            mj.mj_jac(c.m, c.d, jac, None, contact.pos, c.m.geom_bodyid[g])
            torque += sign * w[0] * (contact.frame[:3] @ jac)
        np.testing.assert_allclose(t.components, total, atol=1e-9)
        np.testing.assert_allclose(t.force, total.sum(1), atol=1e-9)
        np.testing.assert_allclose(t.xyz, xyz, atol=1e-9)
        np.testing.assert_allclose(t.torque, torque[c.jmap.side("right").hand.qvel], atol=1e-9)
        self.assertGreater(t.components[:, 0].sum(), 0.05)
        self.assertGreater(t.components[:, 1].sum(), 0.05)
        self.assertEqual(t.points, count)
        self.assertLessEqual(c.contact_count, len(FINGERS))
        self.assertEqual(c.contact_count, np.count_nonzero(t.force > 0.05))


if __name__ == "__main__":
    unittest.main()
