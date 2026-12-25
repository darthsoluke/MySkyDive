import unittest

import numpy as np
from articulated import DRAWER
from test_primitives import action, execute
from test_whole_body_control import steer
from wet_cell import WetCell


class InterruptTests(unittest.TestCase):
    def setUp(self):
        self.c = WetCell()

    def start(self):
        c = self.c
        c.start([action("slide", DRAWER)])
        for _ in range(10000):
            if c.primitive.stage == "Execute" and c.mechanisms.drawer.qpos[0] > 0.06:
                break
            c.step_control()
        self.assertTrue(c.busy, c.error)
        self.assertIn("right", c.collision.allowed)

    def test_stop_and_resume(self):
        c = self.c
        self.start()
        pos = c.tcp
        before = c.seq
        self.assertTrue(steer(c, "stop").accepted)
        c.advance(2)
        self.assertFalse(c.busy)
        self.assertLessEqual(c.seq - before, 2)
        self.assertFalse(c.collision.allowed)
        self.assertLess(np.linalg.norm(c.tcp - pos), 5.0)
        c.advance(180)
        start = c.mechanisms.drawer.qpos[0]
        self.assertLess(start, 0.16)
        execute(c, action("slide", DRAWER))
        self.assertGreater(c.mechanisms.drawer.qpos[0], 0.26)

    def test_hold_and_amend(self):
        c = self.c
        self.start()
        old = c.skills.envelope(action("amend", DRAWER, delta_position_mm=[0, 1, 0]))
        self.assertTrue(c.steer(old).accepted)
        self.assertFalse(c.steer(old).accepted)
        self.assertFalse(steer(c, "amend", delta_position_mm=[121, 0, 0]).accepted)
        c.advance(30)
        self.assertAlmostEqual(c.primitive.offset[1], 1.0)
        self.assertTrue(steer(c, "hold").accepted)
        c.advance(80)
        self.assertFalse(c.busy)
        self.assertFalse(c.collision.allowed)
        self.assertFalse(c.steer(old).accepted)
        self.assertLess(c.mechanisms.drawer.qpos[0], 0.2)

    def test_force_and_loss(self):
        c = self.c
        execute(c, action("apply_wrench", "button", limit_n=0.3), expect=False)
        self.assertFalse(c.collision.allowed)
        self.assertFalse(c.mechanisms.power)
        self.assertTrue("力" in c.error)
        c.reset()
        self.start()
        self.assertTrue(steer(c, "amend", delta_position_mm=[0, 0, 70]).accepted)
        for _ in range(1500):
            c.step_control()
            if not c.busy:
                break
        self.assertEqual(c.primitive.stage, "LostContact", c.error)
        self.assertFalse(c.collision.allowed)


if __name__ == "__main__":
    unittest.main()
