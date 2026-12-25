"""External loads are injected only in tests, through object wrenches."""

import unittest

from execution import State
from wet_cell import WetCell


class Reflex(unittest.TestCase):
    def setUp(self):
        c = self.c = WetCell()
        c.start([{"op": "pick", "object": "bottle"}])
        while c.busy:
            c.advance(5)
        c.advance(400)
        self.assertTrue(c.grasp().stable)

    def pulse(self, axis, mag, ticks):
        c = self.c
        load = c.bodies["bottle"].xfrc_applied
        before = c.gripper.reflexes
        baseline = c.touch["right"].force.sum()
        peak = 0
        try:
            load[axis] = mag
            for _ in range(ticks):
                c.step_control()
                peak = max(c.gripper.boost, peak)
        finally:
            load[:] = 0
        self.assertGreater(c.gripper.reflexes, before)
        self.assertGreater(peak, 0)
        if not c.busy:
            c.advance(60 - ticks)
            self.assertGreater(c.touch["right"].force.sum(), baseline)
        self.assertEqual(c.held, "bottle")

    def test_loads(self):
        c = self.c
        for mag, ticks in ((1, 10), (2, 20), (4, 40), (6, 20)):
            for axis in range(3):
                for sign in (1, -1):
                    with self.subTest(axis=axis, mag=mag * sign):
                        self.pulse(axis, mag * sign, ticks)
                        c.advance(250 - 60 + ticks)
                        self.assertTrue(c.grasp().stable)
        self.assertNotIn("grasp_lost", [e.kind for e in c.drain_events()])

    def test_motion_lock(self):
        c = self.c
        c.start([{"op": "reach", "x": 110, "y": -85, "z": 155, "duration": 1.8}])
        c.advance(10)
        group = c.skills.arbiter
        rev = group.revision("motion")
        locks = group.locks.copy()
        self.pulse(1, 4, 20)
        self.assertTrue(c.busy)
        self.assertEqual(group.locks, locks)
        self.assertEqual(group.revision("motion"), rev)
        self.assertLess(c.gripper.speed, 1)
        c.advance(1800)
        self.assertIsNone(c.error)
        self.assertEqual(c.held, "bottle")
        self.assertFalse(c.busy)

    def test_overload(self):
        c = self.c
        c.bodies["bottle"].xfrc_applied[0] = 60
        c.advance(150)
        self.assertEqual(c.phase, State.FAULT)
        self.assertIn("grasp_lost", [e.kind for e in c.drain_events()])
        self.assertIsNone(c.held)
        self.assertFalse(c.d.xfrc_applied.any())


if __name__ == "__main__":
    unittest.main()
