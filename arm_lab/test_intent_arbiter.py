import unittest
from dataclasses import replace

import numpy as np
from intent_arbiter import ActionEnvelope, CommandSource, IntentArbiter, Priority
from wet_cell import WetCell


class Authority(unittest.TestCase):
    def test_ranks_and_atomicity(self):
        a = IntentArbiter()

        def cmd(group, source, locks):
            return ActionEnvelope.create(
                {"op": "stop" if source in (CommandSource.STOP, CommandSource.SAFETY) else "wait"},
                "s",
                4,
                2,
                a.revision(group),
                81,
                source=source,
                locks=locks,
            )

        def take(group, source, *locks):
            e = cmd(group, source, locks)
            a.acquire(e, group, "s", 4, 2, 81, locks)
            return e

        self.assertEqual([cmd("g", s, ()).priority for s in CommandSource], list(Priority))
        take("one", CommandSource.SKILL, "left_arm", "left_hand")
        old = a.locks.copy()
        with self.assertRaises(ValueError):
            take("two", CommandSource.PLANNER, "right_arm", "left_hand")
        self.assertEqual(old, a.locks)
        take("two", CommandSource.HUMAN, "right_arm", "left_hand")
        self.assertNotIn("left_arm", a.locks)
        with self.assertRaises(ValueError):
            take("low", CommandSource.LOOKAHEAD, "right_arm")
        take("guard", CommandSource.CONTACT, "right_arm")
        take("stop", CommandSource.STOP)
        self.assertFalse(a.locks)

    def test_stale(self):
        c = WetCell()
        cmd = c.skills.envelope({"op": "gaze", "head_yaw": 35})
        for stale in [
            replace(cmd, epoch=-1),
            replace(cmd, session_id="old"),
            replace(cmd, action_id=43),
            replace(cmd, revision=99),
            replace(cmd, expires_ns=1),
            replace(cmd, observation_seq=-102),
            replace(cmd, priority=Priority.P0_HARDWARE_SAFETY),
            replace(cmd, resources=("base",)),
        ]:
            self.assertFalse(c.steer(stale).accepted)
        self.assertTrue(c.steer(cmd).accepted)
        self.assertFalse(c.steer(cmd).accepted)
        self.assertFalse(c.steer(replace(cmd, command_id="late")).accepted)
        before = c.d.qpos.copy()
        self.assertTrue(c.steer(c.skills.envelope({"op": "stop"})).accepted)
        np.testing.assert_array_equal(before, c.d.qpos)
        self.assertFalse(c.skills.arbiter.locks)
        self.assertIsNone(c.skills.head)

    def test_100_overlapping(self):
        c = WetCell()
        c.start([{"op": "pick", "object": "bottle"}])
        while c.busy:
            c.advance(8)
        c.start([{"op": "drive", "x": 950, "y": 150}])
        c.advance(10)
        rev = c.skills.arbiter.revision("motion")
        for i in range(100):
            for cmd in [
                {"op": "gaze", "head_yaw": i % 40, "head_pitch": 40},
                {"op": "maintain_grasp"},
            ]:
                res = c.steer(c.skills.envelope(cmd))
                self.assertTrue(res.accepted, res.reason)
            c.advance(10)
            self.assertTrue(c.busy)
            self.assertEqual(c.held, "bottle")
            self.assertEqual(c.skills.arbiter.revision("motion"), rev)
        self.assertGreater(c.body_axes[0], 0)
        self.assertGreater(c.body_axes[6], 24)
        while c.busy:
            c.advance(8)
        np.testing.assert_allclose(c.body_axes[:2], [950, 150])
        self.assertEqual(c.held, "bottle")


if __name__ == "__main__":
    unittest.main()
