"""Phase-by-phase handoff interruption and release interlock tests."""

import unittest
from types import SimpleNamespace

import numpy as np
from execution import State
from intent_arbiter import resources
from wet_cell import WetCell

ACTION = {"op": "handoff", "object": "bottle", "from": "right", "to": "left"}
PHASES = (
    "MoveToExchange",
    "ReceiverApproach",
    "DualSupport",
    "LoadTransfer",
    "SourceUnload",
    "ReceiverStable",
)


class HandoffInterruptions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = WetCell()

    def setUp(self):
        self.c.reset()

    def until(self, predicate):
        c = self.c
        for _ in range(8000):
            if c.error:
                self.fail((c.error, c.status))
            if predicate():
                return
            c.step_control()
        self.fail(c.status)

    def start(self):
        c = self.c
        c.start([{"op": "pick", "object": "bottle"}])
        self.until(lambda: not c.busy)
        c.start([ACTION])
        self.assertEqual(
            set(resources(ACTION)), {"right_hand", "left_hand", "right_arm", "left_arm", "torso"}
        )
        self.assertTrue(set(resources(ACTION)) <= c.skills.arbiter.locks.keys())

    def finish(self):
        c = self.c
        self.until(lambda: not c.busy)
        self.assertIsNone(c.error)
        self.assertEqual(c.grasp().owners, ("left",))
        self.assertTrue(c.grasp().stable)
        self.assertEqual(c.held, "bottle")
        self.assertNotIn("grasp_lost", [e.kind for e in c.drain_events()])

    def interrupt(self, op):
        self.start()
        c = self.c
        for phase in PHASES:
            self.until(lambda phase=phase: c.grasp().transfer_phase == phase)
            c.advance(5)
            g = c.grasp()
            self.assertEqual(g.transfer_phase, phase)
            transfer = c.handoff
            if phase not in ("SourceUnload", "ReceiverStable"):
                self.assertFalse(transfer.release_permitted)
                self.assertIn("right", g.owners)
            if phase in ("DualSupport", "LoadTransfer"):
                self.assertEqual(g.owners, ("right", "left"))
            if phase == "ReceiverStable":
                self.assertEqual(g.owners, ("left",))
            stale = c.skills.envelope(ACTION)
            tick = c.seq
            self.assertTrue(c.steer(c.skills.envelope({"op": op})).accepted)
            self.assertLessEqual(c.seq - tick, 2)
            self.assertFalse(c.busy)
            self.assertEqual(c.phase, State.STOPPED if op == "stop" else State.HOLDING)
            ctrl = c.d.ctrl.copy()
            c.advance(12)
            np.testing.assert_array_equal(c.d.ctrl, ctrl)
            self.assertFalse(c.steer(stale).accepted)
            self.assertFalse(
                c.steer(
                    c.skills.envelope({"op": "request_release", "target_id": "tracking_tray"})
                ).accepted
            )
            self.assertEqual(c.held, "bottle")
            self.assertIs(c.handoff, transfer)
            self.assertEqual(c.grasp().owners, g.owners)
            self.assertEqual(c.grasp().transfer_phase, phase)
            c.start([ACTION])
        self.finish()

    def test_hold(self):
        self.interrupt("hold")

    def test_stop(self):
        self.interrupt("stop")

    def test_receiver_perturbation(self):
        self.start()
        c = self.c
        thumb = c.m.geom_bodyid[c.jmap.side("left").tips[0]]
        for phase in PHASES:
            self.until(lambda phase=phase: c.grasp().transfer_phase == phase)
            force = c.d.xfrc_applied[thumb]
            peak = 0.0
            try:
                force[1] = 2.0
                for _ in range(10):
                    c.step_control()
                    peak = max(peak, c.touch["left"].risk)
            finally:
                force[:] = 0
            if phase in ("DualSupport", "LoadTransfer", "SourceUnload", "ReceiverStable"):
                self.assertGreater(peak, 0.35, phase)
            self.assertEqual(c.held, "bottle")
            if phase not in ("SourceUnload", "ReceiverStable"):
                self.assertFalse(c.handoff.release_permitted)
        self.finish()

    def test_no_release_from_horizontal_force(self):
        c = self.c
        hand = SimpleNamespace(
            key="bottle", opposed=True, risk=0.0, support=0.0, force=np.full(5, 10.0)
        )
        skill = SimpleNamespace(
            key="bottle",
            source="right",
            receiver="left",
            owners=("right", "left"),
            phase="LoadTransfer",
            revision=3,
            stable_ticks=25,
            load_ticks=50,
            tilt_deg=1.0,
            support_ratio=1.0,
        )
        simulated = SimpleNamespace(
            held="bottle",
            handoff=skill,
            gripper=SimpleNamespace(side="right", revision=3),
            m=c.m,
            bodies=c.bodies,
            touch={"left": hand},
        )
        guard = c.guard.release
        args = (simulated, "bottle", "right", "left", 3)
        with self.assertRaises(ValueError):
            guard.check_handoff(*args)
        hand.support = c.m.body_mass[c.bodies["bottle"].id] * 9.81
        guard.check_handoff(*args)
        for obj, field, bad in (
            (hand, "support", 0.94 * hand.support),
            (skill, "support_ratio", 0.94),
            (skill, "stable_ticks", 24),
            (skill, "load_ticks", 49),
            (hand, "risk", 1.0),
            (hand, "opposed", False),
            (hand, "key", "jar"),
            (skill, "tilt_deg", 6.0),
            (skill, "phase", "DualSupport"),
            (skill, "revision", 4),
            (skill, "receiver", "right"),
            (skill, "owners", ("right",)),
        ):
            old = getattr(obj, field)
            setattr(obj, field, bad)
            with self.subTest(field=field), self.assertRaises(ValueError):
                guard.check_handoff(*args)
            setattr(obj, field, old)


if __name__ == "__main__":
    unittest.main()
