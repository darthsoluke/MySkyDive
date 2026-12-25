"""Control-side handoff tests. No Qt, network or physical devices."""

import unittest
from dataclasses import replace

from execution import ActionCandidate, ExecutionCommand, HaltReason, HaltRequest, State
from lookahead import Lookahead
from wet_cell import WetCell


class GuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = WetCell()

    def setUp(self):
        self.c = self.cell
        self.c.reset()
        self.c.submit(ExecutionCommand(({"op": "wait", "seconds": 1},), self.c.epoch + 1, "test"))
        self.c.advance(100)
        self.pred = Lookahead.predict(self.c.snapshot())
        self.cmd = ExecutionCommand(({"op": "wait", "seconds": 0.1},), self.c.epoch, "test", 2)
        self.candidate = ActionCandidate(self.cmd, 1, self.c.scene_revision, self.pred)

    def test_handoff(self):
        self.assertTrue(self.c.commit_candidate(self.candidate).accepted)
        self.c.advance(350)
        self.assertEqual(self.c.action_id, 1)
        self.c.advance(60)
        rows = self.c.drain_events()
        finish = next(e for e in rows if e.kind == "action_finished")
        start = next(e for e in rows if e.kind == "action_started" and e.action_id == 2)
        self.assertLessEqual(start.seq - finish.seq, 2)
        self.assertGreaterEqual(start.seq, finish.seq)
        self.assertEqual(sum(e.kind == "prefetch_hit" for e in rows), 1)
        self.assertFalse(self.c.commit_candidate(self.candidate).accepted)

    def test_guard_boundaries(self):
        self.c.advance(401)
        s = self.c.snapshot()
        self.assertEqual(s.execution.state, State.COMPLETED)

        def ok(snapshot):
            return Lookahead.validate(self.candidate, snapshot).accepted

        self.assertTrue(ok(s))
        for k, v in [
            ("session_id", "other"),
            ("epoch", 0),
            ("scene_revision", s.scene_revision + 1),
            ("measurements", ({},)),
            ("grasp", replace(s.grasp, object_id="jar", stable=True)),
            ("execution", replace(s.execution, action_id=3)),
            ("execution", replace(s.execution, error="failed")),
        ]:
            self.assertFalse(ok(replace(s, **{k: v})), k)
        for field, limit in [
            ("base_center_mm", 10),
            ("tcp_mm", 5),
            ("orientation_deg", 3),
            ("yaw", 2),
        ]:
            for extra in (0, 0.1):
                r = dict(s.robot)
                if field == "yaw":
                    r["body"] = {**r["body"], "yaw": limit + extra}
                else:
                    r[field] = list(
                        {
                            "base_center_mm": self.pred.base,
                            "tcp_mm": self.pred.tcp,
                            "orientation_deg": self.pred.orientation,
                        }[field]
                    )
                    r[field][0] += limit + extra
                self.assertEqual(ok(replace(s, robot=r)), not extra, field)

    def test_rejection_on_actual_change(self):
        for change in ("scene", "base", "measurement"):
            self.setUp()
            self.assertTrue(self.c.commit_candidate(self.candidate).accepted)
            if change == "scene":
                self.c.scene_revision += 1
            if change == "base":
                self.c.body_axes[0] += 11
            if change == "measurement":
                self.c.results.append({"value": 12})
            self.c.advance(410)
            self.assertFalse(self.c.busy)
            self.assertIn("prefetch_discarded", [e.kind for e in self.c.drain_events()])

    def test_irreversible_and_contact_barriers(self):
        s = self.c.snapshot()
        for op in (
            "pick",
            "weigh",
            "optical",
            "fold",
            "unfold",
            "twist",
            "scramble",
            "throw",
            "hand",
            "open",
            "drop",
            "place",
            "interact",
            "spin",
            "transfer",
            "close",
            "grip",
        ):
            bad = replace(s, execution=replace(s.execution, active_action={"op": op}))
            self.assertIsNone(Lookahead.predict(bad))
            cmd = replace(self.cmd, plan=({"op": op},))
            self.assertFalse(self.c.commit_candidate(replace(self.candidate, command=cmd)).accepted)
        self.assertFalse(Lookahead.safe([], None))
        self.assertFalse(Lookahead.safe([{"op": "move"}], "bottle"))

    def test_cancel_at_last_tick(self):
        self.c.commit_candidate(self.candidate)
        self.c.advance(400)
        self.c.request_halt(HaltRequest(self.c.epoch + 1, HaltReason.STOP))
        self.c.advance(50)
        self.assertEqual(self.c.phase, State.STOPPED)
        self.assertEqual(self.c.action_id, 1)

    def test_measurement_barrier(self):
        for op in ("weigh", "optical"):
            self.c.reset()
            self.c.start([{"op": op, "object": "jar"}])
            for _ in range(6000):
                if self.c.measuring:
                    break
                self.c.step_control()
            self.assertEqual(self.c.measuring, op)
            self.c.advance(249)
            self.assertFalse(self.c.results)
            self.assertIsNone(Lookahead.predict(self.c.snapshot()))
            self.c.step_control()
            self.assertEqual(self.c.results[0]["samples"], 250)

    def test_timing(self):
        self.assertTrue(Lookahead.schedule(self.pred, [1]))
        self.assertFalse(Lookahead.schedule(self.pred, [0.01]))
        self.assertFalse(Lookahead.schedule(replace(self.pred, remaining_s=8.1), [25]))


if __name__ == "__main__":
    unittest.main()
