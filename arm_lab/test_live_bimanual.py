"""Offline Live capability negotiation, observation fences and the real simulator."""

import json
import subprocess
import unittest
from dataclasses import replace
from unittest.mock import Mock

from coordinator import Coordinator
from execution import ActionCandidate, ExecutionCommand, State
from live_context import LiveContext
from lookahead import Lookahead
from robot_backend import SimulationBackend
from test_live_bridge import PROGRAM, run
from test_robot_runtime import wait
from wet_cell import WetCell

HANDOFF = {"op": "handoff", "object": "bottle", "from": "right", "to": "left"}


def validate(plan):
    msg = {
        "id": 10,
        "op": "validate_plan",
        "objects": [{"id": "bottle"}, {"id": "station_c"}],
        "plan": plan,
    }
    p = subprocess.run(
        [str(PROGRAM), "lab"],
        input=json.dumps(msg) + "\n",
        capture_output=True,
        encoding="utf8",
        check=True,
        timeout=10,
    )
    return json.loads(p.stdout)


class LiveBimanual(unittest.TestCase):
    def test_contracts(self):
        default, dual = run(
            {"op": "live_providers"}, {"op": "live_providers", "capabilities": ["bimanual"]}
        )
        self.assertEqual(len(default["tools"]), 11)
        self.assertEqual(set(dual["tools"]) - set(default["tools"]), {"move", "handoff"})
        self.assertEqual(dual["capabilities"], ["bimanual"])
        plan = [
            {"op": "pick", "object": "bottle", "strategy": "wrap", "arm": "right"},
            HANDOFF,
            {"op": "reach", "arm": "left", "x": 250, "y": -80, "z": 180},
            {"op": "move", "arm": "left", "x": 200, "y": -60, "z": 155, "yaw": 15},
        ]
        self.assertEqual(validate(plan)["plan"], plan)
        self.assertEqual(validate([HANDOFF | {"to": "right"}])["type"], "error")
        self.assertEqual(
            validate([{"op": "pick", "object": "bottle"}])["plan"],
            [{"op": "pick", "object": "bottle"}],
        )

    def test_grasp_fence(self):
        c = WetCell()
        self.assertTrue(
            c.submit(
                ExecutionCommand(({"op": "wait", "seconds": 1.0},), c.epoch + 1, "test")
            ).accepted
        )
        c.advance(100)
        frame = c.snapshot()
        ctx = LiveContext(Mock(latest=c.snapshot), Mock(epoch=0), None, None)
        ctx.connect(1)
        ctx.publish(frame)
        with self.assertRaises(ValueError):
            ctx.dispatch(
                dict(
                    ctx.header(),
                    name="handoff",
                    arguments={k: v for k, v in HANDOFF.items() if k != "op"},
                    call_id="legacy",
                )
            )
        ctx.connect(2, ["bimanual"])
        ctx.publish(frame)
        old = dict(ctx.header(), name="report", arguments={"text": "stale"}, call_id="late")
        predicted = Lookahead.predict(frame)
        self.assertIsNotNone(predicted)
        candidate = ActionCandidate(
            ExecutionCommand(({"op": "wait", "seconds": 0.2},), frame.epoch, "test", 2),
            1,
            frame.scene_revision,
            predicted,
        )
        ended = replace(frame, execution=replace(frame.execution, state=State.COMPLETED))
        self.assertTrue(Lookahead.validate(candidate, ended).accepted)
        c.gripper.revision += 1
        self.assertFalse(Lookahead.validate(candidate, replace(ended, grasp=c.grasp())).accepted)
        with self.assertRaises(ValueError):
            ctx.dispatch(old)
        self.assertIsNotNone(ctx.publish(c.snapshot()))

    def test_hold_resume_and_place(self):
        with SimulationBackend() as b:
            ctx = LiveContext(b, Coordinator(b, Mock(), Mock(), Mock()), Mock(), Mock())
            ctx.connect(1, ["bimanual"])

            def call(cid, op, **args):
                ctx.publish(b.latest())
                return ctx.dispatch(dict(ctx.header(), call_id=cid, name=op, arguments=args))

            def finished():
                f = wait(b, lambda s: not s.robot["busy"], timeout=40)
                self.assertIsNone(f.execution.error)
                return f

            b.start(validate([{"op": "pick", "arm": "right", "object": "bottle"}])["plan"])
            self.assertEqual(finished().grasp.owners, ("right",))
            self.assertTrue(call("transfer", **HANDOFF)["accepted"])
            dual = wait(
                b,
                lambda s: s.grasp.transfer_phase == "LoadTransfer" or s.execution.error,
                timeout=40,
            )
            self.assertEqual(set(dual.grasp.owners), {"right", "left"}, dual.execution.error)
            self.assertTrue(call("pause", "hold")["accepted"])
            settled = finished()
            self.assertEqual(set(settled.grasp.owners), {"right", "left"})
            state = call("observe", "observe")
            self.assertEqual(state["grasp_revision"], settled.grasp.revision)
            self.assertFalse(state["handoff"]["release_permitted"])
            for side in ("left", "right"):
                self.assertTrue(
                    {"contacts", "support_ratio", "slip_risk"} <= state["handoff"][side].keys()
                )
            self.assertTrue(call("continue", **HANDOFF)["accepted"])
            self.assertEqual(finished().grasp.owners, ("left",))
            b.start(
                validate([{"op": "transfer", "object": "bottle", "target": "station_c"}])["plan"]
            )
            placed = finished()
            self.assertFalse(placed.grasp.owners)
            self.assertEqual(
                next(row for row in placed.objects if row["id"] == "station_c")["occupied_by"],
                "bottle",
            )
            self.assertNotIn("grasp_lost", [e.kind for e in b.poll_events()])


if __name__ == "__main__":
    unittest.main()
