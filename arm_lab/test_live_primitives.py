"""Offline compiled CLI tests for System 1/2 physical_ops negotiation & dispatch."""

import json
import subprocess
import unittest
from unittest.mock import Mock

from articulated import DRAWER
from coordinator import Coordinator
from live_context import LiveContext
from robot_backend import SimulationBackend
from test_live_bridge import PROGRAM, run
from test_robot_runtime import wait


def validate(plan, objects=None):
    base = [
        {"id": "dry_bench_4_top"},
        {"id": "oven_2_door"},
        {"id": "button"},
        {"id": "dial"},
        {"id": "trolley"},
        {"id": "marker"},
        {"id": "vial_0"},
        {"id": "cup_6"},
        {"id": "dish_10"},
        {"id": "cap_13"},
        {"id": "bottle"},
    ]
    msg = {
        "id": 22,
        "op": "validate_plan",
        "objects": objects or base,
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


class LivePrimitives(unittest.TestCase):
    def test_capability_matrix_11_13_19_21(self):
        default, bimanual, physical, both = run(
            {"op": "live_providers"},
            {"op": "live_providers", "capabilities": ["bimanual"]},
            {"op": "live_providers", "capabilities": ["physical_ops"]},
            {"op": "live_providers", "capabilities": ["bimanual", "physical_ops"]},
        )
        self.assertEqual(len(default["tools"]), 11)
        self.assertEqual(len(bimanual["tools"]), 13)
        self.assertEqual(len(physical["tools"]), 19)
        self.assertEqual(len(both["tools"]), 21)
        phys_ops = {
            "approach_contact",
            "compliant_move",
            "apply_wrench",
            "slide",
            "rotate",
            "insert",
            "support",
            "tool_use",
        }
        self.assertEqual(set(physical["tools"]) - set(default["tools"]), phys_ops)
        self.assertEqual(
            set(both["tools"]) - set(default["tools"]),
            phys_ops | {"move", "handoff"},
        )

    def test_system2_primitive_validation(self):
        plan = [
            {"op": "navigate", "object": DRAWER},
            {"op": "slide", "object": DRAWER, "part": "handle", "distance_mm": 270.0},
            {"op": "inspect", "object": DRAWER},
            {"op": "pick", "object": "marker", "arm": "right"},
            {"op": "tool_use", "object": "marker", "target": "button", "limit_n": 12.0},
            {"op": "insert", "object": "vial_0", "target": "dish_10"},
            {"op": "support", "object": DRAWER, "arm": "left", "action": "hold"},
            {"op": "rotate", "object": "dial", "angle_deg": 45.0},
            {"op": "apply_wrench", "object": "button", "force_n": 3.5},
            {"op": "approach_contact", "object": "button", "force_n": 0.4},
            {
                "op": "compliant_move",
                "object": "button",
                "direction": [0.0, 0.0, -1.0],
                "tangent": [1.0, 0.0, 0.0],
                "distance_mm": 10.0,
            },
            {"op": "slide", "object": DRAWER, "action": "close"},
        ]
        res = validate(plan)
        self.assertEqual(res["type"], "result", res)
        self.assertEqual(len(res["plan"]), len(plan))
        # Unknown fields or invalid parameters must be rejected strictly.
        bad = validate([{"op": "slide", "object": DRAWER, "cheat_qpos": 0.27}])
        self.assertEqual(bad["type"], "error")
        bad_zero = validate([{"op": "slide", "object": DRAWER, "distance_mm": 0.0}])
        self.assertEqual(bad_zero["type"], "error")

    def test_live_dispatch_and_preemption(self):
        with SimulationBackend() as b:
            ctx = LiveContext(b, Coordinator(b, Mock(), Mock(), Mock()), Mock(), Mock())
            ctx.connect(1, ["bimanual", "physical_ops"])

            def call(cid, op, **args):
                ctx.publish(b.latest())
                return ctx.dispatch(
                    dict(ctx.header(), call_id=cid, name=op, arguments=args)
                )

            # Closed drawer must hide interior marker from live dispatch & observation.
            obs = call("obs0", "observe")
            self.assertNotIn("marker", obs["visible_objects"])
            with self.assertRaises(ValueError):
                call("hidden-tool", "tool_use", object="marker", target="button")

            # Live physical slide opens drawer and supports mid-action hold/stop.
            out = call("slide-open", "slide", object=DRAWER, distance_mm=275)
            self.assertTrue(out["accepted"])
            wait(
                b,
                lambda s: s.robot["mechanisms"][DRAWER]["position_mm"] > 60.0,
                timeout=30,
            )
            self.assertTrue(call("hold-mid", "hold")["accepted"])
            settled = wait(b, lambda s: not s.robot["busy"], timeout=20)
            self.assertIsNone(settled.execution.error)
            self.assertGreater(settled.robot["mechanisms"][DRAWER]["position_mm"], 50.0)


if __name__ == "__main__":
    unittest.main()
