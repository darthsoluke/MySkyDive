"""Frozen paired physics suite. No network, hardware or credentials."""

import json
import os
import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np
from agent_session import Session
from articulated import DRAWER
from live_context import LiveContext
from physical_evaluation import SCENARIOS, evaluate
from test_primitives import action, execute
from wet_cell import WetCell


class PhysicalScenarios(unittest.TestCase):
    def test_pairs(self):
        self.assertEqual(
            Counter(x["task"] for x in SCENARIOS),
            {
                "retrieve": 10,
                "drawer": 8,
                "door": 6,
                "button": 8,
                "dial": 6,
                "trolley": 6,
                "tool": 6,
            },
        )
        self.assertEqual(len({x["seed"] for x in SCENARIOS}), 50)
        result = evaluate(
            workers=int(os.getenv("MSD_EVAL_WORKERS", "6")),
            output=os.getenv("MSD_EVAL_REPORT"),
        )
        self.assertEqual(result["success"], 50)
        self.assertEqual(result["negative_failures"], 0)

    def test_visibility(self):
        c = WetCell()
        live = LiveContext(None, None, None, None)
        live.connect(1, ["physical_ops"])
        c.frame = c.snapshot()
        view = SimpleNamespace(
            cell=c,
            rgba=np.zeros((8, 8, 4), np.uint8),
            selected="marker",
            catalog=lambda: {r["id"]: r for r in c.objects()},
        )
        session = Session("取笔", "mock", view, True)
        session.steps = [
            {
                "action": {"op": "inspect", "object": DRAWER},
                "outcome": {"contents": ["marker"]},
            }
        ]

        def check(seen):
            c.frame = c.snapshot()
            req = session.request(
                view, [{"object": "marker", "position_mm": [-2724, -65, -147]}]
            )
            req.pop("jpeg")
            for payload in (req, live.describe(c.frame)):
                self.assertEqual("marker" in json.dumps(payload), seen)
            self.assertEqual(
                "marker" in c.state()["mechanisms"][DRAWER]["contents"], True
            )

        check(False)
        execute(c, action("slide", DRAWER))
        check(False)
        execute(c, action("inspect", DRAWER))
        check(True)
        execute(c, action("slide", DRAWER, action="close"))
        check(False)


if __name__ == "__main__":
    unittest.main()
