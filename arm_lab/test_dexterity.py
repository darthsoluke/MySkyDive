"""Headless checks for feedback, dexterous dynamics and contact-driven actions."""

import json
import unittest

from agent_session import Session
from cube_observer import forecast
from wet_cell import WetCell


class Dexterity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = WetCell()

    def setUp(self):
        self.cell.reset()

    def execute(self, *steps):
        self.cell.start(steps)
        for _ in range(5000):
            if not self.cell.busy:
                break
            self.cell.advance(16)
        self.assertFalse(self.cell.busy)
        self.assertIsNone(self.cell.error)

    def test_joint_mapping(self):
        c = self.cell
        self.assertEqual(c.m.nu, 62)
        for arm in ("left", "right"):
            self.execute({"op": "hand", "arm": arm, "angles": [0.0] * 22})
            state = c.state()["hands"][arm]
            self.assertEqual(len(state["angles_deg"]), 22)
            self.assertEqual(len(state["force_n"]), 5)
            self.assertEqual(state["mode"], "independent")

    def test_turn_without_history(self):
        c = self.cell
        c.precision("puzzle")
        self.execute({"op": "twist", "face": "F", "turns": 1})
        observation = Session.observation(c)
        self.assertNotIn("history", observation["dex"])
        self.assertNotIn("events", observation["dex"])
        next_move = min(forecast(c.dex.cube)["forecasts"], key=lambda f: f["wrong_after"])
        self.assertEqual(next_move["wrong_after"], 0)
        self.execute(next_move["action"])
        self.assertTrue(c.dex.cube.state()["is_solved"])
        self.assertGreaterEqual(c.dex.cube.events[-1]["contacts"], 3)

    def test_roll(self):
        c = self.cell
        c.precision("pen", 3)
        c.start([{"op": "spin", "degrees": 120}])
        c.advance(154)
        c.dex.pen.disturb()
        for _ in range(350):
            if not c.busy:
                break
            c.advance(10)
        state = c.state()["dex"]
        self.assertFalse(c.busy)
        self.assertFalse(state["lost"])
        self.assertEqual(state["perturbations"], 1)
        self.assertAlmostEqual(state["accumulated_deg"], 120, delta=3)
        json.dumps(state, allow_nan=False)

    def test_feedback(self):
        self.execute({"op": "pick", "object": "jar"}, {"op": "weigh", "object": "jar"})
        self.assertAlmostEqual(self.cell.results[-1]["value"], 114, delta=0.15)
        self.assertEqual(self.cell.occupant("station_b"), "jar")
        self.assertEqual(self.cell.transforms().shape, (123, 12))


if __name__ == "__main__":
    unittest.main()
