"""Headless checks for feedback, dexterous dynamics and contact-driven actions."""

import json
import sys
import time
import unittest
from pathlib import Path

import numpy as np
from agent_session import Session
from cube_observer import forecast
from robot_io import JointLimits, JointTarget, RobotIO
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

    def test_driver_feedback(self):
        driver = [sys.executable, str(Path(__file__).with_name("twin_driver.py").resolve())]
        span = np.full((2, 29), 100.0)  # test-only limits for this simulation
        with RobotIO(
            driver,
            limits=JointLimits(-span, span, span),
            allow_write=True,
            startup_ms=15000,
            max_age_ms=2000,
            deadman_ms=2000,
        ) as robot:
            self.assertFalse(robot.read().enabled)
            robot.enable()
            start = robot.read()
            goal = start.q.copy()
            goal[:, 0] += [0.025, -0.025]
            goal[:, 14] += [0.08, -0.08]
            time.sleep(0.005)
            ack = robot.send(JointTarget(1, time.monotonic_ns(), goal))
            self.assertEqual(ack.target_seq, 1)
            self.assertFalse(np.array_equal(robot.read().q, goal))
            for _ in range(79):
                measured = robot.read()
            delta = measured.q - start.q
            np.testing.assert_allclose(delta[:, 0], [0.025, -0.025], atol=0.002)
            np.testing.assert_allclose(delta[:, 14], [0.066, -0.066], atol=0.005)
            robot.estop()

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
