"""Headless checks for feedback, dexterous dynamics and contact-driven actions."""

import itertools
import json
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_fold_left_idle_phases(self):
        c = self.cell
        for idle in range(16):
            with self.subTest(idle=idle):
                c.reset()
                c.workspace(True)
                c.advance(idle)
                c.start([{"op": "fold", "object": "shirt", "part": "left"}])
                carried = False
                for _ in range(500):
                    if not c.busy:
                        break
                    c.advance(8)
                    carried |= c.shirt.attached and c.status == "折叠左袖"
                self.assertIsNone(c.error)
                self.assertFalse(c.busy)
                self.assertTrue(carried)
                self.assertFalse(c.shirt.attached)

    def test_bad_witness_preserves_pinch_state(self):
        c = self.cell
        c.workspace(True)
        hand, shirt = c.hands["right"], c.shirt
        anchor = shirt.positions[0] + [0, 0, 11]
        for closed in (False, True):
            shirt.step(0, anchor, closed)
            self.assertEqual(shirt.attached, closed)
            for distance in (0.0, 0.002, 0.009):

                def displaced(model, data, a, b, limit, pair, gap=distance):
                    pair[:] = 0.5
                    return gap

                with patch("garment.mj.mj_geomDistance", side_effect=displaced):
                    shirt.step_hand(0.008, hand)
                self.assertEqual(shirt._closed, closed)
                self.assertEqual(shirt.attached, closed)
                np.testing.assert_array_equal(shirt._tcp, anchor)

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

    def test_navigation_around_bench(self):
        from mobility import BASE, _Floor

        cell = self.cell
        floor = _Floor(cell.obstacles, BASE)
        self.execute({"op": "navigate", "object": "bin"})
        path = np.asarray(cell.route_points)
        self.assertGreater(len(path), 2)
        self.assertLessEqual(floor._limit(BASE, path[-1]), 1)
        for start, end in itertools.pairwise(path):
            self.assertGreater(floor._limit(start, end), 1)
        np.testing.assert_allclose(cell.body_axes[:2] + BASE, path[-1], atol=0.001)
        self.assertEqual(cell.body_axes[4], 0)
        self.execute({"op": "home"})
        np.testing.assert_allclose(cell.body_axes[:3], 0, atol=0.001)
        cell.start([{"op": "drive", "x": 0, "y": -600}])
        self.assertFalse(cell.busy)
        self.assertIsNotNone(cell.error)
        np.testing.assert_allclose(cell.body_axes[:2], 0, atol=0.001)

    def test_carry_to_other_side_after_partial_drive(self):
        self.execute({"op": "pick", "object": "bottle"}, {"op": "drive", "x": 950, "y": 150})
        parking = Session.observation(self.cell)["bench_parking"]
        self.execute({"op": "drive", **parking["far"]})
        self.assertEqual(self.cell.held, "bottle")
        self.assertLess(self.cell.body_axes[1], -1400)
        self.assertEqual(self.cell.body_axes[2], 180)

    def test_wave_pose_is_independent_of_removed_linkage(self):
        cell = self.cell
        for side in ("left", "right"):
            arm = cell.jmap.side(side)
            hand = cell.hands[side]
            self.assertEqual(cell.m.body_parentid[arm.palm_body], arm.wrist_body)
            self.assertEqual(cell.m.body_mocapid[arm.palm_body], -1)
            local = hand.d.body(arm.palm_body).xpos - hand.d.body(arm.wrist_body).xpos
            self.assertAlmostEqual(np.linalg.norm(local), 0.065)
            before = hand.d.geom_xpos[hand.sensors].copy()
            self.execute({"op": "hand", "arm": side, "angles": [0.0] * 22})
            self.assertGreater(np.linalg.norm(hand.d.geom_xpos[hand.sensors] - before), 0.01)

    def test_joint_mapping(self):
        c = self.cell
        self.assertEqual(c.m.nu, 58)
        ids = np.concatenate(
            [group.ctrl for a in c.jmap.arms.values() for group in (a.arm, a.hand)]
        )
        np.testing.assert_array_equal(np.sort(ids), np.arange(c.m.nu))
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
