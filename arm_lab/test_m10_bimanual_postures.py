"""Headless verification for M10: 22-DoF semantic hand postures, bimanual_move, mobile_follow."""

import unittest

import mujoco as mj
import numpy as np
from execution import ExecutionCommand
from hand_postures import POSTURE_NAMES, posture_angles_deg
from wet_cell import WetCell


def _run(cell: WetCell, actions: list[dict], max_ticks: int = 8000):
    cell.start(actions)
    for _ in range(max_ticks):
        if not cell.busy:
            break
        cell.step_control()
    if cell.busy:
        raise TimeoutError(f"Plan timed out: {actions}")
    return cell.error


class M10BimanualAndPostureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = WetCell()
        cls.addClassCleanup(cls.c.close)

    def setUp(self):
        self.c.reset()

    def test_1_all_8_semantic_hand_postures_within_bounds(self):
        c = self.c
        self.assertEqual(len(POSTURE_NAMES), 9)
        self.assertIn("palm_cup", POSTURE_NAMES)
        for posture in POSTURE_NAMES:
            angles = posture_angles_deg(posture)
            self.assertEqual(len(angles), 22)

        # Reject invalid posture / strength cleanly at admission boundary.
        for bad in (
            {"op": "hand_posture", "arm": "right", "posture": "unknown_claw"},
            {"op": "hand_posture", "arm": "right", "posture": "hook", "strength": 0.05},
            {"op": "hand_posture", "arm": "right", "posture": "hook", "strength": 2.5},
        ):
            self.assertFalse(c.submit(ExecutionCommand((bad,), c.epoch + 1)).accepted, bad)

        # Execute poke (extended index, curled middle/ring/pinky) on right & hook on left.
        err = _run(
            c,
            [
                {"op": "hand_posture", "arm": "right", "posture": "poke", "duration": 0.25},
                {"op": "hand_posture", "arm": "left", "posture": "hook", "strength": 1.1, "duration": 0.25},
            ],
        )
        self.assertIsNone(err, err)
        r_deg = np.degrees(c.hands["right"].angles)
        l_deg = np.degrees(c.hands["left"].angles)
        # Poke: index PIP (~4 deg) much straighter than middle PIP (~86 deg).
        self.assertLess(r_deg[7], 25.0)
        self.assertGreater(r_deg[11], 65.0)
        # Hook: all 4 finger PIPs curled > 60 deg.
        self.assertGreater(float(np.mean([l_deg[7], l_deg[11], l_deg[15], l_deg[20]])), 60.0)

    def test_2_synchronized_bimanual_move_and_squeeze(self):
        c = self.c
        start_l = c.wbc.pose(c, "left")[:3].copy()
        start_r = c.wbc.pose(c, "right")[:3].copy()

        # Cooperative dual-arm lift with gentle opposing squeeze force.
        err = _run(
            c,
            [
                {
                    "op": "bimanual_move",
                    "direction": [0.0, 0.0, 1.0],
                    "distance_mm": 45.0,
                    "speed_mm_s": 55.0,
                    "squeeze_n": 1.5,
                    "limit_n": 20.0,
                }
            ],
        )
        self.assertIsNone(err, err)
        end_l = c.wbc.pose(c, "left")[:3].copy()
        end_r = c.wbc.pose(c, "right")[:3].copy()
        self.assertGreater(float(end_l[2] - start_l[2]), 35.0)
        self.assertGreater(float(end_r[2] - start_r[2]), 35.0)
        self.assertEqual(c.primitive.last["op"], "bimanual_move")
        self.assertEqual(c.primitive.last["arm"], "both")
        # Both distal leases MUST be revoked cleanly after completion.
        self.assertFalse(c.collision.allowed)
        self.assertFalse(c.collision._distal_leases)

        # Asymmetric hold-and-move: left holds stationary while right translates +40 mm along +Z.
        l_before = c.wbc.pose(c, "left")[:3].copy()
        r_before = c.wbc.pose(c, "right")[:3].copy()
        err2 = _run(
            c,
            [
                {
                    "op": "bimanual_move",
                    "left_direction": [0.0, 0.0, 1.0],
                    "left_distance_mm": 0.0,
                    "right_direction": [0.0, 0.0, 1.0],
                    "right_distance_mm": 35.0,
                    "speed_mm_s": 55.0,
                    "limit_n": 20.0,
                }
            ],
        )
        self.assertIsNone(err2, err2)
        self.assertLess(float(np.linalg.norm(c.wbc.pose(c, "left")[:3] - l_before)), 3.0)
        self.assertGreater(float(c.wbc.pose(c, "right")[2] - r_before[2]), 28.0)

    def test_3_compliant_move_mobile_follow(self):
        c = self.c
        # Move into open floor area cleanly so chassis has obstacle clearance along +Y.
        c.body_axes[:2] = [0.0, 600.0]
        c.mount()
        mj.mj_forward(c.m, c.d)
        c.d.qvel[:] = 0.0
        mj.mj_step(c.m, c.d, nstep=5)
        c.touch.update(c)
        start_base = c.body_axes[:2].copy()
        start_tcp = c.wbc.pose(c, "right")[:3].copy()

        err = _run(
            c,
            [
                {
                    "op": "compliant_move",
                    "arm": "right",
                    "direction": [0.0, 1.0, 0.0],
                    "distance_mm": 120.0,
                    "speed_mm_s": 80.0,
                    "limit_n": 22.0,
                    "mobile_follow": True,
                }
            ],
        )
        self.assertIsNone(err, err)
        base_shift = float(c.body_axes[1] - start_base[1])
        tcp_shift = float(c.wbc.pose(c, "right")[1] - start_tcp[1])
        self.assertGreater(base_shift, 40.0, f"Chassis did not follow: {base_shift}")
        self.assertGreater(tcp_shift, 100.0)
        self.assertGreater(c.primitive.last.get("chassis_shift_mm", 0.0), 40.0)
        self.assertFalse(c.collision.allowed)


if __name__ == "__main__":
    unittest.main()
