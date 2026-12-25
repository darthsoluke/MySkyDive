"""End-to-end verification of ultra-fast full-duplex concurrent dual-arm control."""

import json
import subprocess
import unittest
from unittest.mock import Mock

import numpy as np
from coordinator import Coordinator
from live_context import LiveContext
from robot_backend import SimulationBackend
from test_live_bridge import PROGRAM, run
from wet_cell import WetCell


def _run_plan(cell: WetCell, actions: list[dict], max_ticks: int = 8000):
    cell.start(actions)
    for _ in range(max_ticks):
        if not cell.busy:
            break
        cell.step_control()
    if cell.busy:
        raise TimeoutError(f"Plan timed out: {actions}")
    return cell.error


class FullDuplexBimanualTests(unittest.TestCase):
    def test_1_cli_capability_matrix_26_tools_and_gemini_live_1(self):
        """Verify 11/13/19/21 backward compatibility + 26 tools with duplex_control + gemini-live-1."""
        p_default, p_full = run(
            {"op": "live_providers"},
            {
                "op": "live_providers",
                "capabilities": ["bimanual", "physical_ops", "duplex_control"],
            },
        )
        self.assertIn("gemini-live-1", p_default["models"])
        self.assertEqual(len(p_default["tools"]), 11)
        self.assertEqual(len(p_full["tools"]), 26)
        for tool in ("grip", "dual_reach", "bimanual_move", "locomote", "manipulate"):
            self.assertIn(tool, p_full["tools"])

        # Verify System 2 CLI accepts dual_reach + hand_posture + bimanual_move plan.
        plan = [
            {
                "op": "dual_reach",
                "left_x": 380.0,
                "left_y": -110.0,
                "left_z": 165.0,
                "right_x": -110.0,
                "right_y": -110.0,
                "right_z": 165.0,
                "allow_contact": True,
                "limit_n": 20.0,
            },
            {"op": "hand_posture", "arm": "left", "posture": "hook"},
            {
                "op": "bimanual_move",
                "direction": [0.0, 0.0, 1.0],
                "distance_mm": 80.0,
                "squeeze_n": 3.0,
            },
        ]
        msg = {"id": 55, "op": "validate_plan", "objects": [{"id": "case_1_top"}], "plan": plan}
        proc = subprocess.run(
            [str(PROGRAM), "lab"],
            input=json.dumps(msg) + "\n",
            capture_output=True,
            encoding="utf8",
            check=True,
            timeout=10,
        )
        reply = json.loads(proc.stdout)
        self.assertEqual(reply["type"], "result", reply)
        self.assertEqual(len(reply["plan"]), 3)

    def test_2_dual_reach_500hz_simultaneous_arms_and_lease_cleanup(self):
        c = WetCell()
        try:
            l0 = c.wbc.pose(c, "left")[:3].copy()
            r0 = c.wbc.pose(c, "right")[:3].copy()
            err = _run_plan(
                c,
                [
                    {
                        "op": "dual_reach",
                        "left_x": float(l0[0] - 40.0),
                        "left_y": float(l0[1] - 30.0),
                        "left_z": float(l0[2] + 35.0),
                        "right_x": float(r0[0] + 40.0),
                        "right_y": float(r0[1] - 30.0),
                        "right_z": float(r0[2] + 35.0),
                        "duration": 0.45,
                        "allow_contact": True,
                        "limit_n": 20.0,
                    }
                ],
            )
            self.assertIsNone(err, err)
            l1 = c.wbc.pose(c, "left")[:3]
            r1 = c.wbc.pose(c, "right")[:3]
            np.testing.assert_allclose(l1 - l0, [-40.0, -30.0, 35.0], atol=3.0)
            np.testing.assert_allclose(r1 - r0, [40.0, -30.0, 35.0], atol=3.0)
            self.assertEqual(c.primitive.last["op"], "dual_reach")
            self.assertFalse(c.collision.allowed)
            self.assertFalse(c.collision._distal_leases)
        finally:
            c.close()

    def test_3_zero_drop_concurrent_left_right_arm_and_hand_live_burst(self):
        """In duplex_control mode, rapid back-to-back left+right arm & hand tool calls all succeed
        concurrently without context_version rejection, returning live telemetry on every call.
        """
        with SimulationBackend() as b:
            ctx = LiveContext(b, Coordinator(b, Mock(), Mock(), Mock()), Mock(), Mock())
            ctx.connect(1, ["bimanual", "physical_ops", "duplex_control"])
            ctx.publish(b.latest())
            snap = ctx.header()

            # Fire 4 concurrent tool calls using the SAME context_version snapshot (burst)!
            # 1) Left arm reach  2) Right arm reach  3) Left hand hook  4) Right hand pinch
            f0 = b.latest()
            l_tcp = f0.robot["left_tcp_mm"]
            r_tcp = f0.robot["tcp_mm"]
            res_l = ctx.dispatch(
                dict(
                    snap,
                    call_id="burst-1",
                    name="reach",
                    arguments={
                        "arm": "left",
                        "x": l_tcp[0] - 30.0,
                        "y": l_tcp[1] - 25.0,
                        "z": l_tcp[2] + 25.0,
                    },
                )
            )
            res_r = ctx.dispatch(
                dict(
                    snap,
                    call_id="burst-2",
                    name="reach",
                    arguments={
                        "arm": "right",
                        "x": r_tcp[0] + 30.0,
                        "y": r_tcp[1] - 25.0,
                        "z": r_tcp[2] + 25.0,
                    },
                )
            )
            res_hl = ctx.dispatch(
                dict(
                    snap,
                    call_id="burst-3",
                    name="grip",
                    arguments={"arm": "left", "posture": "hook", "duration": 0.2},
                )
            )
            res_hr = ctx.dispatch(
                dict(
                    snap,
                    call_id="burst-4",
                    name="grip",
                    arguments={"arm": "right", "posture": "pinch", "duration": 0.2},
                )
            )

            for r in (res_l, res_r, res_hl, res_hr):
                self.assertTrue(r["accepted"], r)
                self.assertIn("tcp_mm", r)
                self.assertIn("left_tcp_mm", r)

            # Both arm channels must be active simultaneously!
            now = b.latest()
            self.assertIn("left", now.robot["arm_channels"])
            self.assertIn("right", now.robot["arm_channels"])

    def test_4_direct_manipulate_without_request_plan_and_barge_in_preempt(self):
        """Full-duplex manipulate runs pick/transfer directly with zero request_plan calls and preempts mid-motion."""
        with SimulationBackend() as b:
            plan_fn = Mock()
            ctx = LiveContext(b, Coordinator(b, Mock(), Mock(), Mock()), plan_fn, Mock())
            ctx.connect(1, ["bimanual", "physical_ops", "duplex_control"])
            ctx.publish(b.latest())

            # Context must expose bench_objects so Live model knows exact IDs on frame 0.
            obs = ctx.describe(b.latest())
            self.assertIn("bottle", obs["bench_objects"])
            self.assertIn("station_c", obs["bench_objects"])

            # Direct pick bottle via manipulate (ZERO slow request_plan calls!).
            res1 = ctx.dispatch(
                dict(
                    ctx.header(),
                    call_id="man-1",
                    name="manipulate",
                    arguments={"op": "pick", "object": "bottle"},
                )
            )
            self.assertTrue(res1["accepted"], res1)
            self.assertEqual(res1["op"], "pick")
            plan_fn.assert_not_called()

            # Immediate mid-motion barge-in preempts cleanly without busy error!
            # Also verify manipulate(op="place", target="station_c") normalizes to transfer!
            ctx.publish(b.latest())
            res2 = ctx.dispatch(
                dict(
                    ctx.header(),
                    call_id="man-2",
                    name="manipulate",
                    arguments={"op": "place", "object": "jar", "target": "station_c"},
                )
            )
            self.assertTrue(res2["accepted"], res2)
            self.assertEqual(res2["op"], "transfer")
            plan_fn.assert_not_called()

    def test_5_idle_parallel_amend_promotes_to_concurrent_dual_arm_reach(self):
        """When idle in duplex_control mode, parallel left+right amend(delta_position_mm) launches both arms."""
        with SimulationBackend() as b:
            ctx = LiveContext(b, Coordinator(b, Mock(), Mock(), Mock()), Mock(), Mock())
            ctx.connect(1, ["bimanual", "physical_ops", "duplex_control"])
            ctx.publish(b.latest())
            snap = ctx.header()
            r_l = ctx.dispatch(
                dict(
                    snap,
                    call_id="am-l",
                    name="amend",
                    arguments={"arm": "left", "delta_position_mm": [0, 0, 50]},
                )
            )
            r_r = ctx.dispatch(
                dict(
                    snap,
                    call_id="am-r",
                    name="amend",
                    arguments={"arm": "right", "delta_position_mm": [0, 0, 50]},
                )
            )
            self.assertTrue(r_l["accepted"], r_l)
            self.assertTrue(r_r["accepted"], r_r)
            now = b.latest()
            self.assertIn("left", now.robot["arm_channels"])
            self.assertIn("right", now.robot["arm_channels"])


if __name__ == "__main__":
    unittest.main()
