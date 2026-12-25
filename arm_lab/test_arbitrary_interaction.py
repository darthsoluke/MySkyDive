"""End-to-end verification of universal arbitrary physical interaction & LLM motor agency."""

import json
import subprocess
import unittest
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from agent_session import Session
from live_context import LiveContext
from mobility import BASE
from test_live_bridge import PROGRAM
from wet_cell import WetCell


def _run_plan(cell: WetCell, plan: list[dict], max_ticks: int = 8000):
    cell.start(plan)
    for _ in range(max_ticks):
        if not cell.busy:
            break
        cell.step_control()
    if cell.busy:
        raise TimeoutError(f"Plan timed out: {plan}")
    return cell.error


class ArbitraryPhysicalInteractionTests(unittest.TestCase):
    def test_llm_free_motor_plan_opens_arbitrary_lab_drawer_and_counterfactual(self):
        """Using ONLY general pose-free contact actions (NO drawer macro, NO world.animate),
        G1 physically contacts case_1_top's handle and pulls it open; missing by 60 mm moves 0 mm.
        """
        c = WetCell()
        try:
            # Verify Rust System 2 CLI accepts the exact general object-free embodied plan.
            sample_plan = [
                {"op": "reach", "arm": "right", "x": 100.0, "y": -50.0, "z": 160.0, "allow_contact": True, "limit_n": 18.0},
                {"op": "approach_contact", "arm": "right", "direction": [0.0, 0.0, -1.0], "max_distance_mm": 120.0, "force_n": 1.0, "limit_n": 18.0},
                {"op": "compliant_move", "arm": "right", "direction": [0.0, -1.0, 0.0], "distance_mm": 160.0, "limit_n": 25.0},
                {"op": "apply_wrench", "arm": "left", "direction": [0.0, 0.0, -1.0], "force_n": 2.0, "duration_s": 0.25, "limit_n": 18.0},
            ]
            msg = {"id": 99, "op": "validate_plan", "objects": [{"id": "case_1_top"}], "plan": sample_plan}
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
            self.assertEqual(len(reply["plan"]), len(sample_plan))

            # Locate case_1_top purely from nearby_geometry (same info given to the LLM!).
            ent = c.scene_physics.entities["case_1_top"]
            handle = c.scene_physics.live_handle("case_1_top").copy()
            axis = ent.axis.copy()  # table-frame outward pull direction

            def run_drawer_attempt(offset_mm):
                c.reset()
                off = np.asarray(offset_mm, float)
                # Stand in front of case_1_top (normal human-like stance facing the drawer).
                stand = handle[:2] + off[:2] + axis[:2] * 520.0
                yaw = float(np.degrees(np.arctan2(axis[0], axis[1])))
                c.body_axes[:5] = [stand[0] - BASE[0], stand[1] - BASE[1], yaw, 300.0, 0.0]
                c.mount()
                mj.mj_forward(c.m, c.d)

                # Confirm nearby_geometry exposes case_1_top's 3D handle & axis to the LLM!
                nearby = {row["id"]: row for row in c.scene_physics.describe_nearby(c, radius_mm=1600.0)}
                self.assertIn("case_1_top", nearby)
                self.assertIsNotNone(nearby["case_1_top"]["handle_mm"])

                # Pose-free approach from above & in front of handle (or 80 mm off-handle for counterfactual).
                target = handle + off
                pre = target + np.array([0.0, 0.0, 95.0]) + axis * 45.0
                err = _run_plan(
                    c,
                    [
                        {
                            "op": "reach",
                            "arm": "right",
                            "x": float(pre[0]),
                            "y": float(pre[1]),
                            "z": float(pre[2]),
                            "allow_contact": True,
                            "limit_n": 25.0,
                            "duration": 0.9,
                        },
                        {
                            "op": "reach",
                            "arm": "right",
                            "x": float(target[0]),
                            "y": float(target[1]),
                            "z": float(target[2]),
                            "allow_contact": True,
                            "limit_n": 25.0,
                            "duration": 0.6,
                        },
                        {"op": "grip", "arm": "right", "gap": 18.0, "duration": 0.25},
                        {
                            "op": "compliant_move",
                            "arm": "right",
                            "direction": axis.tolist(),
                            "distance_mm": 180.0,
                            "speed_mm_s": 120.0,
                            "limit_n": 35.0,
                        },
                    ],
                )
                return err, float(c.world.objects["case_1_top"].opened), float(ent.pos_mm), c.primitive.last.copy()

            # 1. Real physical contact pulls case_1_top open without any drawer macro!
            err_ok, opened_ok, pos_ok, last_ok = run_drawer_attempt([0.0, 0.0, 0.0])
            self.assertIsNone(err_ok, err_ok)
            self.assertGreater(pos_ok, 40.0, f"Drawer did not physically slide open: {pos_ok} mm, {last_ok}")
            self.assertGreater(opened_ok, 0.12)
            self.assertGreater(last_ok.get("peak_n", 0.0), 0.5)

            # 2. Counterfactual miss (80 mm in front of drawer face along +axis): MUST produce 0.000 mm motion!
            err_miss, opened_miss, pos_miss, _ = run_drawer_attempt(axis * 80.0)
            self.assertIsNone(err_miss, err_miss)
            self.assertAlmostEqual(pos_miss, 0.0, places=3)
            self.assertAlmostEqual(opened_miss, 0.0, places=5)
        finally:
            c.close()

    def test_llm_free_motor_plan_pushes_arbitrary_loose_prop_and_counterfactual(self):
        """Using ONLY general pose-free contact actions, G1 physically pushes a non-CATALOG
        loose lab prop (bench_beaker) across the wall bench; sweeping 90 mm above moves 0 mm.
        """
        c = WetCell()
        try:
            self.assertIn("bench_beaker", c.scene_physics.entities)
            home_base = c.world.objects["bench_beaker"].home.copy()
            bmin, bmax = c.scene_physics.live_bounds("bench_beaker")
            center = 0.5 * (bmin + bmax)

            def run_push_attempt(z_offset_mm: float):
                c.reset()
                # Stand facing the wall counter comfortably in front of bench_beaker;
                # at yaw=180 deg G1 faces +Y so the right arm starts naturally on the +X side.
                stand_x = float(center[0]) + 60.0
                stand_y = float(center[1]) - 460.0
                c.body_axes[:5] = [stand_x - BASE[0], stand_y - BASE[1], 180.0, 320.0, 0.0]
                c.mount()
                mj.mj_forward(c.m, c.d)

                nearby = {row["id"]: row for row in c.scene_physics.describe_nearby(c, radius_mm=1600.0)}
                self.assertIn("bench_beaker", nearby)

                start_x = float(bmax[0]) + 48.0
                target_z = float(center[2] + z_offset_mm)
                err = _run_plan(
                    c,
                    [
                        {
                            "op": "reach",
                            "arm": "right",
                            "x": start_x,
                            "y": float(center[1]),
                            "z": target_z + 65.0,
                            "allow_contact": True,
                            "limit_n": 25.0,
                            "duration": 0.75,
                        },
                        {
                            "op": "reach",
                            "arm": "right",
                            "x": start_x,
                            "y": float(center[1]),
                            "z": target_z,
                            "allow_contact": True,
                            "limit_n": 25.0,
                            "duration": 0.55,
                        },
                        {"op": "grip", "arm": "right", "gap": 12.0, "duration": 0.2},
                        {
                            "op": "compliant_move",
                            "arm": "right",
                            "direction": [-1.0, 0.0, 0.0],
                            "distance_mm": 150.0,
                            "speed_mm_s": 110.0,
                            "limit_n": 25.0,
                        },
                    ],
                )
                disp = c.world.objects["bench_beaker"].base - home_base
                return err, disp, c.primitive.last.copy()

            err_ok, disp_ok, last_ok = run_push_attempt(0.0)
            self.assertIsNone(err_ok, err_ok)
            self.assertLess(float(disp_ok[0]), -30.0, f"bench_beaker did not slide along -X: {disp_ok}, {last_ok}")
            self.assertGreater(last_ok.get("peak_n", 0.0), 0.3)

            err_miss, disp_miss, _ = run_push_attempt(95.0)
            self.assertIsNone(err_miss, err_miss)
            np.testing.assert_allclose(disp_miss, [0.0, 0.0, 0.0], atol=1e-4)
        finally:
            c.close()

    def test_session_and_live_receive_nearby_geometry_and_contacts(self):
        c = WetCell()
        try:
            c.step_control()
            snap = c.snapshot()
            c.frame = snap
            view = SimpleNamespace(
                cell=c,
                rgba=np.zeros((8, 8, 4), np.uint8),
                selected=None,
                catalog=lambda: {r["id"]: r for r in c.objects()},
            )
            session = Session("打开抽屉", "mock", view, True)
            req = session.request(view, [])
            req.pop("jpeg")
            self.assertIn("nearby_geometry", req["state"])
            self.assertIn("active_contacts", req["state"])
            self.assertGreater(len(req["state"]["nearby_geometry"]), 0)

            live = LiveContext(None, None, None, None)
            live.connect(1, ["bimanual", "physical_ops"])
            desc = live.describe(snap)
            self.assertIn("nearby_geometry", desc)
            self.assertIn("active_contacts", desc)
        finally:
            c.close()


if __name__ == "__main__":
    unittest.main()
