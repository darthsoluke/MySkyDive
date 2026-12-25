"""M20: Real-physics regression suite for all 6 user-log failure modes & SkyDive v2 flight recorder."""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from coordinator import Coordinator
from flow import Flow
from PyQt6.QtWidgets import QApplication
from robot_backend import SimulationBackend
from skydive_stream import SkyDiveStream
from wet_cell import STATIONS, WetCell


def _run(cell: WetCell, plan: list[dict], max_ticks: int = 25000):
    cell.start(plan)
    for _ in range(max_ticks):
        if not cell.busy:
            break
        cell.step_control()
    if cell.busy:
        raise TimeoutError(f"Plan timed out: {plan}")
    return cell.error


class TaskQualityRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_1_720deg_wrist_spin_then_optical_and_weigh(self):
        """Reproduces 00:01:44 -> 00:01:59 -> 00:03:04: 720 deg spin while holding bottle followed by optical & weigh."""
        c = WetCell()
        try:
            self.assertIsNone(_run(c, [{"op": "pick", "object": "bottle"}]), c.error)
            self.assertEqual(c.held, "bottle")
            tcp = c.tcp.copy()
            self.assertIsNone(
                _run(
                    c,
                    [
                        {
                            "op": "move",
                            "arm": "right",
                            "x": float(tcp[0]),
                            "y": float(tcp[1]),
                            "z": float(tcp[2]),
                            "yaw": 720.0,
                            "duration": 2.4,
                        }
                    ],
                ),
                c.error,
            )
            self.assertEqual(c.held, "bottle")
            self.assertIsNone(_run(c, [{"op": "optical", "object": "bottle"}]), c.error)
            self.assertIsNone(_run(c, [{"op": "weigh", "object": "bottle"}]), c.error)
            events = [e.kind for e in c.drain_events()]
            self.assertNotIn("grasp_lost", events)
            self.assertEqual(len(c.results), 2)
            self.assertEqual({r["op"] for r in c.results}, {"optical", "weigh"})
        finally:
            c.close()

    def test_2_station_c_offcenter_recenter_and_optical(self):
        """Reproduces 00:01:17: off-center slip during bottle transport recenters and passes Station C optical check."""
        c = WetCell()
        try:
            self.assertIsNone(_run(c, [{"op": "pick", "object": "bottle"}]), c.error)
            # Perturb held bottle horizontally by ~10 mm inside grasp (simulating transport slip)
            adr = c.m.jnt_qposadr[c.m.body_jntadr[c.bodies["bottle"].id]]
            c.d.qpos[adr] += 0.006
            c.d.qpos[adr + 1] -= 0.008
            self.assertIsNone(
                _run(c, [{"op": "transfer", "object": "bottle", "target": "station_c"}]),
                c.error,
            )
            self.assertTrue(c._at_rest("bottle", STATIONS["station_c"][:2]))
            self.assertIsNone(_run(c, [{"op": "optical", "object": "bottle"}]), c.error)
            self.assertEqual(c.results[-1]["op"], "optical")
        finally:
            c.close()

    def test_3_dense_rack_vial_pick_without_bulldozing_neighbors(self):
        """Reproduces 21:11:57 -> 21:12:04: picking vial_5_2 must not knock away vial_5_1, vial_4_2, or measuring_set."""
        c = WetCell()
        try:
            p_v51_0 = c.world.position("vial_5_1").copy()
            p_v42_0 = c.world.position("vial_4_2").copy()
            p_mset_0 = c.world.position("measuring_set").copy()

            self.assertIsNone(_run(c, [{"op": "navigate", "object": "vial_5_2"}], max_ticks=30000), c.error)
            self.assertIsNone(_run(c, [{"op": "pick", "object": "vial_5_2"}], max_ticks=30000), c.error)
            self.assertEqual(c.world.carried, "vial_5_2")
            self.assertEqual(c.state()["held"], "vial_5_2")

            d_mset = float(np.linalg.norm(c.world.position("measuring_set") - p_mset_0))
            d_v51 = float(np.linalg.norm(c.world.position("vial_5_1") - p_v51_0))
            d_v42 = float(np.linalg.norm(c.world.position("vial_4_2") - p_v42_0))
            self.assertLess(d_mset, 1.0, f"measuring_set shifted by {d_mset:.1f} mm")
            self.assertLess(d_v51, 3.0, f"neighbor vial_5_1 bulldozed by {d_v51:.1f} mm")
            self.assertLess(d_v42, 3.0, f"neighbor vial_4_2 bulldozed by {d_v42:.1f} mm")
        finally:
            c.close()

    def test_4_navigate_bench_zero_measuring_set_collision_and_unified_carried_physics(self):
        """Reproduces 21:09:58 -> 21:10:47: base transit clears measuring_set and ScenePhysicsPool does not fight world.carried."""
        c = WetCell()
        try:
            p_mset_0 = c.world.position("measuring_set").copy()
            self.assertIsNone(
                _run(c, [{"op": "navigate", "object": "measure_cylinder_2"}], max_ticks=30000),
                c.error,
            )
            self.assertIsNone(
                _run(c, [{"op": "pick", "object": "measure_cylinder_2"}], max_ticks=30000),
                c.error,
            )
            self.assertEqual(c.world.carried, "measure_cylinder_2")
            ent_idx = c.scene_physics._key_to_idx["measure_cylinder_2"]
            ent = c.scene_physics._entity_list[ent_idx]
            self.assertEqual(float(np.linalg.norm(ent.lin_vel_mm_s)), 0.0)

            self.assertIsNone(_run(c, [{"op": "navigate", "object": "bench"}], max_ticks=30000), c.error)
            d_mset = float(np.linalg.norm(c.world.position("measuring_set") - p_mset_0))
            self.assertLess(d_mset, 1.0, f"measuring_set collided during navigate: {d_mset:.1f} mm")
            self.assertEqual(c.world.carried, "measure_cylinder_2")
        finally:
            c.close()

    def test_5_skydive_anti_thrashing_post_done_settlement_and_run_logging(self):
        """Verifies M16 anti-self-preemption, post-done settlement, holding guard, and M19 run log JSON creation."""
        with tempfile.TemporaryDirectory() as tmp, SimulationBackend() as b:
            runs_dir = Path(tmp)
            planner = Mock()
            planner.submit.side_effect = [201, 202, 203, 204]
            coord = Coordinator(b, planner, Mock(), Mock())
            view = SimpleNamespace(
                rgba=np.full((480, 640, 4), 120, dtype=np.uint8),
                cell=b,
                catalog=lambda: {row["id"]: row for row in b.objects()},
                render_frame=lambda: None,
            )
            ctrl = SkyDiveStream(
                b,
                coord,
                planner,
                get_view=lambda: view,
                get_provider_model=lambda: ("deepseek", "deepseek-flash"),
                on_trace=Mock(),
                on_status=Mock(),
                on_track=Mock(),
                on_signal=Mock(),
                on_select=Mock(),
                runs_dir=runs_dir,
            )
            ctrl.submit("把琥珀瓶放到C区")
            ctx = {
                "op": "stream_step",
                "session_id": ctrl.session_id,
                "epoch": ctrl.epoch,
                "model": "deepseek-flash",
            }
            # Turn 1 streams transfer(bottle -> station_c).
            ctrl.on_action_delta(
                ctx,
                {
                    "index": 0,
                    "ms": 380,
                    "action": {"op": "transfer", "object": "bottle", "target": "station_c"},
                },
            )
            epoch_after_start = ctrl.epoch
            # Wait briefly until backend reports busy=True.
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not b.latest().robot["busy"]:
                b.sync()
                time.sleep(0.01)
            self.assertTrue(b.latest().robot["busy"])

            # Mid-flight duplicate pick & transfer must be idempotently skipped (ZERO self-preemption!).
            ok_dup1, det1 = ctrl.execute_action({"op": "pick", "object": "bottle"})
            ok_dup2, det2 = ctrl.execute_action(
                {"op": "transfer", "object": "bottle", "target": "station_c"}
            )
            self.assertTrue(ok_dup1 and det1 == "already_executing")
            self.assertTrue(ok_dup2 and det2 == "already_executing")
            self.assertEqual(ctrl.epoch, epoch_after_start)

            # Model emits done while motion is still in-flight -> controller defers stop until motion settles!
            ctx_now = dict(ctx, epoch=ctrl.epoch)
            ctrl.on_turn_done(
                ctx_now,
                {
                    "type": "result",
                    "status": "done",
                    "message": "已放至C区",
                    "actions": [{"op": "transfer", "object": "bottle", "target": "station_c"}],
                    "first_action_ms": 380,
                    "ms": 510,
                },
            )
            self.assertTrue(ctrl.active)  # Still waiting for physical motion to finish!

            # Let physical transfer complete and pump ctrl.tick().
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline and ctrl.active:
                b.sync()
                for ev in b.poll_events():
                    ctrl.on_execution_event(ev)
                ctrl.tick()
                time.sleep(0.02)

            self.assertFalse(ctrl.active, "SkyDiveStream did not finalize after settlement")
            self.assertIsNone(b.error)

            # Verify M19 flight-recorder run log was written cleanly!
            logs = list(runs_dir.glob("*.json"))
            self.assertEqual(len(logs), 1)
            rec = json.loads(logs[0].read_text(encoding="utf8"))
            self.assertEqual(rec["mode"], "skydive_stream")
            self.assertEqual(rec["goal"], "把琥珀瓶放到C区")
            self.assertEqual(rec["first_action_ms"], 380)
            self.assertIsNone(rec["error"])
            self.assertEqual(len(rec["plan"]), 1)

    def test_6_flow_timeline_covers_all_new_bimanual_and_posture_ops(self):
        """Reproduces callbacks.log 00:03:18 KeyError in Flow.begin."""
        flow = Flow()
        flow.begin(
            [
                {"op": "hand_posture", "arm": "left", "posture": "hook"},
                {
                    "op": "dual_reach",
                    "left_x": 380,
                    "left_y": -110,
                    "left_z": 165,
                    "right_x": -110,
                    "right_y": -110,
                    "right_z": 165,
                },
                {"op": "bimanual_move", "direction": [0, 0, 1], "distance_mm": 60},
                {"op": "locomote", "forward": 200},
                {"op": "manipulate", "object": "bottle"},
                {"op": "transfer", "object": "jar", "target": "left_palm"},
                {"op": "transfer", "object": "bottle", "target": "right_palm"},
                {"op": "future_unknown_op"},
            ],
            held=None,
        )
        self.assertIn("放入左手掌", flow.steps)
        self.assertIn("放入右手掌", flow.steps)
        self.assertGreaterEqual(len(flow.steps), 8)

    def test_7_pick_and_place_into_left_palm_all_three_items(self):
        """Real-MuJoCo-gravity test: pick cube, jar, and bottle and place each stably into the open upturned left palm."""
        for key in ("cube", "jar", "bottle"):
            with self.subTest(object=key):
                c = WetCell()
                try:
                    err = _run(
                        c,
                        [{"op": "transfer", "object": key, "target": "left_palm"}],
                        max_ticks=25000,
                    )
                    self.assertIsNone(err, f"{key} -> left_palm failed: {c.error}")
                    self.assertIsNone(c.held)
                    st = c.state()
                    palm = st.get("palm_hold")
                    self.assertIsNotNone(palm, f"{key} not detected on upturned left palm")
                    self.assertEqual(palm["arm"], "left")
                    self.assertEqual(palm["object"], key)
                    wt = float(c.m.body_mass[c.bodies[key].id] * 9.81)
                    self.assertGreaterEqual(palm["support_n"], 0.45 * wt)
                    self.assertGreater(c.position(key)[2], 180.0)
                    # Hold another 1.0 s (500 ticks) of free gravity to prove zero roll-off!
                    c.advance(500)
                    self.assertGreater(c.position(key)[2], 180.0)
                    self.assertIsNotNone(c.palm_hold_state())
                finally:
                    c.close()

    def test_8_symmetric_right_palm_and_auto_handoff_palm_placement(self):
        """Real-MuJoCo-gravity test: place bottle and already-right-held cube into the open upturned right palm."""
        # Case A: direct left-pick -> right_palm
        c1 = WetCell()
        try:
            self.assertIsNone(
                _run(c1, [{"op": "transfer", "object": "bottle", "target": "right_palm"}], max_ticks=25000),
                c1.error,
            )
            palm1 = c1.state().get("palm_hold")
            self.assertIsNotNone(palm1)
            self.assertEqual(palm1["arm"], "right")
            self.assertEqual(palm1["object"], "bottle")
            self.assertGreater(c1.position("bottle")[2], 180.0)
        finally:
            c1.close()

        # Case B: right hand already holds jar -> asked to place into right_palm -> auto-handoffs to left -> places into right_palm!
        c2 = WetCell()
        try:
            self.assertIsNone(_run(c2, [{"op": "pick", "object": "jar", "arm": "right"}]), c2.error)
            self.assertEqual((c2.held, c2.gripper.side), ("jar", "right"))
            self.assertIsNone(
                _run(c2, [{"op": "place", "object": "jar", "target": "right_palm"}], max_ticks=35000),
                c2.error,
            )
            palm2 = c2.state().get("palm_hold")
            self.assertIsNotNone(palm2)
            self.assertEqual(palm2["arm"], "right")
            self.assertEqual(palm2["object"], "jar")
            self.assertGreater(c2.position("jar")[2], 180.0)
        finally:
            c2.close()

    def test_9_freeform_steer_bimanual_palm_cup_approach_and_release(self):
        """Verifies raw SkyDive steer() reach(allow_contact=True) + palm_cup can bring held jar onto upturned left palm without collision blocks."""
        from intent_arbiter import ActionEnvelope

        c = WetCell()
        try:
            self.assertIsNone(_run(c, [{"op": "pick", "object": "jar", "arm": "right"}]), c.error)

            def steer(act):
                grp = c.skills.group(act)
                rev = c.skills.arbiter.revision(grp)
                return c.steer(
                    ActionEnvelope.create(
                        act,
                        c.session_id,
                        c.epoch,
                        c.action_id,
                        rev,
                        c.seq,
                    )
                )

            # Stage right arm up & turn left hand into upturned palm_cup bowl via steer()!
            r1 = steer({"op": "reach", "arm": "right", "x": 140.0, "y": -85.0, "z": 295.0})
            self.assertTrue(r1.accepted, r1.reason)
            c.advance(450)
            r2 = steer({"op": "hand_posture", "arm": "left", "posture": "palm_cup", "duration": 0.35})
            self.assertTrue(r2.accepted, r2.reason)
            r3 = steer(
                {
                    "op": "reach",
                    "arm": "left",
                    "x": 245.0,
                    "y": -115.0,
                    "z": 285.0,
                    "pitch": 121.0,
                    "yaw": 45.0,
                    "allow_contact": True,
                }
            )
            self.assertTrue(r3.accepted, r3.reason)
            c.advance(950)
            self.assertIsNone(c.error)

            # Compute live left palm pad and steer right arm holding jar directly onto left palm with allow_contact=True!
            mc = c.d.geom_xpos[c.m.geom("left_hand_C_MC").id]
            pp = np.mean([c.d.body(f"left_{f}_PP").xpos for f in ("index", "middle", "ring")], axis=0)
            pad = (0.28 * mc + 0.72 * pp) * 1000.0
            offset = c.wbc.pose(c, "right")[:3] - c.position("jar")
            r4 = steer(
                {
                    "op": "reach",
                    "arm": "right",
                    "x": float(pad[0] + offset[0]),
                    "y": float(pad[1] + offset[1]),
                    "z": float(pad[2] + 68.0 + offset[2]),
                    "allow_contact": True,
                    "limit_n": 24.0,
                }
            )
            self.assertTrue(r4.accepted, f"CollisionGuard blocked palm approach: {r4.reason}")
            c.advance(950)
            self.assertIsNone(c.error, f"Runtime collision fault during palm contact: {c.error}")
        finally:
            c.close()


if __name__ == "__main__":
    unittest.main()
