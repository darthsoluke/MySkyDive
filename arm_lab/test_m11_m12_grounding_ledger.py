"""Headless verification for M11 point_to_3d grounding, M12 AttemptLedger, and M14 Physics HUD math."""

import math
import unittest
from types import SimpleNamespace

import numpy as np
from attempt_ledger import AttemptLedger
from lab_world import display
from physics_hud import (
    collect_contact_vectors,
    collect_selected_handle,
    project_table_point,
)
from point_grounding import ground_box, ground_pixel
from render_scene import H, W
from scene import Camera
from sensor_camera import SensorCamera
from world_model import WorldModel


def _synthetic_frame(cam: SensorCamera, plane_z_m: float = 0.15, *, add_bg_wall: bool = True):
    """Build a calibrated synthetic RGB-D SensorFrame for a horizontal surface at z = plane_z_m."""
    h, w = cam.height, cam.width
    depth = np.full((h, w), 3.0 if add_bg_wall else 0.0, dtype=np.float64)
    valid = np.full((h, w), bool(add_bg_wall), dtype=bool)
    # Render a 120x120 mm horizontal patch at (0.10, -0.15, plane_z_m) into the depth buffer.
    ys, xs = np.mgrid[0:h, 0:w]
    uv = np.stack((xs, ys), axis=-1).astype(np.float64)
    # Ray directions in world frame for unit depth.
    p0 = cam.world_from_camera[:3, 3]
    p1 = cam.unproject(uv, np.ones((h, w), dtype=np.float64))
    dirs = p1 - p0
    # Intersect z = plane_z_m: p0[2] + t * dirs[..., 2] = plane_z_m
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (plane_z_m - p0[2]) / dirs[..., 2]
    hit = p0 + dirs * t[..., None]
    on_patch = (
        (t > cam.near)
        & (t < cam.far)
        & (np.abs(hit[..., 0] - 0.10) <= 0.06)
        & (np.abs(hit[..., 1] - (-0.15)) <= 0.06)
    )
    depth[on_patch] = t[on_patch]
    valid[on_patch] = True
    return SimpleNamespace(cameras={"head": cam}, depth=depth, valid=valid, frame_seq=42)


class M11M12M14Tests(unittest.TestCase):
    def test_1_point_to_3d_grounding_and_open_vocab_world_model(self):
        # Place head camera above looking down-forward at (0.10, -0.15, 0.15) m.
        w, h = 320, 240
        focal = 280.0
        K = np.array([[focal, 0.0, (w - 1) / 2], [0.0, focal, (h - 1) / 2], [0.0, 0.0, 1.0]])
        cam_pos = np.array([0.10, 0.35, 0.75], dtype=np.float64)
        target = np.array([0.10, -0.15, 0.15], dtype=np.float64)
        forward = target - cam_pos
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        T = np.eye(4)
        T[:3, :3] = np.column_stack((right, down, forward))
        T[:3, 3] = cam_pos
        cam = SensorCamera("head", "test_calib", w, h, 0.05, 5.0, K, T)

        frame = _synthetic_frame(cam, plane_z_m=0.15, add_bg_wall=True)
        # Project exact target center into normalized (u, v) and ground it back to 3D!
        uv_px, _ = cam.project(target)
        u_norm = float(uv_px[0] / (w - 1))
        v_norm = float(uv_px[1] / (h - 1))

        gp = ground_pixel(frame, u_norm, v_norm, camera_id="head", normalized=True)
        np.testing.assert_allclose(gp.point_mm, target * 1000.0, atol=0.5)
        # Horizontal patch normal must point upward (+Z) toward the overhead camera.
        self.assertGreater(gp.normal[2], 0.99)
        self.assertGreater(gp.confidence, 0.8)

        # Box grounding around the patch should also reject background wall (3.0 m) cleanly.
        gb = ground_box(
            frame,
            max(0.0, u_norm - 0.15),
            max(0.0, v_norm - 0.15),
            min(1.0, u_norm + 0.15),
            min(1.0, v_norm + 0.15),
            camera_id="head",
            normalized=True,
        )
        np.testing.assert_allclose(gb.point_mm, target * 1000.0, atol=4.0)
        self.assertGreater(gb.normal[2], 0.98)

        # Persist into open-vocabulary WorldModel without any ground-truth import!
        wm = WorldModel()
        trk = wm.ingest_grounded_point("custom_drawer_handle", gp)
        self.assertEqual(trk.label, "custom_drawer_handle")
        np.testing.assert_allclose(wm.pose_of("custom_drawer_handle"), target * 1000.0, atol=0.5)
        ctx = wm.export_context()
        self.assertEqual(ctx["perception_mode"], "SIM_VISION")
        self.assertTrue(any(t["label"] == "custom_drawer_handle" for t in ctx["tracked_objects"]))

    def test_2_attempt_ledger_stagnation_and_diagnostic_hints(self):
        ledger = AttemptLedger()
        # Two consecutive zero-force contact attempts trigger stagnation hint.
        ledger.record(
            {"op": "compliant_move", "arm": "right", "object": "case_1_top", "direction": [0, -1, 0]},
            {"ok": True, "status": "已完成", "contact_result": {"peak_n": 0.0, "travel_mm": 120.0}},
        )
        self.assertEqual(ledger.stagnation_streak, 1)
        ledger.record(
            {"op": "approach_contact", "arm": "right", "direction": [0, 1, 0]},
            {"ok": False, "status": "LostContact · 探测距离耗尽未检测到接触"},
        )
        self.assertEqual(ledger.stagnation_streak, 2)
        summary = ledger.summary()
        self.assertIn("hint", summary)
        self.assertIn("approach_contact", summary["hint"])

        # Overforce triggers dedicated overforce adaptation hint.
        ledger.record(
            {"op": "compliant_move", "arm": "right", "direction": [0, -1, 0]},
            {"ok": False, "status": "Blocked · 接触超力"},
        )
        self.assertIn("超力", ledger.hint())

        # Successful contact resets stagnation streak cleanly.
        ledger.record(
            {"op": "compliant_move", "arm": "right", "direction": [0, -1, 0]},
            {
                "ok": True,
                "status": "已完成",
                "contact_result": {"peak_n": 8.4, "travel_mm": 150.0, "contacted": "case_1_top"},
            },
        )
        self.assertEqual(ledger.stagnation_streak, 0)
        self.assertIsNone(ledger.hint())

    def test_3_physics_hud_exact_projection_and_collection(self):
        cam = Camera()
        rect = (10.0, 20.0, float(W), float(H))
        test_pt_mm = np.array([120.0, -80.0, 95.0], dtype=float)
        proj = project_table_point(cam, rect, test_pt_mm)
        self.assertIsNotNone(proj)
        sx, sy, depth_cm = proj
        self.assertGreater(depth_cm, 1.0)

        # Invert screen pixel back through Viewport's ray formula and confirm exact alignment!
        px = (sx - rect[0]) * W / rect[2]
        py = (sy - rect[1]) * H / rect[3]
        right, up, back = cam.basis()
        tangent = math.tan(math.radians(cam.fov) * 0.5)
        ray = -back + tangent * ((2 * px + 1 - W) * right + (H - 2 * py - 1) * up) / W
        reconstructed_disp = cam.eye + ray * depth_cm
        np.testing.assert_allclose(reconstructed_disp, display(test_pt_mm), atol=1e-6)

        # Behind-camera point must return None cleanly.
        behind_disp = cam.eye + back * 50.0
        from lab_world import table

        self.assertIsNone(project_table_point(cam, rect, table(behind_disp)))

        # Verify headless vector & handle collection from mock cell frame.
        mock_cell = SimpleNamespace(
            frame=SimpleNamespace(
                robot={
                    "active_contacts": [
                        {
                            "arm": "right",
                            "finger": "index",
                            "object_id": "case_1_top",
                            "point_mm": [3075.0, 2519.0, 0.0],
                            "force_n": [0.0, -8.5, 0.0],
                        }
                    ],
                    "nearby_geometry": [
                        {
                            "id": "case_1_top",
                            "handle_mm": [3075.0, 2519.0, 0.0],
                            "axis": [0.0, -1.0, 0.0],
                            "travel_mm": 310.0,
                            "state": "opened 25%",
                        }
                    ],
                    "hands": {},
                }
            )
        )
        vecs = collect_contact_vectors(mock_cell)
        self.assertEqual(len(vecs), 1)
        self.assertAlmostEqual(vecs[0].magnitude_n, 8.5, places=3)
        handle = collect_selected_handle(mock_cell, "case_1_top")
        self.assertIsNotNone(handle)
        self.assertEqual(handle.travel_mm, 310.0)


if __name__ == "__main__":
    unittest.main()
