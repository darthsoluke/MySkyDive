import unittest

import numpy as np
from lab_world import display
from sensor_camera import RIG, rig
from wet_cell import WetCell


class CameraTests(unittest.TestCase):
    def test_link_calibration(self):
        s = WetCell().snapshot()
        mounts = dict(reversed(list(s.mounts.items())))
        with self.assertRaises(KeyError):
            rig({})
        for name, cam in rig(mounts).items():
            spec = RIG["cameras"][name]
            pos, rot = mounts[spec["link"]]
            np.testing.assert_allclose(cam.world_from_camera[:3, 3], pos + rot @ spec["origin"])
            self.assertAlmostEqual(np.linalg.det(cam.world_from_camera[:3, :3]), 1)
            if name.endswith("_wrist"):
                tcp = s.robot["left_tcp_mm" if name == "left_wrist" else "tcp_mm"]
                projected, z_tcp = cam.project(np.array(tcp) * 0.001)
                self.assertGreater(z_tcp, cam.near)
                self.assertLess(np.linalg.norm(projected - cam.K[:2, 2]), 1.5)
            uv = np.random.default_rng(22).random((100, 2)) * [cam.width - 1, cam.height - 1]
            depth = np.linspace(0.02, cam.far, 100)
            xyz = cam.unproject(uv, depth)
            actual, z = cam.project(xyz)
            np.testing.assert_allclose(z, depth)
            self.assertLessEqual(np.linalg.norm(actual - uv, axis=1).max(), 1.5)
            _, vp = cam.matrices()
            clip = np.array([vp @ np.r_[display(p * 1000), 1] for p in xyz])
            pixels = (clip[:, :2] / clip[:, 3:] + 1) * [cam.width / 2, cam.height / 2] - 0.5
            self.assertLessEqual(np.linalg.norm(pixels - uv, axis=1).max(), 1.5)

    def test_no_viewport(self):
        import ast
        from pathlib import Path

        for path in [
            *Path(__file__).parent.glob("sensor_*.py"),
            Path(__file__).with_name("visual_servo.py"),
        ]:
            tree = ast.parse(path.read_text(encoding="utf8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotEqual(node.module, "viewport")
                if isinstance(node, ast.Import):
                    self.assertNotIn("viewport", [k.name for k in node.names])
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, ("VideoCapture", "camera"))


if __name__ == "__main__":
    unittest.main()
