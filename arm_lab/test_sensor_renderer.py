import os
import time
import unittest

import numpy as np
from robot_backend import SimulationBackend
from sensor_runtime import SensorClient
from visual_servo import VisualServo


class Rendering(unittest.TestCase):
    def test_wrist_sightlines_and_backpressure(self):
        from sensor_renderer import SensorRenderer
        from sensor_transport import RenderInput
        from wet_cell import WetCell

        data = RenderInput.from_snapshot(WetCell().snapshot())
        renderer = SensorRenderer()
        try:
            for _ in range(3):
                self.assertTrue(renderer.submit(data))
            self.assertFalse(renderer.submit(data))
            deadline = time.monotonic() + 3
            while renderer.pending:
                self.assertLess(time.monotonic(), deadline)
                f = renderer.poll()
                if f is not None:
                    frame = f
            for name in ("left_wrist", "right_wrist"):
                # Read the hardware Z buffer for calibration only. The central
                # optical ray must reach the TCP (181 mm) before any opaque mesh.
                cam = frame.cameras[name]
                raw = renderer.views[name].read(attachment=-1, dtype="f4", components=1)
                depth = np.frombuffer(raw, "f4").reshape(cam.height, cam.width)
                z = depth[cam.height // 2, cam.width // 2]
                self.assertGreater(cam.near * cam.far / (cam.far - (cam.far - cam.near) * z), 0.18)
        finally:
            renderer.close()

    def test_pipeline(self):
        with SimulationBackend() as b, SensorClient(b) as d:
            self.assertNotIn(d.process.pid, [os.getpid(), b.process.pid])
            self.assertTrue(b.steer({"op": "gaze", "head_pitch": 55}).accepted)
            while b.latest().robot["body"]["head_pitch"] < 55:
                d.next_frame()
            for _ in range(10):
                d.next_frame()
            data = []
            start = time.monotonic()
            for _ in range(150):
                f = d.next_frame()
                data.append([f.render_ns / 1e6, f.gpu_ns / 1e6, f.processing_ns / 1e6, f.age_ms])
                for k, h, w in (
                    ("head", 360, 640),
                    ("left_wrist", 240, 320),
                    ("right_wrist", 240, 320),
                ):
                    self.assertEqual(f.rgba[k].shape, (h, w, 4))
                    self.assertEqual(f.rgba[k].dtype, np.uint8)
            fps = len(data) / (time.monotonic() - start)
            p95 = np.percentile(data, 95, axis=0)
            print(d.device, "fps", fps, "P95 ms CPU/GPU/fence inclusive/age", p95, flush=True)
            self.assertEqual(f.depth.dtype, np.float32)
            np.testing.assert_array_equal(f.valid, f.depth > 0)
            self.assertTrue(np.all(f.depth[~f.valid] == 0))
            cam = f.cameras["head"]
            for point in ([0.085, -0.205, 0.006], [0.2, -0.1, 0], [0.12, -0.1, 0]):
                uv = cam.project(point)[0].round().astype(int)
                z = f.depth[uv[1], uv[0]]
                err = abs(cam.unproject(uv, z)[2] - point[2])
                print("plane", point, "error mm", err * 1000)
                self.assertLessEqual(err, 0.003)
            detector = VisualServo()
            obs = detector.measure(f)
            self.assertEqual(detector.ids, (0, 1, 2, 3))
            self.assertTrue(obs.valid)
            if os.environ.get("MSD_CI_RELAXED_PERF") != "1":
                self.assertLessEqual(p95[3], 80)
                self.assertGreaterEqual(fps, 30)
                self.assertLessEqual(p95[2], 25 if d.software else 6)
        self.assertEqual(d.process.returncode, 0)
        self.assertFalse(d.reader.is_alive())


if __name__ == "__main__":
    unittest.main()
