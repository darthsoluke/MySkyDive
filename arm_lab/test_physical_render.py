"""Cross-check station poses against native MuJoCo geometry and both renderer inputs."""

import os
import pickle
import time
import unittest
from unittest.mock import Mock

import numpy as np
from lab_world import BASIS, ORIGIN
from physical_world import RENDER_BODIES
from render_scene import RenderScene
from robot_backend import SimulationBackend
from scene import Camera
from sensor_renderer import SensorRenderer
from sensor_runtime import SensorClient
from sensor_transport import RenderInput
from wet_cell import WetCell


class StationRendering(unittest.TestCase):
    def test_same_frame(self):
        c = WetCell()
        observer = RenderScene()
        observer.render = Mock()
        sensor = SensorRenderer()
        self.addCleanup(sensor.close)
        cam = Camera()
        eye, at = cam.eye.copy(), cam.at.copy()
        # Give the passive joints initial velocities for this calibration run.
        for key, v in (("drawer_x", 0.35), ("door_z", 0.9), ("dial_z", 1.2), ("travel", 0.15)):
            c.d.joint(key).qvel[:] = v
        start = c.snapshot().physical_scene
        self.assertEqual(len(start.poses), len(RENDER_BODIES))
        errors = []
        for _ in range(5):
            c.advance(12)
            frame = c.snapshot()
            self.assertEqual(frame.poses.shape, (123, 12))
            payload = pickle.loads(pickle.dumps(RenderInput.from_snapshot(frame)))
            self.assertEqual(payload.seq, payload.physical_scene.seq)
            self.assertFalse(payload.physical_scene.poses.flags.writeable)
            with self.assertRaises(ValueError):
                payload.physical_scene.poses.setflags(write=True)
            observer.visual.sync(frame.visual, frame.robot["dex"]["mode"])
            observer.draw(frame.poses, cam, physical_scene=frame.physical_scene)
            matrices = observer.render.call_args.args[0]
            sensor.assets.prepare(payload)
            sensed = sensor.assets.instances[:, :12].reshape(-1, 3, 4)
            active = observer.links >= observer.scene.physical_start
            np.testing.assert_array_equal(matrices[active], sensed[active])
            self.assertEqual(
                len(observer.geom_rows), sum(c.m.body(k).geomnum[0] for k in RENDER_BODIES)
            )
            for name, row in observer.geom_rows.items():
                actual = c.d.geom(name)
                xyz = (matrices[row, :, 3] - ORIGIN) @ BASIS * 0.01
                R = matrices[row, :, :3].astype(float)
                R /= np.linalg.norm(R, axis=0)
                delta = (BASIS @ R @ BASIS.T) @ actual.xmat.reshape(3, 3).T
                angle = np.degrees(np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1)))
                errors.append([np.linalg.norm(xyz - actual.xpos) * 1000, angle])
        self.assertFalse(np.array_equal(start.poses, frame.physical_scene.poses))
        np.testing.assert_array_equal(cam.eye, eye)
        np.testing.assert_array_equal(cam.at, at)
        print("Station geometry max mm/deg", np.max(errors, axis=0))
        self.assertLessEqual(np.max(errors), 0.1)

    def test_worker_frames(self):
        with SimulationBackend() as c, SensorClient(c) as d:
            snapshot = c.latest()
            self.assertEqual(snapshot.seq, snapshot.physical_scene.seq)
            self.assertFalse(snapshot.physical_scene.poses.flags.writeable)
            for _ in range(12):
                d.next_frame()
            start = time.monotonic()
            samples = []
            for _ in range(150):
                frame = d.next_frame()
                self.assertEqual(frame.depth.shape, (360, 640))
                self.assertEqual(set(frame.rgba), {"head", "left_wrist", "right_wrist"})
                samples.append(frame.processing_ns / 1e6)
            fps = len(samples) / (time.monotonic() - start)
            p95 = np.percentile(samples, 95)
            print(d.device, "three cameras FPS, P95 ms", fps, p95)
            if os.environ.get("MSD_CI_RELAXED_PERF") != "1":
                self.assertLessEqual(p95, 25 if d.software else 6)
                self.assertGreaterEqual(fps, 30)


if __name__ == "__main__":
    unittest.main()
