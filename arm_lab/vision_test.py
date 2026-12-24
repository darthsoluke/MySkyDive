"""Synthetic RGB, timestamp and local decoder tests. No devices or network."""

import tempfile
import time
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

import cv2
import numpy as np
from robot_io import JointState, LatestFrame
from vision import Calibration, Vision, VisionError


def state(stamp_ns):
    q = np.zeros((2, 29))
    return JointState(1, stamp_ns, q, q)


class VisionTests(unittest.TestCase):
    def test_sdk_pair(self):
        mailbox = LatestFrame()
        with Vision(mailbox, max_age_ms=200) as camera:
            self.assertIs(camera.latest, mailbox)
            t = time.monotonic_ns() - 10_000_000
            measured = state(t)
            self.assertIsNone(camera.pair(measured))
            rgb = np.full((12, 18, 3), 42, np.uint8)
            frame = mailbox.publish(rgb[:, ::-1], t + 5_000_000)
            rgb.fill(88)
            pair = camera.pair(measured, max_skew_ms=5)
            self.assertIs(pair.state, measured)
            self.assertIs(pair.frame, frame)
            self.assertTrue(pair.frame.image.flags.c_contiguous)
            self.assertFalse(pair.frame.image.flags.writeable)
            self.assertTrue((pair.frame.image == 42).all())
            self.assertEqual(pair.skew_ms, 5)
            self.assertIsNone(camera.pair(measured, max_skew_ms=4.9))
            self.assertIsNone(camera.pair(measured, after=frame.seq))
            self.assertEqual(camera.pair(state(t + 6_000_000)).skew_ms, -1)
            self.assertIsNone(camera.pair(state(t - 300_000_000), max_skew_ms=500))
            self.assertIsNone(camera.pair(state(t + 100_000_000), max_skew_ms=500))
        self.assertIsNone(camera.pair(measured))
        self.assertRaises(VisionError, camera.open)

    def test_expired_frame(self):
        with Vision(None) as camera:
            t = time.monotonic_ns()
            camera.latest.publish(np.zeros((4, 4, 3), np.uint8), t - 500_000_000)
            self.assertIsNone(camera.pair(state(t), max_skew_ms=1000))

    def test_local_video(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "synthetic.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (160, 96))
            self.assertTrue(writer.isOpened())
            try:
                for i in range(12):
                    writer.write(np.full((96, 160, 3), (15 + i, 40, 210), np.uint8))
            finally:
                writer.release()
            with Vision(path, max_age_ms=500) as camera:
                first = camera.latest.get(max_age_ms=500)
                self.assertEqual(first.image.shape, (96, 160, 3))
                self.assertGreater(first.image[0, 0, 0], 200)
                self.assertLess(first.image[0, 0, 2], 40)
                self.assertIsNotNone(camera.pair(state(first.stamp_ns), 0))
                limit = time.monotonic() + 3
                while not camera.ended and not camera.error and time.monotonic() < limit:
                    time.sleep(0.005)
                self.assertIsNone(camera.error)
                self.assertTrue(camera.ended)
                last = camera.latest.get(max_age_ms=500)
                self.assertEqual(last.seq, 12)
                self.assertGreater(last.stamp_ns - first.stamp_ns, 350_000_000)

    def test_mock_camera(self):
        # Simulate a removable USB camera without even enumerating devices.
        disconnect = Event()
        count = 0

        def read():
            nonlocal count
            if count:
                disconnect.wait(2)
                return False, None
            count += 1
            return True, np.array([[[7, 8, 9]]], np.uint8)

        with patch.object(cv2, "VideoCapture") as backend:
            handle = backend.return_value
            handle.read.side_effect = read
            with Vision("0", width=640, height=360, fps=30) as camera:
                backend.assert_called_once_with(0)
                handle.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 640)
                frame = camera.latest.get()
                self.assertEqual(frame.image[0, 0].tolist(), [9, 8, 7])
                disconnect.set()
                limit = time.monotonic() + 1
                while not camera.error and time.monotonic() < limit:
                    time.sleep(0.001)
                self.assertTrue(camera.error)
                self.assertIsNone(camera.pair(state(frame.stamp_ns)))
            handle.release.assert_called_once()

    def test_source_failure(self):
        self.assertRaises(ValueError, Vision, -1)
        self.assertRaises(ValueError, Vision, "rtsp://unused/video")
        self.assertRaises(ValueError, Vision, "//unused/video")
        with patch.object(cv2, "VideoCapture") as backend:
            backend.return_value.isOpened.return_value = False
            camera = Vision(5)
            self.assertRaises(VisionError, camera.open)
            self.assertTrue(camera.error)
            backend.return_value.release.assert_called_once()

    def test_depth(self):
        transform = np.array([[0, -1, 0, 0.2], [1, 0, 0, 0.1], [0, 0, 1, -0.25], [0, 0, 0, 1.0]])
        calibration = Calibration(500, 400, 320, 240, transform)
        transform[:] = 0
        np.testing.assert_allclose(calibration.to_robot(370, 320, 2), [-0.2, 0.3, 1.75])
        points = calibration.to_robot([320, 370], 240, [1, 2])
        np.testing.assert_allclose(points, [[0.2, 0.1, 0.75], [0.2, 0.3, 1.75]])
        self.assertRaises(ValueError, calibration.to_robot, 10, 20, 0)
        self.assertRaises(ValueError, Calibration, 0, 400, 320, 240, np.eye(4))
        self.assertRaises(ValueError, Calibration, 500, 400, 320, 240, np.diag([1, -1, 1, 1]))


if __name__ == "__main__":
    unittest.main()
