"""Local RGB capture and timestamp pairing with G1 telemetry."""

import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from time import monotonic_ns

import numpy as np
from robot_io import Frame, JointState, LatestFrame


class VisionError(RuntimeError):
    """Frame acquisition failed."""


@dataclass(frozen=True, slots=True)
class Observation:
    frame: Frame
    state: JointState
    skew_ms: float


@dataclass(frozen=True, slots=True, eq=False)
class Calibration:
    """Rectified RGB intrinsics in pixels and camera-to-robot rigid transform in metres."""

    fx: float
    fy: float
    cx: float
    cy: float
    camera_to_robot: np.ndarray

    def __post_init__(self):
        if (
            not np.isfinite([self.fx, self.fy, self.cx, self.cy]).all()
            or min(self.fx, self.fy) <= 0
        ):
            raise ValueError("Invalid camera intrinsics")
        transform = np.asarray(self.camera_to_robot, dtype=np.float64)
        rotation = transform[:3, :3] if transform.ndim == 2 else None
        if (
            transform.shape != (4, 4)
            or not np.isfinite(transform).all()
            or not np.allclose(transform[3], (0, 0, 0, 1))
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)
        ):
            raise ValueError("Expected a rigid 4x4 camera-to-robot transform")
        matrix = np.frombuffer(transform.tobytes(), np.float64).reshape(4, 4)
        object.__setattr__(self, "camera_to_robot", matrix)

    def to_robot(self, u, v, depth_m):
        """Unproject registered pixel(s) and optical-axis depth to robot XYZ metres."""
        u, v, z = np.broadcast_arrays(*[np.asarray(a, dtype=np.float64) for a in (u, v, depth_m)])
        if not np.isfinite([u, v, z]).all() or np.any(z <= 0):
            raise ValueError("Expected finite pixels and positive measured depth")
        xyz = np.stack(((u - self.cx) * z / self.fx, (v - self.cy) * z / self.fy, z), axis=-1)
        return xyz @ self.camera_to_robot[:3, :3].T + self.camera_to_robot[:3, 3]


def _source(value):
    if value is None or isinstance(value, LatestFrame):
        return None
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    if type(value) is int:
        if value < 0:
            raise ValueError("Expected a nonnegative camera index")
        return value
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError("Expected a camera index, local video path or LatestFrame")
    path = os.fspath(value)
    if "://" in path or path.startswith(("//", "\\\\")):
        raise ValueError("Only local video files are accepted")
    file = Path(path)
    if not file.is_file():
        raise ValueError("Local video file does not exist")
    return str(file.resolve())


class Vision:
    """An explicit, single-use capture session. Only the reader owns the OpenCV handle."""

    def __init__(self, source, *, width=None, height=None, fps=None, max_age_ms=100):
        self.source = _source(source)
        self.latest = source if isinstance(source, LatestFrame) else LatestFrame()
        for value in (max_age_ms, width, height, fps):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("Capture dimensions and timing must be positive")
        self.max_age_ms = max_age_ms
        self.width, self.height, self.fps = width, height, fps
        self.error = None
        self.ended = False
        self._thread = None
        self._ready = threading.Event()
        self._stop = threading.Event()

    def open(self):
        if self._thread or self._ready.is_set() or self._stop.is_set():
            raise VisionError("Capture session cannot be reused")
        if self.source is None:
            self._ready.set()
            return self
        self._thread = threading.Thread(target=self._capture, name="MSD RGB", daemon=True)
        self._thread.start()
        if not self._ready.wait(5):
            self.error = "Timed out waiting for first RGB frame"
        if self.error:
            self.close()
            raise VisionError(self.error)
        return self

    __enter__ = open

    def __exit__(self, *_):
        self.close()

    def _capture(self):
        try:
            import cv2
        except ImportError as exc:
            self.error = str(exc)
            self._ready.set()
            return

        cap = None
        try:
            camera = isinstance(self.source, int)
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                raise VisionError("Cannot open requested camera or video")
            if camera:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                for prop, value in (
                    (cv2.CAP_PROP_FRAME_WIDTH, self.width),
                    (cv2.CAP_PROP_FRAME_HEIGHT, self.height),
                    (cv2.CAP_PROP_FPS, self.fps),
                ):
                    if value is not None:
                        cap.set(prop, value)
            else:
                fps = self.fps or cap.get(cv2.CAP_PROP_FPS)
                if not math.isfinite(fps) or fps <= 0:
                    raise VisionError("Video has no frame rate. Specify fps for playback.")
                interval = 1_000_000_000 / fps
            while not self._stop.is_set():
                ok, bgr = cap.read()
                stamp = monotonic_ns()
                if self._stop.is_set():
                    break
                if not ok:
                    if not camera and self._ready.is_set():
                        self.ended = True
                        break
                    raise VisionError("No frame received from capture source")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                self.latest.publish(rgb, stamp)
                if not self._ready.is_set():
                    next_frame = stamp
                    self._ready.set()
                if not camera:
                    next_frame += interval
                    self._stop.wait(max(0, next_frame - monotonic_ns()) / 1e9)
        except (cv2.error, OSError, ValueError, RuntimeError, OverflowError) as exc:
            self.error = str(exc)
        finally:
            if cap is not None:
                cap.release()
            self._ready.set()

    def pair(self, robot_state, max_skew_ms=30, *, after=0):
        if not math.isfinite(max_skew_ms) or max_skew_ms < 0:
            raise ValueError("Maximum skew must be nonnegative")
        if robot_state is None or self._stop.is_set() or self.error:
            return None
        frame = self.latest.get(max_age_ms=self.max_age_ms, after=after)
        if frame is None:
            return None
        now = monotonic_ns()
        age = self.max_age_ms * 1_000_000
        if not 0 <= now - robot_state.stamp_ns < age or now - frame.stamp_ns >= age:
            return None
        skew = (frame.stamp_ns - robot_state.stamp_ns) / 1_000_000
        if abs(skew) > max_skew_ms:
            return None
        return Observation(frame, robot_state, skew)

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
            if self._thread.is_alive() and not self.error:
                self.error = "Camera backend is still blocked in capture"
