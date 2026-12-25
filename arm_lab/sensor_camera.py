"""Table-world metres, OpenCV pixel centres and camera axes (right, down, forward)."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from lab_world import BASIS, ORIGIN

RIG = json.loads(Path(__file__).with_name("sensor_rig.json").read_text(encoding="utf8"))


@dataclass(frozen=True, slots=True)
class SensorCamera:
    camera_id: str
    calibration_id: str
    width: int
    height: int
    near: float
    far: float
    K: np.ndarray
    world_from_camera: np.ndarray

    def project(self, points):
        t = self.world_from_camera
        xyz = (np.asarray(points) - t[:3, 3]) @ t[:3, :3]
        uvz = xyz @ self.K.T
        return uvz[..., :2] / uvz[..., 2:], xyz[..., 2]

    def unproject(self, uv, depth):
        xy = (np.asarray(uv) - self.K[:2, 2]) / self.K.diagonal()[:2]
        local = (
            np.concatenate((xy, np.ones_like(xy[..., 0:1])), axis=-1) * np.asarray(depth)[..., None]
        )
        t = self.world_from_camera
        return local @ t[:3, :3].T + t[:3, 3]

    def matrices(self):
        # RenderScene uses mirrored display centimetres.
        t = self.world_from_camera
        view = np.eye(4)
        view[:3, :3] = t[:3, :3].T @ BASIS.T * 0.01
        view[:3, 3] = -view[:3, :3] @ ORIGIN - t[:3, :3].T @ t[:3, 3]
        w, h, n, f = self.width, self.height, self.near, self.far
        p = np.zeros((4, 4))
        p[0, 0] = 2 * self.K[0, 0] / w
        p[1, 1] = 2 * self.K[1, 1] / h
        p[2, 2] = (f + n) / (f - n)
        p[2, 3] = -2 * f * n / (f - n)
        p[3, 2] = 1
        return view, p @ view


def rig(mounts):
    cameras = {}
    for name, s in RIG["cameras"].items():
        pos, rot = mounts[s["link"]]
        forward = np.asarray(s["forward"], float)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, s["up"])
        right /= np.linalg.norm(right)
        t = np.eye(4)
        t[:3, :3] = rot @ np.column_stack((right, np.cross(forward, right), forward))
        t[:3, 3] = pos + rot @ s["origin"]
        w, h = s["width"], s["height"]
        focal = 0.5 * w / np.tan(np.radians(s["hfov"] * 0.5))
        k = np.array([[focal, 0, (w - 1) / 2], [0, focal, (h - 1) / 2], [0, 0, 1.0]])
        cameras[name] = SensorCamera(name, RIG["calibration_id"], w, h, s["near"], s["far"], k, t)
    return cameras
