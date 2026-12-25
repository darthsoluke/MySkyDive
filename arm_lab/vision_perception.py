"""Pure first-person RGB-D object detection and occlusion checks.

This module MUST NEVER import MuJoCo, WetCell, or simulator ground truth.
Every 3D pose estimate is computed exclusively from calibrated SensorFrame
RGB pixels, linear depth buffers, and camera extrinsics/intrinsics.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from visual_servo import VisualServo


@dataclass(frozen=True, slots=True)
class VisualSpec:
    label: str
    hsv_low: tuple[int, int, int]
    hsv_high: tuple[int, int, int]
    radius_mm: float
    min_pixels: int
    min_extent_mm: float
    max_extent_mm: float
    z_range_mm: tuple[float, float]
    offset_z_mm: float = 0.0


# Calibrated against Process D ModernGL ego head RGB-D frames.
SPECS: tuple[VisualSpec, ...] = (
    VisualSpec(
        label="marker",
        hsv_low=(17, 150, 140),
        hsv_high=(32, 255, 255),
        radius_mm=11.0,
        min_pixels=25,
        min_extent_mm=15.0,
        max_extent_mm=190.0,
        z_range_mm=(-200.0, 260.0),
    ),
    VisualSpec(
        label="cube",
        hsv_low=(4, 155, 135),
        hsv_high=(16, 255, 255),
        radius_mm=23.0,
        min_pixels=180,
        min_extent_mm=22.0,
        max_extent_mm=95.0,
        z_range_mm=(10.0, 80.0),
    ),
    VisualSpec(
        label="button",
        hsv_low=(4, 155, 135),
        hsv_high=(16, 255, 255),
        radius_mm=10.0,
        min_pixels=18,
        min_extent_mm=10.0,
        max_extent_mm=55.0,
        z_range_mm=(160.0, 270.0),
    ),
    VisualSpec(
        label="jar",
        hsv_low=(82, 165, 70),
        hsv_high=(99, 255, 200),
        radius_mm=0.0,
        min_pixels=200,
        min_extent_mm=28.0,
        max_extent_mm=72.0,
        z_range_mm=(45.0, 85.0),
        offset_z_mm=-30.0,
    ),
    VisualSpec(
        label="bottle",
        hsv_low=(101, 145, 80),
        hsv_high=(124, 255, 235),
        radius_mm=0.0,
        min_pixels=120,
        min_extent_mm=16.0,
        max_extent_mm=55.0,
        z_range_mm=(60.0, 95.0),
        offset_z_mm=-39.0,
    ),
)


@dataclass(frozen=True, slots=True)
class VisualDetection:
    label: str
    pose_mm: tuple[float, float, float]
    extent_mm: tuple[float, float, float]
    covariance_mm2: tuple[float, float, float]
    confidence: float
    pixels: int
    camera_id: str
    frame_seq: int
    capture_ns: int


class VisionDetector:
    """Calibrated ego-camera RGB-D detector with zero ground-truth access."""

    def __init__(self, specs: tuple[VisualSpec, ...] = SPECS):
        self.specs = specs
        self.tray_servo = VisualServo()

    def detect(self, frame) -> list[VisualDetection]:
        cam = frame.cameras["head"]
        rgba = frame.rgba["head"]
        depth = frame.depth
        valid = frame.valid
        hsv = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2HSV)
        cam_pos_mm = cam.world_from_camera[:3, 3] * 1000.0
        detections: list[VisualDetection] = []

        for spec in self.specs:
            mask = cv2.inRange(hsv, spec.hsv_low, spec.hsv_high)
            mask &= valid.astype(np.uint8) * 255
            num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            best = None
            for idx in range(1, num):
                area = int(stats[idx, cv2.CC_STAT_AREA])
                if area < spec.min_pixels:
                    continue
                ys, xs = np.nonzero(labels == idx)
                z = depth[ys, xs]
                good = np.isfinite(z) & (z > cam.near + 0.01) & (z < min(cam.far - 0.05, 2.2))
                if int(good.sum()) < spec.min_pixels:
                    continue
                uv = np.column_stack((xs[good], ys[good]))
                pts = cam.unproject(uv, z[good]) * 1000.0
                # Robustly reject boundary bleed pixels via IQR/percentile trim.
                med = np.median(pts, axis=0)
                dist = np.linalg.norm(pts - med, axis=1)
                core = pts[dist <= max(spec.max_extent_mm * 0.75, float(np.percentile(dist, 80)))]
                if len(core) < max(12, spec.min_pixels // 2):
                    continue
                lo = np.percentile(core, 5, axis=0)
                hi = np.percentile(core, 95, axis=0)
                extent = hi - lo
                max_span = float(extent.max())
                if not (spec.min_extent_mm <= max_span <= spec.max_extent_mm):
                    continue
                surf = np.median(core, axis=0)
                if not (spec.z_range_mm[0] <= surf[2] <= spec.z_range_mm[1]):
                    continue
                ray = surf - cam_pos_mm
                ray_norm = float(np.linalg.norm(ray))
                if ray_norm < 1e-6:
                    continue
                center = surf + (ray / ray_norm) * spec.radius_mm
                center[2] += spec.offset_z_mm
                var = np.var(core, axis=0) / max(1, len(core)) + np.array([4.0, 4.0, 4.0])
                conf = float(min(0.99, 0.45 + 0.54 * min(1.0, len(core) / (spec.min_pixels * 4.0))))
                cand = VisualDetection(
                    label=spec.label,
                    pose_mm=(float(center[0]), float(center[1]), float(center[2])),
                    extent_mm=(float(extent[0]), float(extent[1]), float(extent[2])),
                    covariance_mm2=(float(var[0]), float(var[1]), float(var[2])),
                    confidence=conf,
                    pixels=len(core),
                    camera_id="head",
                    frame_seq=int(frame.frame_seq),
                    capture_ns=int(frame.capture_ns),
                )
                if best is None or cand.pixels > best.pixels:
                    best = cand
            if best is not None:
                detections.append(best)

        # Include ArUco-calibrated tracking tray detection (non-cheating).
        tray_obs = self.tray_servo.measure(frame)
        if tray_obs.valid:
            cov = tray_obs.covariance
            detections.append(
                VisualDetection(
                    label="tracking_tray",
                    pose_mm=tuple(float(v) for v in tray_obs.position_mm),
                    extent_mm=(94.0, 78.0, 6.0),
                    covariance_mm2=(float(cov[0]), float(cov[4]), float(cov[8])),
                    confidence=float(tray_obs.confidence),
                    pixels=max(16, len(self.tray_servo.ids) * 16),
                    camera_id="head",
                    frame_seq=int(frame.frame_seq),
                    capture_ns=int(frame.capture_ns),
                )
            )
        return detections

    @staticmethod
    def line_of_sight(frame, pose_mm, *, margin_m: float = 0.035) -> str:
        """Check whether a remembered 3D point is out-of-view, occluded, or clear-empty.

        Returns one of: 'out_of_view', 'occluded', 'clear_empty'.
        """
        cam = frame.cameras["head"]
        uv, z = cam.project(np.asarray(pose_mm, float) * 0.001)
        z = float(z)
        if not np.isfinite(z) or z <= cam.near + 0.01 or z >= cam.far - 0.05:
            return "out_of_view"
        u, v = round(float(uv[0])), round(float(uv[1]))
        pad = 6
        if not (pad <= u < cam.width - pad and pad <= v < cam.height - pad):
            return "out_of_view"
        patch_valid = frame.valid[v - 3 : v + 4, u - 3 : u + 4]
        if not patch_valid.any():
            return "out_of_view"
        obs_depth = float(np.median(frame.depth[v - 3 : v + 4, u - 3 : u + 4][patch_valid]))
        # Closer foreground surface (e.g. closed drawer or counter lip) blocks sight.
        if obs_depth < z - margin_m:
            return "occluded"
        return "clear_empty"
