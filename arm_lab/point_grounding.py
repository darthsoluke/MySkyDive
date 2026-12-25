"""Pure RGB-D pixel/box to 3D table-frame grounding (zero ground-truth imports).

Allows any multimodal VLM or visual planner to point at `(u, v)` or `[u0, v0, u1, v1]`
on a calibrated SensorFrame (head or wrist RGB-D camera) and obtain exact 3D table-frame
coordinates (mm), surface approach normal, and local 3D patch bounds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class GroundedPoint:
    point_mm: tuple[float, float, float]
    normal: tuple[float, float, float]
    bbox_min_mm: tuple[float, float, float]
    bbox_max_mm: tuple[float, float, float]
    depth_mm: float
    valid_pixels: int
    confidence: float
    camera_id: str
    frame_seq: int
    pixel_uv: tuple[float, float]

    def as_dict(self) -> dict:
        return {
            "point_mm": [round(float(v), 2) for v in self.point_mm],
            "normal": [round(float(v), 4) for v in self.normal],
            "bbox_min_mm": [round(float(v), 2) for v in self.bbox_min_mm],
            "bbox_max_mm": [round(float(v), 2) for v in self.bbox_max_mm],
            "depth_mm": round(float(self.depth_mm), 1),
            "valid_pixels": int(self.valid_pixels),
            "confidence": round(float(self.confidence), 3),
            "camera_id": self.camera_id,
            "frame_seq": int(self.frame_seq),
            "pixel_uv": [round(float(v), 2) for v in self.pixel_uv],
        }


def _resolve_depth(frame, camera_id: str) -> tuple[object, np.ndarray, np.ndarray]:
    if camera_id not in frame.cameras:
        raise ValueError(f"未知相机: {camera_id}")
    cam = frame.cameras[camera_id]
    depth = frame.depth[camera_id] if isinstance(frame.depth, dict) else frame.depth
    valid = frame.valid[camera_id] if isinstance(frame.valid, dict) else frame.valid
    if depth is None or valid is None:
        raise ValueError(f"相机 {camera_id} 缺少深度缓冲")
    return cam, np.asarray(depth, dtype=np.float64), np.asarray(valid, dtype=bool)


def _estimate_normal(pts_mm: np.ndarray, center_mm: np.ndarray, cam_pos_mm: np.ndarray) -> np.ndarray:
    to_cam = cam_pos_mm - center_mm
    to_cam_norm = float(np.linalg.norm(to_cam))
    fallback = to_cam / to_cam_norm if to_cam_norm > 1e-6 else np.array([0.0, 0.0, 1.0])
    if len(pts_mm) < 4:
        return fallback
    centered = pts_mm - pts_mm.mean(axis=0)
    try:
        _, svals, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return fallback
    if svals[1] < 1e-3:
        return fallback
    normal = vh[-1].astype(np.float64)
    n_norm = float(np.linalg.norm(normal))
    if n_norm < 1e-8:
        return fallback
    normal /= n_norm
    if float(np.dot(normal, fallback)) < 0.0:
        normal = -normal
    return normal


def ground_pixel(
    frame,
    u: float,
    v: float,
    *,
    camera_id: str = "head",
    normalized: bool = True,
    patch_radius: int = 4,
) -> GroundedPoint:
    """Back-project a 2D image point `(u, v)` into 3D table-frame millimetres and surface normal."""
    if not (np.isfinite(u) and np.isfinite(v)):
        raise ValueError("像素坐标必须为有限数值")
    cam, depth, valid = _resolve_depth(frame, camera_id)
    h, w = depth.shape[:2]
    if normalized:
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            raise ValueError("归一化图像坐标 u, v 必须在 [0, 1] 范围内")
        px = float(np.clip(u * (w - 1), 0.0, w - 1))
        py = float(np.clip(v * (h - 1), 0.0, h - 1))
    else:
        if not (0.0 <= u <= w - 1 and 0.0 <= v <= h - 1):
            raise ValueError("像素坐标超出图像范围")
        px, py = float(u), float(v)

    cx, cy = round(px), round(py)
    r = max(1, int(patch_radius))
    ys, xs, dvals = None, None, None
    for rad in (r, r * 2):
        y0, y1 = max(0, cy - rad), min(h, cy + rad + 1)
        x0, x1 = max(0, cx - rad), min(w, cx + rad + 1)
        sub_valid = valid[y0:y1, x0:x1] & np.isfinite(depth[y0:y1, x0:x1]) & (depth[y0:y1, x0:x1] > cam.near)
        if np.any(sub_valid):
            ly, lx = np.nonzero(sub_valid)
            ys = ly + y0
            xs = lx + x0
            dvals = depth[ys, xs]
            break

    if dvals is None or dvals.size == 0:
        raise ValueError("该像素附近没有有效深度测量")

    # Prefer the foreground depth cluster near the queried pixel (prevents background wall bleed).
    center_d = float(depth[cy, cx]) if (valid[cy, cx] and depth[cy, cx] > cam.near) else float(np.percentile(dvals, 25))
    inlier = np.abs(dvals - center_d) <= 0.045
    if int(inlier.sum()) < 3:
        inlier = np.abs(dvals - float(np.median(dvals))) <= 0.08
    if int(inlier.sum()) == 0:
        inlier = np.ones_like(dvals, dtype=bool)

    xs_i = xs[inlier].astype(np.float64)
    ys_i = ys[inlier].astype(np.float64)
    ds_i = dvals[inlier]
    uv = np.column_stack((xs_i, ys_i))
    pts_mm = cam.unproject(uv, ds_i) * 1000.0

    # Sub-pixel bilinear depth interpolation when all 4 corners are valid foreground inliers.
    x0_i, y0_i = int(np.floor(px)), int(np.floor(py))
    x1_i, y1_i = min(w - 1, x0_i + 1), min(h - 1, y0_i + 1)
    corners_ok = (
        valid[y0_i, x0_i]
        and valid[y0_i, x1_i]
        and valid[y1_i, x0_i]
        and valid[y1_i, x1_i]
    )
    if corners_ok:
        d00, d10 = float(depth[y0_i, x0_i]), float(depth[y0_i, x1_i])
        d01, d11 = float(depth[y1_i, x0_i]), float(depth[y1_i, x1_i])
        if max(abs(d00 - center_d), abs(d10 - center_d), abs(d01 - center_d), abs(d11 - center_d)) <= 0.045:
            fx, fy = px - x0_i, py - y0_i
            d_interp = (
                (1.0 - fx) * (1.0 - fy) * d00
                + fx * (1.0 - fy) * d10
                + (1.0 - fx) * fy * d01
                + fx * fy * d11
            )
            point_mm = cam.unproject(np.array([[px, py]], dtype=np.float64), np.array([d_interp]))[0] * 1000.0
        elif valid[cy, cx] and abs(float(depth[cy, cx]) - center_d) <= 0.045:
            point_mm = cam.unproject(np.array([[float(cx), float(cy)]], dtype=np.float64), np.array([float(depth[cy, cx])]))[0] * 1000.0
        else:
            point_mm = np.median(pts_mm, axis=0)
    elif valid[cy, cx] and abs(float(depth[cy, cx]) - center_d) <= 0.045:
        point_mm = cam.unproject(np.array([[float(cx), float(cy)]], dtype=np.float64), np.array([float(depth[cy, cx])]))[0] * 1000.0
    else:
        point_mm = np.median(pts_mm, axis=0)

    cam_pos_mm = cam.world_from_camera[:3, 3] * 1000.0
    normal = _estimate_normal(pts_mm, point_mm, cam_pos_mm)
    bmin = pts_mm.min(axis=0)
    bmax = pts_mm.max(axis=0)
    total_area = float((2 * r + 1) ** 2)
    conf = float(np.clip(0.35 + 0.65 * min(1.0, len(pts_mm) / total_area), 0.1, 0.99))

    return GroundedPoint(
        point_mm=(float(point_mm[0]), float(point_mm[1]), float(point_mm[2])),
        normal=(float(normal[0]), float(normal[1]), float(normal[2])),
        bbox_min_mm=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bbox_max_mm=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        depth_mm=float(np.median(ds_i) * 1000.0),
        valid_pixels=len(pts_mm),
        confidence=conf,
        camera_id=camera_id,
        frame_seq=int(getattr(frame, "frame_seq", 0)),
        pixel_uv=(px, py),
    )


def ground_box(
    frame,
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    *,
    camera_id: str = "head",
    normalized: bool = True,
) -> GroundedPoint:
    """Back-project a 2D bounding box `[u0, v0, u1, v1]` to foreground 3D centroid, bbox and normal."""
    cam, depth, valid = _resolve_depth(frame, camera_id)
    h, w = depth.shape[:2]
    if normalized:
        x0, x1 = sorted((float(u0) * (w - 1), float(u1) * (w - 1)))
        y0, y1 = sorted((float(v0) * (h - 1), float(v1) * (h - 1)))
    else:
        x0, x1 = sorted((float(u0), float(u1)))
        y0, y1 = sorted((float(v0), float(v1)))

    ix0, ix1 = max(0, int(np.floor(x0))), min(w, int(np.ceil(x1)) + 1)
    iy0, iy1 = max(0, int(np.floor(y0))), min(h, int(np.ceil(y1)) + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        raise ValueError("无效的 2D 包围盒范围")

    sub_valid = valid[iy0:iy1, ix0:ix1] & np.isfinite(depth[iy0:iy1, ix0:ix1]) & (depth[iy0:iy1, ix0:ix1] > cam.near)
    if not np.any(sub_valid):
        raise ValueError("框选区域内没有有效深度像素")

    ly, lx = np.nonzero(sub_valid)
    xs = lx + ix0
    ys = ly + iy0
    dvals = depth[ys, xs]
    # Keep nearest foreground object cluster (works even when a loose 2D box is >75% background).
    d_fg = float(np.percentile(dvals, 5))
    inlier = np.abs(dvals - d_fg) <= 0.14
    if int(inlier.sum()) < 3:
        inlier = np.ones_like(dvals, dtype=bool)
    xs_i = xs[inlier].astype(np.float64)
    ys_i = ys[inlier].astype(np.float64)
    ds_i = dvals[inlier]
    # Subsample large boxes cleanly to keep grounding O(1) fast.
    if len(ds_i) > 256:
        stride = max(1, len(ds_i) // 256)
        xs_i, ys_i, ds_i = xs_i[::stride], ys_i[::stride], ds_i[::stride]

    pts_mm = cam.unproject(np.column_stack((xs_i, ys_i)), ds_i) * 1000.0
    center = np.median(pts_mm, axis=0)
    cam_pos_mm = cam.world_from_camera[:3, 3] * 1000.0
    normal = _estimate_normal(pts_mm, center, cam_pos_mm)
    bmin = pts_mm.min(axis=0)
    bmax = pts_mm.max(axis=0)
    conf = float(np.clip(0.4 + 0.6 * min(1.0, len(pts_mm) / 48.0), 0.15, 0.99))

    return GroundedPoint(
        point_mm=(float(center[0]), float(center[1]), float(center[2])),
        normal=(float(normal[0]), float(normal[1]), float(normal[2])),
        bbox_min_mm=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bbox_max_mm=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        depth_mm=float(np.median(ds_i) * 1000.0),
        valid_pixels=len(pts_mm),
        confidence=conf,
        camera_id=camera_id,
        frame_seq=int(getattr(frame, "frame_seq", 0)),
        pixel_uv=(0.5 * (x0 + x1), 0.5 * (y0 + y1)),
    )
