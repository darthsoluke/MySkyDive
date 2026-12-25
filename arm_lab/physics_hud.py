"""3D real-time contact force vector & handle axis overlay for the 3D viewport (M14).

Projection and vector extraction use pure NumPy (headlessly testable with zero GUI).
`draw_physics_hud` overlays crisp 3D arrows and Newton badges via QPainter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from lab_world import display
from render_scene import H, W


@dataclass(frozen=True, slots=True)
class ForceVectorOverlay:
    arm: str
    finger: str
    object_id: str
    point_mm: tuple[float, float, float]
    force_n: tuple[float, float, float]
    magnitude_n: float


@dataclass(frozen=True, slots=True)
class HandleAxisOverlay:
    object_id: str
    handle_mm: tuple[float, float, float]
    axis: tuple[float, float, float]
    travel_mm: float
    label: str


def project_table_point(
    camera, rect_xywh: tuple[float, float, float, float], point_mm
) -> tuple[float, float, float] | None:
    """Project a table-frame 3D point (mm) into viewport screen coordinates (sx, sy, depth_cm).

    Exact algebraic inverse of `Viewport`'s ray projection equation. Returns None if behind camera.
    """
    pt_disp = display(np.asarray(point_mm, dtype=np.float64))
    right, up, back = camera.basis()
    rel = pt_disp - camera.eye
    z_cam = -float(rel @ back)
    if z_cam <= 1.0:
        return None
    x_cam = float(rel @ right)
    y_cam = float(rel @ up)
    tangent = math.tan(math.radians(camera.fov) * 0.5)
    if tangent <= 1e-6:
        return None
    px = 0.5 * (W - 1.0 + W * x_cam / (z_cam * tangent))
    py = 0.5 * (H - 1.0 - W * y_cam / (z_cam * tangent))
    rx, ry, rw, rh = rect_xywh
    sx = rx + (px / W) * rw
    sy = ry + (py / H) * rh
    return sx, sy, z_cam


def collect_contact_vectors(cell) -> list[ForceVectorOverlay]:
    """Gather live 3D contact force vectors from ScenePhysicsPool and MuJoCo tactile sensors."""
    out: list[ForceVectorOverlay] = []
    frame = getattr(cell, "frame", None)
    robot = getattr(frame, "robot", None) if frame is not None else None
    if robot is None:
        try:
            robot = cell.state()
        except Exception:  # noqa: BLE001
            robot = {}

    # 1. Whole-lab ScenePhysicsPool contacts (exact 3D contact point & force vector).
    for item in robot.get("active_contacts") or ():
        if not isinstance(item, dict):
            continue
        pt = item.get("point_mm")
        fv = item.get("force_n")
        if not pt or not fv or len(pt) != 3 or len(fv) != 3:
            continue
        mag = float(np.linalg.norm(np.asarray(fv, dtype=float)))
        if mag < 0.05:
            continue
        out.append(
            ForceVectorOverlay(
                arm=str(item.get("arm", "right")),
                finger=str(item.get("finger", "")),
                object_id=str(item.get("object_id", "")),
                point_mm=(float(pt[0]), float(pt[1]), float(pt[2])),
                force_n=(float(fv[0]), float(fv[1]), float(fv[2])),
                magnitude_n=mag,
            )
        )

    # 2. MuJoCo 5-finger tactile contacts (CATALOG objects & table).
    hands = robot.get("hands") or {}
    finger_names = ("thumb", "index", "middle", "ring", "pinky")
    for side in ("left", "right"):
        hstate = hands.get(side)
        if not isinstance(hstate, dict):
            continue
        tips = hstate.get("tips_mm") or {}
        tact = hstate.get("tactile") or {}
        f_xyz = tact.get("force_xyz_n") or ()
        obj_id = str(tact.get("object") or "mujoco")
        for idx, fname in enumerate(finger_names):
            if idx >= len(f_xyz) or fname not in tips:
                continue
            fv = f_xyz[idx]
            pt = tips[fname]
            mag = float(np.linalg.norm(np.asarray(fv, dtype=float)))
            if mag < 0.08:
                continue
            out.append(
                ForceVectorOverlay(
                    arm=side,
                    finger=fname,
                    object_id=obj_id,
                    point_mm=(float(pt[0]), float(pt[1]), float(pt[2])),
                    force_n=(float(fv[0]), float(fv[1]), float(fv[2])),
                    magnitude_n=mag,
                )
            )
    return out


def collect_selected_handle(cell, selected: str | None) -> HandleAxisOverlay | None:
    """Return live 3D handle & motion axis for the currently selected interactive object."""
    if not selected:
        return None
    frame = getattr(cell, "frame", None)
    robot = getattr(frame, "robot", None) if frame is not None else None
    if robot is None:
        try:
            robot = cell.state()
        except Exception:  # noqa: BLE001
            return None
    for row in robot.get("nearby_geometry") or ():
        if not isinstance(row, dict) or row.get("id") != selected:
            continue
        handle = row.get("handle_mm")
        if not handle or len(handle) != 3:
            return None
        axis = row.get("axis") or (0.0, 0.0, 0.0)
        return HandleAxisOverlay(
            object_id=selected,
            handle_mm=(float(handle[0]), float(handle[1]), float(handle[2])),
            axis=(float(axis[0]), float(axis[1]), float(axis[2])),
            travel_mm=float(row.get("travel_mm") or 0.0),
            label=str(row.get("state") or row.get("kind") or selected),
        )
    return None


def draw_physics_hud(painter, camera, rect, cell, *, selected: str | None = None) -> None:
    """Draw 3D projected contact force vectors and selected handle axis onto QPainter."""
    from PyQt6.QtCore import QPointF, QRectF, Qt
    from PyQt6.QtGui import QColor, QFont, QPen, QPolygonF

    rect_xywh = (rect.left(), rect.top(), rect.width(), rect.height())
    vectors = collect_contact_vectors(cell)
    handle = collect_selected_handle(cell, selected)
    if not vectors and handle is None:
        return

    painter.save()
    painter.setRenderHint(painter.RenderHint.Antialiasing)
    font = QFont("Consolas", 9)
    font.setBold(True)
    painter.setFont(font)

    # 1. Draw selected object handle anchor & slide/pull axis preview.
    if handle is not None:
        p0 = project_table_point(camera, rect_xywh, handle.handle_mm)
        if p0 is not None:
            sx0, sy0, _ = p0
            accent = QColor("#ffd166")
            painter.setPen(QPen(accent, 1.8))
            painter.setBrush(QColor(255, 209, 102, 55))
            painter.drawEllipse(QPointF(sx0, sy0), 6.5, 6.5)
            ax = np.asarray(handle.axis, dtype=float)
            ax_norm = float(np.linalg.norm(ax))
            if ax_norm > 0.5 and handle.travel_mm > 1.0:
                tip_mm = np.asarray(handle.handle_mm) + (ax / ax_norm) * min(130.0, handle.travel_mm)
                p1 = project_table_point(camera, rect_xywh, tip_mm)
                if p1 is not None:
                    pen = QPen(accent, 2.0, Qt.PenStyle.DashLine)
                    painter.setPen(pen)
                    painter.drawLine(QPointF(sx0, sy0), QPointF(p1[0], p1[1]))
                    painter.setBrush(accent)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.drawEllipse(QPointF(p1[0], p1[1]), 3.5, 3.5)

    # 2. Draw live 3D contact force arrows (color-coded by arm).
    for vec in vectors:
        p0 = project_table_point(camera, rect_xywh, vec.point_mm)
        if p0 is None:
            continue
        f_arr = np.asarray(vec.force_n, dtype=float)
        scale_mm = min(145.0, 26.0 + 9.0 * vec.magnitude_n)
        tip_mm = np.asarray(vec.point_mm) + (f_arr / max(vec.magnitude_n, 1e-6)) * scale_mm
        p1 = project_table_point(camera, rect_xywh, tip_mm)
        if p1 is None:
            continue

        sx0, sy0, _ = p0
        sx1, sy1, _ = p1
        color = QColor("#52f2ff") if vec.arm == "left" else QColor("#ff66b2")

        # Glowing contact point ring.
        painter.setPen(QPen(color, 1.8))
        painter.setBrush(QColor(color.red(), color.green(), color.blue(), 80))
        painter.drawEllipse(QPointF(sx0, sy0), 5.0, 5.0)

        # Force vector shaft & arrowhead.
        painter.setPen(QPen(color, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(sx0, sy0), QPointF(sx1, sy1))
        dx, dy = sx1 - sx0, sy1 - sy0
        seg_len = math.hypot(dx, dy)
        if seg_len >= 6.0:
            ux, uy = dx / seg_len, dy / seg_len
            head = 9.0
            wing = 4.5
            tri = QPolygonF(
                [
                    QPointF(sx1, sy1),
                    QPointF(sx1 - ux * head - uy * wing, sy1 - uy * head + ux * wing),
                    QPointF(sx1 - ux * head + uy * wing, sy1 - uy * head - ux * wing),
                ]
            )
            painter.setBrush(color)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPolygon(tri)

        # Compact Newton badge at arrow tip.
        side_tag = "L" if vec.arm == "left" else "R"
        text = f"{side_tag}·{vec.magnitude_n:.1f}N"
        badge = QRectF(sx1 + 6.0, sy1 - 11.0, 62.0, 18.0)
        painter.setBrush(QColor(9, 10, 18, 210))
        painter.setPen(QPen(color, 1.0))
        painter.drawRoundedRect(badge, 4.0, 4.0)
        painter.setPen(QColor("#ffffff"))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, text)

    painter.restore()
