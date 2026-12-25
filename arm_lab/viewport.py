"""The rendered frame and its pick buffer always share one camera."""

import math
import sys
import time

import numpy as np
from inspect_hud import Highlights, ease
from mobility import BASE
from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QApplication, QLineEdit, QWidget
from render_scene import H, W
from scene import Camera

if sys.platform == "win32":
    from rayframe import Renderer
else:
    from portable_render import Renderer


class Viewport(QWidget):
    picked = pyqtSignal(object)
    driveRequested = pyqtSignal(dict)
    contextRequested = pyqtSignal(object, object)
    speedChanged = pyqtSignal(float)

    def __init__(self, cell):
        super().__init__()
        self.cell = cell
        self.paused = False
        self.camera = Camera()
        self.renderer = Renderer()
        self.refinement = QTimer(self)
        self.refinement.setTimerType(Qt.TimerType.PreciseTimer)
        self.refinement.setInterval(17)
        self.refinement.timeout.connect(self.refine)
        self.selected = None
        self.pointer = None
        self.approach = None
        self.show_physics_hud = True
        self.setMouseTracking(True)
        self.hud = Highlights(self)
        self.drag = None
        self.tray_drag = False
        self.keys = set()
        self.speed = 84.0
        self.turning = False
        self.travelled = False
        self.last_move = time.monotonic()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        QApplication.instance().installEventFilter(self)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMinimumSize(600, 370)
        self.render_frame()

    def catalog(self):
        return {o["id"]: o for o in self.cell.objects()}

    def eventFilter(self, obj, event):
        k = Qt.Key
        kind = event.type()
        if kind == QEvent.Type.ApplicationDeactivate or (
            kind == QEvent.Type.FocusIn and isinstance(obj, QLineEdit)
        ):
            self.keys.clear()
        if (
            kind == QEvent.Type.KeyPress
            and event.key() == k.Key_F
            and not event.modifiers()
            and not isinstance(QApplication.focusWidget(), QLineEdit)
        ):
            if not event.isAutoRepeat():
                self.focus_selected()
            return True
        if kind == QEvent.Type.KeyPress and self.hasFocus():
            steps = {
                k.Key_Up: {"forward": 250},
                k.Key_Down: {"forward": -250},
                k.Key_Left: {"right": -250},
                k.Key_Right: {"right": 250},
                k.Key_BracketLeft: {"turn": 30},
                k.Key_BracketRight: {"turn": -30},
            }
            if event.key() in steps:
                self.driveRequested.emit(steps[event.key()])
                return True
        if kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and event.key() in (
            k.Key_W,
            k.Key_S,
            k.Key_A,
            k.Key_D,
            k.Key_E,
            k.Key_Q,
        ):
            if (
                isinstance(QApplication.focusWidget(), QLineEdit)
                or event.modifiers() & Qt.KeyboardModifier.ControlModifier
            ):
                return False
            if event.isAutoRepeat():
                return True
            if kind == QEvent.Type.KeyPress:
                if not self.keys:
                    self.last_move = time.monotonic()
                self.approach = None
                self.keys.add(event.key())
                if not self.refinement.isActive() and (not self.cell.busy or self.paused):
                    self.refinement.start()
            else:
                self.keys.discard(event.key())
            return True
        return False

    def focus_selected(self):
        if not self.selected:
            return
        obj = self.hud.shape(self.selected)
        if obj.image is None:
            return
        right, up, back = self.camera.basis()
        tangent = math.tan(math.radians(self.camera.fov) * 0.5)
        ray = -back + tangent * ((2 * obj.x + 1 - W) * right + (H - 2 * obj.y - 1) * up) / W
        ray /= np.linalg.norm(ray)
        eye = self.camera.eye.copy()
        aim = eye + ray * obj.distance
        self.approach = (
            time.monotonic(),
            eye,
            self.camera.at.copy(),
            eye + ray * max(0.0, obj.distance - 86),
            aim,
        )
        if not self.cell.busy or self.paused:
            self.refinement.start()

    def hit(self, pt):
        rect = self.bounds()
        if pt is None or not rect.contains(pt):
            return None
        return self.renderer.pick(
            min(W - 1, W * (pt.x() - rect.x()) / rect.width()),
            min(H - 1, H * (pt.y() - rect.y()) / rect.height()),
        )

    def move_camera(self):
        now = time.monotonic()
        dt = min(0.04, now - self.last_move)
        self.last_move = now
        k = Qt.Key
        if self.drag is not None:
            self.travelled = True

        def axis(plus, minus):
            return int(plus in self.keys) - int(minus in self.keys)

        self.camera.travel(
            axis(k.Key_W, k.Key_S),
            axis(k.Key_D, k.Key_A),
            axis(k.Key_E, k.Key_Q),
            dt
            * self.speed
            * (3 if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier else 1),
        )

    def refine(self):
        if (
            (not self.keys and self.approach is None)
            or (self.cell.busy and not self.paused)
            or self.isHidden()
        ):
            self.refinement.stop()
            return
        self.render_frame()

    def render_frame(self, dt=1 / 60):
        if self.keys:
            self.move_camera()

        if self.approach is not None:
            start, eye, at, end, aim = self.approach
            t = ease((time.monotonic() - start) / 0.52)
            self.camera.eye = eye + (end - eye) * t
            self.camera.at = at + (aim - at) * t
            if t >= 1:
                self.approach = None
        frame = self.cell.snapshot()
        self.renderer.visual.sync(frame.visual, frame.robot["dex"]["mode"])
        self.renderer.draw(
            frame.poses,
            self.camera,
            self.selected,
            dt,
            self.cell.measuring,
            frame.garment,
            physical_scene=frame.physical_scene,
        )
        self.hud.cache.clear()
        self.hud.set_hover(self.hit(self.pointer) if self.drag is None and not self.keys else None)
        self.hud.animate()
        self.rgba = self.renderer.rgba()
        self.image = QImage(self.rgba.data, W, H, W * 4, QImage.Format.Format_RGBX8888)
        if (
            (self.keys or self.approach is not None)
            and (not self.cell.busy or self.paused)
            and not self.refinement.isActive()
        ):
            self.refinement.start()
        self.update()

    def bounds(self):
        scale = min(self.width() / W, self.height() / H)
        w, h = W * scale, H * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#060608"))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(self.bounds(), self.image)
        if self.show_physics_hud:
            from physics_hud import draw_physics_hud

            draw_physics_hud(painter, self.camera, self.bounds(), self.cell, selected=self.selected)
        self.hud.draw(painter)
        if self.cell.busy and self.cell.route_points:
            self.draw_route(painter)

    def draw_route(self, painter):
        """Tabletop plan, independent of the operator's camera."""
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        frame = self.bounds()
        size = min(188.0, frame.height() * 0.31)
        painter.translate(frame.left() + 16, frame.top() + 16)
        painter.setPen(QPen(QColor("#615970"), 1))
        painter.setBrush(QColor(9, 9, 17, 226))
        painter.drawRoundedRect(QRectF(0, 0, size, size), 8, 8)
        painter.translate(size / 2, size / 2)
        scale = size / 8280

        def point(xy):
            return QPointF((195 - xy[0]) * scale, (xy[1] + 310) * scale)

        for x0, y0, x1, y1 in self.cell.obstacles:
            painter.fillRect(QRectF(point((x1, y0)), point((x0, y1))), QColor("#494457"))
        path = [point(p) for p in self.cell.route_points]
        current = point(BASE + self.cell.body_axes[:2])
        index = self.cell.route_index
        painter.setPen(QPen(QColor("#736682"), 2))
        painter.drawPolyline(QPolygonF(path[:index] + [current]))
        painter.setPen(QPen(QColor("#82f5eb"), 2))
        painter.drawPolyline(QPolygonF([current] + path[index:]))
        painter.setBrush(QColor("#82f5eb"))
        for p in path[index:-1]:
            painter.drawEllipse(p, 1.7, 1.7)
        painter.setBrush(QColor("#ff58b4"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(path[-1], 4.5, 4.5)
        painter.translate(current)
        painter.rotate(-float(self.cell.body_axes[2]))
        painter.setBrush(QColor("#ffffff"))
        painter.drawPolygon(
            QPolygonF([QPointF(0, -8), QPointF(-5, 5), QPointF(0, 3), QPointF(5, 5)])
        )
        painter.restore()

    def enterEvent(self, event):
        self.pointer = event.position()
        if self.drag is None:
            self.hud.set_hover(self.hit(self.pointer))
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.pointer = None
        self.hud.set_hover(None)
        super().leaveEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.hud.animate()

    def mousePressEvent(self, event):
        self.setFocus()
        self.approach = None
        self.tray_drag = bool(
            event.button() == Qt.MouseButton.LeftButton
            and event.modifiers() & Qt.KeyboardModifier.AltModifier
            and self.hit(event.position()) == "tracking_tray"
        )
        self.drag = event.position()
        self.travelled = bool(self.keys)
        self.turning = False

    def mouseMoveEvent(self, event):
        self.pointer = event.position()
        if self.drag is None:
            self.hud.set_hover(self.hit(self.pointer))
            return
        if self.tray_drag:
            rect = self.bounds()
            u = (event.position().x() - rect.x()) / rect.width() - 0.5
            v = (event.position().y() - rect.y()) / rect.height() - 0.5
            right, up, back = self.camera.basis()
            ray = -back + 2 * math.tan(math.radians(self.camera.fov) / 2) * (
                u * right - v * H / W * up
            )
            if abs(ray[2]) > 1e-6:
                t = (79.6 - self.camera.eye[2]) / ray[2]
                if t > 0:
                    x, y, _ = self.camera.eye + t * ray
                    self.cell.external_target(
                        [
                            float(np.clip(195 - 10 * y, -120, 120)),
                            float(np.clip(365 - 10 * x, -210, -60)),
                            6.0,
                        ]
                    )
            return
        delta = event.position() - self.drag
        if not self.turning and delta.manhattanLength() < 4:
            return
        self.turning = True
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self.drag = event.position()
        if event.buttons() & Qt.MouseButton.MiddleButton:
            self.camera.travel(0, -delta.x() / 100, delta.y() / 100, self.speed)
        else:
            self.camera.look(delta.x(), delta.y())
        self.render_frame()

    def mouseReleaseEvent(self, event):
        if self.tray_drag:
            self.tray_drag = False
            self.drag = None
            return
        pt = event.position()
        self.pointer = pt
        self.hud.set_hover(self.hit(pt))
        if event.button() == Qt.MouseButton.LeftButton and not (
            self.turning or self.travelled or self.keys
        ):
            key = self.hit(pt)
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier and key:
                if key != "room":
                    self.driveRequested.emit({"object": key})
                    self.drag = None
                    self.setCursor(Qt.CursorShape.CrossCursor)
                    return
                rect = self.bounds()
                x = min(W - 1, int(W * (pt.x() - rect.x()) / rect.width()))
                y = min(H - 1, int(H * (pt.y() - rect.y()) / rect.height()))
                depth = float(self.renderer.buffer[1, y, x] >> 16) / 10
                right, up, back = self.camera.basis()
                ray = (
                    -back
                    + math.tan(math.radians(self.camera.fov) * 0.5)
                    * ((2 * x + 1 - W) * right + (H - 2 * y - 1) * up)
                    / W
                )
                point = self.camera.eye + ray * depth / np.linalg.norm(ray)
                self.driveRequested.emit({"x": float(-10 * point[1]), "y": float(-10 * point[0])})
            else:
                self.picked.emit(None if self.selected == key else key)
        if event.button() == Qt.MouseButton.RightButton and not (
            self.turning or self.travelled or self.keys
        ):
            key = self.hit(pt)
            if key:
                self.contextRequested.emit(key, event.globalPosition().toPoint())
        self.drag = None
        self.setCursor(Qt.CursorShape.CrossCursor)

    def wheelEvent(self, event):
        self.speed = min(2400.0, max(1.0, self.speed * 1.25 ** (event.angleDelta().y() / 120.0)))
        self.speedChanged.emit(self.speed)
        event.accept()

    def preset(self, index):
        self.approach = None
        self.camera.reset(index)
        self.render_frame()

    def close_renderer(self):
        self.refinement.stop()
        self.hud.timer.stop()
        QApplication.instance().removeEventFilter(self)
        self.renderer.close()
