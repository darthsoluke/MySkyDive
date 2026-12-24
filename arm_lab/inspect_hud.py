"""Object outlines and proximity callouts painted over a clean DXR frame."""

import math
import time

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import (
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PyQt6.QtWidgets import QFrame, QGraphicsOpacityEffect
from render_scene import H, W

GOLD = QColor("#ffda41")
WHITE = QColor("#ffffff")
CYAN = QColor("#8befef")


def ease(x):
    t = min(1.0, max(0.0, x))
    return t * t * (3 - 2 * t)


class Footprint:
    """Visible surface only. Track a real foreground pixel, even on concave silhouettes."""

    def __init__(self, buffer, group):
        self.image = None
        step = 4
        ys, xs = np.nonzero((buffer[::step, ::step] & 255) == group)
        if not len(xs):
            # Sub-pixel parts and thin markings can miss the coarse grid.
            step = 1
            ys, xs = np.nonzero((buffer & 255) == group)
            if not len(xs):
                return
        j = ((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2).argmin()
        self.x, self.y = int(xs[j] * step), int(ys[j] * step)
        self.distance = float(buffer[self.y, self.x] >> 16) / 10.0
        x0 = max(0, int(xs.min() * step) - step)
        y0 = max(0, int(ys.min() * step) - step)
        x1 = min(W, int(xs.max() * step) + step + 1)
        y1 = min(H, int(ys.max() * step) + step + 1)
        self.rect = QRectF(x0, y0, x1 - x0, y1 - y0)
        region = buffer[y0:y1, x0:x1]
        self.levels = np.where((region & 255) == group, (region >> 8) & 3, 0).astype("u1")
        self.image = QImage(
            self.levels.data,
            x1 - x0,
            y1 - y0,
            self.levels.strides[0],
            QImage.Format.Format_Indexed8,
        )

    def anchor(self, rect):
        return QPointF(
            rect.x() + (self.x + 0.5) * rect.width() / W,
            rect.y() + (self.y + 0.5) * rect.height() / H,
        )

    def bounds(self, rect):
        s = rect.width() / W
        r = self.rect
        return QRectF(rect.x() + r.x() * s, rect.y() + r.y() * s, r.width() * s, r.height() * s)

    def paint(self, p, rect, color, age, selected):
        if self.image is None:
            return
        p.save()
        target = self.bounds(rect)
        rgb = color.rgb() & 0xFFFFFF
        self.image.setColorTable([0, rgb | 0x5C000000, rgb | 0xE8000000, rgb | 0xFF000000])
        wave = 0.5 + 0.5 * math.cos(age * math.tau / 2.35 - 0.9)
        p.setOpacity(ease(age / (0.14 if selected else 0.32)) * (0.46 + 0.54 * wave))
        if not selected and age < 0.64:
            # A pair of arcs grows from the top of the silhouette.
            middle = target.center()
            radius = math.hypot(target.width(), target.height()) * 0.55
            circle = QRectF(middle.x() - radius, middle.y() - radius, 2 * radius, 2 * radius)
            path = QPainterPath()
            spread = ease(age / 0.64) * 180
            path.moveTo(middle)
            path.arcTo(circle, 90 - spread, spread * 2)
            path.closeSubpath()
            p.setClipPath(path)
        p.drawImage(target, self.image)
        p.restore()


class Inspector(QFrame):
    def __init__(self, view):
        super().__init__(view)
        self.setObjectName("panel")
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_NoMousePropagation)
        self.fade = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self.fade)
        self.setFixedWidth(316)
        self.telemetry = ""
        self.hide()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width() - 1, self.height() - 1
        path = QPolygonF(
            [QPointF(x, y) for x, y in [(0, 11), (11, 0), (w, 0), (w, h - 15), (w - 15, h), (0, h)]]
        )
        glass = QLinearGradient(0, 0, w, h)
        glass.setColorAt(0, QColor(12, 24, 31, 248))
        glass.setColorAt(1, QColor(6, 9, 18, 235))
        p.setPen(QPen(QColor("#6d8788"), 1))
        p.setBrush(glass)
        p.drawPolygon(path)
        p.setPen(QPen(GOLD, 2))
        p.drawLine(1, 12, 12, 1)
        p.drawLine(12, 1, 70, 1)
        p.drawLine(w - 55, h - 1, w - 16, h - 1)
        p.drawLine(w - 16, h - 1, w - 1, h - 16)
        p.setPen(QPen(QColor(109, 215, 220, 72), 1))
        p.drawLine(16, 36, w - 16, 36)
        for i in range(11):
            x = w - 65 + 4 * i
            p.drawLine(x, 21, x, 16 if i % 5 else 12)
        p.setFont(QFont("Consolas", 10))
        p.setPen(CYAN)
        p.drawText(17, 24, self.telemetry)


class Highlights:
    def __init__(self, view):
        self.view = view
        self.card = Inspector(view)
        self.hover = self.selected = None
        self.cache = {}
        self.hover_start = self.selected_start = 0.0
        self.reveal = None
        self.side = 0
        self.timer = QTimer(view)
        self.timer.setInterval(25)
        self.timer.timeout.connect(self.animate)

    def shape(self, key):
        if key not in self.cache:
            r = self.view.renderer
            self.cache[key] = Footprint(r.buffer[1], r.scene.groups[key])
        return self.cache[key]

    def set_hover(self, key):
        if key == self.hover:
            return
        if self.hover != self.selected:
            self.cache.pop(self.hover, None)
        self.hover = key
        self.hover_start = time.monotonic()
        self.animate()

    def select(self, key):
        if self.selected != self.hover:
            self.cache.pop(self.selected, None)
        self.selected = key
        self.selected_start = time.monotonic()
        self.side = 0
        self.conceal()
        self.animate()

    def conceal(self):
        self.reveal = None
        self.card.hide()

    def animate(self):
        if not self.hover and not self.selected:
            self.timer.stop()
        elif not self.timer.isActive():
            self.timer.start()
        if self.selected:
            obj = self.shape(self.selected)
            near = 141 if self.reveal is not None else 130
            if obj.image is None or obj.distance > near:
                self.conceal()
            else:
                if self.reveal is None:
                    self.reveal = time.monotonic()
                self.arrange(obj)
        self.view.update()

    def arrange(self, obj):
        frame = self.view.bounds()
        self.pin = obj.anchor(frame)
        bounds = obj.bounds(frame)
        panel = self.card
        w, h = panel.width(), panel.height()
        margin = 14
        left = frame.left() + margin
        right = frame.right() - w - margin
        top = frame.top() + margin
        bottom = frame.bottom() - h - margin
        x, y = self.pin.x(), self.pin.y()
        if not self.side:
            self.side = 1 if x < frame.center().x() else -1
        if x < left + w + 38:
            self.side = 1
        if x > right - 38:
            self.side = -1
        offset = min(240, max(142, bounds.width() * 0.5 + 90))
        px = x + offset if self.side > 0 else x - offset - w
        px = max(left, min(px, right))
        py = max(top, min(y - h - 110, bottom))
        if y < top + h * 0.65:
            py = min(bottom, y + 72)
        trace = self.view.window().trace
        if trace.isVisible() and QRectF(px, py, w, h).intersects(QRectF(trace.geometry())):
            if x > left + w + 55:
                self.side = -1
                px = max(left, x - w - offset)
            else:
                py = min(bottom, trace.geometry().bottom() + 10)
        self.entry = QPointF(px if self.side > 0 else px + w, py + (h - 28 if py < y else 27))
        self.elbow = QPointF(
            x + self.side * min(abs(self.entry.y() - y), abs(self.entry.x() - x) * 0.62),
            self.entry.y(),
        )
        alpha = ease((time.monotonic() - self.reveal - 0.18) / 0.26)
        panel.move(round(px), round(py))
        text = f"OBJ  {self.view.renderer.scene.groups[self.selected]:02d}    //    {obj.distance / 100:.2f} m"
        if text != panel.telemetry:
            panel.telemetry = text
            panel.update()
        if alpha > 0:
            panel.fade.setOpacity(alpha)
            panel.show()

    def draw(self, p):
        now = time.monotonic()
        rect = self.view.bounds()
        if self.hover and self.hover != self.selected:
            self.shape(self.hover).paint(p, rect, WHITE, now - self.hover_start, False)
        if not self.selected:
            return
        obj = self.shape(self.selected)
        obj.paint(p, rect, GOLD, now - self.selected_start, True)
        if self.reveal is None:
            return
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        progress = ease((now - self.reveal) / 0.29)
        a, b, c = self.pin, self.elbow, self.entry
        end = b + (c - b) * max(0.0, progress * 2 - 1)
        bend = a + (b - a) * min(1.0, progress * 2)
        path = QPolygonF([a, bend, end] if progress > 0.5 else [a, bend])
        p.setPen(QPen(QColor(0, 0, 0, 165), 3.5))
        p.drawPolyline(path)
        p.setPen(QPen(GOLD, 1.35))
        p.drawPolyline(path)
        p.setBrush(QColor(10, 13, 20, 200))
        p.drawEllipse(a, 5, 5)
        p.setBrush(GOLD)
        p.drawEllipse(a, 1.8, 1.8)
        if progress == 1.0:
            p.drawRect(QRectF(c.x() - 2, c.y() - 2, 4, 4))
        p.restore()
