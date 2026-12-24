"""Telemetry driven pixel art. Animation never changes the simulation or camera."""

import math
import time

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen
from PyQt6.QtWidgets import QWidget

INK = QColor("#fc5fbe")
ICE = QColor("#83f5ef")
LIGHT = QColor("#f2ecfa")


class Signal(QWidget):
    def __init__(self, cell):
        super().__init__()
        self.cell = cell
        self.command = ""
        self.busy = False
        self.started = time.monotonic()
        self.elapsed = None
        self.setFixedHeight(70)
        self.setMinimumWidth(190)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update)
        self.timer.start(33)

    def push(self, command):
        self.command = command
        self.started = time.monotonic()
        self.elapsed = None
        self.busy = True
        self.setToolTip(command)

    def paintEvent(self, event):
        t = time.monotonic()
        elapsed = t - self.started
        live = self.busy
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#060608"))
        # Receding, spectrally separated trails.
        for i in range(56):
            a = i * 2.39996
            u = (i * 0.61803 + t * (0.35 if live else 0.063)) % 1
            x = 62 + math.cos(a) * u * u * 100
            y = 36 + math.sin(a) * u * u * 45
            if not (0 < x < 120):
                continue
            for j, col in enumerate(("#ff3579", "#48eed0", "#685fff")):
                p.setPen(QPen(QColor(col), 0.9))
                l = u * (2.5 if live else 1.25)
                p.setOpacity(0.25 + 0.66 * u)
                p.drawLine(
                    QPointF(x + (j - 1) * l * math.cos(a), y + (j - 1) * l * math.sin(a)),
                    QPointF(x + j * l * math.cos(a), y + j * l * math.sin(a)),
                )
        p.setOpacity(1.0)
        # A dithered wrist and two fingers. Spacing is driven by measured pad gap.
        gap = 1 + round(min(94, max(0, self.cell.gap)) / 24)
        for y in range(15):
            for x in range(-7, 8):
                a = abs(x)
                pixel = (
                    (y < 6 and (a == gap or (y < 2 and a == gap - 1)))
                    or (6 <= y < 9 and a <= gap + 1)
                    or (y >= 9 and a <= 2)
                )
                if not pixel:
                    continue
                strength = math.sin(0.51 * x + 0.48 * y + t * 3)
                color = INK if strength > 0.15 else QColor("#a288ff") if strength > -0.6 else LIGHT
                rx = 60 + x * 4
                ry = 5 + y * 4
                if strength > -0.1:
                    p.fillRect(rx, ry, 3, 3, color)
                else:
                    p.setPen(QPen(color, 0.6))
                    p.drawRect(QRectF(rx, ry, 2.6, 2.6))
        if self.cell.held or self.cell.shirt.attached:
            p.fillRect(58, 13, 7, 7, ICE)
        p.setFont(QFont("Consolas", 9))
        clock = elapsed if live else self.elapsed or 0
        p.setPen(INK if live else QColor("#938f9e"))
        p.drawText(
            126,
            23,
            f"[:: RUN ]  {int(clock // 60):02}:{int(clock % 60):02}:{int(clock * 100 % 100):02}"
            if live
            else f"[:: END ]   {clock:.2f} s"
            if self.elapsed is not None
            else "[:: MSD ]   G1  /  READY",
        )
        content = (
            self.command
            if live or self.elapsed is not None
            else "左键 + WASD 飞行    ·    滚轮调速"
        )
        limit = int(elapsed * 23) + 1 if live else len(content)
        p.setFont(QFont("Microsoft YaHei UI", 11))
        msg = p.fontMetrics().elidedText(
            content[:limit], Qt.TextElideMode.ElideRight, max(5, self.width() - 154)
        )
        if limit < len(content):
            p.setPen(QColor("#bc44ff"))
            p.drawText(128, 47, msg)
        p.setPen(LIGHT)
        p.drawText(126, 48, msg)
        if live and int(t * 3) % 2 == 0:
            p.fillRect(131 + p.fontMetrics().horizontalAdvance(msg), 35, 7, 14, INK)
        if live:
            sweep = (t * 210) % max(1, self.width() - 135)
            grad = QLinearGradient(126 + sweep - 115, 0, 126 + sweep, 0)
            grad.setColorAt(0, QColor("#10071a"))
            grad.setColorAt(0.7, QColor("#9345ff"))
            grad.setColorAt(1, ICE)
            p.fillRect(QRectF(126 + max(0, sweep - 115), 60, min(sweep, 115), 1.5), grad)


class SpeedScope(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(227, 34)
        self.setToolTip("右夹爪实际速度  /  任务结束后显示采样峰值")
        self.reset()

    def reset(self):
        self.peak = 0.0
        self.last = 0.0
        self.finished = False
        self.samples = []
        self.update()

    def sample(self, velocity):
        self.last = math.sqrt(sum(v * v for v in velocity)) / 1000
        self.peak = max(self.last, self.peak)
        self.samples.append(self.last)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setFont(QFont("Consolas", 10))
        p.setPen(ICE if self.finished else LIGHT)
        header = "PEAK" if self.finished else "TCP"
        value = self.peak if self.finished else self.last
        p.drawText(0, 21, f"{header} {value:.2f} m/s")
        values = self.samples
        if not self.finished:
            values = values[-40:]
        scale = max(0.25, self.peak)
        for i in range(40):
            a = int(i * len(values) / 40)
            b = int((i + 1) * len(values) / 40)
            v = max(values[a:b], default=0.0)
            t = v / scale
            col = QColor.fromRgbF(0.35 + 0.62 * t, 0.28 + 0.2 * t, 0.64 + 0.32 * t)
            h = 1 + int(t * 22)
            p.fillRect(106 + i * 3, 28 - h, 2, h, col)
