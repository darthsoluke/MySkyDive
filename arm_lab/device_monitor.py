"""Operator-only readout. Has no planning, network transmission or write path."""

import argparse
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget
from robot_io import RobotError, RobotIO
from vision import Vision, VisionError


class Inputs:
    """Dedicated reader exposes only the newest immutable observation to Qt."""

    def __init__(self, driver=None, source=None):
        self.driver = driver
        self.source = source
        self.exit = threading.Event()
        self.observation = (None, None, None)
        self.status = "正在连接本地设备…"
        self.worker = threading.Thread(target=self._read, daemon=True, name="MSD sensor input")

    def _read(self):
        try:
            with ExitStack() as stack:
                robot = (
                    stack.enter_context(RobotIO(self.driver, startup_ms=10000))
                    if self.driver
                    else None
                )
                camera = (
                    stack.enter_context(Vision(self.source)) if self.source is not None else None
                )
                self.status = "只读 · 本地监看"
                while not self.exit.is_set():
                    state = robot.read() if robot else None
                    frame = None
                    skew = None
                    if camera:
                        if camera.error:
                            raise VisionError(camera.error)
                        if state is not None:
                            obs = camera.pair(state, max_skew_ms=35)
                            if obs is not None:
                                frame, skew = obs.frame, obs.skew_ms
                        else:
                            frame = camera.latest.get()
                        if camera.ended and frame is None:
                            self.status = "视频已结束"
                            break
                    if not camera or frame is not None:
                        self.observation = state, frame, skew
                    self.exit.wait(0.004 if robot else 0.012)
        except (OSError, ValueError, RobotError, VisionError, RuntimeError) as e:
            self.status = f"连接已停止 · {e}"

    def close(self):
        self.exit.set()
        self.worker.join(timeout=1.5)


class Monitor(QWidget):
    def __init__(self, driver, source):
        super().__init__()
        self.setWindowTitle("MSD  /  Vision + Telemetry")
        self.setStyleSheet((Path(__file__).parent / "lab_style.qss").read_text(encoding="utf8"))
        self.resize(940, 710 if source is not None else 275)
        box = QVBoxLayout(self)
        self.line = QLabel()
        self.line.setTextFormat(Qt.TextFormat.PlainText)
        box.addWidget(self.line)
        self.view = QLabel()
        self.view.setMinimumSize(1, 1)
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view.setSizePolicy(
            self.view.sizePolicy().Policy.Ignored, self.view.sizePolicy().Policy.Ignored
        )
        self.view.setVisible(source is not None)
        box.addWidget(self.view, 1)
        self.values = QLabel()
        self.values.setObjectName("meta")
        self.values.setTextFormat(Qt.TextFormat.PlainText)
        self.values.setWordWrap(True)
        box.addWidget(self.values)
        self.inputs = Inputs(driver, source)
        self.inputs.worker.start()
        self.update_timer = QTimer(self)
        self.update_timer.timeout.connect(self.refresh)
        self.update_timer.start(33)
        self.seq = 0

    def refresh(self):
        state, frame, skew = self.inputs.observation
        now = time.monotonic_ns()
        info = [self.inputs.status]
        if self.inputs.source is not None:
            if not frame or now - frame.stamp_ns > 180_000_000:
                self.view.setText("等待同步画面")
            elif self.seq != frame.seq:
                self.seq = frame.seq
                image = frame.image
                h, w = image.shape[:2]
                q = QImage(image.data, w, h, w * 3, QImage.Format.Format_RGB888)
                pix = QPixmap.fromImage(q).scaled(
                    self.view.size() * self.devicePixelRatioF(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                pix.setDevicePixelRatio(self.devicePixelRatioF())
                self.view.setPixmap(pix)
            if frame:
                info.append(f"RGB #{frame.seq}")
            if skew is not None:
                info.append(f"Δt {skew:+.1f} ms")
        if state:
            age = (now - state.stamp_ns) / 1e6
            info.extend(
                (
                    f"STATE #{state.seq}",
                    f"{age:.1f} ms",
                    "ESTOP" if state.estop else "DISARMED" if not state.enabled else "ENABLED",
                )
            )
            lines = []
            for side, angles in zip(("LEFT", "RIGHT"), np.degrees(state.q)):
                for name, q in [("ARM", angles[:7]), ("WAVE", angles[7:])]:
                    lines.append(f"{side} {name}  " + "  ".join(f"{x:+.1f}°" for x in q))
            self.values.setText("\n\n".join(lines) if age < 150 else "遥测已过期")
        self.line.setText("    /    ".join(info))

    def closeEvent(self, event):
        self.update_timer.stop()
        self.inputs.close()
        super().closeEvent(event)


def monitor_args(args):
    parser = argparse.ArgumentParser(description="Read-only local robot and RGB monitor")
    parser.add_argument("--camera", help="Local camera index or recording")
    parser.add_argument("--driver", help="Absolute executable path of an MSD robot adapter")
    parser.add_argument("--driver-arg", action="append", default=[])
    opts = parser.parse_args(args)
    return Monitor([opts.driver, *opts.driver_arg] if opts.driver else None, opts.camera)
