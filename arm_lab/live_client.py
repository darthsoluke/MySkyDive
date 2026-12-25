"""Independent JSONL process, one reader for urgent stops and a latest-only camera feed."""

import base64
import json
import subprocess
import threading
import time
from collections import deque
from queue import Empty, Full, Queue

from PyQt6.QtCore import QObject, pyqtSignal
from sensor_runtime import SensorClient
from visual_servo import VisualServo

MODELS = {
    "Gemini Live 1（推荐·中英超快）": "gemini-live-1",
    "Gemini Live Duplex 1（全双工音视）": "gemini-live-duplex-1",
    "Gemini 4 Live": "gemini-4-live",
    "OpenAI Realtime 2.1": "gpt-realtime-2.1",
}


def jpeg(frame):
    import cv2

    image = cv2.cvtColor(frame.rgba["head"], cv2.COLOR_RGBA2BGR)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ValueError("传感器图像编码失败")
    return base64.b64encode(buf).decode("ascii")


class LiveClient(QObject):
    event = pyqtSignal(object)

    def __init__(self, program, context, model, *, audio_mode="auto"):
        super().__init__()
        self.context = context
        self.model = model
        self.frame_interval = 0.42 if model == "gpt-realtime-2.1" else 1.02
        self.out = Queue(64)
        self.done = threading.Event()
        self.stopped = threading.Event()
        self.online = threading.Event()
        self.generation = 0
        self.barrier = 0
        self.cancelled = deque(maxlen=4096)
        self.sensor = None
        self.header = None
        self.process = subprocess.Popen(
            [str(program), "lab-live"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.send(
            {
                "op": "live_open",
                "model": model,
                "live_id": context.live_id,
                "audio_mode": audio_mode,
                "capabilities": ["bimanual", "physical_ops", "duplex_control"],
                "generation": 1,
            }
        )
        self.workers = [
            threading.Thread(target=fn, daemon=True) for fn in (self.read, self.write, self.capture)
        ]

    def start(self):
        for t in self.workers:
            t.start()

    def send(self, msg):
        if msg["op"] == "live_event":
            self.header = {k: v for k, v in msg.items() if k not in ("op", "text")}
        if self.done.is_set():
            return
        try:
            self.out.put_nowait(msg)
        except Full:
            self.event.emit({"type": "error", "message": "实时发送拥塞"})

    def send_text(self, text: str) -> bool:
        """Send an immediate user instruction directly over the hot Live WebSocket."""
        if not self.online.is_set() or not self.header or self.model == "gemini-live-duplex-1":
            return False
        self.send(dict(op="live_text", **self.header, text=text))
        return True

    def capture(self):
        while not self.online.wait(0.05):
            if self.done.is_set():
                return
        try:
            with SensorClient(self.context.backend) as sensor:
                sensor.servo = VisualServo()
                self.sensor = sensor
                self.done.wait()
        except (OSError, RuntimeError, ValueError):
            self.event.emit({"type": "error", "message": "机器人相机启动失败"})

    def read(self):
        try:
            for line in self.process.stdout:
                msg = json.loads(line)
                if msg.get("live_id", self.context.live_id) != self.context.live_id:
                    continue
                kind = msg["type"]
                if (
                    kind == "error"
                    and msg.get("message") == "invalid live request or expired context"
                ):
                    self.event.emit({"type": "context_rejected"})
                    continue
                if kind in ("local_stop", "reconnecting", "closed", "error"):
                    self.online.clear()
                if kind == "tool_cancelled":
                    self.cancelled.append((msg["generation"], msg["call_id"]))
                if kind == "interrupted" and msg.get("scope") in (
                    "action",
                    "task",
                    "speech",
                    "response",
                    None,
                ):
                    self.barrier += 1
                if kind == "tool_call":
                    msg["barrier"] = self.barrier
                    msg["received_ns"] = time.monotonic_ns()
                if kind == "local_stop":
                    self.stopped.set()
                    self.context.backend.live_stop()
                if kind == "connected":
                    self.generation = msg["generation"]
                    self.online.set()
                if kind not in ("audio_out", "stats"):
                    self.event.emit(msg)
        except (OSError, KeyError, ValueError, RuntimeError):
            self.event.emit({"type": "error", "message": "实时通信异常"})
        finally:
            self.online.clear()
            if not self.done.is_set():
                self.event.emit({"type": "closed"})

    def write(self):
        due = 0.0
        try:
            while not self.done.is_set():
                try:
                    msg = self.out.get(timeout=0.03)
                except Empty:
                    if not self.online.is_set() or not self.header or time.monotonic() < due:
                        continue
                    frame = self.sensor.last if self.sensor else None
                    if frame is None or frame.age_ms > 100:
                        continue
                    due = time.monotonic() + self.frame_interval
                    msg = dict(
                        op="live_frame",
                        **self.header,
                        data=jpeg(frame),
                        camera_id="head",
                        frame_seq=frame.frame_seq,
                        capture_ns=frame.capture_ns,
                        calibration_id=frame.calibration_id,
                    )
                if self.done.is_set():
                    break
                self.line(msg)
            self.line(
                {
                    "op": "live_close",
                    "live_id": self.context.live_id,
                    "generation": self.context.generation or 1,
                }
            )
        except (ValueError, OSError):
            pass
        finally:
            self.process.stdin.close()

    def line(self, msg):
        self.process.stdin.write((json.dumps(dict(v=1, **msg), ensure_ascii=False) + "\n").encode())
        self.process.stdin.flush()

    def close(self):
        self.done.set()
        self.online.clear()
        try:
            self.process.wait(timeout=0.45)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        for t in self.workers:
            t.join(30)
        self.process.stdout.close()
