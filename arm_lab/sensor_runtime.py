"""Latest-only render requests and results. No control thread waits on GL."""

import os
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Client, Listener
from pathlib import Path

from sensor_transport import Latest, RenderInput


class SensorRuntime:
    def __init__(self, conn):
        self.conn = conn
        self.inputs = Latest()
        self.outputs = Latest()
        self.block_until = 0.0
        self.done = threading.Event()

    def read(self):
        try:
            while (item := self.conn.recv()) is not None:
                data, delay = item
                if delay:
                    self.block_until = time.monotonic() + delay
                self.inputs.put(data)
        except (EOFError, OSError):
            pass
        finally:
            self.done.set()
            self.inputs.close()

    def write(self):
        try:
            while (item := self.outputs.take()) is not None:
                self.conn.send(item)
        except (EOFError, OSError):
            self.done.set()
            self.inputs.close()

    def run(self):
        from sensor_renderer import SensorRenderer

        threading.Thread(target=self.read, daemon=True).start()
        engine = SensorRenderer()
        try:
            self.conn.send((engine.device, engine.software))
            threading.Thread(target=self.write, daemon=True).start()
            while not self.done.is_set():
                if self.block_until > time.monotonic():
                    self.done.wait(self.block_until - time.monotonic())
                    continue
                frame = engine.poll()
                if frame is not None:
                    self.outputs.put(frame)
                # On llvmpipe the next draw consumes the same CPU pool as
                # pending rasterization. Retire the fence before submitting.
                if engine.software and engine.pending:
                    time.sleep(0.0001)
                    continue
                data = self.inputs.take(0 if engine.pending else None)
                if data is not None:
                    engine.submit(data)
                elif engine.pending:
                    time.sleep(0.0001)
        finally:
            self.outputs.close()
            engine.close()


def main():
    if sys.platform == "win32":
        # WDDM ABOVE_NORMAL only for D's short GPU jobs, not the CPU or Qt.
        import ctypes as ct

        ct.windll.gdi32.D3DKMTSetProcessSchedulingPriorityClass(ct.c_void_p(-1), 3)
    with Client(
        os.environ.pop("MSD_SENSOR_ADDRESS"),
        authkey=bytes.fromhex(os.environ.pop("MSD_SENSOR_KEY")),
    ) as conn:
        SensorRuntime(conn).run()


class SensorClient:
    def __init__(self, backend):
        self.backend = backend
        self.frames = Latest()
        self.done = threading.Event()
        self.ready = threading.Event()
        self.conn = None
        self.error = None
        self.delay = 0.0
        self.sender = None
        self.servo = None
        self.last = None
        self.observation = None
        key = os.urandom(32)
        self.listener = Listener(family="AF_PIPE" if os.name == "nt" else "AF_UNIX", authkey=key)
        cmd = [sys.executable]
        if not getattr(sys, "frozen", False):
            cmd.append(str(Path(__file__).with_name("sensor_runtime.py")))
        self.process = subprocess.Popen(
            [*cmd, "--sensor-worker"],
            env=dict(
                os.environ, MSD_SENSOR_ADDRESS=self.listener.address, MSD_SENSOR_KEY=key.hex()
            ),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.reader = threading.Thread(target=self.exchange, daemon=True)
        self.reader.start()
        if not self.ready.wait(25) or self.error:
            self.close()
            raise RuntimeError("Sensor process unavailable") from self.error

    def feed(self):
        b = self.backend
        period = 1 / (40 if self.software else 60)
        seq = -1
        try:
            while not self.done.is_set():
                with b.cv:
                    if not b.cv.wait_for(lambda seq=seq: b.closed or b.packet["seq"] != seq, 0.1):
                        continue
                    if b.closed:
                        break
                    p = b.packet
                start = time.monotonic()
                seq = p["seq"]
                data = RenderInput(
                    seq,
                    p["monotonic_ns"],
                    p["mounts"],
                    p["poses"],
                    p["garment"],
                    p["robot"]["dex"]["mode"],
                    p["visual"],
                    p["robot"]["measuring"],
                    p["tray_revision"],
                    p["physical_scene"],
                )
                delay, self.delay = self.delay, 0.0
                self.conn.send((data, delay))
                time.sleep(max(0, start + period - time.monotonic()))
            self.conn.send(None)
        except (EOFError, OSError):
            self.done.set()

    def exchange(self):
        b = self.backend
        try:
            self.conn = self.listener.accept()
            self.device, self.software = self.conn.recv()
            self.sender = threading.Thread(target=self.feed, daemon=True)
            self.sender.start()
            self.ready.set()
            while not self.done.is_set():
                frame = self.conn.recv()
                self.last = frame
                if self.servo:
                    obs = self.servo.measure(frame)
                    b.observe_target(obs)
                    self.observation = obs
                self.frames.put(frame)
        except (EOFError, OSError, RuntimeError, ValueError) as exc:
            if not self.done.is_set():
                self.error = exc
        finally:
            self.done.set()
            self.ready.set()
            self.frames.close()

    def next_frame(self, timeout=3):
        f = self.frames.take(timeout)
        if f is None:
            raise TimeoutError("No sensor frame") from self.error
        return f

    def stall(self, seconds):
        self.delay = seconds

    def acquire(self, timeout=4):
        from visual_servo import VisualServo

        self.servo = VisualServo()
        deadline = time.monotonic() + timeout
        gazed = False
        while time.monotonic() < deadline:
            frame = self.next_frame()
            obs = self.observation
            if not obs or frame.age_ms > 100:
                continue
            if obs.valid and obs.valid_frames >= 3:
                return obs
            if not obs.valid and not gazed:
                result = self.backend.steer({"op": "gaze", "head_pitch": 55})
                if not result.accepted:
                    raise ValueError(result.reason)
                gazed = True
        raise TimeoutError("Board not visible")

    def follow(self, offset=(0, 0, 110)):
        obs = self.acquire()
        self.backend.start(
            [
                {
                    "op": "track",
                    "target_id": obs.target_id,
                    "target_revision": obs.revision,
                    "delta_position_mm": list(offset),
                }
            ]
        )

    def close(self):
        self.done.set()
        if self.sender:
            self.sender.join(1)
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join(1)
        if self.conn:
            self.conn.close()
        self.listener.close()
        self.frames.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


if __name__ == "__main__":
    main()
