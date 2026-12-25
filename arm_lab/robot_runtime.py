"""Process C. Only this process owns the live physics model."""

import gc
import os
import threading
import time
from collections import deque
from multiprocessing.connection import Client
from queue import SimpleQueue

import numpy as np
from inhand import Pen
from motion_worker import MotionWorker
from wet_cell import WetCell

PERIOD = 2_000_000


class Output:
    """Merge replaceable frames, retaining every ordered event and reply."""

    def __init__(self, pipe, done):
        self.pipe = pipe
        self.done = done
        self.cv = threading.Condition()
        self.packet = None
        self.events = []
        self.replies = []

    def publish(self, packet, events, replies):
        with self.cv:
            self.packet = packet
            self.events.extend(events)
            self.replies.extend(replies)
            self.cv.notify()

    def stop(self):
        with self.cv:
            self.done.set()
            self.cv.notify_all()

    def send(self):
        try:
            while not self.done.is_set():
                with self.cv:
                    self.cv.wait_for(lambda: self.packet is not None or self.done.is_set())
                    if self.done.is_set():
                        return
                    msg = self.packet, self.events, self.replies
                    self.packet = None
                    self.events = []
                    self.replies = []
                self.pipe.send(msg)
        except (OSError, EOFError):
            self.done.set()


def receive(pipe, queue, done):
    try:
        while True:
            msg = pipe.recv()
            if msg is None:
                break
            queue.put(msg)
    except (OSError, EOFError):
        pass
    finally:
        done.set()


def command(c, op, arg):
    if op == "live_stop":
        received = c.seq
        c.steer(c.skills.envelope({"op": "stop"}))
        return received, c.seq
    if op == "steer":
        return c.steer(arg)
    if op == "observe_target":
        return c.observe_target(arg)
    if op == "submit":
        return c.submit(arg)
    if op == "commit":
        return c.commit_candidate(arg)
    if op == "halt":
        return c.request_halt(arg)
    if op == "pause":
        c.paused = arg
    elif op == "reset":
        c.reset()
    elif op == "mode":
        if arg == "puzzle":
            c.precision(arg)
            c.dex.cube.scramble(3)
        else:
            c.workspace(arg == "cloth")
    elif op == "disturb":
        if c.dex.pen:
            c.dex.pen.disturb()
    else:
        raise ValueError("Unknown control operation")
    return None


def metrics(samples):
    if not samples:
        return {}
    a = np.asarray(samples, dtype=float) / 1e6
    return {
        name: dict(
            zip(("p50", "p99", "max"), np.percentile(v, [50, 99, 100]).tolist()),
            over_2ms=int((v > 2).sum()),
            count=len(v),
        )
        for name, v in zip(("compute_ms", "jitter_ms", "loop_ms"), a.T)
    }


def run(c, normal, urgent, out, done):
    samples = deque(maxlen=60000)
    deadline = time.monotonic_ns()
    pen_job = None
    next_frame = 0
    while not done.is_set():
        now = time.monotonic_ns()
        if now < deadline:
            time.sleep((deadline - now) / 1e9)
            continue
        replies = []
        if pen_job and pen_job[2].done():
            ticket, gen, job = pen_job
            pen_job = None
            try:
                if gen != c.worker.generation:
                    raise ValueError("已取消")
                c.precision("pen", pen=job.result())
                replies.append((ticket, None, None))
            except ValueError as e:
                replies.append((ticket, None, str(e)))
        for channel in (urgent, normal):
            if not channel.empty():
                i, op, arg = channel.get()
                try:
                    if op == "pen":
                        pen_job = (i, c.worker.generation, c.worker.pool.submit(Pen, arg))
                        break
                    if op == "metrics":
                        value = metrics(samples)
                        if arg:
                            samples.clear()
                    else:
                        value = command(c, op, arg)
                    replies.append((i, value, None))
                except ValueError as e:
                    replies.append((i, None, str(e)))
                if channel is urgent:
                    break
        start = time.monotonic_ns()
        if not c.paused:
            c.step_control()
            end = time.monotonic_ns()
        events = c.drain_events()
        # Defer a periodic frame by up to two ticks on expensive physics steps.
        # Event / command acknowledgements are published on the same tick.
        due = (
            not c.paused
            and c.seq >= next_frame
            and (end - now < 700_000 or c.seq >= next_frame + 2)
        )
        if replies or events or due:
            out.publish(c.packet(), events, replies)
            next_frame = c.seq + 8
        if not c.paused:
            samples.append((end - start, now - deadline, time.monotonic_ns() - now))
        deadline += PERIOD


def main():
    token = os.environ.pop("MSD_RUNTIME_KEY", None)
    if not token:
        c = WetCell()
        c.advance(500)
        print("MuJoCo", c.seq, "ticks", c.d.time)
        return
    address = os.environ.pop("MSD_RUNTIME_ADDRESS")
    done = threading.Event()
    normal, urgent = SimpleQueue(), SimpleQueue()
    with (
        Client(address, authkey=bytes.fromhex(token)) as pipe,
        Client(address, authkey=bytes.fromhex(token)) as priority,
    ):
        for conn, queue in ((pipe, normal), (priority, urgent)):
            threading.Thread(target=receive, args=(conn, queue, done), daemon=True).start()
        out = Output(pipe, done)
        threading.Thread(target=out.send, daemon=True).start()
        # Exclude initialized static assets/modules from subsequent full GC scans.
        gc.collect()
        gc.freeze()
        c = WetCell()
        # Prioritize the control thread over frame serialization and vision.
        if os.name == "nt":
            import ctypes

            kernel = ctypes.windll.kernel32
            thread = ctypes.c_void_p(kernel.GetCurrentThread())
            kernel.SetThreadPriority(thread, 2)
            # On hybrid CPUs select the highest efficiency class (performance
            # cores). Leave the rest of the application under normal scheduling.
            import struct

            size = ctypes.c_ulong()
            kernel.GetSystemCpuSetInformation(None, 0, ctypes.byref(size), None, 0)
            buf = ctypes.create_string_buffer(size.value)
            if kernel.GetSystemCpuSetInformation(buf, size, ctypes.byref(size), None, 0):
                classes = {}
                offset = 0
                while offset < size.value:
                    length, kind, cpu, eff, flags, rank = struct.unpack_from(
                        "<III6xBBB", buf, offset
                    )
                    if kind == 0 and not flags & 2:
                        classes.setdefault((eff, rank), []).append(cpu)
                    offset += length
                if len(classes) > 1:
                    ids = classes[max(classes)]
                    kernel.SetThreadSelectedCpuSets(
                        thread, (ctypes.c_ulong * len(ids))(*ids), len(ids)
                    )
        c.worker = MotionWorker()
        try:
            run(c, normal, urgent, out, done)
        finally:
            out.stop()
            c.stop()
            c.worker.close()


if __name__ == "__main__":
    main()
