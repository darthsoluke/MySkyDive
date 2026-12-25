"""Simulation IPC. The operator UI consumes one coherent snapshot per refresh."""

import os
import subprocess
import sys
import threading
from collections import deque
from multiprocessing.connection import Listener
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

import numpy as np
from execution import (
    ActionCandidate,
    CommitResult,
    ExecutionCommand,
    ExecutionEvent,
    HaltReason,
    HaltRequest,
)
from observation import ObservationSnapshot, thaw


class RobotBackend(Protocol):
    def steer(self, action) -> CommitResult: ...
    def observe_target(self, obs) -> bool: ...
    def external_target(self, point) -> CommitResult: ...
    def submit(self, cmd: ExecutionCommand) -> CommitResult: ...
    def request_halt(self, request: HaltRequest) -> CommitResult: ...
    def latest(self) -> ObservationSnapshot: ...
    def poll_events(self) -> list[ExecutionEvent]: ...
    def pause(self, paused: bool) -> None: ...
    def commit_candidate(self, candidate: ActionCandidate) -> CommitResult: ...
    def prepare(self, mode: str, seed: int | None = None) -> None: ...
    def disturb(self) -> None: ...
    def reset(self) -> None: ...
    def close(self) -> None: ...


class ShadowBackend(RobotBackend, Protocol):
    """For future read-only mirrored observations."""


class HardwareBackend(RobotBackend, Protocol):
    """Requires an independently authorized vendor driver."""


class SimulationBackend:
    bodies = ("jar", "cube", "bottle")

    def __init__(self):
        self.cv = threading.Condition()
        self.events = deque()
        self.replies = {}
        self.serial = 0
        self.epoch = 0
        self.packet = self.frame = None
        self.closed = False
        self.pipe = self.urgent = None
        key = os.urandom(32)
        self.listener = Listener(family="AF_PIPE" if os.name == "nt" else "AF_UNIX", authkey=key)
        args = [sys.executable]
        if not getattr(sys, "frozen", False):
            args.append(str(Path(__file__).with_name("robot_runtime.py")))
        self.process = subprocess.Popen(
            [*args, "--runtime-worker"],
            env=dict(
                os.environ,
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                MSD_RUNTIME_ADDRESS=self.listener.address,
                MSD_RUNTIME_KEY=key.hex(),
            ),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.reader = threading.Thread(target=self._receive, daemon=True)
        self.reader.start()
        try:
            with self.cv:
                if not self.cv.wait_for(lambda: self.packet or self.closed, 30) or self.closed:
                    raise RuntimeError("仿真进程启动失败")
            self.sync()
        except BaseException:
            self.close()
            raise

    def _receive(self):
        try:
            self.pipe = self.listener.accept()
            self.urgent = self.listener.accept()
            self.listener.close()
            previous = []
            while True:
                packet, events, replies = self.pipe.recv()
                # Rehydrate before publishing. Never mutate a reader's previous frame.
                rows = packet["objects"]
                for i, row in enumerate(rows):
                    if row is None:
                        rows[i] = previous[i]
                previous = rows
                with self.cv:
                    self.packet = packet
                    self.events.extend(events)
                    for i, result, error in replies:
                        self.replies[i] = (result, error)
                    self.cv.notify_all()
        except (EOFError, OSError):
            pass
        finally:
            with self.cv:
                self.closed = True
                self.cv.notify_all()

    def latest(self):
        with self.cv:
            if self.closed:
                raise RuntimeError("仿真进程已断开")
            packet = self.packet
        return ObservationSnapshot.decode(packet)

    def sync(self):
        if self.closed:
            raise RuntimeError("仿真进程已断开")
        if self.frame and self.current is self.packet:
            return False
        self.current = self.packet
        self.frame = ObservationSnapshot.decode(self.current)
        self.data = thaw(self.frame.robot)
        self.data.pop("cube_geometry", None)
        self.data.pop("bench_geometry", None)
        self.catalog = thaw(self.frame.objects)
        self.epoch = max(self.epoch, self.frame.epoch)
        self.busy = self.data["busy"]
        self.status = self.data["status"]
        self.results = self.data["results"]
        self.measuring = self.data["measuring"]
        self.step_index = self.data["step_index"]
        self.error = self.frame.execution.error
        self.route_points = self.data["route_mm"]
        self.route_index = self.frame.execution.route_index
        self.obstacles = self.frame.obstacles
        self.body_axes = np.array(list(self.data["body"].values()))
        self.tcp_speed = np.array(self.data["tcp_velocity_mm_s"])
        self.last_throw = self.data["last_throw"]
        self.mode = self.data["dex"]["mode"]
        self.fabric = self.data["workspace"] == "cloth"
        self.held = self.data["held"]
        self.gap = self.data["gap_mm"]
        self.shirt = SimpleNamespace(attached=self.frame.grasp.source == "cloth")
        return True

    def poll_events(self):
        with self.cv:
            result = list(self.events)
            self.events.clear()
            return result

    def _send(self, op, arg=None):
        with self.cv:
            if self.closed:
                raise RuntimeError("仿真进程已断开")
            self.serial += 1
            i = self.serial
            urgent = op in ("halt", "live_stop") or (
                op == "steer" and arg.action.get("op") in ("stop", "hold", "cancel")
            )
            (self.urgent if urgent else self.pipe).send((i, op, arg))
            if not self.cv.wait_for(lambda: i in self.replies or self.closed, 10) or self.closed:
                raise RuntimeError("控制进程未响应")
            value, error = self.replies.pop(i)
        if op not in ("observe_target", "live_stop"):
            self.sync()
        if error:
            raise ValueError(error)
        return value

    def steer(self, action):
        from intent_arbiter import ActionEnvelope, resources

        if isinstance(action, ActionEnvelope):
            return self._send("steer", action)
        if action["op"] == "stop" and "arm" not in action:
            return self.stop()
        from skill_runtime import SkillRuntime

        f = self.latest()
        group = SkillRuntime.group(action)
        locks = (
            resources(f.execution.active_action or {"op": "wait"})
            if "arm" not in action and action["op"] in ("slow", "amend", "hold", "cancel")
            else resources(action)
        )
        cmd = ActionEnvelope.create(
            action,
            f.session_id,
            f.epoch,
            f.execution.action_id,
            f.revisions.get(group, 0),
            f.seq,
            locks=locks,
        )
        return self._send("steer", cmd)

    def external_target(self, point):
        return self.steer({"op": "external_target", "object": "tracking_tray", "target_mm": point})

    def observe_target(self, obs):
        return self._send("observe_target", obs)

    def submit(self, cmd):
        return self._send("submit", cmd)

    def request_halt(self, request):
        return self._send("halt", request)

    def commit_candidate(self, candidate):
        return self._send("commit", candidate)

    def control_info(self):
        return self._send("control_info")

    def set_perception_mode(self, mode):
        return self._send("set_perception_mode", mode)

    def rearrange(self, key, dx_mm=0.0, dy_mm=0.0):
        return self._send("rearrange", (key, float(dx_mm), float(dy_mm)))

    def metrics(self, clear=False):
        return self._send("metrics", clear)

    def pause(self, paused):
        self._send("pause", paused)

    def reset(self):
        self._send("reset")

    def prepare(self, mode, seed=None):
        if mode == "pen":
            self._send("pen", seed)
        else:
            self._send("mode", mode)

    def disturb(self):
        self._send("disturb")

    def start(self, tasks, session_id="local", action_id=1):
        result = self.submit(ExecutionCommand(tuple(tasks), self.epoch + 1, session_id, action_id))
        if not result.accepted:
            raise ValueError(result.reason)

    def live_stop(self):
        """May be called on L's reader while Qt is busy. No UI mirror writes."""
        return self._send("live_stop")

    def stop(self):
        self.request_halt(HaltRequest(self.epoch + 1, HaltReason.STOP))

    def snapshot(self):
        return self.frame

    def state(self):
        return self.data

    def bench_parking(self):
        from mobility import Mobility

        detail = self.frame.robot.get("bench_geometry")
        return (
            Mobility.parking_from(*detail, self.obstacles, self.data["base_center_mm"])
            if detail
            else {}
        )

    def cube_forecast(self):
        from cube_observer import forecast

        coords, rot = self.frame.robot["cube_geometry"]
        return forecast(SimpleNamespace(coords=coords, rot=rot))

    def objects(self, only=None):
        if only is None:
            return self.catalog
        return [row for row in self.catalog if row["id"] == only]

    def close(self):
        if self.urgent and not self.closed:
            try:
                self.urgent.send(None)
            except OSError:
                pass
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.listener.close()
        self.reader.join(timeout=1)
        for conn in (self.urgent, self.pipe):
            if conn:
                conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
