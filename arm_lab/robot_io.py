"""Local G1/Sharpa driver boundary. All times use the host's monotonic nanosecond clock."""

import json
import math
import os
import subprocess
import threading
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from time import monotonic_ns

import numpy as np

SHAPE = (2, 29)  # left, right × (7 arm + 22 hand)
MAX_LINE = 16384


class RobotError(RuntimeError):
    """A rejected command, a stopped session or a driver protocol failure."""


def _ns(milliseconds):
    if not math.isfinite(milliseconds) or milliseconds <= 0:
        raise ValueError("Timing limits must be positive and finite")
    return max(1, int(milliseconds * 1_000_000))


def _counter(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Expected a positive integer sequence or timestamp")


def _joints(value):
    a = np.asarray(value)
    if a.shape != SHAPE or a.dtype.kind not in "fiu":
        raise ValueError("Expected a finite numeric array of shape (2,29)")
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError("Joint data contains NaN or infinity")
    return np.frombuffer(a.tobytes(), np.float64).reshape(SHAPE)


@dataclass(frozen=True, slots=True, eq=False)
class JointTarget:
    seq: int
    stamp_ns: int
    q: np.ndarray

    def __post_init__(self):
        _counter(self.seq)
        _counter(self.stamp_ns)
        object.__setattr__(self, "q", _joints(self.q))


@dataclass(frozen=True, slots=True, eq=False)
class JointState:
    seq: int
    stamp_ns: int
    q: np.ndarray
    dq: np.ndarray
    estop: bool = False
    enabled: bool = False

    def __post_init__(self):
        _counter(self.seq)
        _counter(self.stamp_ns)
        object.__setattr__(self, "q", _joints(self.q))
        object.__setattr__(self, "dq", _joints(self.dq))
        if type(self.estop) is not bool or type(self.enabled) is not bool:
            raise ValueError("Invalid interlock flags")

    def as_dict(self):
        return {
            "seq": self.seq,
            "stamp_ns": self.stamp_ns,
            "q": self.q.tolist(),
            "dq": self.dq.tolist(),
            "estop": self.estop,
            "enabled": self.enabled,
        }


@dataclass(frozen=True, slots=True, eq=False)
class JointLimits:
    lower: np.ndarray
    upper: np.ndarray
    max_velocity: np.ndarray

    def __post_init__(self):
        for name in ("lower", "upper", "max_velocity"):
            object.__setattr__(self, name, _joints(getattr(self, name)))
        if (self.lower > self.upper).any() or (self.max_velocity <= 0).any():
            raise ValueError("Invalid joint limits")

    def check(self, q, dq):
        if (q < self.lower).any() or (q > self.upper).any():
            raise RobotError("Joint position outside configured limits")
        if (np.abs(dq) > self.max_velocity).any():
            raise RobotError("Joint velocity outside configured limits")


@dataclass(frozen=True, slots=True)
class Ack:
    request_id: int
    op: str
    stamp_ns: int
    target_seq: int | None = None


@dataclass(frozen=True, slots=True, eq=False)
class Frame:
    seq: int
    stamp_ns: int
    image: np.ndarray


class LatestFrame:
    """Single-slot RGB mailbox. Older frames never queue behind inference."""

    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None

    def publish(self, image, stamp_ns=None):
        stamp_ns = monotonic_ns() if stamp_ns is None else stamp_ns
        _counter(stamp_ns)
        rgb = np.asarray(image)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
            raise ValueError("Expected H×W×3 uint8 RGB")
        snapshot = np.frombuffer(rgb.tobytes(), np.uint8).reshape(rgb.shape)
        with self._lock:
            prev = self._frame
            if stamp_ns > monotonic_ns() or (prev and stamp_ns <= prev.stamp_ns):
                raise ValueError("Frame has a future or non-increasing timestamp")
            self._frame = Frame(prev.seq + 1 if prev else 1, stamp_ns, snapshot)
            return self._frame

    def get(self, max_age_ms=100, after=0):
        with self._lock:
            frame = self._frame
        if frame and frame.seq > after and monotonic_ns() - frame.stamp_ns < _ns(max_age_ms):
            return frame
        return None


class RobotIO:
    """One local driver process and one outstanding exchange, without command retries."""

    def __init__(
        self,
        argv,
        *,
        limits=None,
        allow_write=False,
        max_age_ms=80,
        timeout_ms=100,
        deadman_ms=100,
        startup_ms=None,
    ):
        if isinstance(argv, (str, bytes)) or not argv:
            raise ValueError("Pass a local executable and arguments as a sequence")
        exe = Path(argv[0])
        if (
            not exe.is_absolute()
            or str(exe).startswith(("//", "\\\\"))
            or exe.suffix.lower() in {".cmd", ".bat"}
        ):
            raise ValueError("Driver must be an absolute local executable path")
        if type(allow_write) is not bool or (allow_write and type(limits) is not JointLimits):
            raise ValueError("Writing requires explicit opt-in and JointLimits")
        self._argv = tuple(map(os.fspath, argv))
        self._limits = limits
        self._write = allow_write
        self._age = _ns(max_age_ms)
        self._timeout = _ns(timeout_ms)
        self._startup = _ns(startup_ms) if startup_ms is not None else self._timeout
        self._deadman = _ns(deadman_ms)
        self._lease = self._id = 0
        self._latest = self._target = None
        self._proc = None
        self._fault = None
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._requests = Queue(maxsize=1)

    @property
    def latest(self):
        return self._latest

    @property
    def fault(self):
        return self._fault

    def open(self):
        if self._proc is not None or self._fault:
            raise RobotError("Session cannot be reused")
        self._proc = subprocess.Popen(
            self._argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            shell=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._worker = threading.Thread(target=self._serve, daemon=True)
        self._worker.start()
        if self._write:
            threading.Thread(target=self._watch, daemon=True).start()
        return self

    __enter__ = open

    def __exit__(self, *_):
        self.close()

    def _serve(self):
        # Windows anonymous pipes aren't selectable. Keep blocking reads *and*
        # writes off the caller so an unresponsive child cannot defeat its timeout.
        p = self._proc
        with p.stdin, p.stdout:
            while not self._fault:
                job = self._requests.get()
                if job is None:
                    break
                request, response = job
                try:
                    wire = (
                        json.dumps(request, allow_nan=False, separators=(",", ":")).encode() + b"\n"
                    )
                    if (
                        self._fault
                        or len(wire) > MAX_LINE
                        or monotonic_ns() >= request["deadline_ns"]
                    ):
                        raise RobotError("Invalid or expired request")
                    p.stdin.write(wire)
                    p.stdin.flush()
                    line = p.stdout.readline(MAX_LINE + 1)
                    if len(line) > MAX_LINE or not line.endswith(b"\n"):
                        raise RobotError("Driver disconnected or sent an invalid line")
                    response.put(json.loads(line))
                except (OSError, ValueError, RobotError) as exc:
                    response.put(exc)
                    break

    def _watch(self):
        while not self._fault:
            self._wake.clear()
            until = self._lease
            if until and self._latest:
                until = min(until, self._latest.stamp_ns + self._age)
            if until and monotonic_ns() >= until:
                self._abort("Deadman or feedback timeout")
                return
            self._wake.wait(max(0, until - monotonic_ns()) / 1e9 if until else None)

    def _abort(self, reason):
        self._fault = self._fault or reason
        self._lease = 0
        self._wake.set()
        if self._proc:
            if self._proc.poll() is None:
                self._proc.kill()
            # If a job is already pending, the worker observes the latched fault
            # before attempting any write, so a second wake-up is unnecessary.
            with suppress(Full):
                self._requests.put_nowait(None)

    def _exchange(self, op, **fields):
        now = monotonic_ns()
        deadline = now + (self._startup if op == "read" and not self._latest else self._timeout)
        if op not in ("estop", "read"):
            deadline = min(deadline, self._latest.stamp_ns + self._age)
        if self._lease and op != "estop":
            deadline = min(deadline, self._lease)
        if op == "target":
            deadline = min(deadline, fields["target_stamp_ns"] + self._age)
        if op in ("enable", "heartbeat"):
            fields["lease_until_ns"] = now + self._deadman
            deadline = min(deadline, fields["lease_until_ns"])
        self._id += 1
        req = {"v": 1, "id": self._id, "op": op, "stamp_ns": now, "deadline_ns": deadline, **fields}
        response = Queue(maxsize=1)
        try:
            self._requests.put_nowait((req, response))
        except Full as exc:
            raise RobotError("Session stopped") from exc
        try:
            msg = response.get(timeout=max(0, deadline - monotonic_ns()) / 1e9)
        except Empty as exc:
            raise RobotError("Driver timeout") from exc
        if self._fault or monotonic_ns() >= deadline:
            raise RobotError(self._fault or "Late driver response")
        if (
            not isinstance(msg, dict)
            or type(msg.get("v")) is not int
            or msg["v"] != 1
            or type(msg.get("id")) is not int
            or msg["id"] != self._id
        ):
            raise RobotError("Driver response missing or mismatched")
        stamp = msg["stamp_ns"]
        _counter(stamp)
        if stamp > monotonic_ns():
            raise RobotError("Driver timestamp is in the future")
        if op == "read":
            state = JointState(msg["seq"], stamp, msg["q"], msg["dq"], msg["estop"], msg["enabled"])
            prev = self._latest
            if msg.get("op") != "state" or monotonic_ns() - stamp >= self._age:
                raise RobotError("Invalid or stale feedback")
            if prev and (state.seq <= prev.seq or stamp <= prev.stamp_ns):
                raise RobotError("Feedback out of order")
            if self._lease and (state.estop or not state.enabled):
                raise RobotError("Driver interlock opened")
            if self._limits:
                self._limits.check(state.q, state.dq)
            self._latest = state
            return state
        if (
            msg.get("op") != "ack"
            or msg.get("for") != op
            or msg.get("accepted") is not True
            or stamp < now
            or (op == "target" and type(msg.get("target_seq")) is not int)
            or msg.get("target_seq") != fields.get("target_seq")
        ):
            raise RobotError("Missing or rejected driver acknowledgement")
        if op in ("enable", "heartbeat"):
            self._lease = fields["lease_until_ns"]
            self._wake.set()
        return Ack(self._id, op, stamp, fields.get("target_seq"))

    def _request(self, op, target=None):
        if not self._proc or self._fault:
            raise RobotError(self._fault or "Session is not open")
        if op != "read" and not self._write:
            raise RobotError("Read-only session")
        if not self._lock.acquire(blocking=False):
            if op == "estop":
                self._abort("E-stop during in-flight exchange")
            raise RobotError("Driver busy")
        try:
            if op in ("read", "estop"):
                return self._exchange(op)
            state = self._latest
            now = monotonic_ns()
            if not state or state.estop or now - state.stamp_ns >= self._age:
                raise RobotError("No fresh, interlock-clear feedback")
            if op == "enable":
                if self._lease or state.enabled:
                    raise RobotError("Already enabled")
            elif not state.enabled or now >= self._lease:
                raise RobotError("Fresh enabled feedback and live deadman required")
            if op != "target":
                return self._exchange(op)
            if type(target) is not JointTarget or not 0 <= now - target.stamp_ns < self._age:
                raise RobotError("Invalid or stale target")
            for ref in (state, self._target):
                if ref is None:
                    continue
                dt = target.stamp_ns - ref.stamp_ns
                if dt <= 0 or (ref is self._target and target.seq <= ref.seq):
                    raise RobotError("Target out of order")
                self._limits.check(target.q, (target.q - ref.q) * (1e9 / dt))
            ack = self._exchange(
                op,
                target_seq=target.seq,
                target_stamp_ns=target.stamp_ns,
                state_seq=state.seq,
                q=target.q.tolist(),
            )
            self._target = target
            return ack
        except (RobotError, TypeError, KeyError, ValueError) as exc:
            self._abort(str(exc))
            raise RobotError(self._fault) from exc
        finally:
            self._lock.release()

    def read(self):
        return self._request("read")

    def enable(self):
        return self._request("enable")

    def heartbeat(self):
        return self._request("heartbeat")

    def send(self, target):
        return self._request("target", target)

    def estop(self):
        if not self._write:
            raise RobotError("Read-only session")
        try:
            return self._request("estop")
        finally:
            self._abort("E-stop latched")

    def close(self):
        try:
            if self._lease:
                self.estop()
        finally:
            self._abort("Closed")
            if self._proc:
                self._worker.join(timeout=0.25)
                self._proc.wait(timeout=0.25)
