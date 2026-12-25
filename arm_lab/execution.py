"""Simulation command and lifecycle contracts. Positions in mm, angles in degrees."""

import time
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from mobility import BASE


class State(StrEnum):
    READY = "Ready"
    EXECUTING = "Executing"
    BRAKING = "Braking"
    CRITICAL = "Critical"
    HOLDING = "Holding"
    COMPLETED = "Completed"
    STOPPED = "Stopped"
    FAULT = "Fault"


class HaltReason(StrEnum):
    PREEMPT = "preempt"
    STOP = "stop"


@dataclass(frozen=True, slots=True)
class ExecutionCommand:
    plan: tuple[dict, ...]
    epoch: int
    session_id: str = "local"
    action_id: int = 1


@dataclass(frozen=True, slots=True)
class HaltRequest:
    epoch: int
    reason: HaltReason = HaltReason.PREEMPT


@dataclass(frozen=True, slots=True)
class ActionCandidate:
    command: ExecutionCommand
    parent_action_id: int
    scene_revision: int


@dataclass(frozen=True, slots=True)
class CommitResult:
    accepted: bool
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ExecutionEvent:
    kind: str
    epoch: int
    action_id: int
    seq: int
    detail: dict
    session_id: str


class Execution:
    """All transitions run on the sole physics owner, between integration ticks."""

    def reset_execution(self):
        self.seq = getattr(self, "seq", 0)
        self.epoch = getattr(self, "epoch", -1) + 1
        self.scene_revision = getattr(self, "scene_revision", 0) + 1
        self.session_id = "local"
        self.action_id = 0
        self._events = []
        self._last_completed = None
        self._halt_epoch = self.epoch - 1
        self.phase = State.READY
        self.paused = self.recovery_required = self.pending_halt = False
        self.action = None
        self._task = None
        self._throw_tracking = None
        self.progress = 0.0
        self._body_goal = self.body_axes.copy()
        self._delta_body = np.zeros_like(self.body_axes)
        self._delta_ctrl = np.zeros_like(self.d.ctrl)

    def emit(self, kind, **detail):
        self._events.append(
            ExecutionEvent(kind, self.epoch, self.action_id, self.seq, detail, self.session_id)
        )

    def drain_events(self):
        events, self._events = self._events, []
        return events

    def submit(self, cmd):
        if (
            self.busy
            or cmd.epoch <= self._halt_epoch
            or cmd.epoch < self.epoch
            or self.recovery_required
            or self.paused
        ):
            return CommitResult(False, "当前状态不允许执行或计划已过期")
        self._last_completed = None
        self.epoch = cmd.epoch
        self.session_id = cmd.session_id
        self.action_id = cmd.action_id
        self.start(cmd.plan)
        return CommitResult(True)

    def commit_candidate(self, candidate):
        if (
            self._last_completed != candidate.parent_action_id
            or candidate.scene_revision != self.scene_revision
            or candidate.parent_action_id != self.action_id
            or candidate.command.action_id <= self.action_id
            or candidate.command.epoch != self.epoch
            or candidate.command.session_id != self.session_id
            or self.phase not in (State.COMPLETED, State.HOLDING, State.READY)
            or self.error
        ):
            return CommitResult(False, "候选动作已失效")
        return self.submit(candidate.command)

    def _sequence(self, plan):
        for i, action in enumerate(plan):
            self.step_index = i
            self.action = action.copy()
            self.progress = 0.0
            if i:
                self.action_id += 1
            self.phase = State.EXECUTING
            self.emit("action_started", action=self.action)
            start = len(self.results)
            yield from self._single([action])
            if self.pending_halt:
                return
            self._last_completed = self.action_id
            self.emit(
                "action_finished", action=self.action, state=self.state(), start_reading=start
            )
            self.action = None
            self.progress = 1.0

    def _clear_motion(self):
        for gen in (self.active, self._plan):
            if gen is not None:
                gen.close()
        self.active = self._plan = self.measuring = None
        self.d.qfrc_applied[:] = 0
        self.d.xfrc_applied[:] = 0
        self.world.push_targets = []
        if self.dex.pen:
            pen = self.dex.pen
            pen.pulse_ticks = 0
            pen.d.xfrc_applied[:] = 0
            pen.target = pen.angle
        if self.worker:
            self.worker.invalidate()
        self.update_obstacles()
        self.p = self.tcp.copy()
        self._vertical = False
        self.pending_halt = False

    def request_halt(self, request):
        if request.epoch < self.epoch:
            return CommitResult(False, "过期停止请求")
        self._last_completed = None
        self._halt_at = self.status
        self.epoch = request.epoch
        self._halt_epoch = request.epoch
        cube = self.dex.cube
        partial = cube.active and (abs(cube.angle) > 1e-6 or abs(cube.lift) > 1e-6)
        hard = request.reason == HaltReason.STOP
        if not hard and self.busy and self._task == "twist" and (partial or cube.contacts):
            self.phase = State.CRITICAL
            self.pending_halt = True
            return CommitResult(True)
        if hard:
            self.paused = False
            self.recovery_required |= bool(partial)
        moving = self.busy and self.active is not None
        self._clear_motion()
        if moving and not hard:
            self.phase = State.BRAKING
            self.status = "制动中"
            self.active = self.brake()
        else:
            self._halted(hard)
        return CommitResult(True)

    def _halted(self, hard=False):
        self.busy = False
        self.action = None
        self.phase = State.STOPPED if hard else State.HOLDING
        self.status = "已停止" if hard else "已抢占"
        if self.route_points:
            self.route_points = self.route_points[: self.route_index] + [
                (BASE + self.body_axes[:2]).tolist()
            ]
        self.p = self.tcp.copy()
        self.emit(
            "halted",
            preempted_at=self._halt_at,
            held=self.grasp().object_id,
            recovery_required=self.recovery_required,
        )

    def grasp(self):
        from observation import GraspState

        if self.dex.pen:
            p = self.dex.pen
            return GraspState(
                None if p.lost else "pen",
                "pen",
                p.d.ncon,
                p.drop_ticks,
                False,
                bool(p.stable >= 6 and not p.lost),
            )
        if self.dex.cube.active:
            c = self.dex.cube
            return GraspState(
                "puzzle" if c.contacts else None, "cube", int(c.contacts), 0, False, c.contacts >= 3
            )
        if self.shirt.attached:
            return GraspState("shirt", "cloth", 1, 0, False, True)
        if self.world.carried:
            return GraspState(self.world.carried, "prop", 1, 0, self.releasing, not self.releasing)
        return GraspState(
            self.held,
            "rigid",
            self.contact_count,
            self._lost,
            self.releasing,
            bool(self.held and not self._lost and not self.releasing),
        )

    def packet(self):
        state = self.state()
        state["joint_motion"] = bool(
            max(abs(self.d.qvel[:9])) > 0.1 or max(abs(self.d.qvel[27:])) > 0.1
        )
        if self.dex.cube.active:
            state["cube_geometry"] = (self.dex.cube.coords.copy(), self.dex.cube.rot.copy())
        bench = self.world.objects["bench"]
        if not bench.damage and self.world.carried != "bench":
            low, high = self.scene.bounds[self.scene.groups["bench"]]
            state["bench_geometry"] = (bench.base[:2].copy(), 5 * (np.asarray(high) - low)[[1, 0]])
        return {
            "session_id": self.session_id,
            "epoch": self.epoch,
            "seq": self.seq,
            "monotonic_ns": time.monotonic_ns(),
            "sim_time_ns": round(self.d.time * 1e9),
            "scene_revision": self.scene_revision,
            "robot": state,
            "grasp": self.grasp(),
            "execution": {
                "state": self.phase,
                "action_id": self.action_id,
                "active_action": self.action,
                "progress": self.progress,
                "route_mm": self.route_points,
                "route_index": self.route_index,
                "recovery_required": self.recovery_required,
                "paused": self.paused,
                "error": self.error,
            },
            "objects": self.objects(),
            "measurements": state["results"],
            "poses": self.transforms(),
            "garment": self.shirt.positions.copy() if self.fabric else None,
            "visual": self.world.visual(),
            "obstacles": np.asarray(self.obstacles, float),
            "frame_ref": self.seq,
        }

    def snapshot(self):
        from observation import ObservationSnapshot

        return ObservationSnapshot.decode(self.packet())
