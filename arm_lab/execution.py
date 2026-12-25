"""Simulation command and lifecycle contracts. Positions in mm, angles in degrees."""

import time
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from intent_arbiter import CommandSource, resources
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
    INVALIDATE = "invalidate"
    APPEND = "append"


@dataclass(frozen=True, slots=True)
class ExecutionCommand:
    plan: tuple[dict, ...]
    epoch: int
    session_id: str = "local"
    action_id: int = 1
    live_guard: tuple | None = None


@dataclass(frozen=True, slots=True)
class HaltRequest:
    epoch: int
    reason: HaltReason = HaltReason.PREEMPT


@dataclass(frozen=True, slots=True)
class ActionCandidate:
    command: ExecutionCommand
    parent_action_id: int
    scene_revision: int
    prediction: object | None = None
    revision: int | None = None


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
        self.staged = None
        self.expected = None
        self.deadline_seq = 0
        self.trim = False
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

    def submit(self, cmd, *, source=None):
        if cmd.live_guard is not None:
            expected=(self.session_id,self.epoch,self.action_id,self.gripper.revision,self.mechanisms.mechanism_revision,self.inspected_drawer is not None)
            if cmd.live_guard!=expected or len(cmd.plan)!=1:
                return CommitResult(False,"实时物理上下文已过期")
            source=CommandSource.SKILL
        if (
            self.busy
            or cmd.epoch <= self._halt_epoch
            or cmd.epoch < self.epoch
            or self.recovery_required
            or self.paused
        ):
            return CommitResult(False, "当前状态不允许执行或计划已过期")
        try:
            for step in cmd.plan:
                self.guard.check(step)
        except (ValueError, KeyError, TypeError) as exc:
            return CommitResult(False, str(exc))
        self._last_completed = None
        self.epoch = cmd.epoch
        self.session_id = cmd.session_id
        self.action_id = cmd.action_id
        self.start(
            cmd.plan,
            source=source
            or (CommandSource.HUMAN if cmd.session_id == "local" else CommandSource.PLANNER),
        )
        return CommitResult(not self.error, self.error or "")

    def discard_candidate(self, reason):
        if self.staged:
            self.staged = None
            self.emit("prefetch_discarded", reason=reason)

    def commit_candidate(self, candidate):
        if self.handoff or (
            candidate.prediction and candidate.prediction.grasp_revision != self.gripper.revision
        ):
            return CommitResult(False, "持物版本已变化")
        if self.skills.channels or self.skills.base:
            return CommitResult(False, "在线技能运行中")
        from lookahead import Lookahead

        if candidate.revision is not None and candidate.revision != self.skills.arbiter.revision(
            "motion"
        ):
            return CommitResult(False, "动作版本已过期")
        try:
            for step in candidate.command.plan:
                self.guard.check(step)
        except (ValueError, TypeError, KeyError) as exc:
            return CommitResult(False, str(exc))
        if not Lookahead.safe(candidate.command.plan, self.grasp().object_id):
            return CommitResult(False, "该动作必须使用实测观测")
        if candidate.prediction is not None:
            if (
                not self.busy
                or self.trim
                or self.paused
                or self.staged
                or self.phase != State.EXECUTING
                or not self.expected
                or self.action_id != candidate.parent_action_id
                or self.session_id != candidate.command.session_id
                or self.epoch != candidate.command.epoch
                or candidate.command.action_id != self.action_id + 1
                or self.scene_revision != candidate.scene_revision
                or not Lookahead.safe(candidate.command.plan, self.grasp().object_id)
            ):
                return CommitResult(False, "候选过期或需实测确认")
            self.staged = candidate
            return CommitResult(True)
        return self._commit(candidate)

    def apply_staged(self):
        if self.staged is None:
            return
        from types import SimpleNamespace

        from lookahead import Lookahead

        candidate = self.staged
        self.staged = None
        actual = SimpleNamespace(
            session_id=self.session_id,
            epoch=self.epoch,
            scene_revision=self.scene_revision,
            execution=SimpleNamespace(
                state=self.phase,
                action_id=self.action_id,
                error=self.error,
                paused=self.paused,
                recovery_required=self.recovery_required,
            ),
            robot=self.state(),
            measurements=self.results,
            grasp=self.grasp(),
        )
        guard = Lookahead.validate(candidate, actual)
        if guard.accepted:
            result = self._commit(candidate)
            if result.accepted:
                self.emit("prefetch_hit", parent_action_id=candidate.parent_action_id)
                return
            reason = result.reason
        else:
            reason = guard.reason
        self.emit("prefetch_discarded", reason=reason)

    def _commit(self, candidate):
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
        return self.submit(candidate.command, source=CommandSource.LOOKAHEAD)

    def _sequence(self, plan):
        for i, action in enumerate(plan):
            self.step_index = i
            self.expected = None
            # Acquiring a handoff or placing an already received object
            # requires the actual carrier's lease, not the default right hand.
            self.action = action.copy()
            self.progress = 0.0
            if i:
                self.action_id += 1
            self.guard.check(action)
            if action["op"] in (
                "stop",
                "slow",
                "hold",
                "cancel",
                "amend",
                "external_target",
                "gaze",
                "maintain_grasp",
            ):
                raise ValueError("请使用在线控制接口")
            if self.received and action["op"] in ("transfer", "place", "return", "open"):
                action = {"arm": self.gripper.side, **action}
                self.action = action.copy()
            for side in self.skills.channels:
                if side + "_arm" in self.skills.locks(action):
                    raise ValueError("请先取消该侧的在线手臂目标")
            if self.skills.base and "base" in resources(action):
                raise ValueError("底盘通道忙")
            if self.skills.base and action["op"] == "handoff":
                raise ValueError("交接前请停止底盘")
            owner = self.gripper.side if self.held else "right"
            if action["op"] != "handoff" and owner + "_hand" in resources(action):
                self.skills.arbiter.release("grasp")
            self.skills.admit(self.skills.envelope(action, self._source or CommandSource.HUMAN))
            # Once admitted, execution owns these resources until the segment completes.
            self.skills.admit(self.skills.envelope(action, CommandSource.SKILL))
            self.phase = State.EXECUTING
            self.emit("action_started", action=self.action)
            start = len(self.results)
            yield from self._single([action])
            if self.pending_halt:
                return
            if action["op"] != "support" or self.support is None:
                self.skills.arbiter.release(self.skills.group(action))
            if self.held or self.world.carried or self.shirt.attached:
                self.skills.admit(
                    self.skills.envelope(
                        {
                            "op": "maintain_grasp",
                            "arm": self.gripper.side if self.held else "right",
                        },
                        CommandSource.SKILL,
                    )
                )
            if self.skills.interrupted_side:
                self.emit(
                    "action_failed", action=self.action, reason="单侧动作已中止", state=self.state()
                )
                self.skills.interrupted_side = None
                self.action = None
                return
            self._last_completed = self.action_id
            self.emit(
                "action_finished", action=self.action, state=self.state(), start_reading=start
            )
            self.action = None
            self.progress = 1.0
            self.expected = None
            if self.trim:
                return

    def _clear_motion(self):
        self.discard_candidate("动作失效")
        self.expected = None
        for gen in (self.active, self._plan):
            if gen is not None:
                gen.close()
        self.active = self._plan = self.measuring = None
        self.support = None
        self.skills.arbiter.revoke_all()
        for side, region in tuple(self.collision.allowed.items()):
            if region.permission is not None:
                self.collision.allow(self, side, None)
        self.skills.head = None
        self.skills.channels.clear()
        self.skills.hand_channels.clear()
        self.skills.interrupted_side = None
        self.skills.base = None
        self.wbc.reset()
        self.gripper.interrupted()
        self.releasing = False
        self.tray.stop()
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
        self.discard_candidate("人工撤销")
        if request.reason in (HaltReason.INVALIDATE, HaltReason.APPEND):
            if request.reason == HaltReason.APPEND:
                self.trim = True
            return CommitResult(True)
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
            from skill_runtime import HoldSkill

            self.active = HoldSkill().run(self)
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
        from observation import GraspState, HandGrasp

        if self.dex.pen:
            p = self.dex.pen
            return GraspState(
                None if p.lost else "pen",
                "pen",
                p.d.ncon,
                p.drop_ticks,
                False,
                bool(p.stable >= 6 and not p.lost),
                revision=self.gripper.revision,
            )
        if self.dex.cube.active:
            c = self.dex.cube
            return GraspState(
                "puzzle" if c.contacts else None,
                "cube",
                int(c.contacts),
                0,
                False,
                c.contacts >= 3,
                revision=self.gripper.revision,
            )
        if self.shirt.attached:
            return GraspState("shirt", "cloth", 1, 0, False, True, revision=self.gripper.revision)
        if self.world.carried:
            return GraspState(
                self.world.carried,
                "prop",
                1,
                0,
                self.releasing,
                not self.releasing,
                revision=self.gripper.revision,
            )

        owners = (
            tuple(self.handoff.owners)
            if self.handoff
            else ((self.gripper.side,) if self.held else ())
        )
        phase = self.handoff.phase if self.handoff else None

        def hand_state(side):
            data = self.touch[side]
            owner = side in owners
            held = self.held if owner else None
            return HandGrasp(
                arm=side,
                object_id=held,
                phase=phase or (self.gripper.phase if owner else "Idle"),
                stable=bool(
                    held
                    and data.key == held
                    and data.opposed
                    and not self._lost
                    and not self.releasing
                ),
                contacts=int(np.count_nonzero(data.force > 0.05)),
                load_n=float(data.force.sum()),
                support_n=float(data.support),
                slip_risk=float(data.risk),
                lost_ticks=self._lost if owner else 0,
            )

        return GraspState(
            self.held,
            "rigid",
            self.contact_count,
            self._lost,
            self.releasing,
            bool(
                self.held
                and any(self.touch[k].opposed and self.touch[k].key == self.held for k in owners)
                and not self._lost
                and not self.releasing
            ),
            left=hand_state("left"),
            right=hand_state("right"),
            owners=owners,
            transfer_phase=phase,
            revision=self.gripper.revision,
        )

    def forecast_motion(self, step):
        """Only the last deterministic segment of a single action can issue a forecast."""
        self.expected = None
        if (
            self.primitive.running
            or self.support is not None
            or self.handoff
            or self.skills.channels
            or self.skills.base
            or "arm" in step
        ):
            return
        if not self.single or self.fabric or self.dex.mode or self.world.moving or self.measuring:
            return
        from lookahead import PREDICTABLE

        if self._task not in PREDICTABLE:
            return
        op = step["op"]
        base = BASE + self.body_axes[:2]
        yaw = self.body_axes[2]
        tcp = self.tcp.copy()
        angles = self.motion_state()["orientation_deg"]
        duration = step.get("duration")
        if op == "wait":
            duration = step["seconds"]
        elif op == "body":
            if self._task in ("navigate", "drive"):
                if not self.route_points or self.route_index != len(self.route_points) - 1:
                    return
                if step.get("yaw") is None and (
                    self._task == "navigate"
                    or self.action.get("turn")
                    or self.action.get("yaw", yaw) != yaw
                ):
                    return
            if step.get("waist", self.body_axes[4]) != self.body_axes[4]:
                return
            goal = BASE + np.array(
                [step.get("x", self.body_axes[0]), step.get("y", self.body_axes[1])]
            )
            heading = step.get("yaw", yaw)
            lift = step.get("lift", self.body_axes[3]) - self.body_axes[3]
            from g1 import rz

            tcp = rz(np.radians(heading - yaw)) @ (tcp - np.r_[base, 0]) + np.r_[goal, lift]
            angles[2] += heading - yaw
            duration = (
                duration
                or max(0.25, *abs(goal - base) / 320, abs(heading - yaw) / 60, abs(lift) / 160)
            ) + 0.12
            base, yaw = goal, heading
        elif op == "move":
            tcp = np.array([step[k] for k in "xyz"])
            angles = [step.get(k) or 0 for k in ("roll", "pitch", "yaw")]
            if max(map(abs, angles)) > 180:
                return
            duration = (duration or max(0.17, 1.875 * np.linalg.norm(tcp - self.tcp) / 940)) + 0.095
        elif op == "joints":
            if step.get("arm") == "left":
                return
            from copy import copy

            import mujoco as mj
            from free_motion import NEUTRAL

            target = np.radians(step["angles"])
            trial = copy(self.d)
            trial.qpos[self.jmap.side("right").arm.qpos] = target
            mj.mj_forward(self.m, trial)
            site = trial.site("tcp")
            tcp = site.xpos.copy() * 1000
            r = site.xmat.reshape(3, 3) @ NEUTRAL.T
            angles = np.degrees(
                [
                    np.arctan2(r[2, 1], r[2, 2]),
                    np.arctan2(-r[2, 0], np.hypot(*r[2, :2])),
                    np.arctan2(r[1, 0], r[0, 0]),
                ]
            ).tolist()
            duration = (
                duration
                or max(
                    0.25, np.max(abs(target - self.d.ctrl[self.jmap.side("right").arm.ctrl])) / 1.6
                )
            ) + 0.095
        else:
            return
        if duration < 0.4:
            return
        self.forecast_start = self.seq
        self.deadline_seq = self.seq + round(duration / self.m.opt.timestep)
        self.expected = {
            "base": base.tolist(),
            "yaw": float(yaw),
            "tcp": tcp.tolist(),
            "orientation": angles,
        }

    def packet(self):
        from physical_render import PhysicalSceneSnapshot
        from skill_runtime import mounts

        links = self.robot_poses()
        grasp = self.grasp()
        state = self.state(grasp=grasp)
        state["joint_motion"] = bool(np.any(np.abs(self.d.qvel[self.jmap.robot_dofs]) > 0.1))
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
            "grasp": grasp,
            "execution": {
                "state": self.phase,
                "action_id": self.action_id,
                "remaining_s": max(0, self.deadline_seq - self.seq) * self.m.opt.timestep
                if self.expected
                else 0.0,
                "expected": self.expected,
                "active_action": self.action,
                "progress": min(
                    1.0,
                    (self.seq - self.forecast_start)
                    / max(1, self.deadline_seq - self.forecast_start),
                )
                if self.expected
                else self.progress,
                "route_mm": self.route_points,
                "route_index": self.route_index,
                "recovery_required": self.recovery_required,
                "paused": self.paused,
                "error": self.error,
            },
            "objects": self.objects(mechanisms=state["mechanisms"]),
            "measurements": state["results"],
            "poses": self.transforms(links),
            "physical_scene": PhysicalSceneSnapshot.capture(self),
            "garment": self.shirt.positions.copy() if self.fabric else None,
            "visual": self.world.visual(),
            "obstacles": np.asarray(self.obstacles, float),
            "frame_ref": self.seq,
            "mounts": mounts(self, links),
            "revisions": self.skills.arbiter.revisions.copy(),
            "tray_revision": self.tray.revision,
        }

    def snapshot(self):
        from observation import ObservationSnapshot

        return ObservationSnapshot.decode(self.packet())
