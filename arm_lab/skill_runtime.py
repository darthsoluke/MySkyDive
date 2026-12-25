"""Local retargetable motion segments. Physics remains the only writer of qpos."""

from copy import copy

import numpy as np
from action_constraints import LIMITS, min_duration, vector
from body_motion import BODY_AXES
from execution import CommitResult, HaltRequest
from free_motion import NEUTRAL, _orientation
from g1 import ORIGIN, WORLD
from intent_arbiter import (
    ActionEnvelope,
    CommandSource,
    IntentArbiter,
    arm_group,
    resources,
)
from mobility import BASE, _Floor


def mounts(c, poses=None):
    # Link poses precede the renderer's mirror and metre-to-cm conversion.
    if poses is None:
        poses = c.robot_poses()
    return {
        k: (WORLD.T @ (poses[k][0] - ORIGIN), WORLD.T @ poses[k][1])
        for k in ("head_link2", "arm_l_end_link", "arm_r_end_link")
    }


def reference(c, frame, target_id):
    if frame == "world":
        return np.eye(3)
    if frame == "robot_base":
        return c.chassis
    if frame == "object":
        c.guard.release.target(target_id)
        return np.asarray(c.guard.release.observation.rotation).reshape(3, 3)
    names = {
        "head_camera": "head_link2",
        "left_wrist": "arm_l_end_link",
        "right_wrist": "arm_r_end_link",
    }
    if frame not in names:
        raise ValueError("未知参考系")
    rot = mounts(c)[names[frame]][1]
    if frame == "head_camera":
        return rot @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    sign = 1 if frame == "left_wrist" else -1
    f = np.array([-0.065, 0.169 * sign, 0.0])
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1])
    return rot @ np.column_stack((right, np.cross(f, right), f))


class Segment:
    def __init__(self, start, goal, duration, limits, dt):
        self.dt = dt
        self.x = start.copy()
        self.v = np.zeros_like(start)
        self.a = self.v.copy()
        self.limits = np.asarray(limits)
        self.scale = 1.0
        self.retarget(goal, duration)

    def retarget(self, goal, duration):
        # Quintic Bezier control points match (x,v,a) at the join and stop at the goal.
        t = max(duration, 0.04)
        for _ in range(18):
            t = np.ceil(t / self.dt) * self.dt
            b = np.array(
                [
                    self.x,
                    self.x + self.v * t / 5,
                    self.x + 2 * self.v * t / 5 + self.a * t * t / 20,
                    goal,
                    goal,
                    goal,
                ]
            )
            # Bernstein convex hull bounds on each half interval.
            d = b
            for degree, bound in zip((5, 4, 3), self.limits.T):
                d = np.diff(d, axis=0) * degree / t
                if np.any(abs(d) > bound):
                    section = d
                    valid = True
                    while len(section):
                        if (abs(section[[0, -1]]) > bound * 1.00001).any():
                            valid = False
                            break
                        section = (section[:-1] + section[1:]) * 0.5
                    if not valid:
                        break
            else:
                break
            t *= 1.2
        else:
            raise ValueError("微调超出连续运动限制")
        self.goal = goal.copy()
        self.total = round(t / self.dt)
        self.tick = 0
        self.b = b
        if t > LIMITS["max_duration_s"]:
            raise ValueError("重规划时长越界")
        self.duration = t

    def sample(self, rate=1.0):
        self.tick = min(self.total, self.tick + rate)
        u = self.tick / self.total
        t = self.duration
        # de Casteljau retains derivatives even for tiny corrections.
        p = self.b
        for _ in range(3):
            p = p[:-1] + u * (p[1:] - p[:-1])
        self.a = 20 * (p[2] - 2 * p[1] + p[0]) / (t * t)
        q = p[:-1] + u * (p[1:] - p[:-1])
        self.v = 5 * (q[1] - q[0]) / t
        self.x = q[0] + u * (q[1] - q[0])
        return self.x


class DriveSkill(Segment):
    def __init__(self, c, step):
        self.indices = np.array([i for i, k in enumerate(BODY_AXES) if k in step])
        if not len(self.indices):
            raise ValueError("缺少机身参数")
        self.translates = bool(np.any(self.indices < 2))
        self.moves_mount = bool(np.any(self.indices < 5))
        start = c.body_axes[self.indices]
        goal = np.array([step[BODY_AXES[i]] for i in self.indices], float)
        limits = [
            LIMITS[
                "base_derivatives_mm"
                if i < 2
                else "lift_derivatives_mm"
                if i == 3
                else "rotation_derivatives_deg"
            ]
            for i in self.indices
        ]
        t = step.get("duration") or max(
            0.25, max(abs(goal - start) / np.array([320, 320, 60, 160, 48, 90, 75])[self.indices])
        )
        super().__init__(start, goal, t, limits, c.m.opt.timestep)
        self.sweep(c)

    def sweep(self, c):
        for j, i in enumerate(self.indices):
            if i >= 3 and (
                min(self.b[:, j]) < LIMITS["axis_min"][i - 3]
                or max(self.b[:, j]) > LIMITS["axis_max"][i - 3]
            ):
                raise ValueError("机身运动包络越界")
        if not np.any(self.indices < 2):
            return
        floor = _Floor(c.obstacles, BASE + c.body_axes[:2])
        self.floor = floor
        self.scene_revision = c.scene_revision
        start = floor.start
        for p in self.b[1:]:
            axes = c.body_axes.copy()
            axes[self.indices] = p
            end = BASE + axes[:2]
            if floor._limit(start, end) <= 1:
                raise ValueError("底盘制动包络受阻")
            start = end

    def apply(self, c):
        axes = c.body_axes.copy()
        axes[self.indices] = self.sample(1.0 if isinstance(self, GazeSkill) else c.gripper.speed)
        if self.translates:
            if self.scene_revision != c.scene_revision:
                self.floor = _Floor(c.obstacles, BASE + c.body_axes[:2])
                self.scene_revision = c.scene_revision
            if self.floor._limit(BASE + c.body_axes[:2], BASE + axes[:2]) <= 1:
                raise ValueError("底盘扫掠路径被占用")
        c.body_axes = axes
        if self.moves_mount:
            c.mount()
            c.p = c.tcp
            c._vertical = False


class GazeSkill(DriveSkill):
    pass


class MoveSkill(Segment):
    def __init__(self, c, step):
        self.side = step.get("arm", "right")
        self.allow_contact = bool(step.get("allow_contact", False))
        self.limit_n = float(step.get("limit_n", 20.0))
        start = np.r_[c.tcp, c.motion_state()["orientation_deg"]]
        keep_pose = bool(c.held and c.gripper.side == self.side)
        goal = np.array(
            [step[k] for k in "xyz"]
            + [
                step.get(k, x if keep_pose else 0.0)
                for k, x in zip(("roll", "pitch", "yaw"), start[3:])
            ],
            float,
        )
        t = step.get("duration") or max(
            0.18,
            min_duration(np.linalg.norm(goal[:3] - start[:3]), LIMITS["tcp_derivatives_mm"]),
            min_duration(max(abs(goal[3:] - start[3:])), LIMITS["arm_derivatives_deg"]),
        )
        super().__init__(
            start,
            goal,
            t,
            [LIMITS["tcp_derivatives_mm"]] * 3 + [LIMITS["arm_derivatives_deg"]] * 3,
            c.m.opt.timestep,
        )
        self.sweep(c)

    @staticmethod
    def solve(c, p):
        tool = WORLD @ c.shoulder_rotation.T @ _orientation(p[3:]) @ NEUTRAL
        return c._solve(p[:3], tool)

    def sweep(self, c):
        from free_motion import WRIST_ORIGIN

        for p in self.b:
            if -485 < p[0] < 595 and -400 < p[1] < 90 and p[2] < 0:
                raise ValueError("轨迹穿越台面")
            c.guard.joints(self.solve(c, p))
        if np.allclose(self.x[3:], self.goal[3:]):
            tool = WORLD @ c.shoulder_rotation.T @ _orientation(self.goal[3:]) @ NEUTRAL
            a = c._wrist(self.x[:3], tool) - WRIST_ORIGIN
            d = c._wrist(self.goal[:3], tool) - WRIST_ORIGIN - a
            if np.linalg.norm(a + d * np.clip(-a @ d / max(d @ d, 1e-9), 0, 1)) < 107.5:
                raise ValueError("末端扫掠路径不可达")
        else:
            for u in np.linspace(0, 1, 2 + int(max(abs(self.goal[3:] - self.x[3:])) / 10)):
                self.solve(c, self.x + (self.goal - self.x) * u)

    def apply(self, c):
        self.command(c, self.sample(c.gripper.speed))

    def command(self, c, p):
        q = self.solve(c, p)
        c.guard.joints(q)
        c.p = p[:3].copy()
        c.d.ctrl[c.jmap.side("right").arm.ctrl] = q
        c._vertical = bool(np.allclose(p[3:] % 360, 0))


class ReachSkill(MoveSkill):
    """Point-to-point Cartesian approach."""


class TrackSkill(ReachSkill):
    """Targets can only come from fresh external observations."""

    lost = False
    follow = False

    def __init__(self, c, step):
        super().__init__(c, step)
        self.follow = step.get("target_id") == "tracking_tray"
        if self.follow:
            self.offset = vector(step.get("delta_position_mm", (0, 0, 0)), 3)
            if not np.allclose(self.x[3:], self.goal[3:], atol=0.5):
                raise ValueError("跟踪前请对齐腕部")

    def apply(self, c):
        if self.follow:
            from visual_servo import advance

            try:
                c.guard.release.target(c.skills.target_id)
            except ValueError:
                self.lost = True
                return
            obs = c.guard.release.observation
            c.skills.target_revision = obs.revision
            p = advance(self, c.tcp, obs)
            if p[2] < 0:
                raise ValueError("跟踪轨迹穿越台面")
            self.command(c, p)
            return
        c.guard.release.target(c.skills.target_id)
        if c.guard.release.observation.revision != c.skills.target_revision:
            raise ValueError("跟踪目标已改变")
        super().apply(c)


class HoldSkill:
    def run(self, c):
        yield from c.brake()


class ArmChannel(Segment):
    """One Cartesian reference, with unwrapped angles and its own clock."""

    def __init__(self, c, a):
        self.side = a["arm"]
        self.allow_contact = bool(a.get("allow_contact", False))
        self.limit_n = float(a.get("limit_n", 20.0))
        start = c.wbc.pose(c, self.side)
        self.kind = a["op"]
        self.target_id = a.get("target_id")
        self.target_revision = a.get("target_revision")
        self.offset = vector(a.get("delta_position_mm", (0, 0, 0)), 3)
        self.tracking = self.kind == "track"
        if self.tracking:
            goal = start.copy()
            goal[:3] = c.guard.release.target(self.target_id) + self.offset
        elif self.kind == "hold":
            goal = start.copy()
        else:
            goal = np.array(
                [a[k] for k in "xyz"]
                + [
                    a.get(k, x if c.received and self.side == c.gripper.side else 0.0)
                    for k, x in zip(("roll", "pitch", "yaw"), start[3:])
                ],
                float,
            )
        # Leave bandwidth for the joint controller and passive load.
        duration = a.get("duration") or max(
            0.4, np.linalg.norm(goal[:3] - start[:3]) / 190, np.max(abs(goal[3:] - start[3:])) / 95
        )
        super().__init__(
            start,
            goal,
            duration,
            [LIMITS["tcp_derivatives_mm"]] * 3 + [LIMITS["arm_derivatives_deg"]] * 3,
            c.m.opt.timestep,
        )
        self.settling = 0

    def edit(self, c, a):
        scale = a.get("speed_scale", self.scale)
        if a["op"] == "slow" and "speed_scale" not in a:
            raise ValueError("未指定速度")
        goal = self.goal.copy()
        if "target_id" in a:
            goal[:3] = c.guard.release.target(a["target_id"])
            self.target_id = a["target_id"]
            self.target_revision = a["target_revision"]
        if "delta_position_mm" in a:
            goal[:3] += reference(
                c, a.get("reference_frame", "robot_base"), self.target_id
            ) @ vector(a["delta_position_mm"], 3)
        c.guard.cartesian(self.side, goal, allow_contact=self.allow_contact)
        if self.tracking:
            self.offset = goal[:3] - c.guard.release.target(self.target_id)
        self.retarget(goal, max(0.18, (self.total - self.tick) * self.dt * self.scale / scale))
        self.scale = scale
        self.settling = 0

    def advance(self, c):
        if self.tracking:
            from visual_servo import advance

            c.guard.release.target(self.target_id)
            if (
                self.target_id != "tracking_tray"
                and c.guard.release.observation.revision != self.target_revision
            ):
                raise ValueError("跟踪对象版本失效")
            return advance(
                self,
                c.d.site(c.jmap.side(self.side).tcp_site).xpos * 1000,
                c.guard.release.observation,
            )
        if self.allow_contact and self.tick < self.total:
            if c.collision.external_contact_force(c, self.side) >= 0.32 * self.limit_n:
                self.goal = c.wbc.pose(c, self.side).copy()
                grp = c.jmap.side(self.side).arm
                c.d.ctrl[grp.ctrl] = c.d.qpos[grp.qpos]
                c.wbc.reset(self.side)
                self.tick = self.total
                self.settling += 1
                return self.goal
        if self.tick >= self.total:
            self.settling += 1
            return self.goal
        return self.sample(c.gripper.speed)


class SkillRuntime:
    def __init__(self, c):
        self.c = c
        self.arbiter = IntentArbiter()
        self.active = self.head = None
        self.interrupted_side = None
        self.channels = {}
        self.hand_channels = {}
        self.base = None
        self.redirected = False
        self.target_id = None

    def arm_state(self):
        return {
            side: {
                "op": ch.kind,
                "target": ch.goal.tolist(),
                "progress": ch.tick / ch.total,
                "revision": self.arbiter.revision(side + "_arm"),
            }
            for side, ch in self.channels.items()
        }

    def planned_arm(self, action):
        c = self.c
        side = action["arm"]
        ch = ArmChannel(c, action)
        # Install the channel during admission. A cancellation before the
        # first tick must not be overwritten by deferred generator setup.
        self.channels[side] = ch
        if ch.allow_contact:
            c.collision.allow_distal(c, side, ch.limit_n, c.seq + ch.total + 100)
        return self.wait_arm(side)

    def wait_arm(self, side):
        c = self.c
        granted = bool(
            side in self.channels and self.channels[side].allow_contact
        )
        try:
            while side in self.channels:
                ch = self.channels[side]
                c.progress = ch.tick / ch.total
                if ch.settling >= 45:
                    err = c.wbc.pose(c, side) - ch.goal
                    if (
                        np.linalg.norm(err[:3]) < 2
                        and np.max(abs((err[3:] + 180) % 360 - 180)) < 1
                    ):
                        break
                    if ch.allow_contact and (
                        c.touch[side].points > 0
                        or np.linalg.norm(c.touch[side].wrench[:3]) > 0.3
                    ):
                        break
                    if ch.settling > 500:
                        raise ValueError("手臂未能在安全范围内到位")
                yield
        finally:
            self.channels.pop(side, None)
            if granted:
                c.collision.allow(c, side, None)
            c.wbc.reset(side)
            if side == "right":
                c.p = c.tcp.copy()

    def steer_arm(self, cmd):
        c = self.c
        a = cmd.action
        side = a["arm"]
        op = a["op"]
        group = side + "_arm"
        owner = self.arbiter.locks.get(group)
        if c.paused and op not in ("stop", "cancel"):
            raise ValueError("已暂停")
        if owner and owner[0] != group:
            raise ValueError("手臂已被其他任务占用")
        old = self.channels.get(side)
        primary = c.action and arm_group(c.action) == group
        if primary and op in ("hold", "cancel", "stop"):
            c.trim = True
            self.interrupted_side = side
        if op in ("cancel", "stop"):
            self.admit(cmd)
            self.channels.pop(side, None)
            self.arbiter.release(group)
            if (old and old.allow_contact) or side in c.collision._distal_leases:
                c.collision.allow(c, side, None)
            c.wbc.reset(side)
            if side == "right":
                c.p = c.tcp.copy()
        else:
            if op in ("amend", "slow"):
                if old is None:
                    raise ValueError("手臂没有活动目标")
                ch = copy(old)
                ch.edit(c, a)
            else:
                ch = ArmChannel(c, a)
                if old and op != "hold":
                    ch.x, ch.v, ch.a = old.x, old.v, old.a
                    ch.retarget(ch.goal, ch.duration)
            self.admit(cmd)
            self.channels[side] = ch
            if ch.allow_contact:
                c.collision.allow_distal(c, side, ch.limit_n, c.seq + (ch.total - ch.tick) + 10000)
            elif old and old.allow_contact:
                c.collision.allow(c, side, None)
            if op == "track" and ch.target_id == "tracking_tray":
                c.guard.release.required = True
        c.expected = None
        c.discard_candidate("手臂目标已改变")
        c.emit("arm_updated", arm=side, op=op, revision=self.arbiter.revision(group))

    def tick_arms(self, previous_axes):
        c = self.c
        if self.base:
            self.base.apply(c)
            if self.base.tick >= self.base.total:
                self.base = None
                self.arbiter.release("motion")
        if self.hand_channels:
            for side, ch in list(self.hand_channels.items()):
                hand = c.hands[side]
                ch["tick"] += 1
                u = min(1.0, ch["tick"] / ch["total"])
                s = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
                hand.ctrl = ch["start"] + (ch["target"] - ch["start"]) * s
                if ch["tick"] >= ch["total"]:
                    self.hand_channels.pop(side, None)
                    self.arbiter.release(side + "_hand")
        if not self.channels:
            if (
                (c.busy or self.base)
                and not c.handoff
                and not (c.received and c._task in ("transfer", "place", "open", "return"))
            ):
                c.collision.protect(c)
            return
        targets = {}
        for side, ch in self.channels.items():
            try:
                targets[side] = ch.advance(c)
            except ValueError:
                if not ch.tracking:
                    raise
                c.emit("tracking_lost", arm=side, reobserve=True)
                self.steer_arm(self.envelope({"op": "hold", "arm": side}, CommandSource.SKILL))
                targets[side] = self.channels[side].goal
        c.wbc.step(c, targets, previous_axes)
        if "right" in targets:
            c.p = c.tcp.copy()
            c._vertical = False

    def envelope(self, action, source=CommandSource.HUMAN):
        c = self.c
        if action.get("op") == "stop" and "arm" not in action:
            source = CommandSource.STOP
        group = self.group(action)
        locks = self.locks(action)
        return ActionEnvelope.create(
            action,
            c.session_id,
            c.epoch,
            c.action_id,
            self.arbiter.revision(group),
            c.seq,
            source=source,
            locks=locks,
            grasp_revision=c.gripper.revision,
        )

    @staticmethod
    def group(a):
        if arm_group(a):
            return arm_group(a)
        if a.get("op") in ("grip", "hand_posture"):
            return a.get("arm", "right") + "_hand"
        return {
            "support": "support",
            "gaze": "head",
            "external_target": "tray",
            "maintain_grasp": "grasp",
            "request_release": "grasp",
        }.get(a["op"], "motion")

    def locks(self, a):
        from primitives import handles, is_free_contact

        if is_free_contact(a):
            if a.get("op") in ("bimanual_move", "dual_reach"):
                return ("left_arm", "right_arm", "left_hand", "right_hand")
            arm = a.get("arm", "right")
            return (arm + "_arm", arm + "_hand")
        if handles(self.c, a) and a["op"] not in (
            "support",
            "place",
            "insert",
            "return",
            "tool_use",
            "inspect",
        ):
            # A change of station stows both arms. During a support lease
            # the base stays put and only the free hand may be acquired.
            if self.c.support is not None:
                return ("right_arm", "right_hand")
            return ("base", "torso", "right_arm", "right_hand", "left_arm", "left_hand")
        if arm_group(a):
            return resources(a)
        if a["op"] in ("amend", "slow", "cancel", "hold"):
            return tuple(k for k, (owner, _) in self.arbiter.locks.items() if owner == "motion")
        return resources(a)

    def admit(self, cmd, acquire=True):
        a = cmd.action
        group = self.group(a)
        c = self.c
        if (
            cmd.grasp_revision is not None
            and cmd.grasp_revision != c.gripper.revision
            and cmd.source not in (CommandSource.STOP, CommandSource.SAFETY)
        ):
            raise ValueError("持物版本已过期")
        method = self.arbiter.acquire if acquire else self.arbiter.check
        return method(cmd, group, c.session_id, c.epoch, c.action_id, c.seq, self.locks(a))

    def segment(self, skill):
        c = self.c
        self.active = skill
        self.redirected = False
        self.target_id = c.action.get("target_id")
        self.target_revision = c.action.get("target_revision")
        distal_side = (
            skill.side if isinstance(skill, MoveSkill) and skill.allow_contact else None
        )
        if distal_side is not None:
            c.collision.allow_distal(c, distal_side, skill.limit_n, c.seq + skill.total + 100)
        if isinstance(skill, DriveSkill):
            c._body_goal = c.body_axes.copy()
            c._body_goal[skill.indices] = skill.goal
        try:
            while self.active.tick < self.active.total:
                self.active.apply(c)
                c.progress = self.active.tick / self.active.total
                yield
            self.active = None
            yield from c._wait(0.12 if isinstance(skill, DriveSkill) else 0.095)
        finally:
            self.active = None
            if distal_side is not None:
                c.collision.allow(c, distal_side, None)

    def tick_head(self):
        if isinstance(self.active, TrackSkill) and self.active.lost:
            self.c.emit("tracking_lost", reobserve=True)
            self.c.request_halt(HaltRequest(self.c.epoch + 1))
            return
        if self.head:
            self.head.apply(self.c)
            if self.head.tick >= self.head.total:
                self.head = None
                self.arbiter.release("head")

    def update(self, cmd):
        c = self.c
        a = cmd.action
        op = a.get("op")
        try:
            if op == "stop" and (
                "arm" not in a or cmd.source in (CommandSource.STOP, CommandSource.SAFETY)
            ):
                if cmd.source not in (CommandSource.STOP, CommandSource.SAFETY):
                    raise ValueError("无停止权限")
                self.admit(cmd)
                c.stop()
                return CommitResult(True)
            c.guard.check(a)
            self.admit(cmd, False)
            if cmd.target_track_id != a.get("target_id") or cmd.target_revision != a.get(
                "target_revision"
            ):
                raise ValueError("目标标识不一致")
            if c.support is not None and op in ("hold", "cancel") and not c.primitive.running:
                return c.request_halt(HaltRequest(c.epoch + 1))
            if c.primitive.running:
                if op in ("hold", "cancel"):
                    return c.request_halt(HaltRequest(c.epoch + 1))
                if op == "amend":
                    p = c.primitive
                    if (
                        p.stage not in ("EstablishContact", "Execute")
                        or p.key
                        not in ("dry_bench_4_top", "button", "trolley", "dial", "oven_2_door")
                        or arm_group(a)
                    ):
                        raise ValueError("当前接触阶段不可修改")
                    delta = vector(a.get("delta_position_mm"), 3)
                    if np.linalg.norm(p.correction + delta) > 80:
                        raise ValueError("接触修正越界")
                    self.admit(cmd)
                    p.correction += delta
                    c.discard_candidate("接触修正")
                    return CommitResult(True)
                if op != "gaze":
                    raise ValueError("接触原语占用中")
            if c.handoff and op in ("hold", "cancel", "stop"):
                if op == "stop":
                    c.stop()
                    return CommitResult(True)
                return c.request_halt(HaltRequest(c.epoch + 1))
            if op == "drive":
                if (
                    c.paused
                    or self.base
                    or "base" in self.arbiter.locks
                    or (c.busy and not arm_group(c.action or {"op": "wait"}))
                ):
                    raise ValueError("底盘通道忙")
                if not set(a) <= {"op", "x", "y", "yaw", "duration", "expected_revision"}:
                    raise ValueError("并发底盘只接受绝对位姿")
                base = DriveSkill(c, a)
                self.admit(cmd)
                self.base = base
                c._body_goal = c.body_axes.copy()
                c._body_goal[base.indices] = base.goal
                c.discard_candidate("底盘目标已改变")
                c.expected = None
                return CommitResult(True)
            if arm_group(a):
                if cmd.target_track_id is not None:
                    c.guard.release.target(cmd.target_track_id)
                    if cmd.target_revision != c.guard.release.observation.revision:
                        raise ValueError("目标版本失效")
                self.steer_arm(cmd)
                return CommitResult(True)
            if op == "handoff" or (
                cmd.source == CommandSource.SKILL
                and op in ("track", "move", "reach", "request_release")
            ):
                from execution import ExecutionCommand

                # Freshness was checked by the arbiter on this same tick.
                # submit rechecks target revision and ReleaseGuard at opening.
                return c.submit(
                    ExecutionCommand((a,), cmd.epoch + 1, cmd.session_id, cmd.action_id + 1),
                    source=cmd.source,
                )
            if cmd.target_track_id is not None:
                c.guard.release.target(cmd.target_track_id)
                if cmd.target_revision != c.guard.release.observation.revision:
                    raise ValueError("目标版本失效")
            if op == "gaze":
                if self.arbiter.locks.get("head", ("",))[0] == "motion":
                    raise ValueError("头部已由机身动作占用")
                if not any(k in a for k in ("head_yaw", "head_pitch")):
                    raise ValueError("需要头部角度")
                if self.head:
                    skill = copy(self.head)
                    end = skill.goal.copy()
                    for idx in (5, 6):
                        if BODY_AXES[idx] in a:
                            end[idx - 5] = a[BODY_AXES[idx]]
                    skill.retarget(end, max(0.25, max(abs(end - skill.x)) / 60))
                    skill.sweep(c)
                else:
                    skill = GazeSkill(
                        c, {"head_yaw": c.body_axes[5], "head_pitch": c.body_axes[6], **a}
                    )
                if any(i < 5 for i in skill.indices):
                    raise ValueError("观察只允许头部")
                if not set(a) <= {"op", "head_yaw", "head_pitch", "duration", "expected_revision"}:
                    raise ValueError("非法头部参数")
                self.admit(cmd)
                self.head = skill
            elif op in ("grip", "hand_posture"):
                from hand_postures import posture_angles_deg
                from sharpa_control import pinch

                side = a.get("arm", "right")
                if c.paused:
                    raise ValueError("已暂停")
                if c.handoff is not None:
                    raise ValueError("交接中禁止直接改动手型")
                hand = c.hands[side]
                if op == "hand_posture" or a.get("posture"):
                    hand.independent(True)
                    target = np.clip(
                        np.radians(posture_angles_deg(a["posture"], a.get("strength", 1.0))),
                        hand.low,
                        hand.high,
                    )
                else:
                    gap = float(a.get("gap", 44.0))
                    if not np.isfinite(gap) or not 0.0 <= gap <= 94.0:
                        raise ValueError("开度越界")
                    hand.independent(False)
                    hand.gap_mm = gap
                    target = np.clip(pinch(gap * 0.5), hand.low, hand.high)
                dur = float(a.get("duration", 0.22))
                total = max(1, round(dur / c.m.opt.timestep))
                self.admit(cmd)
                self.hand_channels[side] = {
                    "start": hand.ctrl.copy(),
                    "target": target,
                    "tick": 0,
                    "total": total,
                }
                c.emit("hand_updated", arm=side, op=op, revision=self.arbiter.revision(side + "_hand"))
            elif op == "external_target":
                self.admit(cmd)
                c.tray.drag(c, a["target_mm"])
            elif op == "maintain_grasp":
                grasp = c.grasp()
                if not grasp.stable or (grasp.owners and a.get("arm", "right") not in grasp.owners):
                    raise ValueError("未稳定持物")
                self.admit(cmd)
            elif op in ("hold", "cancel"):
                return c.request_halt(HaltRequest(c.epoch + 1))
            elif op in ("amend", "slow"):
                if (
                    not self.active
                    or c.pending_halt
                    or c._task not in ("drive", "body", "move", "track", "reach", "navigate")
                ):
                    raise ValueError("当前没有可更新的运动")
                skill = copy(self.active)
                goal = skill.goal.copy()
                scale = a.get("speed_scale", skill.scale)
                if op == "slow" and "speed_scale" not in a:
                    raise ValueError("未指定速度")
                if "target_id" in a:
                    if not isinstance(skill, MoveSkill):
                        raise ValueError("目标不匹配")
                    goal[:3] = c.guard.release.target(a["target_id"])
                if "delta_position_mm" in a:
                    delta = reference(
                        c,
                        a.get("reference_frame", "robot_base"),
                        a.get("target_id", self.target_id),
                    ) @ vector(a["delta_position_mm"], 3)
                    if isinstance(skill, DriveSkill):
                        if delta[2] or not {0, 1} <= set(skill.indices):
                            raise ValueError("仅支持平面改道")
                        goal[:2] += delta[:2]
                    else:
                        goal[:3] += delta
                if isinstance(skill, TrackSkill) and skill.follow:
                    if a.get("target_id", self.target_id) != self.target_id:
                        raise ValueError("跟踪目标不可更换")
                    skill.offset = goal[:3] - c.guard.release.target(self.target_id)
                skill.retarget(goal, (skill.total - skill.tick) * skill.dt * skill.scale / scale)
                skill.scale = scale
                skill.sweep(c)
                if isinstance(skill, MoveSkill) and "delta_position_mm" in a:
                    c.guard.cartesian("right", goal, allow_contact=skill.allow_contact)
                self.admit(cmd)
                if cmd.source == CommandSource.SKILL:
                    c.trim = True
                self.active = skill
                if isinstance(skill, MoveSkill) and skill.allow_contact:
                    c.collision.allow_distal(
                        c, skill.side, skill.limit_n, c.seq + (skill.total - skill.tick) + 100
                    )
                self.target_id = a.get("target_id", self.target_id)
                self.target_revision = a.get("target_revision", self.target_revision)
                if isinstance(skill, DriveSkill):
                    c._body_goal[skill.indices] = goal
                    if "delta_position_mm" in a:
                        self.redirected = True
                        c.route_points = c.route_points[: c.route_index] + [
                            (BASE + goal[:2]).tolist()
                        ]
                c.expected = None
                c.discard_candidate("运动目标版本变化")
                if c.worker:
                    c.worker.invalidate()
                c.emit("amended", revision=self.arbiter.revision("motion"))
            else:
                raise ValueError("请通过任务入口提交通用动作")
        except (ValueError, KeyError, TypeError) as exc:
            return CommitResult(False, str(exc))
        return CommitResult(True)
