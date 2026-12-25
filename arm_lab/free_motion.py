"""Right-arm position servos for the simulated workcell. Table units are mm and degrees."""

from math import acos, atan2, cos, degrees, hypot, sin, sqrt

import mujoco as mj
import numpy as np
from g1 import DOWN, LIFT, LINKS, ORIGIN, WORLD, joint_angles, ry, rz
from plant import CLOSED, OPEN

NEUTRAL = WORLD.T @ DOWN
TOOL = 389.5
SHOULDER = WORLD.T @ (LINKS["arm_r_link1"] + LIFT - ORIGIN) * 1000
WRIST_ORIGIN = SHOULDER - [0, 0, TOOL]


def _smooth(u):
    return u**3 * (10 + u * (6 * u - 15))


def _nearest(q, reference):
    return q + 2 * np.pi * np.rint((reference - q) / (2 * np.pi))


def _orientation(angles):
    x, y, z = np.radians(angles)
    c, s = cos(x), sin(x)
    return rz(z) @ ry(y) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


class FreeMotion:
    def reset_motion(self):
        self._vertical = True
        self.releasing = False
        self.tcp_speed = np.zeros(3)

    def motion_state(self):
        site = self.d.site("tcp")
        rotation = site.xmat.reshape(3, 3) @ NEUTRAL.T
        pitch = atan2(-rotation[2, 0], hypot(rotation[0, 0], rotation[1, 0]))
        roll = atan2(rotation[2, 1], rotation[2, 2])
        yaw = atan2(rotation[1, 0], rotation[0, 0])
        return {
            "joints_deg": np.degrees(self.d.qpos[self.right.qpos]).round(2).tolist(),
            "orientation_deg": [round(degrees(v), 2) for v in (roll, pitch, yaw)],
            "tcp_velocity_mm_s": self.tcp_speed.round(1).tolist(),
        }

    def _wrist(self, position, tool):
        return self.local_point(position) + WORLD.T @ (tool[:, 1] - DOWN[:, 1]) * TOOL

    def _solve(self, position, tool):
        # Offset the wrist by the rotated tool length, then resolve the final
        # three wrist axes from the orientation in the forearm frame.
        try:
            virtual = self._wrist(position, tool)
            distance = np.linalg.norm(virtual - WRIST_ORIGIN)
            if not 107.5 <= distance <= 502.5:
                raise ValueError("超出双连杆的几何可达范围")
            q = joint_angles(virtual)
            c, s = cos(q[1]), sin(q[1])
            upper = ry(-q[0]) @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
            forearm = upper @ ry(-q[2]) @ rz(q[3])
            axis = -forearm.T @ tool[:, 1]
            q[4] = atan2(axis[2], axis[0])
            q[5] = -acos(np.clip(-axis[1], -1, 1))
            twist = (forearm @ ry(-q[4]) @ rz(-q[5])).T @ tool
            q[6] = atan2(twist[2, 0], twist[0, 0])
            q = _nearest(q, self.d.ctrl[self.right.ctrl])
            self.guard.joints(q)
            return q
        except ValueError as exc:
            raise ValueError("当前肩部与腕部姿态无法到达该位置") from exc

    def command(self, action):
        op = action["op"]
        self.releasing = False
        duration = action.get("duration")
        if op in ("reach", "track") or (op == "move" and self._task == "move"):
            from skill_runtime import MoveSkill, ReachSkill, TrackSkill

            self.active = self.skills.segment(
                {"move": MoveSkill, "reach": ReachSkill, "track": TrackSkill}[op](self, action)
            )
            return
        if op in ("move", "_cast"):
            target = np.array([action[k] for k in "xyz"], dtype=float)
            angles = np.array([action.get(k) or 0.0 for k in ("roll", "pitch", "yaw")])
            if np.max(abs(angles)) > 180:
                self.active = self._winding(target, angles, duration)
                return
            tool = WORLD @ self.shoulder_rotation.T @ _orientation(angles) @ NEUTRAL
            if (
                self.held
                or (self.gripper.phase == "Release" and self.gripper.strategy)
            ) and not any(angles):
                self._vertical = True
                self.p = self.tcp.copy()
                tool = WORLD @ self.d.site("tcp").xmat.reshape(3, 3)
            q = self._solve(target, tool)
            cur_tool = WORLD @ self.d.site("tcp").xmat.reshape(3, 3)
            same_tool = bool(np.allclose(cur_tool, tool, atol=0.06))
            vertical = not any(angles)
            length = np.linalg.norm(target - self.p)
            # A straight wrist path cannot pass through the inner reach sphere.
            # Traverse joint space when changing tool angle or crossing this sphere.
            a = self._wrist(self.p, tool) - WRIST_ORIGIN
            offset = self._wrist(target, tool) - WRIST_ORIGIN - a
            closest = np.clip(-a @ offset / max(offset @ offset, 1.0e-12), 0, 1)
            linear = (
                ((vertical and self._vertical) or same_tool)
                and np.linalg.norm(a + closest * offset) > 107.5
            )
            if not duration:
                speed, accel = (460.0, 1850.0) if self.held else (940.0, 4700.0)
                min_dur = 0.28 if self.held else 0.17
                duration = max(min_dur, 1.875 * length / speed, sqrt(5.78 * length / accel))
                if not linear:
                    duration = max(duration, np.max(abs(q - self.d.ctrl[self.right.ctrl])) / 1.6)
            if linear:
                path = self._line(target, tool, duration)
            else:
                self._vertical = False
                path = self._joints(q, duration, target, vertical)
            self.active = self._cast(path, duration) if op == "_cast" else path
        elif op == "joints":
            q = np.radians(action["angles"])
            duration = self.guard.joint_duration(
                self.d.ctrl[self.right.ctrl],
                q,
                duration,
                max(0.25, np.max(abs(q - self.d.ctrl[self.right.ctrl])) / 1.6),
            )
            self._vertical = False
            self.active = self._joints(q, duration, None, False)
        elif op in ("open", "close", "grip"):
            self.hands["right"].independent(False)
            if op == "grip":
                low, high = 0, 0.047
                gap = float(np.clip(action["gap"] / 2000, low, high))
            else:
                gap = OPEN if op == "open" else CLOSED
            if gap > self.jaw:
                self.guard.release.before_open(self)
            self.releasing = gap > self.jaw
            self.active = self._grip(gap, duration or 0.185)
        elif op == "wait":
            self.active = self._wait(action["seconds"])
        else:
            raise ValueError("未知仿真动作")

    def _wait(self, duration):
        for _ in range(round(duration / self.m.opt.timestep)):
            yield

    def _phases(self, duration):
        ticks = max(1, round(duration / self.m.opt.timestep))
        for i in range(1, ticks + 1):
            self.progress = i / ticks
            yield self.progress

    def _line(self, target, tool, duration):
        start = self.p.copy()
        q0 = self._solve(start, tool)
        cur_ctrl = self.d.ctrl[self.right.ctrl].copy()
        branch_diff = float(np.max(np.abs(q0 - cur_ctrl)))
        if branch_diff > 0.025:
            # Smoothly align redundant elbow null-space branch (e.g. after WBC / multi-turn MoveSkill)
            # at stationary TCP before translating so d.ctrl never steps discontinuously.
            blend_dur = max(0.26, branch_diff / 1.4)
            for b in self._phases(blend_dur):
                self.d.ctrl[self.right.ctrl] = cur_ctrl + (q0 - cur_ctrl) * _smooth(b)
                yield
            start = self.p = self.tcp.copy()
        u = 0.0
        while u < 1:
            u = min(1.0, u + self.m.opt.timestep * self.gripper.speed / duration)
            self.progress = u
            self.p = start + (target - start) * _smooth(u)
            self.d.ctrl[self.right.ctrl] = self._solve(self.p, tool)
            yield
        self.p = target
        yield from self._wait(0.095)

    def _winding(self, target, angles, duration):
        """Follow the requested unwrapped Euler path rather than just its end matrix."""
        start = self.tcp
        first = np.asarray(self.motion_state()["orientation_deg"])
        delta = angles - first

        def solve(u):
            p = start + u * (target - start)
            rotation = self.shoulder_rotation.T @ _orientation(first + u * delta)
            return p, self._solve(p, WORLD @ rotation @ NEUTRAL)

        # Check the swept wrist arc before starting. A tool-axis spin can stay
        # on the spot, but tumbling around X/Y needs a 389.5 mm reach radius.
        arc = max(abs(delta))
        try:
            for u in np.linspace(0, 1, 2 + int(arc / 10)):
                solve(u)
        except ValueError as exc:
            if abs(angles[0]) >= 360:
                raise ValueError(
                    "当前姿态不能在固定 TCP 绕世界 X 整圈翻转。要绕工具轴转两圈请用 yaw=720"
                ) from exc
            raise
        self._vertical = False
        for u in self._phases(duration or max(0.25, arc / 180)):
            self.p, self.d.ctrl[self.right.ctrl] = solve(_smooth(u))
            yield
        yield from self._wait(0.15)
        self.p = target
        self._vertical = bool(np.all(np.mod(angles, 360) == 0))

    def _joints(self, q, duration, target, vertical):
        start = self.d.ctrl[self.right.ctrl].copy()
        for u in self._phases(duration):
            self.d.ctrl[self.right.ctrl] = start + (q - start) * _smooth(u)
            self.p = self.tcp
            yield
        yield from self._wait(0.095)
        self.p = self.tcp if target is None else target
        self._vertical = vertical

    def _grip(self, gap, duration):
        yield from self.gripper.aperture("right", gap, duration)

    def drive(self):
        previous_axes = self.body_axes
        previous_shift, previous_rotation = self.shift, self.shoulder_rotation
        if self.active is not None:
            try:
                next(self.active)
            except StopIteration:
                self.active = None
        # Joint velocities omit translation/rotation of the kinematic mount.
        before = self.tcp
        self.skills.tick_head()
        self.skills.tick_arms(previous_axes)
        self.gripper.regulate()
        scene_physics = getattr(self, "scene_physics", None)
        if scene_physics is not None:
            scene_physics.apply_wrenches(self.d)
        try:
            if previous_shift is self.shift:
                mj.mj_step(self.m, self.d)
            else:
                self._moving_step(previous_shift, previous_rotation)
        finally:
            if scene_physics is not None:
                scene_physics.clear_wrenches(self.d)
        self.tcp_speed = (self.tcp - before) / self.m.opt.timestep

    def _cast(self, path, duration):
        # Start opening 37 ms after the trajectory peak. This lead-out is
        # tuned for the simulated jaw and 1.2 m/s throw toward the bin.
        release = min(duration, duration / 2 + 0.037)
        release_tick = max(1, round(release / self.m.opt.timestep))
        for tick, _ in enumerate(path, 1):
            if tick == release_tick:
                key = self.held or self.world.carried
                if key:
                    self._throw_tracking = (key, self.seq + 600)
                self.guard.release.before_open(self)
                self.releasing = True
                self.jaw = OPEN
                self.gripper.release_cast()
            yield

    def free_throw(self, step):
        direction = step.get("direction")
        axis = np.array(direction if direction is not None else [0.0, -1.0, 0.35], dtype=float)
        size = np.linalg.norm(axis)
        if size == 0:
            raise ValueError("投掷方向不能为零向量")
        axis /= size
        speed = step.get("speed")
        if speed is None:
            speed = 1200.0
        if speed <= 0:
            raise ValueError("投掷速度需要大于零")
        # Bias the launch line to counter lateral drift from the right shoulder.
        center = np.array([55.0, -130.0, 183.0])
        reach = 100.0
        start, end = center - reach * axis, center + reach * axis
        self.status = "投掷准备"
        yield {"op": "move", "x": start[0], "y": start[1], "z": start[2]}
        self.status = "挥臂释放"
        # Peak derivative of the quintic blend is 1.875.
        yield {
            "op": "_cast",
            "x": end[0],
            "y": end[1],
            "z": end[2],
            "duration": 3.75 * reach / speed,
        }
        self.status = "观察落点"
        yield {"op": "wait", "seconds": 0.9}
