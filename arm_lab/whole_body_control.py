"""Bounded differential IK for the kinematic base and two MuJoCo arm trees.

The first five rates are prescribed by the authorized chassis trajectory.
Eliminating those equality constraints leaves two small task-space solves.
Collision rows couple both arms again before the single motor command write.
All spatial quantities inside the solver are SI in the table frame.
"""

from math import atan2, hypot

import mujoco as mj
import numpy as np
from action_constraints import LIMITS
from free_motion import NEUTRAL, _nearest, _orientation
from g1 import ORIGIN, WORLD

MIRROR_X = np.diag([-1.0, 1.0, 1.0])
HOME = {"right": NEUTRAL, "left": MIRROR_X @ NEUTRAL @ np.diag([1.0, -1.0, 1.0])}
COLS = {"right": slice(5, 12), "left": slice(12, 19)}
AXIS_UNITS = np.array([0.001, 0.001, np.pi / 180, 0.001, np.pi / 180])


def angular_error(target, actual):
    quat = np.empty(4)
    omega = np.empty(3)
    mj.mju_mat2Quat(quat, (target @ actual.T).ravel())
    mj.mju_quat2Vel(omega, quat, 1.0)
    return omega


class WholeBodyController:
    def __init__(self, c):
        self.dt = c.m.opt.timestep
        self.groups = c.jmap.arms
        roots = c.m.body_rootid
        self.on_robot = np.isin(roots, [roots[group.wrist_body] for group in self.groups.values()])
        self.sites = {s: c.d.site(a.tcp_site) for s, a in self.groups.items()}
        self.indices = np.hstack([self.groups[s].arm.qvel for s in COLS])
        self.motors = np.hstack([self.groups[s].arm.ctrl for s in COLS])
        self.max_q = np.tile(np.radians(LIMITS["arm_abs_deg"]), 2)
        self.vmax, self.amax, self.jmax = np.radians(LIMITS["arm_derivatives_deg"])
        self.raw = np.empty((6, c.m.nv))
        self.velocity = np.zeros(19)
        self.acceleration = np.zeros(19)
        self.reg = np.eye(6) * 0.00012
        self.feed = np.empty(6)
        self.error = np.empty(6)
        self.rhs = np.empty((2, 6))
        self.solved = np.empty((2, 6))
        self.desired = np.zeros(19)
        self.enabled = np.zeros(19, bool)
        self.target_rotation = {}
        self.previous = {}
        self.rest = {}
        self.lag = {
            s: -c.m.actuator_biasprm[g.arm.ctrl, 2] / c.m.actuator_gainprm[g.arm.ctrl, 0] + self.dt
            for s, g in self.groups.items()
        }
        from control_fast import FastWBC

        self.fast = FastWBC(c, self) if c.fast else None
        self.mirror_x = (c.m.body("r1").pos[0] + c.m.body("aux_r1").pos[0]) * 1000
        self._axes(c)

    def reset(self, side=None):
        for s in COLS if side is None else (side,):
            self.velocity[COLS[s]] = 0
            self.acceleration[COLS[s]] = 0
            self.previous.pop(s, None)
            self.rest.pop(s, None)

    def pose(self, c, side):
        tcp = self.sites[side]
        R = tcp.xmat.reshape(3, 3) @ HOME[side].T
        p = np.empty(6)
        p[:3] = tcp.xpos * 1000
        p[3:] = np.degrees(
            [
                atan2(R[2, 1], R[2, 2]),
                atan2(-R[2, 0], hypot(R[0, 0], R[1, 0])),
                atan2(R[1, 0], R[0, 0]),
            ]
        )
        return p

    def solve(self, c, side, p):
        """Analytical endpoint check only. Reflect through the moving shoulders."""
        p = np.asarray(p, float)
        xyz = p[:3]
        R = c.shoulder_rotation.T @ _orientation(p[3:])
        if side == "left":
            local = c.local_point(xyz)
            local[0] = self.mirror_x - local[0]
            xyz = c.shoulder_rotation @ local + c.shift * 1000
            R = MIRROR_X @ R @ MIRROR_X
        q = c._solve(xyz, WORLD @ R @ NEUTRAL)
        q = _nearest(q, c.d.ctrl[self.groups[side].arm.ctrl])
        c.guard.joints(q)
        return q

    def _axes(self, c):
        self.base = WORLD.T @ (c.offset - ORIGIN)
        self.pivot = WORLD.T @ (c.hip - ORIGIN)
        self.axis = WORLD.T @ c.chassis[:, 1]

    def _columns(self, p):
        J = np.zeros((6, 19))
        J[0, 0] = J[1, 1] = J[2, 3] = J[5, 2] = 1.0
        J[0, 2] = self.base[1] - p[1]
        J[1, 2] = p[0] - self.base[0]
        x, y, z = p - self.pivot
        sx, sy, _ = self.axis
        J[:3, 4] = sy * z, -sx * z, sx * y - sy * x
        J[3:, 4] = self.axis
        return J

    def jacobian(self, c, side):
        self._axes(c)
        return self._site_jac(c, side)

    def _site_jac(self, c, side):
        group = self.groups[side]
        J = self._columns(self.sites[side].xpos)
        mj.mj_jacSite(c.m, c.d, self.raw[:3], self.raw[3:], group.tcp_site)
        J[:, COLS[side]] = self.raw[:, group.arm.qvel]
        return J

    def _point(self, c, body, point):
        # Passive joints, world geometry and free bodies have no columns
        # in the 19 commanded DOFs. Their velocity enters the barrier RHS.
        if not self.on_robot[body]:
            return np.zeros((3, 19))
        J = self._columns(point)[:3]
        mj.mj_jac(c.m, c.d, self.raw[:3], None, point, body)
        J[:, 5:] = self.raw[:3, self.indices]
        return J

    def _task(self, c, side, target, base):
        site = self.sites[side]
        group = self.groups[side].arm
        J = self._site_jac(c, side)
        A = J[:, COLS[side]]
        xyz = target[:3] * 0.001
        angles = target[3:].tobytes()
        if side not in self.target_rotation or self.target_rotation[side][0] != angles:
            self.target_rotation[side] = angles, _orientation(target[3:]) @ HOME[side]
        R = self.target_rotation[side][1]
        ctrl = c.d.ctrl[group.ctrl]
        if side not in self.previous:
            self.rest[side] = ctrl.copy()
            last, old = xyz, R
        else:
            last, old = self.previous[side]
        self.previous[side] = xyz, R
        # Differences between successive reference rotations retain multi-turn paths.
        feed = self.feed
        feed[:3] = xyz - last
        feed[3:] = 0.0 if R is old else angular_error(R, old)
        if (
            feed[:3] @ feed[:3] > (self.dt * 1.1) ** 2
            or feed[3:] @ feed[3:] > (self.dt * self.vmax) ** 2
        ):
            # A new hold can start anywhere in the previous servo lag.
            # Use feedback alone for this sample, retaining joint continuity.
            feed.fill(0.0)
            last, old = xyz, R
        error = self.error
        error[:3] = last - site.xpos
        error[3:] = angular_error(old, site.xmat.reshape(3, 3))
        # Servo lag is already accounted for by the integrated position command.
        error -= A @ (ctrl - c.d.qpos[group.qpos])
        command = feed / self.dt - J[:, :5] @ base
        posture = 0.1 * np.clip(self.rest[side] - ctrl, -0.45, 0.45)
        # Position actuators apply kp*(reference-q) - kv*qdot. Lead the
        # feed-forward displacement by kv/kp while preserving feedback damping.
        rhs = self.rhs
        rhs[0] = command
        rhs[1] = 38 * error - A @ posture
        # The damped Gram matrix is SPD. Factor once for both RHS.
        factor = A @ A.T + self.reg
        mj.mju_cholFactor(factor, 0.0)
        mj.mju_cholSolve(self.solved[0], factor, rhs[0])
        mj.mju_cholSolve(self.solved[1], factor, rhs[1])
        rates = A.T @ self.solved.T
        return posture + rates[:, 0] * (1.0 + 38 * self.lag[side]) + rates[:, 1]

    def step(self, c, targets, previous_axes):
        for side in tuple(self.previous):
            if side not in targets:
                self.reset(side)
        if not targets:
            return
        self._axes(c)
        if self.fast:
            return self.fast.run(self, c, targets, previous_axes)
        dt = self.dt
        desired = self.desired
        desired.fill(0)
        desired[:5] = (c.body_axes[:5] - previous_axes[:5]) * AXIS_UNITS / dt
        enabled = self.enabled
        enabled.fill(False)
        for side, target in targets.items():
            desired[COLS[side]] = self._task(c, side, np.asarray(target), desired[:5])
            enabled[COLS[side]] = True

        ctrl = c.d.ctrl[self.motors]
        v = self.velocity[5:]
        a = self.acceleration[5:]
        lo = np.maximum(-self.vmax, (-self.max_q - ctrl) / dt)
        hi = np.minimum(self.vmax, (self.max_q - ctrl) / dt)
        lo = np.maximum(lo, v + dt * np.maximum(-self.amax, a - self.jmax * dt))
        hi = np.minimum(hi, v + dt * np.minimum(self.amax, a + self.jmax * dt))
        if np.any(lo > hi):
            raise ValueError("关节制动余量不足")
        # Limit acceleration in advance of the requested speed to avoid
        # overshooting when deceleration itself is jerk-limited.
        dv = np.clip(desired[5:], -self.vmax, self.vmax) - v
        step = np.sqrt(self.jmax * np.abs(dv)) * dt
        desired[5:] = np.clip(v + np.clip(dv, -step, step), lo, hi)
        rows = c.collision.barriers(c, lambda body, p: self._point(c, body, p))
        if rows:
            for _ in range(4):
                changed = False
                for row, limit in rows:
                    gap = limit - row @ desired
                    if gap <= 1e-8:
                        continue
                    free = enabled.copy()
                    free[5:] &= np.where(row[5:] > 0, desired[5:] < hi, desired[5:] > lo)
                    direction = row * free
                    # Prefer moving the free arm out of a shared obstruction.
                    # A hard collision still overrides the carry reference.
                    if c.held and len(targets) == 2:
                        direction[COLS[c.gripper.side]] *= 0.1
                    denom = row @ direction
                    if denom < 1e-12:
                        raise ValueError("碰撞制动余量不足")
                    desired += direction * (gap / denom)
                    np.clip(desired[5:], lo, hi, out=desired[5:])
                    changed = True
                if not changed:
                    break
            if any(row @ desired < limit - 1e-6 for row, limit in rows):
                raise ValueError("双臂碰撞约束不可行")
        self.acceleration[:] = (desired - self.velocity) / dt
        self.velocity[:] = desired
        c.d.ctrl[self.motors] = ctrl + desired[5:] * dt
