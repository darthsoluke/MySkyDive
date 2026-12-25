"""Matched shoulder frames, independent arm servos and kinematic chassis controls."""

import mujoco as mj
import numpy as np
from free_motion import _smooth
from g1 import LINKS, ORIGIN, WORLD, joint_angles, ry, rz
from plant import CLOSED, OPEN
from sharpa_control import WaveControl

BODY_AXES = ("x", "y", "yaw", "lift", "waist", "head_yaw", "head_pitch")


class BodyMotion(WaveControl):
    def reset_body(self):
        self.body_axes = np.array([0, 0, 0, 300, 0, 0, 22], float)
        roots = [self.m.body(name).id for name in ("mount", "aux_mount")]
        self._on_mount = np.isin(self.m.body_rootid[self.m.geom_bodyid], roots).astype(np.int8)
        self.mount()
        self.d.qpos[30:37] = joint_angles(np.array([-178, -34, 154]))
        self.d.qpos[37:39] = 0.014
        self.d.ctrl[9:18] = self.d.qpos[30:39]

    def body_state(self):
        return {
            "body": dict(zip(BODY_AXES, self.body_axes.round(2).tolist())),
            "left_joints_deg": np.degrees(self.d.qpos[30:37]).round(2).tolist(),
            "left_gap_mm": round(float(self.d.qpos[37:39].sum() * 1000), 1),
            "left_tcp_mm": (self.d.site("aux_tcp").xpos * 1000).round(1).tolist(),
        }

    def mount(self):
        x, y, yaw, lift, waist, _, _ = self.body_axes
        self.chassis = rz(np.radians(yaw))
        self.offset = WORLD @ np.array([x, y, 0]) * 0.001
        self.rise = np.array([0, 0, lift / 1000])
        self.torso = self.chassis @ ry(np.radians(waist))
        pivot = LINKS["body_link2"]
        self.hip = self.offset + self.chassis @ (pivot + self.rise)
        self.shoulder_rotation = WORLD.T @ self.torso @ WORLD
        self.shift = WORLD.T @ (self.hip + self.torso @ (ORIGIN - pivot - [0, 0, 0.3]) - ORIGIN)
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, self.shoulder_rotation.flatten())
        for name in ("mount", "aux_mount"):
            slot = self.m.body(name).mocapid[0]
            self.d.mocap_pos[slot] = self.shift
            self.d.mocap_quat[slot] = quat

    def local_point(self, p):
        return self.shoulder_rotation.T @ (np.asarray(p) - self.shift * 1000)

    def _moving_step(self, previous_shift, previous_rotation):
        """Supply the kinematic base twist missing from MuJoCo's joint velocities."""
        m, d = self.m, self.d
        mj.mj_step1(m, d)
        dt = m.opt.timestep
        rotation = self.shoulder_rotation @ previous_rotation.T
        quat = np.empty(4)
        twist = np.empty(6)
        mj.mju_mat2Quat(quat, rotation.ravel())
        mj.mju_quat2Vel(twist[3:], quat, dt)
        for c in d.contact:
            a, b = c.geom
            sign = self._on_mount[b] - self._on_mount[a]
            if sign == 0 or c.efc_address < 0:
                continue
            # Extrapolate the rigid-frame increment at this contact point. The
            # solver still determines slip, rolling and separation from friction.
            twist[:3] = (self.shift + rotation @ (c.pos - previous_shift) - c.pos) / dt
            local = sign * (twist.reshape(2, 3) @ c.frame.reshape(3, 3).T).ravel()[: c.dim]
            rows = slice(c.efc_address, c.efc_address + c.dim)
            d.efc_vel[rows] += local
            d.efc_aref[rows] -= d.efc_KBIP[rows, 1] * local
        mj.mj_step2(m, d)

    def brake(self):
        # Integrate a decaying velocity on the current segment. Never set qpos.
        db = self._delta_body.copy()
        dc = self._delta_ctrl.copy()
        dc[7:9] = dc[16:18] = 0
        ticks = 40
        if np.any(db):
            ticks = 120
            # Do not extrapolate beyond the current waypoint or torso stops.
            moving = abs(db) > 1e-9
            if moving.any():
                remaining = np.abs((self._body_goal - self.body_axes)[moving] / db[moving])
                ticks = min(ticks, max(1, int(2 * remaining.min())))
        for i in range(1, ticks + 1):
            gain = (1 - i / ticks) ** 2
            if np.any(db):
                self.body_axes = self.body_axes + db * gain
                self.mount()
            self.d.ctrl[:7] += dc[:7] * gain
            self.d.ctrl[9:16] += dc[9:16] * gain
            for hand in self.hands.values():
                if hand.manual:
                    first = self.m.actuator(hand.side + "_thumb_CMC_FE_ctrl").id
                    hand.ctrl[:] = np.clip(
                        hand.ctrl + dc[first : first + 22] * gain, hand.low, hand.high
                    )
            yield

    def body_action(self, step):
        self.releasing = False
        if step["op"] == "body":
            start = self.body_axes.copy()
            end = np.array(
                [start[i] if step.get(k) is None else step[k] for i, k in enumerate(BODY_AXES)]
            )
            # GenieSim G1_120s physical prismatic and revolute stops.
            end[3:] = np.clip(end[3:], [0, 0, -90, -20], [550, 90, 90, 60])
            self._body_goal = end
            t = step.get("duration") or max(
                0.25, max(abs(end - start) / [320, 320, 60, 160, 48, 90, 75])
            )
            for u in self._phases(t):
                self.body_axes = start + (end - start) * _smooth(u)
                self.mount()
                self.p = self.tcp
                self._vertical = False
                yield
            yield from self._wait(0.12)
            self.p = self.tcp
        else:
            joints = step["op"] == "joints"
            if not joints:
                self.hands["left"].independent(False)
            ctrl = self.d.ctrl[9:16] if joints else self.d.ctrl[16:18]
            start = ctrl.copy()
            if joints:
                end = np.radians(step["angles"])
            elif step["op"] == "grip":
                end = np.clip(step["gap"] * 0.0005, 0, 0.047)
            else:
                end = OPEN if step["op"] == "open" else CLOSED
            for u in self._phases(step.get("duration") or (0.7 if joints else 0.32)):
                ctrl[:] = start + (end - start) * _smooth(u)
                yield
            yield from self._wait(0.18)

    def robot_poses(self):
        poses = {
            key: (self.hip + self.torso @ (p - LINKS["body_link2"]), self.torso)
            for key, p in LINKS.items()
        }
        poses["base_link"] = (self.offset, self.chassis)
        poses["body_link1"] = (
            self.offset + self.chassis @ (LINKS["body_link1"] + self.rise),
            self.chassis,
        )
        neck = poses["head_link1"][0]
        yaw = self.torso @ rz(np.radians(self.body_axes[5]))
        poses["head_link1"] = (neck, yaw)
        poses["head_link2"] = (
            neck + yaw @ (LINKS["head_link2"] - LINKS["head_link1"]),
            yaw @ ry(np.radians(self.body_axes[6])),
        )
        # Wave palms and phalanges use their own measured transforms. The legacy
        # linkage slots are unused mesh indices, not joints of either Wave hand.
        for side, prefix in (("l", "aux_"), ("r", "")):
            for i in range(1, 8):
                body = self.d.body(f"{prefix}r{i}")
                name = f"link{i}" if i < 7 else "end_link"
                poses[f"arm_{side}_{name}"] = (
                    ORIGIN + WORLD @ body.xpos,
                    WORLD @ body.xmat.reshape(3, 3),
                )
        return poses
