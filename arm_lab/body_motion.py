"""Matched shoulder frames, independent arm servos and kinematic chassis controls."""

import mujoco as mj
import numpy as np
from free_motion import _smooth
from g1 import LINKS, ORIGIN, WORLD, joint_angles, ry, rz
from plant import CLOSED, OPEN
from sharpa_control import WaveControl

LINK_OFFSETS = np.array(list(LINKS.values())) - LINKS["body_link2"]
BODY_AXES = ("x", "y", "yaw", "lift", "waist", "head_yaw", "head_pitch")


class BodyMotion(WaveControl):
    def reset_body(self):
        self.body_axes = np.array([0, 0, 0, 300, 0, 0, 22], float)
        roots = [self.m.body(name).id for name in ("mount", "aux_mount")]
        self._on_mount = np.isin(self.m.body_rootid[self.m.geom_bodyid], roots).astype(np.int8)
        self._mount_angles = None
        self._contact_offsets = np.arange(6)
        self._local_twist = np.empty((32, 6))
        self._twist = np.empty(6)
        self._dq = np.empty(4)
        from control_fast import MotionBias

        self._bias = MotionBias(self) if self.fast else None
        self._link_names = tuple(
            f"arm_{side}_" + (f"link{i}" if i < 7 else "end_link")
            for side in ("l", "r")
            for i in range(1, 8)
        )
        self._arm_links = np.array(
            [self.m.body(f"{prefix}r{i}").id for prefix in ("aux_", "") for i in range(1, 8)]
        )
        self.mount()
        arm = self.jmap.side("left").arm
        self.d.qpos[arm.qpos] = self.d.ctrl[arm.ctrl] = joint_angles(np.array([-178, -34, 154]))

    def body_state(self):
        return {
            "body": dict(zip(BODY_AXES, self.body_axes.round(2).tolist())),
            "left_joints_deg": np.degrees(self.d.qpos[self.jmap.side("left").arm.qpos])
            .round(2)
            .tolist(),
            "left_gap_mm": round(float(self.hands["left"].gap_mm), 1),
            "left_tcp_mm": (self.d.site("aux_tcp").xpos * 1000).round(1).tolist(),
        }

    def mount(self):
        x, y, yaw, lift, waist, _, _ = self.body_axes
        angles = (yaw, lift, waist)
        if self._mount_angles != angles:
            self.chassis = rz(np.radians(yaw))
            self.rise = np.array([0, 0, lift / 1000])
            self.torso = self.chassis @ ry(np.radians(waist))
            pivot = LINKS["body_link2"]
            self._hip_offset = self.chassis @ (pivot + self.rise)
            self._pivot_shift = self.torso @ (ORIGIN - pivot - [0, 0, 0.3])
            self.shoulder_rotation = WORLD.T @ self.torso @ WORLD
            self._mount_quat = np.empty(4)
            mj.mju_mat2Quat(self._mount_quat, self.shoulder_rotation.ravel())
            self._mount_angles = angles
        self.offset = WORLD @ np.array([x, y, 0]) * 0.001
        self.hip = self.offset + self._hip_offset
        self.shift = WORLD.T @ (self.hip + self._pivot_shift - ORIGIN)
        for name in ("mount", "aux_mount"):
            slot = self.jmap.mocap(name)
            self.d.mocap_pos[slot] = self.shift
            self.d.mocap_quat[slot] = self._mount_quat

    def local_point(self, p):
        return self.shoulder_rotation.T @ (np.asarray(p) - self.shift * 1000)

    def _moving_step(self, previous_shift, previous_rotation):
        """Supply the kinematic base twist missing from MuJoCo's joint velocities."""
        m, d = self.m, self.d
        mj.mj_step1(m, d)
        dt = m.opt.timestep
        translating = bool(self.skills.channels) and previous_rotation is self.shoulder_rotation
        twist = self._twist
        if translating:
            twist[:3] = (self.shift - previous_shift) / dt
            twist[3:] = 0.0
        else:
            rotation = self.shoulder_rotation @ previous_rotation.T
            mj.mju_mat2Quat(self._dq, rotation.ravel())
            mj.mju_quat2Vel(twist[3:], self._dq, dt)
        if self._bias:
            self._bias.apply(self, previous_shift, None if translating else rotation)
            mj.mj_step2(m, d)
            return
        if self.skills.channels:
            # Batch the contact Jacobian bias for a moving base. One constraint
            # row per axis for the elliptic cone, including torsional contacts.
            contacts = d.contact
            on = self._on_mount[contacts.geom]
            signs = on[:, 1] - on[:, 0]
            ix = np.flatnonzero((signs != 0) & (contacts.efc_address >= 0))
            if ix.size:
                frames = contacts.frame[ix].reshape(-1, 3, 3)
                if ix.size > len(self._local_twist):
                    self._local_twist = np.empty((2 * ix.size, 6))
                local = self._local_twist[: ix.size]
                if translating:
                    local[:, :3] = frames @ twist[:3]
                    local[:, 3:] = 0
                else:
                    p = contacts.pos[ix]
                    velocity = (self.shift + (p - previous_shift) @ rotation.T - p) / dt
                    local[:, :3] = np.einsum("ijk,ik->ij", frames, velocity)
                    local[:, 3:] = frames @ twist[3:]
                local *= signs[ix, None]
                offsets = self._contact_offsets
                mask = offsets < contacts.dim[ix, None]
                rows = (contacts.efc_address[ix, None] + offsets)[mask]
                bias = local[mask]
                d.efc_vel[rows] += bias
                d.efc_aref[rows] -= d.efc_KBIP[rows, 1] * bias
            mj.mj_step2(m, d)
            return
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
            for side, hand in self.hands.items():
                groups = self.jmap.side(side)
                arm = groups.arm.ctrl
                self.d.ctrl[arm] += dc[arm] * gain
                if hand.manual and not self.touch[side].opposed:
                    hand.ctrl = np.clip(
                        hand.ctrl + dc[groups.hand.ctrl] * gain, hand.low, hand.high
                    )
            yield

    def body_action(self, step):
        self.releasing = False
        if step["op"] == "body":
            from skill_runtime import DriveSkill

            yield from self.skills.segment(DriveSkill(self, step))
            self.p = self.tcp
        else:
            if step["op"] != "joints":
                self.hands["left"].independent(False)
                if step["op"] == "grip":
                    gap = np.clip(step["gap"] * 0.0005, 0, 0.047)
                else:
                    gap = OPEN if step["op"] == "open" else CLOSED
                yield from self.gripper.aperture("left", gap, step.get("duration") or 0.32)
                return
            ctrl = self.jmap.side("left").arm.ctrl
            start = self.d.ctrl[ctrl]
            end = np.radians(step["angles"])
            duration = self.guard.joint_duration(start, end, step.get("duration"), 0.7)
            for u in self._phases(duration):
                self.d.ctrl[ctrl] = start + (end - start) * _smooth(u)
                yield
            yield from self._wait(0.18)

    def robot_poses(self):
        positions = LINK_OFFSETS @ self.torso.T + self.hip
        poses = {key: (pos, self.torso) for key, pos in zip(LINKS, positions)}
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
        pos = ORIGIN + self.d.xpos[self._arm_links] @ WORLD.T
        rot = WORLD @ self.d.xmat[self._arm_links].reshape(-1, 3, 3)
        poses.update(zip(self._link_names, zip(pos, rot)))
        return poses
