"""Complementary Wave grasp: upright donor, lateral lower-band receiver."""

import mujoco as mj
import numpy as np
from free_motion import _nearest
from g1 import WORLD, ry, rz
from sharpa_control import pinch
from whole_body_control import HOME, MIRROR_X


def receiver_pose(gap):
    q = pinch(gap)
    # Extend the index clear of the donor's wrap. Thumb and ring oppose
    # below the equator, remaining digits cup the lower rim.
    q[5:9] = np.radians([-10, 18, 2, 1])
    return q


class HandoffPlanner:
    def __init__(self, c, key, source, receiver):
        self.c = c
        self.source = source
        self.receiver = receiver
        self.sign = 1 if source == "right" else -1
        self.centre = np.array([c.wbc.mirror_x / 2, -5.0, 300.0])
        self.band = np.array([self.sign * 8.0, 0.0, -{"bottle": 24, "jar": 18, "cube": 13}[key]])
        self.approach = np.array([self.sign * 100.0, 0.0, -20.0])
        rot = ry(np.radians(100)) @ rz(-np.pi / 2)
        self.rotation = rot if receiver == "left" else MIRROR_X @ rot @ MIRROR_X
        self.key = key

    def pose(self, side):
        tcp = self.c.d.site(self.c.jmap.side(side).tcp_site)
        return tcp.xpos * 1000, tcp.xmat.reshape(3, 3) @ HOME[side].T

    def solve(self, side, point, R):
        c = self.c
        if side == "left":
            local = c.local_point(point)
            local[0] = c.wbc.mirror_x - local[0]
            point = c.shoulder_rotation @ local + c.shift * 1000
            R = MIRROR_X @ R @ MIRROR_X
        q = _nearest(
            c._solve(point, WORLD @ R @ HOME["right"]), c.d.ctrl[c.jmap.side(side).arm.ctrl]
        )
        c.guard.joints(q)
        return q

    def certify(self, side, q, hand):
        c = self.c
        guard = c.collision
        guard._pairs(c)
        d = guard.probe
        g = c.jmap.side(side)
        d.qpos[:] = c.d.qpos
        d.mocap_pos[:] = c.d.mocap_pos
        d.mocap_quat[:] = c.d.mocap_quat
        start = d.qpos[g.arm.qpos]
        fingers = d.qpos[g.hand.qpos]
        arc = abs(q - start).max()
        if hand is not None:
            arc = max(arc, abs(hand - fingers).max())
        n = max(2, int(np.ceil(arc / 0.04)))
        for i in range(n + 1):
            u = i / n
            d.qpos[g.arm.qpos] = start + u * (q - start)
            if hand is not None:
                d.qpos[g.hand.qpos] = fingers + u * (hand - fingers)
            mj.mj_kinematics(c.m, d)
            rot = d.xmat.reshape(-1, 3, 3)[c.m.geom_bodyid]
            d.geom_xpos[:] = d.xpos[c.m.geom_bodyid] + np.einsum("ijk,ik->ij", rot, c.m.geom_pos)
            d.geom_xmat[:] = (rot @ guard.orientation).reshape(-1, 9)
            guard.handoff_clearance(d, side, self.key)
