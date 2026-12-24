"""Genie G1_120s: seven physical right-arm axes, fixed lift and parked left arm."""

import json
from math import acos, atan2, cos, sin, sqrt
from pathlib import Path

import mujoco as mj
import numpy as np
from plant import Cell

LINKS = {
    key: np.array(p)
    for key, p in json.loads(Path(__file__).with_name("g1_links.json").read_text()).items()
}
WORLD = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
ORIGIN = np.array([0.365, -0.195, 0.79])
MIRROR = np.diag([1.0, -1, 1])
LIFT = np.array([0, 0, 0.3])
DOWN = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]])


def ry(q):
    c, s = cos(q), sin(q)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(q):
    c, s = cos(q), sin(q)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def joint_angles(p):
    # Construct elbow on the swivel circle, then resolve shoulder, elbow and wrist rolls.
    wrist = ORIGIN + WORLD @ p * 0.001 + [0, 0, 0.3895]
    delta = wrist - LINKS["arm_r_link1"] - LIFT
    d = np.linalg.norm(delta)
    u = delta / d
    side = np.array([0, -1.0, -0.45])
    side -= u * (side @ u)
    h = (0.305**2 - 0.1975**2 + d * d) / (2 * d)
    elbow = h * u + sqrt(0.305**2 - h * h) * side / np.linalg.norm(side)
    a = atan2(elbow[0], -elbow[2])
    b = -acos(-elbow[1] / 0.305)
    c, s = cos(b), sin(b)
    upper = ry(-a) @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    v = upper.T @ (delta - elbow) / 0.1975
    roll = atan2(v[2], v[0])
    flex = acos(-v[1])
    lower = upper @ ry(-roll) @ rz(flex)
    k = -lower[2]
    turn = atan2(k[2], k[0])
    bend = -acos(-k[1])
    last = (lower @ ry(-turn) @ rz(-bend)).T @ DOWN
    return np.array([a, b, roll, flex, turn, bend, atan2(last[2, 0], last[0, 0])])


def gripper(pos, rot, gaps):
    # Solve the two four-bars from the measured contact gaps. Keep pad centres
    # coincident with the slide bodies used by the contact solver.
    yield "base_link", pos, rot
    for tag, sign, gap in zip(("inner", "outer"), (1, -1), gaps):
        dx = gap - 0.0012
        dy = 0.05635 - sqrt(0.05635**2 + 0.009327**2 - (dx - 0.009327) ** 2)
        j1 = np.array([0.032553, -0.10644])
        j4 = np.array([0.023133 + dx, -0.16275 + dy])
        vec = j4 - j1
        dist = np.linalg.norm(vec)
        v = vec / dist
        a2 = 0.01946**2 + 0.0129**2
        h = (dist**2 + a2 - 0.02888**2 - 0.04341**2) / (2 * dist)
        j3 = j1 + h * v + sqrt(a2 - h * h) * np.array([-v[1], v[0]])

        def angle(t, ref, sign=sign):
            return sign * (atan2(t[1], t[0]) - atan2(ref[1], ref[0]))

        for i, xy, q in [
            (1, j1, angle(j3 - j1, (0.01946, -0.0129))),
            (2, (0.017, -0.122), angle((dx - 0.009327, dy - 0.05635), (-0.009327, -0.05635))),
            (3, j3, angle(j4 - j3, (-0.02888, -0.04341))),
            (4, j4, 0),
            (5, (0.002 + dx, -0.207056 + dy), 0),
        ]:
            yield (
                f"{tag}_link{i}",
                pos + rot @ [sign * xy[0], xy[1] - dy - 0.001944, 0],
                rot @ rz(q),
            )


def arm_pose(data, left):
    poses = {}
    arm, hand = ("arm_l_", "gripper_l_") if left else ("arm_r_", "gripper_r_")

    def put(key, p, r):
        if left:
            p, r = MIRROR @ p + [0, -0.0021, 0], MIRROR @ r @ MIRROR
        poses[key] = (p, r)

    for i in range(1, 8):
        b = data.body(f"r{i}")
        p = ORIGIN + WORLD @ b.xpos
        r = WORLD @ b.xmat.reshape(3, 3)
        put(arm + (f"link{i}" if i < 7 else "end_link"), p, r)
    for name, pt, rotation in gripper(p, r, data.qpos[7:9][::-1]):
        put(hand + name, pt, rotation)
    return poses


class G1(Cell):
    model = "g1.xml"
    axes = 7

    def inverse(self, p):
        angles = joint_angles(p)
        return angles + 2 * np.pi * np.rint((self.d.qpos[:7] - angles) / (2 * np.pi))

    def __init__(self):
        super().__init__()
        rest = mj.MjData(self.m)
        rest.qpos[:7] = joint_angles(np.array([-178, -34, 154]))
        rest.qpos[7:9] = 0.014
        mj.mj_forward(self.m, rest)
        self.fixed = {k: (p + LIFT, np.eye(3)) for k, p in LINKS.items()}
        self.fixed["base_link"] = (np.zeros(3), np.eye(3))
        self.fixed.update(arm_pose(rest, True))

    def robot_poses(self):
        poses = self.fixed | arm_pose(self.d, False)
        yaw = rz(atan2(self.tcp[0] * 0.001 - 0.195, 0.68))
        neck = LINKS["head_link1"]
        poses["head_link1"] = (neck + LIFT, yaw)
        poses["head_link2"] = (neck + LIFT + yaw @ (LINKS["head_link2"] - neck), yaw @ ry(0.38))
        return poses

    @staticmethod
    def pack_poses(poses):
        pos, rot = map(np.array, zip(*poses.values()))
        return np.column_stack(
            (pos * [100, -100, 100], (MIRROR @ rot.transpose(0, 2, 1) @ MIRROR).reshape(-1, 9))
        ).astype("<f4")

    def transforms(self):
        poses = self.robot_poses()
        poses["block"] = (
            ORIGIN + WORLD @ self.d.qpos[-7:-4],
            WORLD @ self.d.geom("cube").xmat.reshape(3, 3),
        )
        poses["goal"] = (ORIGIN + WORLD @ self.d.mocap_pos[0], WORLD)
        return self.pack_poses(poses)
