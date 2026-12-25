"""A three-layer twist puzzle in a powered face-indexing cradle.

The indexer orients the entire assembly. A layer turns only through fingertip
traction measured against the exposed row, using the wrist encoder increment.
"""

from itertools import product
from math import atan2, cos, degrees, pi, sin
from random import SystemRandom

import numpy as np
from free_motion import NEUTRAL, _smooth
from g1 import ORIGIN, WORLD, rz

NORMALS = {
    "U": (0, 0, 1),
    "R": (1, 0, 0),
    "F": (0, -1, 0),
    "D": (0, 0, -1),
    "L": (-1, 0, 0),
    "B": (0, 1, 0),
}
COLORS = {"U": 0xF4F3E8, "R": 0xE53130, "F": 0x009C64, "D": 0xFFCB19, "L": 0xFF7418, "B": 0x1366CF}
PIECES = np.array([v for v in product((-1, 0, 1), repeat=3) if any(v)])
STICKERS = [
    (i, face, np.array(n))
    for i, p in enumerate(PIECES)
    for face, n in NORMALS.items()
    if p @ n == 1
]
MOUNT = np.array([0.0, -54.0, 0.0])
CENTER = MOUNT + [0, 0, 74]
GRIP_Z = CENTER[2] + 20
PITCH = 20.0
TOP = np.array([0, 0, 1])


def register_cube(scene, start_link):
    scene.tag("puzzle", "三阶魔方", "转位夹具展示目标面，灵巧手夹住外层后旋转腕部。")
    scene.objects["puzzle"]["role"] = "dex"
    core = scene.finish(0x141A23, 0.39, surface="polymer")
    steel = scene.finish(0x9BA9B2, 0.28, 0.83, surface="brushed")
    mint = scene.finish(0x35CEBC, 0.27, 0, 1.1)
    paint = {k: scene.finish(c, 0.25, 0.05, surface="enamel") for k, c in COLORS.items()}
    for i in range(len(PIECES)):
        scene.box((0, 0, 0), (1.956,) * 3, core, soft=True, link=start_link + i)
    for i, face, n in STICKERS:
        scene.box(
            n * [0.984, -0.984, 0.984],
            np.where(n, 0.03, 1.745),
            paint[face],
            soft=True,
            link=start_link + i,
        )
    base = start_link + len(PIECES)
    for z, r, h, mat in (
        (0.28, 4.9, 0.56, core),
        (0.63, 4.55, 0.16, steel),
        (0.85, 4.08, 0.29, core),
        (1.025, 3.92, 0.08, mint),
        (1.24, 3.92, 0.35, core),
        (2.29, 1.32, 1.78, steel),
        (3.41, 1.95, 0.49, core),
        (3.82, 2.62, 0.34, steel),
        (4.18, 2.98, 0.4, core),
    ):
        scene.cylinder((0, 0, z), r, h, mat, link=base)
    for k in range(4):
        scene.cylinder(
            (4.33 * cos(k * pi / 2), 4.33 * sin(k * pi / 2), 0.73), 0.14, 0.06, core, link=base
        )
    scene.tag()
    return base + 1


def _rotation(axis, theta):
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + sin(theta) * skew + (1 - cos(theta)) * (skew @ skew)


class Cube:
    def __init__(self):
        self.active = False
        self.scramble(0)

    def scramble(self, count):
        if not 0 <= count <= 1000:
            raise ValueError("打乱次数需在 0 到 1000 之间")
        self.coords = PIECES.copy()
        self.rot = np.tile(np.eye(3, dtype=int), (len(PIECES), 1, 1))
        self.mount = np.eye(3)
        self.lift = 0.0
        self.angle = 0.0
        self.layer = np.zeros(len(PIECES), bool)
        self.history = []
        self.events = []
        self.contacts = 0
        self.torque = 0.0
        self.force_n = {}
        rng = SystemRandom()
        last = None
        for _ in range(count):
            last = rng.choice([f for f in NORMALS if f != last])
            self._commit(last, rng.choice((-1, 1, 2)))
        self.events.append({"op": "scramble", "count": count})

    def _commit(self, face, turns):
        axis = NORMALS[face]
        sel = self.coords @ axis == 1
        r = np.rint(_rotation(axis, -turns * pi / 2)).astype(int)
        self.coords[sel] = self.coords[sel] @ r.T
        self.rot[sel] = r @ self.rot[sel]
        self.history.append(face + {1: "", 2: "2", 3: "'"}[turns % 4])

    def state(self):
        # Standard face layout viewed from outside, U above each side face.
        out = {f: [""] * 9 for f in NORMALS}
        faces = {n: f for f, n in NORMALS.items()}
        for i, color, normal in STICKERS:
            n = self.rot[i] @ normal
            f = faces[tuple(n)]
            up = np.array([0, n[2], 0]) if n[2] else TOP
            right = np.cross(up, n)
            p = self.coords[i]
            out[f][3 * (1 - p @ up) + 1 + p @ right] = color
        facelets = {key: "".join(s) for key, s in out.items()}
        return {
            "facelets": facelets,
            "is_solved": not self.angle and all(s == f * 9 for f, s in facelets.items()),
            "history": self.history.copy(),
            "events": self.events.copy(),
            "contacts": self.contacts,
            "fingertip_force_n": self.force_n.copy(),
            "torque_nm": round(float(self.torque), 5),
            "layer_angle_deg": round(degrees(self.angle), 2),
        }

    def poses(self):
        mount = np.tile(self.mount, (len(PIECES), 1, 1))
        mount[self.layer] = rz(self.angle) @ self.mount
        center = CENTER + TOP * self.lift
        hidden = 0 if self.active else -3000
        positions = center + PITCH * np.einsum("ijk,ik->ij", mount, self.coords)
        rotations = WORLD @ mount @ self.rot
        poses = {
            f"cubie_{i}": (ORIGIN + WORLD @ (p + TOP * hidden) * 0.001, r)
            for i, (p, r) in enumerate(zip(positions, rotations))
        }
        poses["puzzle_mount"] = (ORIGIN + WORLD @ (MOUNT + TOP * hidden) * 0.001, WORLD)
        return poses

    def _index(self, cell, face):
        cell.status = f"夹具转位 · {face} 面朝上"
        n = NORMALS[face]
        self.layer = self.coords @ n == 1
        start = self.mount.copy()
        axis = np.cross(start @ n, TOP)
        if np.linalg.norm(axis) < 0.5:
            if (start @ n)[2] > 0.5:
                return
            axis = np.array([1, 0, 0])
            theta = pi
        else:
            theta = pi / 2
        for u in cell._phases(0.36 * theta / (pi / 2)):
            a = theta * _smooth(u)
            self.mount = _rotation(axis, a) @ start
            self.lift = 30 * (abs(cos(a)) + abs(sin(a)) - 1)
            yield None
        self.mount = np.rint(self.mount)
        self.lift = 0.0

    def _forces(self, cell):
        """Estimate normal load in N using a 950 N/m compliant contact envelope."""
        hand = cell.hands["right"]
        m, d = cell.m, cell.d
        inv = rz(self.angle)
        center = (CENTER + [0, 0, PITCH]) * 0.001
        forces = []
        for g in hand.sensors:
            k = m.geom_dataid[g]
            begin = m.mesh_vertadr[k]
            local = m.mesh_vert[begin : begin + m.mesh_vertnum[k]]
            # Project each measured pad surface into the current layer frame.
            p = local @ (d.geom_xmat[g].reshape(3, 3).T @ inv) + (d.geom_xpos[g] - center) @ inv
            depth = -np.min(np.max(np.abs(p) - [0.0299, 0.0299, 0.0099], axis=1))
            forces.append(np.clip(950 * depth, 0.0, 6.0))
        self.force_n = dict(
            zip(("thumb", "index", "middle", "ring", "pinky"), (round(float(f), 3) for f in forces))
        )
        self.contacts = sum(float(x) > 0.08 for x in forces)
        return min(forces[0], sum(forces[1:])) if self.contacts >= 3 and forces[0] > 0.08 else 0.0

    @staticmethod
    def _yaw(cell):
        rotation = cell.d.site("tcp").xmat.reshape(3, 3) @ NEUTRAL.T
        return atan2(rotation[1, 0], rotation[0, 0])

    def _twist(self, cell, target, offset):
        start = self.angle
        previous = self._yaw(cell)
        peak = 0.0
        servo_peak = 0.0
        slip = 0
        count = 0
        dt = cell.m.opt.timestep
        arm = cell.jmap.side("right").arm
        wrist = arm.names.index("q7")
        dof, motor = arm.qvel[wrist], arm.ctrl[wrist]
        bias = cell.d.qfrc_applied[dof]
        cell._vertical = False
        try:
            for u in cell._phases(0.65 * abs(target - start) / (pi / 2) + 0.18):
                demand = start + (target - start) * _smooth(min(1, u * 1.25))
                yaw = rz(demand)
                cell.p = CENTER + TOP * PITCH + yaw @ offset
                cell.d.ctrl[arm.ctrl] = cell._solve(
                    cell.p, WORLD @ cell.shoulder_rotation.T @ yaw @ NEUTRAL
                )
                yield None
                measured = self._yaw(cell)
                step = measured - previous
                previous = measured
                # Quasi-static clutch. A 30 mm moment arm on opposite sides
                # limits the torque available to overcome the loaded rotor.
                normal = self._forces(cell)
                servo = abs(cell.d.actuator_force[motor])
                servo_peak = max(servo_peak, servo)
                capacity = min(0.8 * 0.060 * normal, servo)
                load = 0.006 + 0.002 * abs(step) / dt
                self.torque = np.sign(step) * min(capacity, load)
                # The seventh joint is positive about the downward axis.
                cell.d.qfrc_applied[dof] = bias + self.torque
                self.angle += step * min(1.0, capacity / load)
                peak = max(peak, abs(self.torque))
                count = max(count, self.contacts)
                slip = slip + 1 if normal < 0.08 else 0
                if slip * dt > 0.045:
                    break
        finally:
            cell.d.qfrc_applied[dof] = bias
            self.torque = 0.0
        return count, peak, servo_peak

    def turn(self, cell, face, turns=1):
        face = face.upper()
        if face not in NORMALS or turns not in (-2, -1, 1, 2):
            raise ValueError("魔方转动需指定 U、R、F、D、L、B 和正反一或两次转动")
        if not self.active or cell.held or cell.world.carried or cell.shirt.attached:
            raise ValueError("请先放下物品并切到魔方工作台")
        if self.angle or self.lift:
            raise ValueError("上一次旋转中断，请重置魔方")
        direction = 1 if turns > 0 else -1
        for _ in range(abs(turns)):
            yield {"op": "open"}
            yield {"op": "move", "x": 0, "y": -54, "z": 170}
            yield from self._index(cell, face)
            target = -direction * pi / 2
            for attempt, gap in enumerate((56, 54, 52)):
                cell.status = f"{'重新' if attempt else ''}对准 {face} 面 · 指尖夹持"
                offset = np.array([-2.5, 0.0, 0.0])
                x, y, _ = CENTER + rz(self.angle) @ offset
                yield {"op": "move", "x": x, "y": y, "z": GRIP_Z, "yaw": degrees(self.angle)}
                yield {"op": "grip", "gap": gap}
                if self._forces(cell) > 0.08:
                    cell.status = f"转动 {face} 面 · 指尖接触 {self.contacts} 处"
                    count, torque, servo_peak = yield from self._twist(cell, target, offset)
                    if abs(self.angle - target) < np.radians(1.8):
                        self._commit(face, direction)
                        self.events.append(
                            {
                                "op": "turn",
                                "move": self.history[-1],
                                "contacts": count,
                                "peak_torque_nm": round(float(torque), 5),
                                "wrist_peak_nm": round(float(servo_peak), 5),
                                "retry": attempt,
                                "measured_deg": round(float(degrees(self.angle)), 2),
                            }
                        )
                        self.angle = 0.0
                        break
                self.events.append(
                    {
                        "op": "regrasp",
                        "face": face,
                        "contacts": self.contacts,
                        "measured_deg": round(degrees(self.angle), 2),
                    }
                )
                yield {"op": "open"}
                self.force_n = {}
                self.contacts = 0
                yield {"op": "move", "x": x, "y": y, "z": 150, "yaw": degrees(self.angle)}
            else:
                self.contacts = 0
                raise ValueError("指尖未能稳定夹住魔方外层，请检查姿态后重试")
            yield {"op": "open"}
            self.force_n = {}
            self.contacts = 0
            yield {"op": "move", "x": cell.p[0], "y": cell.p[1], "z": 165, "yaw": degrees(target)}
            yield {"op": "move", "x": 0, "y": -54, "z": 170, "yaw": 0}
            if cell.pending_halt:
                return
