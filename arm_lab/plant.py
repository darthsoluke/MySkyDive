"""Five rotary axes, two driven jaws and a free rigid body. Distances in mm."""

import base64
from io import BytesIO
from math import acos, atan2, cos, hypot, pi, sin, sqrt
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

HOME = (0, -45, 162)
DEFAULT = ((-164, -94), (168, -108))
DT = 0.002
OPEN, CLOSED = 0.044, 0.018


def ik(p):
    x, y, z = (float(t) / 1000 for t in p)
    y -= 0.31
    h = z + 0.125 - 0.14
    r = hypot(x, y)
    a, b = 0.31, 0.29
    elbow = -acos((r * r + h * h - a * a - b * b) / (2 * a * b))
    shoulder = atan2(h, r) - atan2(b * sin(elbow), a + b * cos(elbow))
    yaw = atan2(y, x)
    return yaw, shoulder, elbow, -shoulder - elbow, -pi / 2 - yaw


class Cell:
    model = "workcell.xml"
    axes = 5
    inverse = staticmethod(ik)

    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(Path(__file__).with_name(self.model)))
        self.d = mj.MjData(self.m)
        self.pads = {self.m.geom(k).id for k in ("left_pad", "right_pad")}
        self.cube = self.m.geom("cube").id
        self.reset()

    def reset(self, layout=DEFAULT):
        start, self.goal = layout
        mj.mj_resetData(self.m, self.d)
        self.d.mocap_pos[0, :2] = np.array(self.goal) / 1000
        self.d.qpos[-7:-5] = np.array(start) / 1000
        self.d.qpos[: self.axes] = self.inverse(HOME)
        self.d.qpos[self.axes : self.axes + 2] = OPEN
        self.d.ctrl[:] = self.d.qpos[:-7]
        self.p = np.array(HOME, dtype=float)
        self.jaw = OPEN
        self.active = None
        self.ever_lifted = self.success = False
        self.stable = self.peak = 0.0
        self.gripped = False
        self.contact_count = 0
        mj.mj_forward(self.m, self.d)
        self.advance(125)

    @property
    def tcp(self):
        return self.d.site("tcp").xpos * 1000

    @property
    def block(self):
        return self.d.qpos[-7:-4] * 1000

    @property
    def gap(self):
        return self.d.qpos[self.axes : self.axes + 2].sum() * 1000

    def state(self):
        return {
            "tcp_mm": self.tcp.round(1).tolist(),
            "block_mm": self.block.round(1).tolist(),
            "target_xy_mm": list(self.goal),
            "jaw_open": self.jaw == OPEN,
            "gap_mm": round(float(self.gap), 1),
            "both_pads": self.gripped,
            "lifted": self.ever_lifted,
            "stable_ms": round(self.stable * 1000),
            "success": self.success,
        }

    def command(self, action):
        if self.active or self.success:
            raise ValueError("等待上个动作完成或重置")
        dest = self.p.copy()
        jaw = self.jaw
        op = action["op"]
        if op == "move":
            dest = np.array([action[k] for k in "xyz"], dtype=float)
            x, y, z = dest
            if not (-230 <= x <= 230 and -168 <= y <= 48 and 22 <= z <= 190):
                raise ValueError("目标超出工作区")
            if min(z, self.p[2]) < 95 and np.linalg.norm(dest[:2] - self.p[:2]) > 4:
                raise ValueError("先垂直升至 95 mm 以上再横移")
            length = np.linalg.norm(dest - self.p)
            duration = max(0.25, 1.875 * length / 465, sqrt(5.78 * length / 1550))
        elif op in ("open", "close"):
            jaw = OPEN if op == "open" else CLOSED
            duration = 0.32
        else:
            raise ValueError("未知动作")
        self.active = (self.d.time, self.p.copy(), dest, self.jaw, jaw, duration)

    def drive(self):
        if self.active:
            start, source, dest, before, after, duration = self.active
            t = self.d.time - start
            u = min(t / duration, 1.0)
            s = u**3 * (10 - 15 * u + 6 * u * u)
            self.p = source + (dest - source) * s
            self.jaw = before + (after - before) * s
            self.d.ctrl[: self.axes] = self.inverse(self.p)
            self.d.ctrl[self.axes :] = self.jaw
            if t >= duration + 0.18:
                self.p = dest
                self.jaw = after
                self.active = None
        mj.mj_step(self.m, self.d)

    def advance(self, ticks):
        for _ in range(ticks):
            self.drive()
            seen = set()
            for c in self.d.contact:
                if c.geom1 == self.cube:
                    seen.add(c.geom2)
                elif c.geom2 == self.cube:
                    seen.add(c.geom1)
            self.contact_count = len(seen & self.pads)
            self.gripped = self.contact_count == 2 and self.jaw < 0.023
            if self.gripped:
                self.peak = max(self.peak, float(self.block[2] - 23))
                if self.peak >= 70:
                    self.ever_lifted = True
            if self.ever_lifted and self.jaw == OPEN and self.contact_count == 0:
                x, y, z = self.block
                # Project all eight corners to require the whole box inside the square.
                extent = 23 * np.abs(self.d.geom("cube").xmat.reshape(3, 3)[:2]).sum(axis=1)
                inside = (np.abs([x - self.goal[0], y - self.goal[1]]) + extent <= 66).all()
                quiet = (
                    np.linalg.norm(self.d.qvel[-6:-3]) < 0.006
                    and np.linalg.norm(self.d.qvel[-3:]) < 0.08
                )
                self.stable = self.stable + DT if inside and abs(z - 23) < 1 and quiet else 0.0
                if self.stable >= 0.5:
                    self.success = bool(self.tcp[2] >= 95 and not self.active)
                    self.stable = 0.5
            else:
                self.stable = 0.0

    def observation(self, image, history):
        buf = BytesIO()
        Image.fromarray(image).save(buf, format="JPEG", quality=82)
        return {
            "id": len(history) + 1,
            "width": image.shape[1],
            "height": image.shape[0],
            "jpeg": base64.b64encode(buf.getvalue()).decode("ascii"),
            "state": self.state(),
            "previous": history,
        }
