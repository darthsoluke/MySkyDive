"""Precision skills: articulated fingertips, a free pen and a mounted twist puzzle."""

import numpy as np
from g1 import ORIGIN, WORLD
from inhand import FINGERS, Pen
from sharpa_control import wrist_frame
from twist_cube import Cube, register_cube


def register_props(scene, first_link):
    scene.tag("pen", "滚转笔", "带有刻度与偏心色标的自由笔杆，五指交替接力滚转。")
    scene.objects["pen"]["role"] = "dex"
    ink = scene.finish(0x222C36, 0.23, 0.42)
    foil = scene.finish(0xD1DFEB, 0.18, 0.8, surface="brushed")
    amber = scene.finish(0xFF751E, 0.24, 0.06, surface="enamel")
    mint = scene.finish(0x12D5C6, 0.24, 0.12, 0.6)

    def band(z, r, h, material):
        scene.cylinder((0, 0, z), r, h, material, link=first_link)

    band(0, 1.02, 14.8, ink)
    for side in [-1, 1]:
        for z in [4.8, 5.05, 5.3, 7.28]:
            band(z * side, 1.04, 0.11, foil)
        band(6.32 * side, 1.035, 1.64, amber if side > 0 else mint)
        band(7.42 * side, 0.97, 0.1, foil)
        scene.box((0, 0.47, 7.49 * side), (0.26, 0.92, 0.04), ink, link=first_link)
    scene.box((1.018, 0, 0), (0.033, 0.22, 14.63), mint, link=first_link)
    scene.box((-1.018, 0, 0), (0.033, 0.22, 14.63), amber, link=first_link)
    register_cube(scene, first_link + 1)


class Dexterity:
    def __init__(self):
        self.cube = Cube()
        self.pen = None
        self.mode = None

    def prepare(self, kind, seed=None, pen=None):
        if self.mode == kind:
            return
        self.mode = kind
        self.pen = (pen or Pen(seed)) if kind == "pen" else None
        self.cube.active = kind == "puzzle"

    def poses(self, cell):
        hand = cell.hand_poses()
        barrel = (np.array([0.0, 0.0, -3.0]), np.eye(3))
        if self.pen:
            origin, rotation = wrist_frame(cell.d, "right")
            d = self.pen.d
            for name, i in self.pen.hand_bodies.items():
                hand[name] = (
                    ORIGIN + WORLD @ (origin + rotation @ d.xpos[i]),
                    WORLD @ rotation @ d.xmat[i].reshape(3, 3),
                )
            p = d.body("pen")
            # Cylinder is modelled along the palm Y axis. Scale its displayed
            # width with the actual radius sampled for this run.
            r = self.pen.radius / 10.2
            local = np.array([[r, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -r, 0.0]])
            barrel = (
                ORIGIN + WORLD @ (origin + rotation @ p.xpos),
                WORLD @ rotation @ p.xmat.reshape(3, 3) @ local,
            )
        return hand | {"pen": barrel} | self.cube.poses()

    def telemetry(self, cell):
        hands = cell.hand_state()["hands"]
        state = {"mode": self.mode}
        if self.pen:
            state.update(self.pen.state())
            p, r = wrist_frame(cell.d, "right")
            tip_positions = self.pen.d.geom_xpos[self.pen.ids] @ r.T + p
            hands["right"] = {
                "mode": "rolling",
                "angles_deg": np.degrees(self.pen.d.qpos[self.pen.fingers.qpos]).round(2).tolist(),
                "force_n": self.pen.contact(),
                "tips_mm": dict(zip(FINGERS, (tip_positions * 1000).round(1).tolist())),
            }
        elif self.cube.active:
            state.update(self.cube.state())
            hands["right"]["force_n"] = self.cube.force_n
        return {"dex": state, "hands": hands}

    def act(self, cell, step):
        op = step["op"]
        mode = "pen" if op == "spin" else "puzzle"
        if cell.held or cell.world.carried or cell.shirt.attached:
            raise ValueError("请先放下手中的物体再进入灵巧操作台")
        if self.mode != mode:
            yield from cell.park()
            yield {"op": "open"}
            cell.status = "移动到操作台"
            yield {"op": "move", "x": 0, "y": -45, "z": 162}
            pen = (yield from cell.solve_motion(Pen)) if mode == "pen" else None
            cell.precision(mode, pen=pen)
        if op == "scramble":
            self.cube.scramble(step.get("count") or 3)
            cell.status = "随机打乱魔方"
            yield {"op": "wait", "seconds": 0.3}
        elif op == "twist":
            yield from self.cube.turn(cell, step["face"], step["turns"])
        else:
            if cell.worker:
                cell.worker.invalidate()
            for _ in self.pen.roll(step["degrees"], cell.worker):
                cell.status = f"五指滚转  {np.degrees(self.pen.angle):+.0f}° / {np.degrees(self.pen.target):+.0f}°"
                yield None
