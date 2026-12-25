"""Contact-driven axial pen rolling with the right Wave hand in palm coordinates."""

import xml.etree.ElementTree as ET
from copy import copy, deepcopy
from functools import cache
from pathlib import Path

import mujoco as mj
import numpy as np
from joint_map import FINGERS, FreeBody, JointGroup

XML = Path(__file__).parent / "sharpa" / "right_sharpa_wave" / "right_sharpa_wave.xml"


@cache
def hand_model():
    # Preserve the link inertias, joint axes and ranges. Replace each elastomer
    # by a compliant sphere centred on its mesh, with a tuned position servo.
    root = ET.parse(XML).getroot()
    root.find("compiler").set("meshdir", str(XML.parent / "meshes"))
    hand = mj.MjModel.from_xml_path(str(XML))
    for body in root.iter("body"):
        for g in list(body.findall("geom")):
            name = g.get("name", "")
            if name.endswith("_elastomer"):
                pos = hand.geom(name).pos.copy()
                g.attrib.clear()
                g.attrib.update(
                    name=name,
                    type="sphere",
                    pos=" ".join(map(str, pos)),
                    size=".008",
                    friction="1.55 .0001 .00001",
                    condim="3",
                    solref=".005 1",
                    solimp=".94 .99 .001",
                )
            else:
                body.remove(g)
    root.remove(root.find("asset"))
    root.remove(root.find("contact"))
    for joint in root.find("default").iter("joint"):
        joint.set("frictionloss", "0.0003")
        joint.set("armature", str(0.3 * float(joint.get("armature"))))
    for motor in root.iter("position"):
        motor.set("kp", str(float(motor.get("kp")) * 5))
    ET.SubElement(
        root, "option", timestep=".002", integrator="implicitfast", cone="elliptic", impratio="20"
    )
    return root


class Pen:
    def __init__(self, seed=None):
        rng = np.random.default_rng(seed)
        self.radius = rng.uniform(9.3, 11.6)
        self.mass = rng.uniform(0.017, 0.024)
        self.center = np.array([55.0, 0.0, 120.0])
        self.theta = np.radians([-62.0, 178.0, 62.0, 175.0, 22.0])
        self.lanes = np.array([0.0, 30.0, 10.0, -10.0, -31.0])
        root = deepcopy(hand_model())
        pen = ET.SubElement(root.find("worldbody"), "body", name="pen", pos=".055 0 .120")
        ET.SubElement(pen, "freejoint")
        ET.SubElement(
            pen,
            "geom",
            name="barrel",
            type="cylinder",
            size=f"{self.radius / 1000} .074",
            euler="1.5707963 0 0",
            mass=str(self.mass),
            condim="3",
            friction="1.5 .0001 .00001",
            solref=".004 1",
        )
        self.m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.m.opt.gravity[:] = [5.05252, 0, 8.40881]
        self.lost = False
        self.pulse_ticks = 0
        self.pulse = 0.0
        self.drop_ticks = 0
        self.stable = 0
        self.gait = (0.27, 6.75, 3.25, 2.1)
        self.corrections = 0
        self.perturbations = 0
        self.d = mj.MjData(self.m)
        self.fingers = JointGroup.wave(self.m, "right")
        self.hand_bodies = {
            self.m.body(i).name: i
            for i in (self.m.body("right_hand_C_MC").id, *self.m.jnt_bodyid[self.fingers.joint_ids])
        }
        self.barrel = FreeBody.build(self.m, "pen")
        self.xyz = self.barrel.qpos[:3]
        self.quaternion = self.barrel.qpos[3:]
        self.spin_dof = self.barrel.qvel[4]  # angular velocity about local Y
        self.joint_limits = self.m.jnt_range[self.fingers.joint_ids].T
        self.ids = [self.m.geom(f"right_{f}_elastomer").id for f in FINGERS]
        self.q0 = np.radians([88, -11, 46, 4, 37] + [15, 0, 77, 45] * 3 + [6, 25, 0, 52, 26])
        self.q = self.q0.copy()
        self.J = np.zeros((5, 3, self.m.nv))
        self.phase = np.array([0.0, 0.4, 0.2, 0.8, 0.6])
        self.angle = 0
        self.last = 0
        self.target = 0
        self.clock = 0
        self.d.qpos[self.fingers.qpos] = self.q0
        initial = rng.uniform(-np.pi, np.pi)
        self.d.qpos[self.quaternion] = [np.cos(initial / 2), 0, np.sin(initial / 2), 0]
        self.last = initial
        self.initial = initial
        for _ in range(28):
            self.d.qpos[self.fingers.qpos] = self.q
            mj.mj_forward(self.m, self.d)
            self.solve(self.coords(self.theta, self.radius + 8))
        self.d.ctrl[self.fingers.ctrl] = self.q
        for _ in range(100):
            self.step()
        self.angle = 0

    def coords(self, angles, r):
        return self.center + np.column_stack([r * np.cos(angles), self.lanes, r * np.sin(angles)])

    def solve(self, xyz):
        d = self.d
        for i, g in enumerate(self.ids):
            mj.mj_jacGeom(self.m, d, self.J[i], None, g)
        j = self.J[:, :, self.fingers.qvel] * 1000
        rhs = xyz - d.geom_xpos[self.ids] * 1000
        inv = np.linalg.solve(j @ j.transpose(0, 2, 1) + np.eye(3) * 34, rhs[..., None])
        change = (j.transpose(0, 2, 1) @ inv).sum(axis=0)[:, 0]
        self.q = np.clip(
            d.qpos[self.fingers.qpos] + np.clip(change, -0.15, 0.15), *self.joint_limits
        )

    def step(self):
        d = self.d
        if self.clock % 3 == 0:
            error = self.target - self.angle
            rate = np.clip(error * 4.0, -1.0, 1.0) if abs(error) > 0.02 else 0.0
            arc, radius, lift_height, frequency = self.gait
            self.phase = (self.phase + 0.006 * rate * frequency) % 1
            u = self.phase
            # Tangential power stroke followed by an unloaded return.
            swing = np.where(u < 0.74, u / 0.74, (1 - u) / 0.26) - 0.5
            lift = np.clip(np.minimum((u - 0.69) * 13, (1.05 - u) * 13), 0, 1)
            angles = self.theta - swing * arc
            r = self.radius + radius + lift * lift_height
            self.solve(self.coords(angles, r))
            d.ctrl[self.fingers.ctrl] = self.q
        if self.pulse_ticks > 0:
            d.xfrc_applied[self.barrel.body_id, 4] = self.pulse
            self.pulse_ticks -= 1
        else:
            d.xfrc_applied[self.barrel.body_id, 4] = 0
        mj.mj_step(self.m, d)
        a = 2 * np.arctan2(d.qpos[self.quaternion[2]], d.qpos[self.quaternion[0]])
        self.angle += (a - self.last + np.pi) % (2 * np.pi) - np.pi
        self.last = a
        self.clock += 1
        self.drop_ticks = self.drop_ticks + 1 if d.ncon == 0 else 0
        self.lost = (
            np.linalg.norm(d.qpos[self.xyz] * 1000 - self.center) > 25 or self.drop_ticks > 32
        )
        self.stable = (
            self.stable + 1
            if abs(self.target - self.angle) < 0.035
            and abs(d.qvel[self.spin_dof]) < 0.65
            and d.ncon >= 2
            else 0
        )

    def disturb(self):
        # A real impulse about the barrel, not a change to the measured angle.
        self.perturbations += 1
        self.pulse_ticks = 6
        self.pulse = -0.0006 if self.target >= self.angle else 0.0006

    def contact(self):
        result = dict.fromkeys(FINGERS, 0.0)
        wrench = np.empty(6)
        for i, c in enumerate(self.d.contact):
            for geom in c.geom:
                if geom in self.ids:
                    mj.mj_contactForce(self.m, self.d, i, wrench)
                    result[FINGERS[self.ids.index(geom)]] += round(float(wrench[0]), 3)
        return result

    def state(self):
        return {
            "accumulated_deg": round(float(np.degrees(self.angle)), 2),
            "target_deg": round(float(np.degrees(self.target)), 2),
            "initial_deg": round(float(np.degrees(self.initial)), 2),
            "angular_speed_deg_s": round(float(np.degrees(self.d.qvel[self.spin_dof])), 1),
            "offset_mm": (self.d.qpos[self.xyz] * 1000 - self.center).round(2).tolist(),
            "radius_mm": round(self.radius, 2),
            "mass_g": round(self.mass * 1000, 2),
            "corrections": self.corrections,
            "perturbations": self.perturbations,
            "contacts": self.contact(),
            "lost": bool(self.lost),
            "stable_ticks": self.stable,
        }

    def adapt(self):
        # Roll out short counterfactuals in a copy. Only the gain choice passes
        # back into the live servo; no joint or object state is ever replayed.
        best = float("inf")
        chosen = self.gait
        for profile in dict.fromkeys(
            [
                self.gait,
                (0.27, 6.75, 3.25, 2.1),
                (0.27, 7.2, 3.25, 2.1),
                (0.35, 6.98, 3.25, 1.75),
                (0.31, 6.98, 2.9, 2.1),
            ]
        ):
            trial = copy(self)
            trial.d = copy(self.d)
            trial.gait = profile
            cost = 0.0
            for _ in range(240):
                trial.step()
                if trial.lost:
                    cost += 100
                    break
                cost += max(0, 2 - trial.d.ncon) * 0.003
                if trial.stable >= 6:
                    break
            slip = np.linalg.norm(trial.d.qpos[self.xyz] * 1000 - self.center)
            cost += 0.065 * slip + abs(trial.angle - self.target)
            if cost < best:
                chosen = profile
                best = cost
            if (
                profile == self.gait
                and slip < 6
                and not trial.lost
                and abs(trial.angle - self.target) < abs(self.angle - self.target)
            ):
                break
        if self.gait != chosen:
            self.corrections += 1
            self.gait = chosen

    def roll(self, degrees, worker=None):
        if self.lost:
            raise ValueError("笔已脱手，重新准备转笔任务")
        self.target = self.angle + np.radians(degrees)
        self.gait = (0.25, 7.15, 3.3, 2.05) if degrees < 0 else (0.27, 6.75, 3.25, 2.1)
        self.stable = 0
        for tick in range(round((2.8 + abs(degrees) / 46.0) / self.m.opt.timestep)):
            slip = np.linalg.norm(self.d.qpos[self.xyz] * 1000 - self.center)
            search = (degrees >= 0 and tick % 210 == 0) or (tick % 90 == 0 and slip > 7)
            if worker:
                worker.pen(self, search)
            elif search:
                self.adapt()
            self.step()
            if self.lost:
                raise ValueError("笔滑出指间，请重新准备转笔任务")
            yield None
            if self.stable >= 6:
                return
        raise ValueError("滚转仍有偏差，按测得角度重新规划")
