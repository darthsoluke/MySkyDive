"""Local Wave grip controller. Distances in table mm, joint references in radians."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
from free_motion import _nearest, _smooth
from g1 import WORLD, joint_angles
from plant import CLOSED, OPEN
from sharpa_control import pinch

CONFIG = json.loads(Path(__file__).with_name("grasp_profiles.json").read_text(encoding="utf8"))


def synergy(p):
    q = np.degrees(pinch(p["gap"]))
    thumb = p["thumb"]
    q[1] -= 0.15 * thumb
    q[4] += thumb
    q[0] += p["opposition"] - max(0, (thumb - 14) / 14)
    outer = p["outer"]
    q[5] += outer
    q[6] += p["inward"]
    q[7] -= outer * 0.65
    q[18] += outer
    q[19] -= p["inward"] + 3
    q[20] -= outer * 0.55
    q[10] += p["middle"]
    q[14] -= p["middle"] + 4
    opening = np.degrees(pinch(36))
    opening[1] -= 4
    opening[4] += 26
    return np.radians(opening), np.radians(q)


class GraspController:
    def __init__(self, c):
        self.c = c
        self.side = "right"
        self.phase = "Release"
        self.revision = 0
        self.speed = 1.0
        self.boost = 0.0
        self.reflexes = 0
        self.cooldown = 0
        self.normal = None
        self.up = np.array([0.0, 0.0, 1.0])
        self.J = np.zeros((6, c.m.nv))
        self.strategy = None

    def enter(self, phase):
        self.phase = phase
        self.revision += 1
        self.c.expected = None
        self.c.discard_candidate("持物版本变化")

    def interrupted(self):
        """Stop the trajectory, keep the existing motor preload under P2."""
        if self.c.handoff is not None:
            return
        if self.c.held and self.phase in ("Lift", "Unload"):
            self.enter("Maintain")
        elif not self.c.held and self.phase not in ("Release", "Lost"):
            self.enter("Release")

    def aperture(self, side, gap, duration):
        c = self.c
        hand = c.hands[side]
        opening = side == self.side and c.held and gap > hand.gap_mm * 0.0005
        if opening:
            c.guard.release.before_open(c)
            duration = max(duration, 0.72)
            self.enter("Unload")
            c.releasing = True
        start = hand.ctrl
        end = c.shirt.finger_target(gap, pinch) if c.fabric else pinch(1000 * gap)
        if c.action and c.action.get("op") == "grip" and c.action.get("strategy"):
            # The selected synergy changes opposition, not the requested aperture.
            profile = CONFIG["profiles"][c.action["strategy"]]
            end = synergy({**profile, "gap": 1000 * gap})[1]
        if opening and self.strategy and gap == OPEN:
            end = synergy(self.profile)[0]
        initial = hand.gap_mm
        for u in c._phases(duration):
            if opening and c.held and c.guard.release.required:
                # Let the passive tray settle under the changing load. No finger
                # target advances while its support is moving.
                for _ in range(100):
                    obs = c.guard.release.observation
                    if (
                        not c.held
                        or c.tray.target is not None
                        or not obs
                        or obs.revision != c.tray.revision
                        or np.linalg.norm(c.tray.velocity) < 10
                    ):
                        break
                    yield
                c.guard.release.before_open(c)
            w = _smooth(u)
            hand.ctrl = start + w * (end - start)
            hand.gap_mm = initial + w * (2000 * gap - initial)
            if side == "right":
                c.jaw = hand.gap_mm * 0.0005
            yield
        if side == "right":
            c.jaw = gap
        if opening:
            self.enter("Release")
        yield from c._wait(0.15)

    def release_cast(self):
        self.enter("Release")
        self.c.hands[self.side].command_gap(OPEN)

    def pick(self, key, side, strategy, z, clear, perceived_mm=None):
        from perception_mode import PerceptionMode

        c = self.c
        self.side = side
        self.strategy = strategy or CONFIG["defaults"][key]
        self.profile = CONFIG["profiles"][self.strategy]
        self.speed = 1.0
        self.boost = 0.0
        self.cooldown = 0
        c._lost = 0
        c.releasing = False
        hand = c.hands[side]
        hand.independent(False)
        self.enter("Preshape")
        opened, closed = synergy(self.profile)
        group = c.jmap.side(side)
        arm = group.arm
        if perceived_mm is not None:
            xy = np.asarray(perceived_mm, float)[:2]
        elif getattr(c, "perception_mode", PerceptionMode.SIM_TRUTH) == PerceptionMode.SIM_VISION:
            raise ValueError("SIM_VISION: 需要先通过第一视角视觉定位目标")
        else:
            xy = c.position(key)[:2]
        goal = np.array([*xy, z])
        # Reflect about the midpoint of the two shoulder bases.
        if side == "left":
            goal[0] = (c.m.body("r1").pos[0] + c.m.body("aux_r1").pos[0]) * 1000 - goal[0]
        top = goal.copy()
        top[2] = clear

        def solve(point):
            try:
                q = _nearest(joint_angles(point), c.d.ctrl[arm.ctrl])
            except ValueError as exc:
                raise ValueError("抓取点超出工作范围") from exc
            c.guard.joints(q)
            return q

        q0 = c.d.ctrl[arm.ctrl]
        q1 = solve(top)
        start = hand.ctrl
        for u in c._phases(max(0.48, np.max(abs(q1 - q0)) / 2.0)):
            w = _smooth(u)
            hand.ctrl = start + (opened - start) * w
            c.d.ctrl[arm.ctrl] = q0 + (q1 - q0) * w
            yield
        hand.gap_mm = 72.0
        self.enter("Approach")
        for u in c._phases(0.6):
            c.d.ctrl[arm.ctrl] = solve(top + (goal - top) * _smooth(u))
            yield
        yield from c._wait(0.12)
        self.enter("SeekContact")
        t = c.touch[side]
        for u in c._phases(0.5):
            if self.phase == "SeekContact" and t.opposed:
                self.enter("Load")
            hand.ctrl = opened + (closed - opened) * _smooth(u)
            yield
        hand.gap_mm = self.profile["gap"] * 2
        if side == "right":
            c.jaw = CLOSED
        self.enter("Verify")
        yield from c._wait(0.15)
        if not t.opposed or t.key != key:
            raise ValueError("未形成对向抓取")
        c.held = key
        self.nominal = hand.ctrl
        self.normal = np.clip(t.torque / c.m.actuator_gainprm[group.hand.ctrl, 0], -0.085, 0.085)
        self.up[:] = [0, 0, 1]
        self.enter("Lift")
        for u in c._phases(0.8):
            c.d.ctrl[arm.ctrl] = solve(goal + (top - goal) * _smooth(u))
            yield
        ref = c.d.site(group.tcp_site).xpos.copy()
        # The object starts upright. Integrate angular motion from the loaded
        # contact patches, then right it around a stationary TCP at 100 Hz.
        for i in range(400):
            if i % 5 == 0:
                omega = 6 * np.array([self.up[1], -self.up[0], 0])
                omega /= max(1, np.linalg.norm(omega) / 0.6)
                mj.mj_jacSite(c.m, c.d, self.J[:3], self.J[3:], group.tcp_site)
                J = self.J[:, arm.qvel]
                twist = np.r_[12 * (ref - c.d.site(group.tcp_site).xpos), omega]
                vel = J.T @ np.linalg.solve(J @ J.T + 0.0004 * np.eye(6), twist)
                vel /= max(1, abs(vel).max() / 1.5)
            q = c.d.ctrl[arm.ctrl] + vel * c.m.opt.timestep
            c.guard.joints(q)
            c.d.ctrl[arm.ctrl] = q
            yield
        if t.support < 0.55 * c.m.body(c.bodies[key].id).mass[0] * 9.81:
            raise ValueError("未确认指尖承重")
        c.p = c.tcp.copy()
        c._vertical = True
        if side == "right":
            # Blend the redundant elbow degree back onto the path IK branch
            # before the next Cartesian command, keeping the corrected wrist.
            start = c.d.ctrl[arm.ctrl]
            goal = c._solve(c.p, WORLD @ c.d.site(group.tcp_site).xmat.reshape(3, 3))
            for u in c._phases(0.26):
                c.d.ctrl[arm.ctrl] = start + _smooth(u) * (goal - start)
                yield
            yield from c._wait(0.1)
            c.p = c.tcp.copy()
        self.enter("Maintain")

    def feedback(self):
        c = self.c
        t = c.touch[self.side]
        c.contact_count = int(np.count_nonzero(t.force > 0.05))
        if not c.held:
            c._lost = 0
            return
        if c.releasing:
            if not t.opposed or t.key != c.held:
                c.held = None
                self.enter("Release")
            return
        if t.key != c.held or not t.opposed:
            c._lost += 1
            loss_ticks = 14 if (t.key == c.held and float(t.force.sum()) > 0.15) else 5
            if c._lost >= loss_ticks:
                key, c.held = c.held, None
                self.enter("Lost")
                c.emit("grasp_lost", object=key)
                c._fail("持物中断，失去对向接触")
            return
        c._lost = 0
        if self.phase == "Lift":
            self.up += np.cross(t.rotation, self.up) * c.m.opt.timestep
            self.up /= np.linalg.norm(self.up)

    def regulate(self):
        c = self.c
        if c.handoff is not None or c.received is not None:
            return
        if not c.held or c.releasing or self.normal is None:
            self.speed = 1.0
            return
        t = c.touch[self.side]
        hand = c.hands[self.side]
        if self.phase == "Maintain" and t.risk > (0.6 if c.busy else 0.35) and self.cooldown == 0:
            self.reflexes += 1
            self.cooldown = 125
            c.emit("slip_reflex", arm=self.side, object=c.held)
        self.cooldown = max(0, self.cooldown - 1)
        peak = t.force.max()
        total = t.force.sum()
        if total > self.profile["limit_n"] or peak > 9.0:
            self.boost = max(0.0, self.boost - 0.025)
        else:
            self.boost = np.clip(self.boost + (0.012 if self.cooldown > 65 else -0.007), 0.0, 0.45)
        self.speed = 1.0 - self.boost
        if self.phase == "Lift":
            return
        delta = self.normal * (self.profile["reserve"] + self.boost)
        cmd = c.skills.arbiter.compose_contact(self.nominal, delta, hand.low, hand.high)
        hand.ctrl = hand.ctrl + np.clip(cmd - hand.ctrl, -0.002, 0.002)
