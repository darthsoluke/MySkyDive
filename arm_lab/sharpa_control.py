"""Wrist-mounted Sharpa Wave servos, ordered as in the official MJCF models."""

import mujoco as mj
import numpy as np
from g1 import ORIGIN, WORLD, ry

SIDES = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
MOUNT_OFFSET = {"left": np.array([0, 0.065, 0]), "right": np.array([0, -0.065, 0])}
MOUNT_ROT = {
    side: np.array([[1, 0, 0], [0, 0, -sign], [0, sign, 0]]) @ ry(np.radians(-31))
    for side, sign in zip(SIDES, (-1, 1))
}


def wrist_frame(d, side):
    joint = d.body("r7" if side == "right" else "aux_r7")
    rot = joint.xmat.reshape(3, 3)
    return joint.xpos + rot @ MOUNT_OFFSET[side], rot @ MOUNT_ROT[side]


def pinch(half_gap):
    """Oppose the thumb to the index/middle pad pair for a measured half-gap in mm."""
    g = half_gap
    # Synergy fitted to the elastomer centre positions. At large openings the
    # knuckles meet their extension stops, so more flexion moves to the DIP.
    spread = max(0.0, g - 30.0)
    fe = 27.0 - g
    pip = 61.0 + 0.55 * g - 1.4 * spread
    dip = 36.0 + 0.5 * g + 1.2 * spread
    return np.radians(
        [
            94 + 0.08 * g,
            3.7 - 0.15 * g,
            max(-2.0, 16 - 0.65 * g),
            max(-7.0, -2 - 0.16 * g),
            max(0.0, 14 - 0.52 * g),
            fe,
            1,
            pip,
            dip,
            fe - 1.3,
            2,
            pip + 2,
            dip + 1,
            fe - 2.5,
            3,
            pip - 2,
            dip - 1,
            0,
            fe - 4,
            3,
            pip - 8,
            dip - 3,
        ]
    )


class WaveHand:
    def __init__(self, model, data, side):
        self.m, self.d, self.side = model, data, side
        palm = model.body(f"{side}_hand_C_MC")
        self.slot = palm.mocapid[0]
        self.bodies = range(palm.id, palm.id + 23)
        self.link_slice = slice(self.bodies.start, self.bodies.stop)
        self.links = [model.body(i).name for i in self.bodies]
        self.geoms = np.flatnonzero(np.isin(model.geom_bodyid, self.bodies))
        self.tips = {model.body(f"{side}_{k}_DP").id: k for k in FINGERS}
        self.sensors = [model.geom(f"{side}_{k}_elastomer").id for k in FINGERS]
        first = f"{side}_thumb_CMC_FE"
        pos = model.joint(first).qposadr[0]
        actuator = model.actuator(first + "_ctrl").id
        self.angles = data.qpos[pos : pos + 22]
        self.ctrl = data.ctrl[actuator : actuator + 22]
        self.low, self.high = model.actuator_ctrlrange[actuator : actuator + 22].T
        prefix = "aux_" if side == "left" else ""
        self.pads = [model.geom(prefix + k + "_pad").id for k in ("left", "right")]
        self.slides = data.qpos[37:39] if side == "left" else data.qpos[7:9]
        self.owner = None
        self.independent(False)
        self.sync()
        self.angles[:] = self.ctrl

    def independent(self, enabled):
        # One set of collision surfaces at a time. The standard bench tasks
        # resolve grip with the parallel contact proxy and drive finger servos
        # from its actual aperture. Direct commands use the Wave mesh contacts.
        if (
            self.owner
            and self.side == "right"
            and enabled != self.manual
            and (self.owner.held or self.owner.world.carried or self.owner.shirt.attached)
        ):
            raise ValueError("持物期间禁止切换碰撞面")
        self.manual = enabled
        self.m.geom_conaffinity[self.geoms] = 13 if enabled else 12
        self.m.geom_contype[self.pads] = 0 if enabled else 2
        self.m.geom_conaffinity[self.pads] = 0 if enabled else 1

    def sync(self):
        pos, rot = wrist_frame(self.d, self.side)
        self.d.mocap_pos[self.slot] = pos
        mj.mju_mat2Quat(self.d.mocap_quat[self.slot], rot.ravel())
        if not self.manual:
            target = pinch(500 * self.slides.sum())
            np.clip(target, self.low, self.high, out=self.ctrl)

    def state(self):
        forces = dict.fromkeys(FINGERS, 0.0)
        wrench = np.empty(6)
        for i, c in enumerate(self.d.contact):
            a, b = self.m.geom_bodyid[c.geom]
            if a in self.bodies and b in self.bodies:
                continue
            tip = self.tips.get(a) or self.tips.get(b)
            if tip:
                mj.mj_contactForce(self.m, self.d, i, wrench)
                forces[tip] += float(wrench[0])
        return {
            "mode": "independent" if self.manual else "grip",
            "angles_deg": np.degrees(self.angles).round(2).tolist(),
            "tips_mm": dict(
                zip(FINGERS, (1000 * self.d.geom_xpos[self.sensors]).round(1).tolist())
            ),
            "force_n": {k: round(v, 3) for k, v in forces.items()},
        }

    def poses(self):
        pos = self.d.xpos[self.link_slice] @ WORLD.T + ORIGIN
        rot = WORLD @ self.d.xmat[self.link_slice].reshape(-1, 3, 3)
        return dict(zip(self.links, zip(pos, rot)))


class WaveControl:
    def reset_hands(self):
        self.hands = {s: WaveHand(self.m, self.d, s) for s in SIDES}
        for hand in self.hands.values():
            hand.owner = self
        mj.mj_forward(self.m, self.d)

    def hand_state(self):
        return {"hands": {s: h.state() for s, h in self.hands.items()}}

    def hand_poses(self):
        return self.hands["left"].poses() | self.hands["right"].poses()

    def hand_action(self, action):
        self.releasing = False
        hand = self.hands[action["arm"]]
        hand.independent(True)
        start = hand.ctrl.copy()
        target = np.clip(np.radians(action["angles"]), hand.low, hand.high)
        duration = self.guard.joint_duration(start, target, action.get("duration"), 0.32)
        for u in self._phases(duration):
            hand.ctrl[:] = start + (target - start) * (u**3 * (10 - 15 * u + 6 * u * u))
            yield
        yield from self._wait(0.14)
