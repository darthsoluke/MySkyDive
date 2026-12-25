"""Wrist-mounted Sharpa Wave servos, ordered as in the official MJCF models."""

import numpy as np
from g1 import ORIGIN, WORLD

SIDES = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def wrist_frame(d, side):
    palm = d.body(side + "_hand_C_MC")
    return palm.xpos, palm.xmat.reshape(3, 3)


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
    def __init__(self, cell, side):
        self.owner, self.m, self.d, self.side = cell, cell.m, cell.d, side
        arm = cell.jmap.side(side)
        self.group = arm.hand
        self.bodies = np.asarray(arm.bodies)
        self.links = [self.m.body(i).name for i in self.bodies]
        self.sensors = np.asarray(arm.tips)
        self.low, self.high = self.m.actuator_ctrlrange[self.group.ctrl].T
        self.manual = False
        self.command_gap(0.044 if side == "right" else 0.014)
        self.d.qpos[self.group.qpos] = self.ctrl

    @property
    def angles(self):
        return self.d.qpos[self.group.qpos]

    @property
    def ctrl(self):
        return self.d.ctrl[self.group.ctrl]

    @ctrl.setter
    def ctrl(self, value):
        self.d.ctrl[self.group.ctrl] = np.clip(value, self.low, self.high)

    def command_gap(self, half_gap):
        self.gap_mm = half_gap * 2000
        self.ctrl = pinch(half_gap * 1000)

    def independent(self, enabled):
        if enabled != self.manual and (
            (self.owner.held and self.owner.gripper.side == self.side)
            or (self.side == "right" and (self.owner.world.carried or self.owner.shirt.attached))
        ):
            raise ValueError("持物期间禁止切换控制模式")
        self.manual = enabled

    def state(self):
        touch = self.owner.touch[self.side]
        return {
            "mode": "independent" if self.manual else "grip",
            "angles_deg": np.degrees(self.angles).round(2).tolist(),
            "tips_mm": dict(
                zip(FINGERS, (1000 * self.d.geom_xpos[self.sensors]).round(1).tolist())
            ),
            "force_n": dict(zip(FINGERS, touch.force.round(3).tolist())),
            "tactile": touch.state(),
        }

    def poses(self):
        pos = self.d.xpos[self.bodies] @ WORLD.T + ORIGIN
        rot = WORLD @ self.d.xmat[self.bodies].reshape(-1, 3, 3)
        return dict(zip(self.links, zip(pos, rot)))


class WaveControl:
    def reset_hands(self):
        self.hands = {side: WaveHand(self, side) for side in SIDES}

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
            hand.ctrl = start + (target - start) * (u**3 * (10 - 15 * u + 6 * u * u))
            yield
        yield from self._wait(0.14)
