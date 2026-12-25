"""Closed-loop handover; only joint servos are commanded."""

import numpy as np
from free_motion import _smooth
from g1 import ry, rz
from grasp_controller import synergy
from handoff_planner import HandoffPlanner, receiver_pose
from sharpa_control import pinch


def correction(axis):
    # Shortest rotation bringing the current vertical axis back to table Z.
    x, y, z = axis
    K = np.array([[0.0, 0.0, -x], [0.0, 0.0, -y], [x, y, 0.0]])
    return np.eye(3) + K + K @ K / (1 + z)


class HandoffSkill:
    def __init__(self, c, action):
        self.c = c
        self.key = action["object"]
        self.source = action["from"]
        self.receiver = action["to"]
        self.owners = (self.source,)
        self.phase = "SourceStable"
        self.revision = c.gripper.revision
        self.stable_ticks = self.load_ticks = 0
        self.support_ratio = 0.0
        self.release_permitted = False
        self.low = 0
        self.weight = c.m.body_mass[c.bodies[self.key].id] * np.linalg.norm(c.m.opt.gravity)
        self.last_v = 0.0
        self.acc = 0.0
        self.plan = HandoffPlanner(c, self.key, self.source, self.receiver)
        self.program = self.sequence()
        self.drift = 0.0
        self.peak_tilt = 0.0
        self.proof = None

    @property
    def axis(self):
        return self.c.bodies[self.key].xmat.reshape(3, 3)[:, 2]

    @property
    def tilt_deg(self):
        return float(np.degrees(np.arccos(np.clip(self.axis[2], -1, 1))))

    def state(self):
        return {
            "phase": self.phase,
            "owners": self.owners,
            "release_permitted": self.release_permitted,
            "stable_ticks": self.stable_ticks,
            "load_ticks": self.load_ticks,
            "tilt_deg": self.tilt_deg,
            "drift_mm": self.drift,
        }

    def enter(self, phase):
        self.phase = phase
        c = self.c
        c.gripper.enter(phase)
        self.revision = c.gripper.revision
        c.discard_candidate("交接阶段已改变")
        c.status = phase
        c.emit("handoff", phase=phase, owners=self.owners)

    def feedback(self):
        c = self.c
        a, b = c.touch[self.source], c.touch[self.receiver]
        valid = b.key == self.key and b.opposed
        v = c.bodies[self.key].cvel[5]
        self.acc = 0.9 * self.acc + 0.1 * (v - self.last_v) / c.m.opt.timestep
        self.last_v = v
        self.support_ratio = (
            float(b.support / (self.weight * max(1.0, 1 + self.acc / 9.81))) if valid else 0.0
        )
        self.stable_ticks = self.stable_ticks + 1 if valid else 0
        self.load_ticks = self.load_ticks + 1 if self.support_ratio >= 0.8 else 0
        c.contact_count = int(sum(np.count_nonzero(t.force > 0.05) for t in (a, b)))
        self.low = 0 if valid or (a.key == self.key and a.opposed) else self.low + 1
        if self.low >= 5:
            c.held = None
            c.emit("grasp_lost", object=self.key)
            c.handoff = None
            c._fail("交接失去对向接触")

    def run(self):
        # The skill owns the continuation. Closing the outer task cannot
        # implicitly advance the transfer. Only a matching request resumes it.
        while next(self.program, False):
            yield None

    def move(self, side, p, R, n, hand=None):
        c = self.c
        idx = c.jmap.side(side).arm.ctrl
        q0 = c.d.ctrl[idx]
        q = self.plan.solve(side, p, R)
        self.plan.certify(side, q, hand)
        h = c.hands[side]
        h0 = h.ctrl
        for i in range(n):
            w = _smooth((i + 1) / n)
            c.d.ctrl[idx] = q0 + (q - q0) * w
            if hand is not None:
                h.ctrl = h0 + (hand - h0) * w
            yield True

    def level(self, s):
        p, R = self.plan.pose(s)
        for _ in range(2):
            R = correction(self.axis) @ R
            yield from self.move(s, p, R, 160)
            for _ in range(50):
                yield True

    def sequence(self):
        c = self.c
        s, r = self.source, self.receiver
        plan = self.plan
        t = c.touch[r]
        self.enter("SourceStable")
        if c.held != self.key or c.gripper.side != s or not c.touch[s].opposed:
            raise ValueError("源手未稳定")
        yield True
        self.enter("PlanSharedPose")
        yield True
        _, R = plan.pose(s)
        self.enter("MoveToExchange")
        yield from self.move(s, plan.centre, R, 650)
        yield from self.level(s)
        # A small counter-tilt offsets the measured roll during lateral closing.
        p0, R0 = plan.pose(s)
        yield from self.move(s, p0, correction(np.array([0.0, -0.035, 0.999387])) @ R0, 120)
        self.enter("ReceiverApproach")
        if r == "right":
            yield from self.move(r, np.array([-178.0, -34.0, 154.0]), np.eye(3), 460, pinch(14))
        p = c.position(self.key) + plan.band
        yield from self.move(r, p + plan.approach, plan.rotation, 700, receiver_pose(35))
        yield from self.move(r, p, plan.rotation, 500)
        self.enter("ReceiverContact")
        yield from self.move(r, p, plan.rotation, 240, receiver_pose(12))
        for _ in range(100):
            if self.stable_ticks >= 25:
                break
            yield True
        if self.stable_ticks < 25:
            raise ValueError("接收手未形成对向接触")
        self.owners = ("right", "left")
        self.enter("DualSupport")
        for _ in range(30):
            yield True
        self.enter("LoadTransfer")
        idx = c.jmap.side(r).arm.ctrl
        self.load_ticks = 0
        for _ in range(450):
            if (
                self.load_ticks >= 50
                and self.support_ratio >= 0.95
                and t.risk < 0.6
                and self.tilt_deg <= 5
            ):
                break
            p[2] += np.clip((1.13 - self.support_ratio) * 0.025, -0.025, 0.045)
            c.d.ctrl[idx] = plan.solve(r, p, plan.rotation)
            yield True
        c.guard.release.check_handoff(c, self.key, s, r, self.revision)
        self.proof = (self.stable_ticks, self.load_ticks, self.support_ratio, self.tilt_deg)
        q0 = c.hands[s].ctrl
        opened = synergy(c.gripper.profile)[0]
        # Check the opening corridor and withdrawal before committing any
        # source joint. Both are checked again against the live state on retreat.
        plan.certify(s, c.d.ctrl[c.jmap.side(s).arm.ctrl], opened)
        retreat = plan.pose(s)[0] + [0, 0, 70]
        plan.certify(s, plan.solve(s, retreat, plan.pose(s)[1]), opened)
        self.release_permitted = True
        self.enter("SourceUnload")
        z0 = p[2]
        for i in range(300):
            for pause in range(150):
                if t.opposed and t.key == self.key and t.risk < 0.6 and self.support_ratio >= 0.8:
                    break
                # Freeze the donor. Transfer a little more vertical load to
                # the receiver only while its opposed contacts still exist.
                if pause >= 3 and t.opposed and t.key == self.key and self.support_ratio < 0.8:
                    p[2] = min(z0 + 2.0, p[2] + 0.012)
                    c.d.ctrl[idx] = plan.solve(r, p, plan.rotation)
                yield True
            else:
                raise ValueError("接收手滑移")
            c.hands[s].ctrl = q0 + (opened - q0) * _smooth((i + 1) / 300)
            yield True
        self.release_permitted = False
        self.owners = (r,)
        c.gripper.side = r
        self.enter("SourceRetreat")
        pos, R = plan.pose(s)
        yield from self.move(s, pos + [0, 0, 70], R, 300)
        yield from self.move(s, pos + [-plan.sign * 190, 0, 40], R, 480)
        yield from self.level(r)
        self.enter("ReceiverStable")
        start = c.position(self.key)
        qref = c.d.ctrl[idx]
        for i in range(1000):
            if i % 10 == 0:
                point, rot = plan.pose(r)
                qref = plan.solve(
                    r, point + 0.1 * (start - c.position(self.key)), correction(self.axis) @ rot
                )
            c.d.ctrl[idx] += np.clip((qref - c.d.ctrl[idx]) * 0.055, -0.001, 0.001)
            yield True
            self.drift = max(self.drift, float(np.linalg.norm(c.position(self.key) - start)))
            self.peak_tilt = max(self.peak_tilt, self.tilt_deg)
            if self.drift > 5 or self.tilt_deg > 5 or not t.opposed:
                raise ValueError("接收手不稳定")
        c.received = self
        c.p = c.tcp.copy()
        c.gripper.enter("Maintain")

    def place(self, step):
        from wet_cell import STATIONS

        c = self.c
        r = self.receiver
        target = step.get("target")
        if step["op"] != "open":
            if step["op"] == "transfer":
                if target not in STATIONS:
                    raise ValueError("请指定空放置区")
                dest = STATIONS[target]
            elif step["op"] == "return":
                dest = c.homes[self.key] * [1, 1, 0]
            else:
                dest = np.array([step["x"], step["y"], step.get("z", 0)])
            p, R = self.plan.pose(r)
            # A lateral grip leaves the proximal wrist below the fingertips.
            # Choose a clear azimuth around the goal before moving either arm.
            sign = self.plan.sign
            lean = 0.31 if self.key == "cube" else 0.25 if sign < 0 else 0.18
            for azimuth in (0.8, 1.0, 0.6, 1.2, 0.45, 0.3, 1.4):
                yaw = rz(sign * azimuth)
                rot = yaw @ ry(-sign * lean)
                goal = dest + yaw @ [-sign * 14, 0, 90] + rot @ (p - c.position(self.key))
                try:
                    self.plan.certify(r, self.plan.solve(r, goal, rot @ R), None)
                except ValueError:
                    continue
                break
            else:
                raise ValueError("目标区没有无碰撞的侧握路径，保持夹持")
            for _ in self.move(r, goal, rot @ R, 960):
                yield None
            yield {"op": "wait", "seconds": 0.15}
        c.guard.release.before_open(c)
        c.releasing = True
        h = c.hands[r]
        q = h.ctrl
        for i in range(120):
            h.ctrl = q + (receiver_pose(36) - q) * _smooth((i + 1) / 120)
            yield None
        h.gap_mm = 72.0
        yield {"op": "wait", "seconds": 0.8}
        if target in STATIONS and c.occupant(target) != self.key:
            raise ValueError("未稳定放到目标区")
