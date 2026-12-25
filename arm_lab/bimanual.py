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


PALM_TARGETS = {
    "left_palm": "left",
    "g1_left": "left",
    "right_palm": "right",
    "g1_right": "right",
}


def _servo_cartesian(c, side, goal_pose, steps, hand_goal=None, forward_arc_mm=0.0):
    g = c.jmap.side(side)
    p0 = c.wbc.pose(c, side).copy()
    p1 = np.asarray(goal_pose, dtype=float).copy()
    # Shortest angular path for roll/pitch/yaw:
    p1[3:] = p0[3:] + (p1[3:] - p0[3:] + 180.0) % 360.0 - 180.0
    q_actual_0 = c.d.ctrl[g.arm.ctrl].copy()
    q_ik_0 = c.wbc.solve(c, side, p0)
    q_residual = q_actual_0 - q_ik_0
    h = c.hands[side]
    h0 = h.ctrl.copy()
    for i in range(steps):
        w = _smooth((i + 1) / steps)
        p = p0 + (p1 - p0) * w
        if forward_arc_mm:
            p[1] -= forward_arc_mm * np.sin(np.pi * w)
        q = c.wbc.solve(c, side, p) + q_residual * (1.0 - w)
        c.guard.joints(q)
        c.d.ctrl[g.arm.ctrl] = q
        if hand_goal is not None:
            h.ctrl = h0 + (hand_goal - h0) * w
        yield None


def place_in_palm(c, key, target):
    """Pick `key` if needed, supinate the receiving hand into `palm_cup`, and place `key` onto the open palm under real contact force verification."""
    from hand_postures import posture_angles_deg
    from plant import OPEN
    from wet_cell import ITEMS

    receiver = PALM_TARGETS.get(target)
    if receiver not in ("left", "right"):
        raise ValueError("未知手掌目标")
    if key not in c.physical.entities or c.physical.entities[key].kind != "free":
        raise ValueError("放入手掌心需要真实自由刚体")
    if c.world.carried or c.shirt.attached:
        raise ValueError("请先松开其他夹持物")
    if c.held and c.held != key:
        raise ValueError(f"当前夹持{c.physical.entities[c.held].name}，需要先松手")

    c.workspace(False)
    donor = "right" if receiver == "left" else "left"

    # If the target receiving hand is currently grasping the object itself, set it onto the bench first so the donor hand grasps it cleanly from above.
    if c.held == key and c.gripper.side == receiver:
        if key not in ITEMS:
            raise ValueError("目标手正持有该物体，请指定另一只手掌承接")
        if c.received is not None:
            yield from c.received.place({"op": "return", "object": key})
        elif receiver == "right":
            yield from c._place(key, None)
        else:
            handoff = HandoffSkill(c, {"op": "handoff", "object": key, "from": "left", "to": "right"})
            c.handoff = handoff
            try:
                yield from handoff.run()
            finally:
                c.handoff = None
            c.received = None

    if not c.held:
        if donor == "right":
            if key in ITEMS and np.linalg.norm(c.body_axes[:5] - [0, 0, 0, 300, 0]) > 0.1:
                yield from c.park()
            yield from c._pick_for_arm(key, "right")
        else:
            x_obj = float(c.position(key)[0])
            sx = 0.0 if x_obj >= 110.0 else float(np.clip(x_obj - 175.0, -340.0, 0.0))
            if abs(c.body_axes[0] - sx) > 1.0 or np.linalg.norm(c.body_axes[1:5] - [0, 0, 300, 0]) > 0.5:
                yield {"op": "body", "x": sx, "y": 0.0, "yaw": 0.0, "lift": 300.0, "waist": 0.0}
            c.collision.allow_distal(c, "right", 22.0, c.seq + 2000, peer_hand=True)
            try:
                yield from _servo_cartesian(
                    c, "right", [sx - 145.0, -70.0, 240.0, 0.0, 0.0, 0.0], 220
                )
            finally:
                c.collision.allow(c, "right", None)
            yield from c._pick_for_arm(key, "left")

    if c.held != key or c.gripper.side != donor:
        raise ValueError("递物手未能稳定持有目标")

    sx = float(c.body_axes[0])
    palm_cup = np.radians(posture_angles_deg("palm_cup"))
    clean_open = pinch(47)
    body_id = c.physical.entities[key].body_ids[0]
    wt = float(c.m.body_mass[body_id] * np.linalg.norm(c.m.opt.gravity))
    if key in ITEMS:
        half_h = ITEMS[key].height / 2.0
    else:
        gids = c.collision.items[key]
        z_hi = float((c.d.geom_xpos[gids, 2] + c.m.geom_rbound[gids]).max())
        z_lo = float((c.d.geom_xpos[gids, 2] - c.m.geom_rbound[gids]).min())
        half_h = max(12.0, (z_hi - z_lo) * 500.0)

    rec_label = "左手掌" if receiver == "left" else "右手掌"
    c.collision.allow_distal(c, donor, 30.0, c.seq + 6000, peer_hand=True)
    c.collision.allow_distal(c, receiver, 30.0, c.seq + 6000, peer_hand=True)
    try:
        c.status = f"抬高持物并翻开{rec_label}"
        don_pose0 = c.wbc.pose(c, donor)
        lateral_grip = abs(float(don_pose0[3])) > 45.0
        if donor == "right":
            stage_x = sx + (210.0 if lateral_grip else 135.0)
        else:
            stage_x = sx + (245.0 if lateral_grip else 425.0)
        yield from _servo_cartesian(
            c, donor, [stage_x, -110.0, 290.0, *don_pose0[3:]], 280, forward_arc_mm=40.0
        )

        c.hands[receiver].independent(True)
        rec_pose = (
            [sx + 245.0, -95.0, 250.0, 0.0, 121.0, 45.0]
            if receiver == "left"
            else [sx + 286.0, -95.0, 250.0, 0.0, -121.0, -45.0]
        )
        yield from _servo_cartesian(
            c, receiver, rec_pose, 400, palm_cup, forward_arc_mm=55.0
        )
        for _ in range(60):
            yield None

        mc = c.d.geom_xpos[c.m.geom(f"{receiver}_hand_C_MC").id]
        pp = np.mean([c.d.body(f"{receiver}_{f}_PP").xpos for f in ("index", "middle", "ring")], axis=0)
        pad = (0.28 * mc + 0.72 * pp) * 1000.0

        don_pose = c.wbc.pose(c, donor)
        offset = don_pose[:3] - c.position(key)
        above = np.array(
            [pad[0] + offset[0], pad[1] + offset[1], min(302.0, pad[2] + half_h + 62.0 + offset[2]), *don_pose[3:]],
            dtype=float,
        )
        c.status = f"对准{rec_label}掌心"
        yield from _servo_cartesian(c, donor, above, 340, forward_arc_mm=25.0)

        c.status = f"轻放入{rec_label}确认承托"
        target_z = pad[2] + 8.0 + half_h + offset[2]
        cur_z = float(above[2])
        contact_ticks = 0
        donor_ctrl = c.jmap.side(donor).arm.ctrl
        for _ in range(380):
            _, fz = c.collision.hand_support_force(c, receiver, key)
            if fz >= 0.15 * wt:
                # Receiving palm is now touching the payload; suppress false slip-drop abort during load transfer.
                c.releasing = True
            if fz >= 0.60 * wt:
                contact_ticks += 1
                if contact_ticks >= 15:
                    break
            else:
                contact_ticks = 0
                cur_z = max(target_z, cur_z - 0.25)
            pose = above.copy()
            pose[2] = cur_z
            c.d.ctrl[donor_ctrl] = c.wbc.solve(c, donor, pose)
            yield None

        c.status = f"松开手指留置于{rec_label}"
        c.releasing = True
        c.gripper.enter("Unload")
        hold_pose = above.copy()
        hold_pose[2] = cur_z
        yield from _servo_cartesian(c, donor, hold_pose, 260, clean_open)

        c.held = None
        c.releasing = False
        c.received = None
        c.gripper.enter("Release")
        c.hands[donor].gap_mm = 94.0
        if donor == "right":
            c.jaw = OPEN

        retreat_up = above.copy()
        retreat_up[2] = min(302.0, cur_z + 65.0)
        yield from _servo_cartesian(c, donor, retreat_up, 240)
        retreat_side = [sx + (0.0 if donor == "right" else 545.0), -135.0, 220.0, 0.0, 0.0, 0.0]
        yield from _servo_cartesian(c, donor, retreat_side, 320, forward_arc_mm=65.0)
        if donor == "right":
            c.p = c.tcp.copy()

        for _ in range(250):
            yield None

        pts, fz = c.collision.hand_support_force(c, receiver, key)
        if pts == 0 or fz < 0.45 * wt or c.position(key)[2] < 110.0:
            raise ValueError(f"物体未能稳定承托在{rec_label}掌心")
        c.status = f"{rec_label}已稳稳托住{c.physical.entities[key].name}"
    finally:
        c.wbc.reset(donor)
        c.wbc.reset(receiver)
        c.collision.allow(c, donor, None)
        c.collision.allow(c, receiver, None)
