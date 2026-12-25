"""Live tool tip calibration relative to the loaded hand."""

import numpy as np
from contact_planner import blend, servo
from mechanism_observer import load


class ToolFrame:
    def __init__(self, c, key):
        self.hand = c.d.body(c.jmap.side("right").palm_body)
        self.tool = c.d.body(c.physical.entities[key].body_ids[0])
        self.local = np.array(
            {"marker": [0, -68, -11], "rod_14": [0, 46, 0], "fork_15": [0, -47, -7]}[key], float
        )
        self.radius = 10 if key == "rod_14" else 0

    def tip(self):
        R = self.hand.xmat.reshape(3, 3)
        self.translation = R.T @ (self.tool.xpos - self.hand.xpos)
        self.rotation = R.T @ self.tool.xmat.reshape(3, 3)
        return self.hand.xpos * 1000 + R @ (self.translation * 1000 + self.rotation @ self.local)


def use(skill, a):
    c = skill.c
    key = a["object"]
    target = a["target"]
    if c.held != key:
        raise ValueError("先抓起工具")
    press = target == "button"
    frame = ToolFrame(c, key)
    # Save the approach joint goal so a following placement can safely
    # untilt the tool before lowering the torso.
    if skill.tool_entry is None:
        skill.tool_entry = (
            key,
            c.d.ctrl[c.jmap.side("right").arm.ctrl],
            c.body_axes[3:5].copy(),
            skill.pose.copy(),
        )
    roll = 40 if press else -12.0
    yaw = 0 if press else -50.0
    if press:
        yield {"op": "body", "lift": 480.0, "waist": 50.0}
        goal = c.position(target) + [-5.0, 60.0, 120.0]
        axis = np.array([0.0, 0.0, -1.0])
    else:
        goal = c.position(target) + [-85, -30, 75]
        axis = np.array([1.0, 0.0, 0.0])
    start = c.position(target)
    count = c.mechanisms.activations
    skill.enter("Approach")
    if press:
        yield from blend(c, skill.solve(goal, yaw, roll), minimum=720)
    else:
        from free_motion import _smooth

        initial = c.tcp.copy()
        for i in range(540):
            u = _smooth((i + 1) / 540)
            servo(c, skill.solve(initial + (goal - initial) * u, yaw * u, u * roll))
            yield None
    yield from c._wait(0.15)
    point = start + skill.offset
    if press:
        point[2] += 6
    else:
        point += [-20 - frame.radius, 0, 8.0]
    skill.enter("EstablishContact")
    peak = 0.0
    direct = False
    stroke = 0.0
    for i in range(1400):
        tip = frame.tip()
        _, hand = load(c, key, "right")
        _, hit = load(c, target, "right")
        direct |= hit or any(c.contacts.hand_links(target, "left"))
        for e in c.contacts.between(key, target):
            if hand and c.touch["right"].opposed and np.linalg.norm(e.point_mm - tip) < 24:
                peak = max(peak, float(axis @ e.force_n))
                if peak > 0 and skill.stage != "Execute":
                    skill.enter("Execute")
        if direct or peak > a.get("limit_n", 12.0):
            raise ValueError("Blocked · 工具接触越界")
        stroke = max(
            stroke,
            c.mechanisms.state()["button"]["position_mm"]
            if press
            else float(axis @ (c.position(target) - start)),
        )
        if press and c.mechanisms.activations > count or not press and stroke >= 22:
            break
        delta = point - tip
        ahead = delta @ axis
        target_delta = delta - axis * ahead + axis * (ahead + (10 if press else 35))
        if ahead < (-9 if press else -34):
            break
        if not press and abs(delta[2]) > 2:
            target_delta[0] = 0
        goal += np.clip(target_delta * 0.12, -0.16, 0.16)
        servo(c, skill.solve(goal, yaw, roll))
        yield None
    skill.last.update(peak_n=peak, stroke_mm=stroke, direct=direct)
    skill.enter("Verify")
    skill.enter("Retreat")
    above = goal + [0, 0, 42]
    yield from skill.go(goal, above, 240, yaw, roll=roll)
    yield from c._wait(0.18)
    skill.pose = above
    if (
        not peak
        or direct
        or not c.grasp().stable
        or c.contacts.touching(key, target)
        or (press and (c.mechanisms.activations != count + 1 or c.mechanisms.pressed))
        or (not press and stroke < 10)
    ):
        raise ValueError("LostContact · 工具传力不足")
