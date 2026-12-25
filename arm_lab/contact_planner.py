"""Dry station stances and local contact frames. All distances are millimetres."""

import numpy as np
from articulated import CART, DOOR, DRAWER
from free_motion import _smooth
from mobility import BASE, _Floor
from sharpa_control import pinch

MECHANISMS = {DRAWER: "handle", DOOR: "pull", "button": "pushbutton", "dial": "fin", CART: "bumper"}
TOOLS = ("marker", "rod_14", "fork_15")
CONTAINERS = ("cup_6", "cup_7", "dish_10", "cylinder_8", "cylinder_9", DRAWER)
OPS = (
    "approach_contact",
    "compliant_move",
    "apply_wrench",
    "slide",
    "rotate",
    "insert",
    "support",
    "tool_use",
)
DOCKS = {
    DRAWER: (-1810, -278, -90, 180, 25),
    DOOR: (-1970, 337, -90, 550, 0),
    "button": (-2100, -123, -90, 400, 0),
    "dial": (-2100, -8, -90, 400, 0),
    CART: (-2100, -1510, -90, 390, 0),
}


def finger():
    q = pinch(14)
    q[5:9] = np.radians([27, 0, 15, 4])
    return q


def stance(c, key):
    if key in DOCKS:
        return DOCKS[key]
    if key == "marker":
        return (-1810, -278, -90, 350, 35)
    x, y, _ = c.position(key)
    if y > 0:
        if key == "fork_15":
            return (-2130, 150, -60, 480, 55)
        if key == "cap_13":
            return (-2120, y - 330, -75, 400, 10)
        if key == "mass_12":
            return (-2130, 0, -60, 400, 0)
        return (-2130, 60, -60, 400, 50)
    if key == "mass_11":
        return (-2190, -570, -60, 400, 40)
    if x < -2950:
        return (-2190, y - 110, -60, 400, 25)
    return (-2190, y - 213, -90, 400, 25)


def servo(c, q, side="right"):
    c.guard.joints(q)
    c.d.ctrl[c.jmap.side(side).arm.ctrl] = q


def blend(c, q, side="right", pose=None, minimum=180):
    arm = c.jmap.side(side).arm
    start = c.d.ctrl[arm.ctrl]
    hand = c.hands[side]
    initial = hand.ctrl
    count = max(minimum, int(max(abs(q - start)) * 180))
    for i in range(count):
        u = _smooth((i + 1) / count)
        servo(c, start + (q - start) * u, side)
        if pose is not None:
            hand.ctrl = initial + (pose - initial) * u
        yield None


def dock(c, key):
    x, y, yaw, h, w = stance(c, key)
    if np.max(abs(c.body_axes[:5] - [x - BASE[0], y - BASE[1], yaw, h, w])) < 0.05:
        return
    if c.held or c.support is not None:
        raise ValueError("持物或支撑期间不可自动换站")
    if np.linalg.norm(BASE + c.body_axes[:2] - [x, y]) < 1 and abs(c.body_axes[2] - yaw) < 0.01:
        yield {"op": "body", "lift": float(h), "waist": float(w)}
        yield from c._wait(0.12)
        return
    route = yield from c.solve_motion(
        _Floor(c.obstacles, BASE + c.body_axes[:2]).route, np.array([x, y])
    )
    if not route:
        raise ValueError("工作站不可达")
    yield from blend(c, np.array([1, -0.72, -1, 1.6, -1, -2, 3.0]))
    yield from blend(c, np.array([1, -0.72, -1, 1.6, -1, -2, 3.0]), "left")
    if key == DOOR:
        yield {"op": "body", "lift": 550.0}
    yield from c._dock(route, yaw, h, w)
    yield from c._wait(0.1)
