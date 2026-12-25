"""Read-only mechanism kinematics and travel-triggered device state."""

from math import degrees

import numpy as np

DRAWER = "dry_bench_4_top"
DOOR = "oven_2_door"
CART = "trolley"


class Articulated:
    def __init__(self, c):
        self.d = c.d
        self.drawer = c.d.joint("drawer_x")
        self.door = c.d.joint("door_z")
        self.button = c.d.joint("button_z")
        self.dial = c.d.joint("dial_z")
        self.travel = c.d.joint("travel")
        self.axles = c.d.joint("spin_0"), c.d.joint("spin_1")
        self.radius = float(c.m.geom("wheel0_-1").size[0])
        self.travel_limit = float(c.m.joint("drawer_x").range[1])
        self.angle_limit = float(c.m.joint("door_z").range[1])
        self.pressed = self.power = False
        self.activations = self.mechanism_revision = 0
        self._moving = 0
        self._bounds = []
        for key in (DRAWER, DOOR, CART):
            g = np.asarray(c.physical.entities[key].geom_ids)
            self._bounds.append((g, c.m.geom_aabb[g, :3], c.m.geom_aabb[g, 3:]))
        self._nav_position = self._positions()
        self._state_key = None

    def _positions(self):
        return float(self.drawer.qpos[0]), float(self.door.qpos[0]), float(self.travel.qpos[0])

    def update(self, c):
        stroke = self.button.qpos[0]
        previous = self.pressed
        if not self.pressed and stroke >= 0.005:
            self.power = not self.power
            self.activations += 1
            self.pressed = True
        elif self.pressed and stroke <= 0.0015:
            self.pressed = False

        # Do not churn the revision on steady-state wheel creep or while
        # a slider is moving continuously. Record both starts and stops.
        moving = 0
        for bit, joint, epsilon in (
            (1, self.drawer, 0.001),
            (2, self.door, 0.004),
            (4, self.travel, 0.001),
            (8, self.dial, 0.004),
            (16, self.button, 0.001),
        ):
            if abs(joint.qvel[0]) > (epsilon if self._moving & bit else 2 * epsilon):
                moving |= bit
        changed = self._moving ^ moving
        if changed or previous != self.pressed:
            self.mechanism_revision += 1
            c.discard_candidate("机构状态变化")
        self._moving = moving
        x, angle, y = self._positions()
        x0, a0, y0 = self._nav_position
        if changed & 7 or abs(x - x0) >= 0.001 or abs(angle - a0) >= 0.0015 or abs(y - y0) >= 0.001:
            self._nav_position = x, angle, y
            return True
        return False

    def footprints(self):
        """Current swept-part bounds in table mm, padded for update quantization."""
        bounds = []
        for g, centre, half in self._bounds:
            R = self.d.geom_xmat[g].reshape(-1, 3, 3)
            p = self.d.geom_xpos[g] + np.einsum("nij,nj->ni", R, centre)
            r = np.einsum("nij,nj->ni", abs(R), half)
            lo = (p - r).min(axis=0) * 1000 - 2
            hi = (p + r).max(axis=0) * 1000 + 2
            bounds.append((float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])))
        return bounds

    def observe(self, c):
        from mechanism_observer import inventory

        state = self.state().copy()
        for key, items in inventory(c).items():
            state[key] = dict(state.get(key, {}), contents=items)
        return state

    def state(self):
        x, angle, y = self._positions()
        key = (
            x,
            angle,
            y,
            self.drawer.qvel[0],
            self.door.qvel[0],
            self.travel.qvel[0],
            self.dial.qpos[0],
            self.dial.qvel[0],
            self.button.qpos[0],
            self.pressed,
            self.activations,
            self.axles[0].qpos[0],
            self.axles[1].qpos[0],
        )
        if key == self._state_key:
            return self._state
        self._state_key = key
        wheels = [-float(j.qpos[0]) * self.radius * 1000 for j in self.axles]
        error = max(abs(y * 1000 - s) for s in wheels)
        self._state = {
            DRAWER: {
                "position_mm": 1000 * x,
                "travel_mm": 1000 * self.travel_limit,
                "velocity_mm_s": float(self.drawer.qvel[0]) * 1000,
            },
            DOOR: {
                "angle_deg": degrees(angle),
                "travel_deg": degrees(self.angle_limit),
                "velocity_deg_s": degrees(self.door.qvel[0]),
            },
            "button": {
                "position_mm": float(self.button.qpos[0]) * 1000,
                "pressed": self.pressed,
                "power": self.power,
                "activations": self.activations,
            },
            "dial": {
                "angle_deg": degrees(self.dial.qpos[0]),
                "velocity_deg_s": degrees(self.dial.qvel[0]),
            },
            CART: {
                "position_mm": y * 1000,
                "velocity_mm_s": float(self.travel.qvel[0]) * 1000,
                "wheel_mm": wheels,
                "rolling_error_mm": error,
                "rolling_consistent": error <= 2.0,
            },
        }
        return self._state
