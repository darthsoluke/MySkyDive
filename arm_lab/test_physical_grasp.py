"""Independent seeded tests with a free body, randomized before the first motion."""

import unittest

import mujoco as mj
import numpy as np
from wet_cell import ITEMS, WetCell


def trial(c, key, side, offset, yaw, mass_scale, friction_scale, hold=250):
    body = ITEMS[key].body
    gid = c.m.body(body).id
    mat = c.m.geom_bodyid == gid
    mass = c.m.body_mass[gid]
    inertia = c.m.body_inertia[gid].copy()
    friction = c.m.geom_friction[mat].copy()
    c.m.body_mass[gid] = mass * mass_scale
    c.m.body_inertia[gid] = inertia * mass_scale
    c.m.geom_friction[mat] = friction * friction_scale
    try:
        mj.mj_setConst(c.m, c.d)
        c.reset()
        obj = c.jmap.free_body(body)
        xyz = c.position(key).copy()
        if side == "left":
            xyz[0] = 1000 * (c.m.body("r1").pos[0] + c.m.body("aux_r1").pos[0]) - xyz[0]
        xyz[:2] += offset
        a = np.radians(yaw) * 0.5
        c.d.qpos[obj.qpos] = np.r_[xyz * 0.001, np.cos(a), 0.0, 0.0, np.sin(a)]
        mj.mj_forward(c.m, c.d)
        c.start([{"op": "pick", "arm": side, "object": key}])
        for _ in range(350):
            if not c.busy:
                break
            c.advance(8)
        if c.busy or c.error:
            return False, 180.0, c.error or "timeout"
        loads = []
        for _ in range(hold):
            c.step_control()
            if c.world.carried or c.held != key or c.error:
                return False, 180.0, c.error or "lost"
            loads.append(c.touch[side].support)
        tilt = np.degrees(np.arccos(np.clip(c.bodies[key].xmat[8], -1, 1)))
        ratio = np.mean(loads[-100:]) / (mass * mass_scale * 9.81)
        ok = (
            c.position(key)[2] - xyz[2] > 70
            and c.grasp().stable
            and abs(ratio - 1) < 0.05
            and c.contact_count >= 3
        )
        return bool(ok), tilt, round(float(ratio), 3)
    finally:
        c.m.body_mass[gid] = mass
        c.m.body_inertia[gid] = inertia
        c.m.geom_friction[mat] = friction


class PhysicalGrasp(unittest.TestCase):
    def test_randomized(self):
        rng = np.random.default_rng(972135)
        c = WetCell()
        angles = []
        for i in range(100):
            key = ("bottle", "jar", "cube")[i % 3]
            side = ("left", "right")[i % 2]
            offset = rng.uniform(-10, 10, 2)
            yaw = rng.uniform(-15, 15)
            ok, angle, info = trial(
                c, key, side, offset, yaw, rng.uniform(0.9, 1.1), rng.uniform(0.85, 1.15)
            )
            if ok:
                angles.append(angle)
            if not ok or angle > 5:
                print(i, key, side, yaw, info, angle, flush=True)
        print(
            "100 trials, supported",
            len(angles),
            "P95 degrees",
            np.percentile(angles, 95),
            flush=True,
        )
        self.assertGreaterEqual(len(angles), 95)
        self.assertLessEqual(np.percentile(angles, 95), 5)

    def test_precision_and_interrupted_lift(self):
        c = WetCell()
        c.start([{"op": "pick", "strategy": "precision", "object": "cube"}])
        for _ in range(3000):
            if c.gripper.phase == "Lift" and c.position("cube")[2] > 100:
                break
            c.step_control()
        self.assertEqual(c.gripper.phase, "Lift")
        self.assertEqual(c.gripper.strategy, "precision")
        c.stop()
        c.advance(400)
        self.assertTrue(c.grasp().right.stable)
        self.assertEqual(c.grasp().right.phase, "Maintain")
        self.assertEqual(c.grasp().owners, ("right",))

    def test_long_hold(self):
        c = WetCell()
        ok, angle, info = trial(c, "bottle", "right", [0.0, 0.0], 0, 1, 1, 15000)
        self.assertTrue(ok, (angle, info))
        self.assertNotIn("grasp_lost", [e.kind for e in c.drain_events()])


if __name__ == "__main__":
    unittest.main()
