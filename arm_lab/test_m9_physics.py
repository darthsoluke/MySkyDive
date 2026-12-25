"""Headless verification for M9 whole-lab physics: containment, prop-prop collisions, liquid pouring."""

import time
import unittest

import mujoco as mj
import numpy as np
from scene_physics import ScenePhysicsPool
from test_scene_physics import _place_hand_finger_at, _step_chassis_delta
from wet_cell import WetCell


class M9WholeLabPhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = WetCell()
        cls.pool = cls.c.scene_physics
        cls.addClassCleanup(cls.c.close)

    def setUp(self):
        self.c.reset()

    def test_1_dynamic_drawer_containment_and_carry(self):
        """A loose prop placed inside an open drawer rides along physically when the drawer moves."""
        c = self.c
        pool = self.pool
        drawer_key = "case_1_top"
        prop_key = "bench_beaker"
        d_ent = pool.entities[drawer_key]
        p_ent = pool.entities[prop_key]
        d_idx = pool._key_to_idx[drawer_key]
        p_idx = pool._key_to_idx[prop_key]

        # Open drawer physically to 160 mm along its pull axis.
        handle = d_ent.handle_home_mm.copy()
        axis = d_ent.axis.copy()
        _place_hand_finger_at(c, handle)
        pool.step(c)
        for _ in range(420):
            _step_chassis_delta(c, pool, axis * 0.4)
        self.assertGreater(d_ent.pos_mm, 120.0)

        # Place bench_beaker inside the open drawer's live interior and let it settle.
        dmin, dmax = pool.live_bounds(drawer_key)
        d_center = 0.5 * (dmin + dmax)
        p_obj = c.world.objects[prop_key]
        p_obj.detached = True
        p_obj.base = np.array([d_center[0], d_center[1], dmin[2] + 18.0], dtype=float)
        c.world.changed.add(prop_key)
        pool._sync_entity_aabb(p_idx, p_ent, c.world)
        pool._update_carrier(p_idx, p_ent, p_obj.base, c.world)
        self.assertEqual(p_ent.carrier_key, drawer_key)

        before_prop = c.world.position(prop_key).copy()
        before_drawer = float(d_ent.pos_mm)

        # Pull drawer further by another ~80 mm -> beaker MUST slide along with the drawer!
        live_handle = pool.live_handle(drawer_key)
        _place_hand_finger_at(c, live_handle)
        pool.step(c)
        for _ in range(250):
            _step_chassis_delta(c, pool, axis * 0.4)

        drawer_delta = float(d_ent.pos_mm) - before_drawer
        prop_delta = float(np.dot(c.world.position(prop_key) - before_prop, axis))
        self.assertGreater(drawer_delta, 40.0)
        self.assertAlmostEqual(prop_delta, drawer_delta, delta=2.0)

        # describe_nearby must expose dynamic `carrier` metadata.
        nearby = {r["id"]: r for r in pool.describe_nearby(c, radius_mm=2000.0, limit=50)}
        self.assertEqual(nearby[prop_key].get("carrier"), drawer_key)
        self.assertGreater(pool._entity_list[d_idx].pos_mm, before_drawer)

    def test_2_prop_to_prop_collision_momentum_transfer(self):
        """Pushing one loose movable prop into another physically knocks the second prop."""
        c = self.c
        pool = self.pool
        k1 = "bench_beaker"
        k2 = "bench_cylinder_1"
        e2 = pool.entities[k2]
        i1 = pool._key_to_idx[k1]
        i2 = pool._key_to_idx[k2]

        # Position k2 30 mm ahead of k1 along +X on the same bench surface.
        o1 = c.world.objects[k1]
        o2 = c.world.objects[k2]
        b1_min, b1_max = pool.live_bounds(k1)
        c1 = 0.5 * (b1_min + b1_max)
        o2.detached = True
        o2.base = np.array([float(b1_max[0]) + 42.0, float(c1[1]), float(o1.home[2])], dtype=float)
        c.world.changed.add(k2)
        pool._sync_entity_aabb(i2, e2, c.world)
        start_2 = o2.base.copy()

        # Push k1 along +X into k2.
        start_hand = np.array([float(b1_min[0]) - 8.0, float(c1[1]), float(c1[2])])
        _place_hand_finger_at(c, start_hand)
        pool.step(c)
        for _ in range(360):
            _step_chassis_delta(c, pool, np.array([0.45, 0.0, 0.0]))

        disp_1 = float(o1.base[0] - o1.home[0])
        disp_2 = float(o2.base[0] - start_2[0])
        self.assertGreater(disp_1, 40.0)
        self.assertGreater(disp_2, 20.0, f"Second prop was not knocked forward: {disp_2}")
        self.assertGreater(pool._live_min[i2][0], pool._live_min[i1][0])

    def test_3_tilt_driven_liquid_pouring_between_vessels(self):
        """Tilting a grasped liquid-bearing vessel pours liquid into a receiver vessel below."""
        c = self.c
        pool = self.pool
        # Find two liquid-bearing movables in the pool.
        liquid_keys = [e.key for e in pool._entity_list if e.kind == "movable" and e.has_liquid]
        self.assertGreaterEqual(len(liquid_keys), 2)
        src_key, dst_key = liquid_keys[0], liquid_keys[1]
        src_ent = pool.entities[src_key]
        dst_ent = pool.entities[dst_key]
        src_obj = c.world.objects[src_key]
        dst_obj = c.world.objects[dst_key]
        src_obj.liquid = 1.0
        dst_obj.liquid = 0.2

        # Grasp src_key with right hand.
        c.hands["right"].command_gap(0.044)
        am = c.jmap.side("right")
        c.d.qpos[am.hand.qpos] = c.d.ctrl[am.hand.ctrl]
        mj.mj_forward(c.m, c.d)
        center = 0.5 * (src_ent.home_min_mm + src_ent.home_max_mm)
        delta = center - c.tcp
        c.body_axes[0] += delta[0]
        c.body_axes[1] += delta[1]
        c.body_axes[3] += delta[2]
        c.mount()
        c.d.qvel[:] = 0.0
        mj.mj_forward(c.m, c.d)
        pool.step(c)
        c.hands["right"].command_gap(0.014)
        for _ in range(180):
            mj.mj_step(c.m, c.d)
            pool.step(c)
        self.assertEqual(src_ent.grasp_arm, "right")

        # Place receiver directly 110 mm below the grasped source vessel.
        src_now = c.world.position(src_key)
        dst_obj.detached = True
        dst_obj.base = np.array([src_now[0], src_now[1], src_now[2] - 110.0], dtype=float)
        c.world.changed.add(dst_key)
        pool._sync_entity_aabb(pool._key_to_idx[dst_key], dst_ent, c.world)

        # Upright: MUST NOT pour.
        for _ in range(40):
            mj.mj_step(c.m, c.d)
            pool.step(c)
        self.assertAlmostEqual(src_obj.liquid, 1.0, places=4)
        self.assertAlmostEqual(dst_obj.liquid, 0.2, places=4)

        # Tilt grasped vessel past 75 degrees (simulate wrist roll/pitch).
        # Rotate grasp_up_local reference by 80 deg relative to current TCP frame.
        R = c.d.site(pool._tcp_sites["right"]).xmat.reshape(3, 3)
        tilted_world_up = np.array([0.985, 0.0, 0.173], dtype=float)  # ~80 deg tilt
        src_ent.grasp_up_local = R.T @ tilted_world_up

        for _ in range(250):
            mj.mj_step(c.m, c.d)
            pool.step(c)

        self.assertLess(src_obj.liquid, 0.90)
        self.assertGreater(dst_obj.liquid, 0.30)
        # Conservation of liquid volume during pour.
        self.assertAlmostEqual(src_obj.liquid + dst_obj.liquid, 1.2, places=3)
        self.assertIsNotNone(pool.last_pour)
        self.assertEqual(pool.last_pour["source"], src_key)
        self.assertEqual(pool.last_pour["target"], dst_key)

    def test_4_500hz_budget_preserved(self):
        c = self.c
        pool = ScenePhysicsPool(c)
        for _ in range(10):
            pool.step(c)
        t0 = time.perf_counter()
        for _ in range(500):
            pool.step(c)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 500.0
        self.assertLess(avg_ms, 0.12)


if __name__ == "__main__":
    unittest.main()
