"""Unit and counterfactual physics tests for ScenePhysicsPool."""

import time
import unittest

import mujoco as mj
import numpy as np
from lab_world import table
from physical_world import CATALOG
from scene_physics import ScenePhysicsPool
from wet_cell import WetCell


def _place_hand_finger_at(cell: WetCell, target_mm: np.ndarray, *, side: str = "right") -> None:
    """Position robot chassis so the chosen hand's closed fingertip cluster sits at target_mm."""
    # Close fingers into a tight cluster around the middle fingertip for clean contact testing.
    cell.hands[side].command_gap(0.008)
    am = cell.jmap.side(side)
    cell.d.qpos[am.hand.qpos] = cell.d.ctrl[am.hand.ctrl]
    mj.mj_forward(cell.m, cell.d)

    tip_gid = int(am.tips[2])  # middle finger elastomer
    cur_tip_mm = cell.d.geom_xpos[tip_gid] * 1000.0
    delta_mm = np.asarray(target_mm, dtype=np.float64) - cur_tip_mm
    cell.body_axes[0] += delta_mm[0]
    cell.body_axes[1] += delta_mm[1]
    cell.body_axes[3] += delta_mm[2]
    cell.mount()
    mj.mj_forward(cell.m, cell.d)
    # Sync arm velocities to zero after positioning so no spurious teleport impulse occurs.
    cell.d.qvel[:] = 0.0
    mj.mj_forward(cell.m, cell.d)


def _step_chassis_delta(cell: WetCell, pool: ScenePhysicsPool, delta_mm: np.ndarray) -> None:
    """Move the robot chassis smoothly by delta_mm for one 500 Hz tick and step pool + MuJoCo."""
    cell.body_axes[0] += float(delta_mm[0])
    cell.body_axes[1] += float(delta_mm[1])
    cell.body_axes[3] += float(delta_mm[2])
    cell.mount()
    mj.mj_step(cell.m, cell.d)
    pool.step(cell)


class ScenePhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = WetCell()
        cls.pool = ScenePhysicsPool(cls.c)

    def setUp(self):
        self.c.reset()
        self.pool.reset()

    def test_1_indexing_and_500hz_budget(self):
        pool = self.pool
        c = self.c

        self.assertGreaterEqual(len(pool.entities), 100)
        self.assertTrue(set(pool.entities).isdisjoint(CATALOG))
        for forbidden in ("room", "shirt", "pen", "puzzle", "g1", "station_a"):
            self.assertNotIn(forbidden, pool.entities)

        counts: dict[str, int] = {}
        for key, ent in pool.entities.items():
            counts[ent.kind] = counts.get(ent.kind, 0) + 1
            self.assertIn(
                ent.kind,
                {"drawer", "door", "sash", "lid", "dial", "switch", "movable"},
            )
            self.assertTrue(np.all(np.isfinite(ent.home_min_mm)), key)
            self.assertTrue(np.all(np.isfinite(ent.home_max_mm)), key)
            self.assertTrue(np.all(ent.home_max_mm >= ent.home_min_mm), key)
            self.assertTrue(np.all(np.isfinite(ent.handle_home_mm)), key)
            if ent.kind in ("drawer", "door", "sash", "lid"):
                self.assertGreater(ent.travel_mm, 1.0, key)
                self.assertAlmostEqual(float(np.linalg.norm(ent.axis)), 1.0, places=5, msg=key)

        self.assertGreaterEqual(counts.get("drawer", 0), 40)
        self.assertGreaterEqual(counts.get("door", 0), 15)
        self.assertGreaterEqual(counts.get("sash", 0), 1)
        self.assertGreaterEqual(counts.get("dial", 0), 2)
        self.assertGreaterEqual(counts.get("movable", 0), 29)

        # Warm up 10 ticks, then benchmark 500 ticks of ScenePhysicsPool.step().
        for _ in range(10):
            pool.step(c)
        t0 = time.perf_counter()
        for _ in range(500):
            pool.step(c)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 500.0
        print(f"ScenePhysicsPool indexed={len(pool.entities)} counts={counts} avg={avg_ms:.4f} ms/tick")
        self.assertLess(avg_ms, 0.15)
        self.assertEqual(len(pool.active_contacts), 0)

    def test_2_drawer_contact_vs_counterfactual(self):
        c = self.c
        pool = self.pool
        key = "case_1_top"
        ent = pool.entities[key]
        handle = ent.handle_home_mm.copy()
        axis = ent.axis.copy()

        # --- Positive contact trial: hook drawer handle and pull along +axis ---
        _place_hand_finger_at(c, handle)
        pool.step(c)  # prime previous geom positions without teleport velocity

        step_vec = axis * 0.4  # 200 mm/s at 500 Hz -> 200 mm over 500 ticks (~64% open)
        saw_contact = False
        max_hand_force = 0.0
        for _ in range(500):
            _step_chassis_delta(c, pool, step_vec)
            if any(ct.object_id == key for ct in pool.active_contacts):
                saw_contact = True
            f_mag = float(np.linalg.norm(pool.force_by_arm["right"]))
            max_hand_force = max(max_hand_force, f_mag)

        opened = c.world.objects[key].opened
        print(f"Drawer {key} pulled: opened={opened:.3f}, pos_mm={ent.pos_mm:.1f}, max_F={max_hand_force:.2f} N")
        self.assertTrue(saw_contact)
        self.assertGreater(max_hand_force, 0.5)
        self.assertGreater(opened, 0.3)
        self.assertIn(key, c.world.changed)

        # Verify LabWorld.catalog() reflects real live physical opening percentage.
        row = c.world.catalog(key)[0]
        self.assertIn("物理抽屉/门", row["state"])
        self.assertNotIn("静态背景", row["state"])

        # Verify contact_summary() is cleanly serializable.
        summary = pool.contact_summary()
        self.assertIsInstance(summary, list)
        if summary:
            self.assertIn("object_id", summary[0])
            self.assertIn("force_n", summary[0])

        # --- Counterfactual trial: exact same motion 60 mm off-handle ---
        c.reset()
        pool.reset()
        # Shift 60 mm in front of the drawer face along +axis AND ensure all fingertips stay >= 60 mm clear.
        am = c.jmap.side("right")
        c.hands["right"].command_gap(0.008)
        c.d.qpos[am.hand.qpos] = c.d.ctrl[am.hand.ctrl]
        mj.mj_forward(c.m, c.d)
        # Align closest fingertip point to be 60 mm in front of handle along +axis.
        tips_mm = c.d.geom_xpos[am.tips] * 1000.0
        proj = (tips_mm - handle) @ axis
        closest_tip_idx = int(np.argmin(proj))
        closest_tip = tips_mm[closest_tip_idx]
        target_for_closest = handle + axis * 60.0
        delta = target_for_closest - closest_tip
        c.body_axes[0] += delta[0]
        c.body_axes[1] += delta[1]
        c.body_axes[3] += delta[2]
        c.mount()
        c.d.qvel[:] = 0.0
        mj.mj_forward(c.m, c.d)
        pool.step(c)

        cf_contacts = 0
        for _ in range(500):
            _step_chassis_delta(c, pool, step_vec)
            cf_contacts += sum(1 for ct in pool.active_contacts if ct.object_id == key)

        self.assertEqual(ent.pos_mm, 0.0)
        self.assertEqual(c.world.objects[key].opened, 0.0)
        self.assertEqual(cf_contacts, 0)
        self.assertEqual(float(np.linalg.norm(pool.force_by_arm["right"])), 0.0)

    def test_3_movable_prop_contact_and_describe_nearby(self):
        c = self.c
        pool = self.pool
        key = "bench_beaker"
        ent = pool.entities[key]
        home_base = c.world.objects[key].home.copy()
        center = 0.5 * (ent.home_min_mm + ent.home_max_mm)

        # --- Counterfactual: sweep 70 mm above the beaker -> strictly stationary ---
        _place_hand_finger_at(c, np.array([center[0] - 80.0, center[1], ent.home_max_mm[2] + 70.0]))
        pool.step(c)
        for _ in range(250):
            _step_chassis_delta(c, pool, np.array([0.5, 0.0, 0.0]))
        np.testing.assert_allclose(c.world.objects[key].base, home_base, atol=1e-9)
        self.assertNotIn(key, c.world.changed)

        # --- Positive contact: push bench_beaker horizontally along +X ---
        c.reset()
        pool.reset()
        start_pt = np.array([ent.home_min_mm[0] - 8.0, center[1], center[2]])
        _place_hand_finger_at(c, start_pt)
        pool.step(c)
        saw_contact = False
        for _ in range(300):
            _step_chassis_delta(c, pool, np.array([0.4, 0.0, 0.0]))
            if any(ct.object_id == key for ct in pool.active_contacts):
                saw_contact = True

        disp = c.world.objects[key].base - home_base
        print(f"Movable {key} pushed: disp_mm={disp.round(2)}")
        self.assertTrue(saw_contact)
        self.assertGreater(float(disp[0]), 20.0)
        self.assertAlmostEqual(float(c.world.objects[key].base[2]), float(home_base[2]), places=2)
        self.assertIn(key, c.world.changed)

        # --- describe_nearby() accuracy near bench_beaker & at home (CATALOG + pool) ---
        nearby_beaker = pool.describe_nearby(c, radius_mm=1600.0, limit=18)
        self.assertTrue(nearby_beaker)
        by_id = {row["id"]: row for row in nearby_beaker}
        self.assertIn(key, by_id)
        row = by_id[key]
        live_min, live_max = pool.live_bounds(key)
        np.testing.assert_allclose(row["bbox_min_mm"], live_min, atol=0.15)
        np.testing.assert_allclose(row["bbox_max_mm"], live_max, atol=0.15)
        np.testing.assert_allclose(row["handle_mm"], pool.live_handle(key), atol=0.15)
        # Distances must be sorted ascending.
        dists = [r["distance_mm"] for r in nearby_beaker]
        self.assertEqual(dists, sorted(dists))

        # Check at reset that CATALOG objects (cube/jar/bottle) AND nearby pool props both appear.
        c.reset()
        pool.reset()
        nearby_home = pool.describe_nearby(c, radius_mm=1600.0, limit=18)
        home_ids = {r["id"] for r in nearby_home}
        self.assertIn("cube", home_ids)
        self.assertIn("measuring_set", home_ids)

    def test_4_switch_hysteresis_dial_and_wrench_isolation(self):
        c = self.c
        pool = self.pool

        # 1. Switch press hysteresis on entry wall button.
        sw_key = "entry"
        sw_ent = pool.entities[sw_key]
        sw_center = 0.5 * (sw_ent.home_min_mm + sw_ent.home_max_mm)
        initial_power = c.world.objects[sw_key].power

        # Add an external wrench on palm body to verify pool never stomps external wrenches.
        palm_b = c.jmap.side("right").palm_body
        c.d.xfrc_applied[palm_b, :3] = [0.0, 0.0, 1.25]

        _place_hand_finger_at(c, sw_center)
        for _ in range(15):
            mj.mj_step(c.m, c.d)
            pool.step(c)
        # Held for 15 ticks (>= 5) -> toggled ONCE (no chatter).
        self.assertNotEqual(c.world.objects[sw_key].power, initial_power)
        toggled_power = c.world.objects[sw_key].power

        # Move away to release hysteresis, then press again -> toggles back.
        _place_hand_finger_at(c, sw_center + np.array([0.0, 150.0, 0.0]))
        for _ in range(3):
            mj.mj_step(c.m, c.d)
            pool.step(c)
        self.assertFalse(sw_ent.latched)
        # External wrench on palm must be preserved after pool clears its own forces.
        np.testing.assert_allclose(c.d.xfrc_applied[palm_b, :3], [0.0, 0.0, 1.25], atol=1e-5)

        _place_hand_finger_at(c, sw_center)
        for _ in range(10):
            mj.mj_step(c.m, c.d)
            pool.step(c)
        self.assertEqual(c.world.objects[sw_key].power, initial_power)
        self.assertNotEqual(c.world.objects[sw_key].power, toggled_power)

        # 2. Dial rotation on stirrer knob via tangential swipe.
        c.reset()
        pool.reset()
        dial_key = "stirrer"
        dial_ent = pool.entities[dial_key]
        dial_center = 0.5 * (dial_ent.home_min_mm + dial_ent.home_max_mm)
        # Touch upper edge of knob (offset +Z) and swipe along +X to generate torque around -Y axis.
        _place_hand_finger_at(c, dial_center + np.array([-5.0, -5.0, 18.0]))
        pool.step(c)
        for _ in range(60):
            _step_chassis_delta(c, pool, np.array([0.3, 0.0, 0.0]))
        self.assertGreater(abs(c.world.objects[dial_key].dial), 5.0)
        self.assertIn("物理旋钮", c.world.catalog(dial_key)[0]["state"])

        # 3. Verify bounds coordinate transform matches table() for drawers.
        lo_cm, hi_cm = c.scene.bounds[c.scene.groups["aux_bench_1_top"]]
        p0, p1 = table(lo_cm), table(hi_cm)
        aux_ent = pool.entities["aux_bench_1_top"]
        np.testing.assert_allclose(aux_ent.home_min_mm, np.minimum(p0, p1), atol=1e-6)
        np.testing.assert_allclose(aux_ent.home_max_mm, np.maximum(p0, p1), atol=1e-6)

    def test_5_movable_pinch_grasp_lift_and_gravity_drop(self):
        c = self.c
        pool = self.pool
        key = "bench_cylinder_1"
        ent = pool.entities[key]
        home_base = c.world.objects[key].home.copy()
        center = 0.5 * (ent.home_min_mm + ent.home_max_mm)

        # Position open right hand centered on the cylinder so thumb and fingers straddle it.
        c.hands["right"].command_gap(0.044)
        am = c.jmap.side("right")
        c.d.qpos[am.hand.qpos] = c.d.ctrl[am.hand.ctrl]
        mj.mj_forward(c.m, c.d)
        delta = center - c.tcp
        c.body_axes[0] += delta[0]
        c.body_axes[1] += delta[1]
        c.body_axes[3] += delta[2]
        c.mount()
        c.d.qvel[:] = 0.0
        mj.mj_forward(c.m, c.d)
        pool.step(c)

        # Close fingers to make opposing thumb vs index/middle contact.
        c.hands["right"].command_gap(0.014)
        for _ in range(180):
            mj.mj_step(c.m, c.d)
            pool.step(c)
        self.assertEqual(ent.grasp_arm, "right")

        # Lift vertically by +100 mm while holding grasp.
        for _ in range(200):
            _step_chassis_delta(c, pool, np.array([0.0, 0.0, 0.5]))
        lifted_z = float(c.world.objects[key].base[2])
        self.assertGreater(lifted_z, float(home_base[2]) + 60.0)

        # Open fingers -> releases grasp and falls under gravity back onto home[2].
        c.hands["right"].command_gap(0.044)
        for _ in range(300):
            mj.mj_step(c.m, c.d)
            pool.step(c)
        self.assertIsNone(ent.grasp_arm)
        self.assertAlmostEqual(float(c.world.objects[key].base[2]), float(home_base[2]), places=1)


if __name__ == "__main__":
    unittest.main()
