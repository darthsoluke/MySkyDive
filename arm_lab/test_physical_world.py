"""Model ownership, passive dynamics and causal support checks."""

import unittest

import mujoco as mj
import numpy as np
from physical_world import CATALOG, STATION
from wet_cell import WetCell


class PhysicalWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = WetCell()

    def setUp(self):
        self.c.reset()

    def test_rigid_and_passive_inventory(self):
        c = self.c
        m = c.m
        self.assertEqual(m.nu, 58)
        self.assertEqual(len(c.physical.entities), 26)
        self.assertEqual(set(CATALOG), set(c.physical.entities))
        free = {i for i in range(m.njnt) if m.jnt_type[i] == mj.mjtJoint.mjJNT_FREE}
        self.assertEqual(len(free), 20)
        mechanisms = set()
        for key, e in c.physical.entities.items():
            self.assertIn(key, c.scene.groups)
            self.assertTrue(e.geom_ids)
            self.assertFalse(set(e.joint_ids).intersection(m.actuator_trnid[:, 0]))
            self.assertTrue(all(m.body_mocapid[b] < 0 for b in e.body_ids))
            if e.kind == "free":
                self.assertEqual(len(e.joint_ids), 1)
                free.remove(e.joint_ids[0])
                group = c.jmap.free_body(m.body(e.body_ids[0]).name)
                self.assertEqual((len(group.qpos), len(group.qvel)), (7, 6))
            elif e.kind != "tray":
                mechanisms.add(e.kind)
                for j in e.joint_ids:
                    self.assertEqual(c.jmap.passive[m.joint(j).name], j)
        self.assertFalse(free)
        self.assertEqual(mechanisms, {"drawer", "door", "button", "dial", "trolley"})

    def test_open_cup(self):
        c = self.c
        body = c.d.body("cup_6")
        cap = c.jmap.free_body("cap_13")
        c.d.qpos[cap.qpos[:3]] = body.xpos + [0.004, 0, 0.095]
        c.d.qvel[cap.qvel] = 0
        mj.mj_forward(c.m, c.d)
        self.assertGreater(c.position("cap_13")[2] - c.position("cup_6")[2], 85)
        c.advance(600)
        xyz = c.position("cap_13") - c.position("cup_6")
        self.assertLess(np.linalg.norm(xyz[:2]), 8)
        self.assertAlmostEqual(xyz[2], 10, delta=0.25)
        edges = c.contacts.between("cup_6", "cap_13")
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0].geom_a, "cup_6")
        weight = c.m.body_mass[cap.body_id] * 9.81
        print("Lid on cup floor (N)", edges[0].force_n[2], "gravity", weight)
        self.assertAlmostEqual(edges[0].force_n[2], weight, delta=0.005)
        np.testing.assert_allclose(
            c.objects("cap_13")[0]["position_mm"], c.position("cap_13"), atol=0.01
        )

    def test_no_virtual_paths(self):
        c = self.c
        w = c.world
        w.begin_sweep(c, "right")
        self.assertFalse(set(w.push_targets) & set(CATALOG))
        before = c.d.qpos.copy()
        for key in CATALOG:
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    w.bind(key, c.tcp)
                with self.assertRaises(ValueError):
                    w.animate(c, key, "push")
                with self.assertRaises(ValueError):
                    w.detach(key)
                w.push_targets = [key]
                with self.assertRaises(ValueError):
                    w.sweep(c)
                w.push_targets = []
                w.carried = key
                with self.assertRaises(ValueError):
                    w.release(np.zeros(3))
                w.carried = None
                w.moving.add(key)
                with self.assertRaises(ValueError):
                    w.advance(c)
                w.moving.clear()
        self.assertIsNone(w.carried)
        np.testing.assert_array_equal(c.d.qpos, before)
        for key in STATION:
            with self.assertRaises(ValueError):
                next(c.room_pick(key))
            with self.assertRaises(ValueError):
                next(c.room_task({"op": "interact", "object": key, "action": "open"}))
        # Background non-physical drawers/doors must also refuse telekinetic open/close animations.
        for bg in ("case_1_top", "dry_bench_1_top", "aux_bench_1_top"):
            if bg in w.objects:
                self.assertNotIn("open", w.actions(bg))
                with self.assertRaises(ValueError):
                    next(c.room_task({"op": "interact", "object": bg, "action": "open"}))


if __name__ == "__main__":
    unittest.main()
