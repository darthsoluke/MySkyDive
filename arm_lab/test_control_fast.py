"""Use identical MuJoCo inputs for the reference and native computations."""

import ctypes as ct
import os
import unittest
from unittest.mock import patch

import control_fast as cf
import mujoco as mj
import numpy as np
from collision_guard import CollisionGuard, ContactPermission
from contact_graph import ContactGraph
from mobility import BASE
from tactile import Tactile
from wet_cell import WetCell
from whole_body_control import WholeBodyController


class Differential(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, MSD_CONTROL_BACKEND="native"):
            cls.cell = WetCell()
        cls.addClassCleanup(cls.cell.close)
        print(cls.cell.fast.info)

    def setUp(self):
        self.c = self.cell
        self.c.reset()
        self.error = 0.0

    def compare(self, a, b):
        self.error = max(self.error, float(np.max(np.abs(np.asarray(a) - b), initial=0.0)))
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12, equal_nan=False)

    def tearDown(self):
        print(self._testMethodName, "max absolute error", self.error)

    def test_abi(self):
        c = self.c
        lib = c.fast.lib
        self.assertEqual(lib.msd_control_abi_version(), cf.ABI)
        ptr = cf.Ptr()
        self.assertEqual(lib.msd_control_create(cf.Config(0, 1, 1), ct.byref(ptr)), 1)
        self.assertFalse(ptr)
        with self.assertRaises(ValueError):
            cf.indices(np.array([2**32]))
        src = c.touch.fast.src
        dst = c.touch.fast.dst
        other = cf.ControlContext(c.m.ngeom, 1)
        self.assertEqual(lib.msd_contacts_step(other.ptr, src, dst), 2)
        other.reset()
        other.close()
        other.close()
        with self.assertRaises(ValueError):
            other.reset()
        stride = src.slots[0].stride_bytes
        src.slots[0].stride_bytes = 1
        self.assertEqual(lib.msd_contacts_step(c.fast.ptr, src, dst), 1)
        src.slots[0].stride_bytes = stride
        with patch.dict(os.environ, MSD_CONTROL_BACKEND="python"):
            py = WetCell()
            self.assertIsNone(py.fast)
            py.close()

    def test_touch_graph(self):
        c = self.c
        with patch.object(c, "fast", None):
            touch = Tactile(c)
            touch.update(c)
        with patch.object(c, "touch", touch):
            graph = ContactGraph(c)
        c.start([{"op": "pick", "object": "bottle"}])
        counts = set()
        for tick in range(5000):
            c.step_control()
            touch.update(c)
            with patch.object(c, "touch", touch):
                graph.update(c)
            self.assertEqual(graph.contact_revision, c.contacts.contact_revision)
            self.assertEqual(graph._birth, c.contacts._birth)
            counts.add((c.d.ncon, c.d.nefc))
            for side, h in touch.items():
                t = c.touch[side]
                self.assertEqual(
                    (h.key, h.opposed, h.ticks, h.points), (t.key, t.opposed, t.ticks, t.points)
                )
                self.assertEqual(h.risk >= 0.6, t.risk >= 0.6)
                if tick % 19 == 0 or not c.busy:
                    for key in (
                        "raw",
                        "wrench",
                        "components",
                        "centre",
                        "xyz",
                        "support",
                        "force",
                        "tangent",
                        "slip_speed",
                        "risk",
                        "torque",
                        "rotation",
                    ):
                        self.compare(getattr(h, key), getattr(t, key))
            if not c.busy:
                break
        self.assertGreater(len(counts), 1)
        self.assertEqual(c.held, "bottle", c.error)
        # Scalar MuJoCo ground truth for the summed contact wrench.
        force = np.zeros(3)
        wrench = np.empty(6)
        for j, pt in enumerate(c.d.contact):
            a, b = pt.geom
            if c._geom_item.get(a) == "bottle":
                sgn = -1
            elif c._geom_item.get(b) == "bottle":
                sgn = 1
            else:
                continue
            mj.mj_contactForce(c.m, c.d, j, wrench)
            force += sgn * (wrench[:3] @ pt.frame.reshape(3, 3))
        np.testing.assert_allclose(c.touch["right"].xyz.sum(0), force, rtol=0, atol=1e-9)

    def test_wbc(self):
        c = self.c
        with patch.object(c, "fast", None):
            ref = WholeBodyController(c)
        rng = np.random.default_rng(618)
        for _ in range(40):
            c.wbc.reset()
            ref.reset()
            base = c.body_axes.copy()
            base[:5] += rng.normal(0, 0.0001, 5)
            targets = {s: c.wbc.pose(c, s) + rng.normal(0, 0.00001, 6) for s in ("right", "left")}
            for _ in range(3):
                before = c.d.ctrl.copy()
                ref.step(c, targets, base)
                ctrl = c.d.ctrl.copy()
                c.d.ctrl[:] = before
                c.wbc.step(c, targets, base)
                self.compare(c.d.ctrl, ctrl)
                self.compare(c.wbc.velocity, ref.velocity)
                for target in targets.values():
                    target[:3] += rng.normal(0, 0.00001, 3)
        f = c.wbc.fast
        f.params[20] = -1e5
        self.assertEqual(c.fast.lib.msd_wbc_step(c.fast.ptr, f.src, f.dst), 4)
        f.params[20] = c.wbc.reg[0, 0]
        f.src.n = 1
        f.rows[0] = 0
        f.rows[0, 19] = 1
        self.assertEqual(c.fast.lib.msd_wbc_step(c.fast.ptr, f.src, f.dst), 5)
        f.params[0] = np.nan
        self.assertEqual(c.fast.lib.msd_wbc_step(c.fast.ptr, f.src, f.dst), 3)

    def test_collision(self):
        c = self.c
        native = c.collision
        with patch.object(c, "fast", None):
            ref = CollisionGuard(c)
        rng = np.random.default_rng(314)
        for x in [0, -1810, 0, *rng.uniform(-1900, 300, 16)]:
            c.body_axes[0] = x
            c.mount()
            mj.mj_forward(c.m, c.d)
            for guard in (ref, native):
                guard._pairs(c)
                guard._boxes(c.d)
            np.testing.assert_array_equal(native.local_scene, ref.local_scene)
            self.compare(native.mid[native.dynamic], ref.mid[ref.dynamic])
            self.compare(native.ext[native.dynamic], ref.ext[ref.dynamic])
            np.testing.assert_array_equal(
                native._candidates(*native.pairs[None], native.window),
                ref._candidates(*ref.pairs[None], ref.window),
            )
        c.body_axes[:5] = [*([-1810., -278.] - BASE), -90, 180, 25]
        c.mount()
        mj.mj_forward(c.m, c.d)
        permit = ContactPermission(
            "right",
            ("right_index_DP",),
            "dry_bench_4_top",
            "handle",
            (1.0, 0.0, 0.0),
            8.0,
            c.seq + 5,
        )
        for guard in (ref, native):
            guard.authorize(c, permit)
            guard._pairs(c)
        np.testing.assert_array_equal(native.pairs["right"], ref.pairs["right"])
        c.seq += 6
        for guard in (ref, native):
            guard.validate_contacts(c)
            self.assertFalse(guard.allowed)

    def test_all_contact_dimensions(self):
        c = self.c
        src, dst = cf.Frame(), cf.Frame()
        src.n, src.m = 4, 14
        dims = np.array([1, 3, 4, 6], np.int32)
        addr = np.array([0, 1, 4, 8], np.int32)
        # Strides here deliberately differ from MuJoCo's packed contact records.
        geom = np.tile(np.array([0, 1, 0], np.int32), (4, 1))[:, :2]
        points = np.zeros((4, 4))[:, :3]
        frames = np.tile(np.eye(3).ravel(), (8, 1))[::2]
        src.bind(0, geom, dims, addr, points, frames, rows=True)
        mask = np.zeros(c.m.ngeom, np.uint8)
        mask[1] = 1
        twist = np.arange(1.0, 7.0)
        src.bind(
            5,
            mask,
            np.eye(3),
            np.zeros(3),
            np.zeros(3),
            twist,
            np.array([0.002, 1.0, 1.0]),
            np.zeros(14),
            np.ones(14),
            np.full((14, 4), 0.5),
        )
        vel, aref = np.zeros(14), np.zeros(14)
        dst.bind(0, vel, aref)
        call = c.fast.lib.msd_motion_bias
        self.assertEqual(call(c.fast.ptr, src, dst), 0)
        expected = np.concatenate([twist[:n] for n in dims])
        self.compare(vel, expected)
        self.compare(aref, 1 - 0.5 * expected)
        addr[-1] = 9
        self.assertEqual(call(c.fast.ptr, src, dst), 1)

    def test_collision_rejection(self):
        c = self.c
        with patch.object(c, "fast", None):
            ref = CollisionGuard(c)
        c.body_axes[:5] = [*([-1810., -278.] - BASE), -90, 180, 25]
        c.mount()
        mj.mj_forward(c.m, c.d)
        q = c.wbc.solve(c, "right", np.array([-2492.0, -107.0, 25.0, 0.0, 0.0, -90.0]))
        for guard in (ref, c.collision):
            with self.assertRaises(ValueError):
                guard.check(c, "right", q)

    def test_motion_bias(self):
        c = self.c
        c.start([{"op": "pick", "object": "bottle"}])
        while c.busy:
            c.step_control()
        self.assertEqual(c.held, "bottle")
        d = c.d
        for yaw in (0, 0.001):
            prev = c.shift.copy()
            rot = c.shoulder_rotation
            c.body_axes[:3] += [0.01, 0.005, yaw]
            c.mount()
            mj.mj_step1(c.m, d)
            v, a = d.efc_vel.copy(), d.efc_aref.copy()
            with patch.object(mj, "mj_step1"), patch.object(mj, "mj_step2"):
                with patch.object(c, "_bias", None):
                    c._moving_step(prev, rot)
                expected = d.efc_vel.copy(), d.efc_aref.copy()
                d.efc_vel[:] = v
                d.efc_aref[:] = a
                c._moving_step(prev, rot)
            self.assertTrue(np.any(expected[0] != v))
            self.compare(d.efc_vel, expected[0])
            self.compare(d.efc_aref, expected[1])
            mj.mj_step2(c.m, d)


if __name__ == "__main__":
    unittest.main()
