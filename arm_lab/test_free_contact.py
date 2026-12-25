"""Tests for pose-free dual-arm contact primitives, distal leases, and allow_contact."""

import types
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np
from collision_guard import CollisionGuard
from execution import ExecutionCommand
from free_contact import _measured_force
from test_whole_body_control import steer
from wet_cell import WetCell


def run(c, actions, max_ticks=12000, expect=True):
    c.start(list(actions))
    for _ in range(max_ticks):
        if not c.busy:
            break
        c.step_control()
    if c.busy or bool(c.error) == expect:
        raise AssertionError((actions, c.error, c.status, c.primitive.stage, c.primitive.last))
    return c.primitive.last


class FreeContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = WetCell()
        cls.addClassCleanup(cls.c.close)

    def setUp(self):
        self.c.reset()

    def test_approach_contact_both_arms_and_empty_air(self):
        c = self.c
        for arm in ("right", "left"):
            with self.subTest(arm=arm, mode="table"):
                c.reset()
                base_before = c.body_axes.copy()
                last = run(
                    c,
                    [
                        {
                            "op": "approach_contact",
                            "arm": arm,
                            "direction": [0.0, 0.0, -1.0],
                            "max_distance_mm": 200.0,
                            "speed_mm_s": 55.0,
                            "force_n": 1.2,
                            "limit_n": 20.0,
                        }
                    ],
                )
                np.testing.assert_array_equal(c.body_axes, base_before)
                self.assertEqual(c.primitive.stage, "Complete")
                self.assertEqual(last["op"], "approach_contact")
                self.assertEqual(last["arm"], arm)
                self.assertIsNone(last["object"])
                self.assertGreater(last["peak_n"], 0.5)
                self.assertGreater(last["travel_mm"], 50.0)
                self.assertEqual(last["contacted"], "table")
                self.assertEqual(len(last["contact_point_mm"]), 3)
                self.assertFalse(c.collision.allowed)
                self.assertFalse(c.collision._distal_leases)

                # Follow up with pose-free apply_wrench on the contacted table.
                wrench_last = run(
                    c,
                    [
                        {
                            "op": "apply_wrench",
                            "arm": arm,
                            "direction": [0.0, 0.0, -1.0],
                            "force_n": 3.0,
                            "duration_s": 0.2,
                            "limit_n": 22.0,
                            "max_travel_mm": 40.0,
                        }
                    ],
                )
                self.assertEqual(c.primitive.stage, "Complete")
                self.assertEqual(wrench_last["arm"], arm)
                self.assertGreater(wrench_last["peak_n"], 1.0)
                self.assertGreaterEqual(wrench_last["held_s"], 0.19)
                self.assertEqual(wrench_last["contacted"], "table")
                self.assertFalse(c.collision.allowed)

            with self.subTest(arm=arm, mode="empty_air"):
                c.reset()
                last = run(
                    c,
                    [
                        {
                            "op": "approach_contact",
                            "arm": arm,
                            "direction": [0.0, 0.0, 1.0],
                            "max_distance_mm": 40.0,
                            "speed_mm_s": 60.0,
                            "force_n": 0.8,
                            "limit_n": 18.0,
                        }
                    ],
                    expect=False,
                )
                self.assertEqual(c.primitive.stage, "LostContact", c.error)
                self.assertIn("LostContact", c.error)
                self.assertIsNone(last["contacted"])
                self.assertFalse(c.collision.allowed)
                self.assertFalse(c.collision._distal_leases)

    def test_compliant_move_both_arms_and_overforce_braking(self):
        c = self.c
        for arm, direction in (
            ("right", [0.8, -0.5, 0.3]),
            ("left", [-0.8, -0.5, 0.3]),
        ):
            with self.subTest(arm=arm, mode="free_3d"):
                c.reset()
                start = c.wbc.pose(c, arm)[:3].copy()
                axis = np.asarray(direction, float)
                axis /= np.linalg.norm(axis)
                last = run(
                    c,
                    [
                        {
                            "op": "compliant_move",
                            "arm": arm,
                            "direction": direction,
                            "distance_mm": 50.0,
                            "speed_mm_s": 60.0,
                            "limit_n": 20.0,
                            "stiffness": 550.0,
                        }
                    ],
                )
                end = c.wbc.pose(c, arm)[:3].copy()
                self.assertEqual(c.primitive.stage, "Complete")
                self.assertEqual(last["arm"], arm)
                self.assertAlmostEqual(last["travel_mm"], 50.0, delta=0.5)
                np.testing.assert_allclose(end - start, axis * 50.0, atol=2.5)
                self.assertEqual(len(last["final_tcp_mm"]), 3)
                self.assertFalse(c.collision.allowed)

            with self.subTest(arm=arm, mode="overforce_brake"):
                c.reset()
                last = run(
                    c,
                    [
                        {
                            "op": "compliant_move",
                            "arm": arm,
                            "direction": [0.0, 0.0, -1.0],
                            "distance_mm": 180.0,
                            "speed_mm_s": 55.0,
                            "limit_n": 3.0,
                        }
                    ],
                    expect=False,
                )
                self.assertEqual(c.primitive.stage, "Blocked", c.error)
                self.assertIn("Blocked", c.error)
                self.assertGreater(last["peak_n"], 3.0)
                self.assertFalse(c.collision.allowed)
                self.assertFalse(c.collision._distal_leases)

    def test_reach_move_allow_contact_safety_and_revocation(self):
        c = self.c
        # Default allow_contact=False still rejects distal table/bottle contact.
        self.assertFalse(
            c.submit(
                ExecutionCommand(
                    ({"op": "reach", "x": 0.0, "y": -45.0, "z": 10.0},), c.epoch + 1
                )
            ).accepted
        )
        bpos = c.position("bottle")
        self.assertFalse(
            c.submit(
                ExecutionCommand(
                    (
                        {
                            "op": "move",
                            "arm": "right",
                            "x": float(bpos[0] + 20.0),
                            "y": float(bpos[1]),
                            "z": float(bpos[2] + 20.0),
                        },
                    ),
                    c.epoch + 1,
                )
            ).accepted
        )

        # Invalid allow_contact / limit_n values are rejected.
        for bad in (
            {"op": "reach", "x": 0.0, "y": -45.0, "z": 120.0, "allow_contact": "yes"},
            {"op": "reach", "x": 0.0, "y": -45.0, "z": 120.0, "limit_n": 0},
            {"op": "reach", "x": 0.0, "y": -45.0, "z": 120.0, "limit_n": 45.0},
            {"op": "reach", "x": 0.0, "y": -45.0, "z": 120.0, "limit_n": True},
            {"op": "wait", "seconds": 0.1, "allow_contact": True},
        ):
            self.assertFalse(c.submit(ExecutionCommand((bad,), c.epoch + 1)).accepted, bad)

        # Right ReachSkill (no arm field) with allow_contact=True touches table & revokes lease.
        run(
            c,
            [
                {
                    "op": "reach",
                    "x": 0.0,
                    "y": -45.0,
                    "z": 10.0,
                    "allow_contact": True,
                    "limit_n": 20.0,
                }
            ],
        )
        self.assertLess(c.tcp[2], 15.0)
        self.assertFalse(c.collision.allowed)
        self.assertFalse(c.collision._distal_leases)

        # Left ArmChannel reach with allow_contact=True touches table & revokes lease.
        c.reset()
        run(
            c,
            [
                {
                    "op": "reach",
                    "arm": "left",
                    "x": 565.9,
                    "y": -34.0,
                    "z": 10.0,
                    "allow_contact": True,
                    "limit_n": 20.0,
                }
            ],
        )
        self.assertLess(c.wbc.pose(c, "left")[2], 15.0)
        self.assertFalse(c.collision.allowed)
        self.assertFalse(c.collision._distal_leases)

        # Right ArmChannel move with allow_contact=True touches bottle & revokes lease.
        c.reset()
        bpos = c.position("bottle")
        run(
            c,
            [
                {
                    "op": "move",
                    "arm": "right",
                    "x": float(bpos[0] + 20.0),
                    "y": float(bpos[1]),
                    "z": float(bpos[2] + 20.0),
                    "allow_contact": True,
                    "limit_n": 20.0,
                }
            ],
        )
        self.assertFalse(c.collision.allowed)
        self.assertFalse(c.collision._distal_leases)

        # Torso and arm-to-arm collision barriers remain strictly active with allow_contact=True.
        c.reset()
        c.collision._pairs(c)
        c.collision._boxes(c.d)
        torso_mm = c.collision.mid[c.collision.torso] * 1000
        self.assertFalse(
            c.submit(
                ExecutionCommand(
                    (
                        {
                            "op": "reach",
                            "arm": "right",
                            "x": float(torso_mm[0]),
                            "y": float(torso_mm[1] - 60.0),
                            "z": float(torso_mm[2]),
                            "allow_contact": True,
                        },
                    ),
                    c.epoch + 1,
                )
            ).accepted
        )
        run(c, [{"op": "reach", "arm": "left", "x": 260.0, "y": -45.0, "z": 155.0}])
        self.assertFalse(
            c.submit(
                ExecutionCommand(
                    (
                        {
                            "op": "reach",
                            "arm": "right",
                            "x": 255.0,
                            "y": -45.0,
                            "z": 155.0,
                            "allow_contact": True,
                        },
                    ),
                    c.epoch + 1,
                )
            ).accepted
        )

        # Stopping mid-motion revokes distal lease cleanly (both MoveSkill and ArmChannel).
        for action in (
            {
                "op": "reach",
                "x": 0.0,
                "y": -45.0,
                "z": 12.0,
                "duration": 2.0,
                "allow_contact": True,
                "limit_n": 18.0,
            },
            {
                "op": "reach",
                "arm": "right",
                "x": 0.0,
                "y": -45.0,
                "z": 12.0,
                "duration": 2.0,
                "allow_contact": True,
                "limit_n": 18.0,
            },
        ):
            c.reset()
            c.start([action])
            c.advance(40)
            self.assertIn("right", c.collision._distal_leases)
            self.assertTrue(steer(c, "stop").accepted)
            c.advance(2)
            self.assertFalse(c.collision.allowed)
            self.assertFalse(c.collision._distal_leases)

        # Per-arm steered cancel also revokes distal lease.
        c.reset()
        self.assertTrue(
            steer(
                c,
                "reach",
                arm="left",
                x=565.9,
                y=-34.0,
                z=20.0,
                duration=2.0,
                allow_contact=True,
                limit_n=18.0,
            ).accepted
        )
        c.advance(30)
        self.assertIn("left", c.collision._distal_leases)
        self.assertTrue(steer(c, "cancel", arm="left").accepted)
        self.assertFalse(c.collision.allowed)
        self.assertFalse(c.collision._distal_leases)

    def test_distal_lease_scene_physics_and_native_python_parity(self):
        c = self.c
        native = c.collision
        with patch.object(c, "fast", None):
            ref = CollisionGuard(c)

        # Parity across single-arm, dual-arm distal leases, revocation, and expiry.
        for leases in (
            [("right", 18.0, 25)],
            [("left", 15.0, 25)],
            [("right", 18.0, 25), ("left", 15.0, 25)],
        ):
            for guard in (ref, native):
                for s in ("right", "left"):
                    guard.allow(c, s, None)
                for side, limit_n, dt_ticks in leases:
                    guard.allow_distal(c, side, limit_n=limit_n, expires_tick=c.seq + dt_ticks)
                guard._pairs(c)
                guard._boxes(c.d)
            for key in ("right", "left", None):
                np.testing.assert_array_equal(native.pairs[key], ref.pairs[key])
            np.testing.assert_array_equal(native.window, ref.window)
            np.testing.assert_array_equal(
                native._candidates(*native.pairs[None], native.window),
                ref._candidates(*ref.pairs[None], ref.window),
            )
            # Verify upper-arm/forearm/shoulder links, torso, and arm-arm remain active.
            for side, _, _ in leases:
                opp = "left" if side == "right" else "right"
                a, b = native.pairs[side]
                non_hand_arm = np.setdiff1d(native.gids[side], native._hand_ids[side])
                self.assertTrue(np.isin(non_hand_arm, a[b == 0]).all())
                self.assertTrue(np.isin(native.gids[side], a[b == native.torso]).all())
                self.assertTrue(np.isin(native.gids[opp], b).all())
                self.assertFalse(
                    (np.isin(a, native._hand_ids[side]) & np.isin(b, native.scene)).any()
                )

        # Auto-expiry in validate_contacts.
        c.seq += 30
        for guard in (ref, native):
            guard.validate_contacts(c)
            self.assertFalse(guard.allowed)
            self.assertFalse(guard._distal_leases)

        # Optional scene_physics.force_by_arm integration in both _measured_force & validate_contacts.
        c.reset()
        orig_scene_physics = getattr(c, "scene_physics", None)
        c.scene_physics = types.SimpleNamespace(
            force_by_arm={"right": np.array([0.0, 0.0, 8.0])},
            active_contacts=[
                types.SimpleNamespace(
                    arm="right", object_id="mock_switch", force_n=(0.0, 0.0, -8.0)
                )
            ],
        )
        try:
            f = _measured_force(c, "right")
            np.testing.assert_allclose(f, [0.0, 0.0, -8.0], atol=1e-6)
            native.allow_distal(c, "right", limit_n=5.0, expires_tick=c.seq + 50)
            with self.assertRaisesRegex(ValueError, "Blocked · 自由接触超力"):
                native.validate_contacts(c)
            self.assertFalse(native.allowed)
            self.assertFalse(native._distal_leases)
        finally:
            if orig_scene_physics is None:
                delattr(c, "scene_physics")
            else:
                c.scene_physics = orig_scene_physics

        # Verify MuJoCo forward + parity after restoring normal state.
        mj.mj_forward(c.m, c.d)
        for guard in (ref, native):
            guard._pairs(c)
            guard._boxes(c.d)
        np.testing.assert_array_equal(native.pairs[None], ref.pairs[None])


if __name__ == "__main__":
    unittest.main()
