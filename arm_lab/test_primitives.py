import unittest
from unittest.mock import patch

from articulated import CART, DOOR, DRAWER
from mechanism_observer import contents, load, support_force, weight
from wet_cell import ITEMS, WetCell


def execute(c, *actions, expect=True, observe=None):
    c.start(list(actions))
    for _ in range(35000):
        if not c.busy:
            break
        c.step_control()
        if observe is not None:
            observe(c)
    if c.busy or bool(c.error) == expect:
        raise AssertionError((actions, c.error, c.status, c.primitive.last))
    return c.primitive.last


def action(op, key, **fields):
    return {"op": op, "object": key, **fields}


def opening(c):
    execute(c, action("slide", DRAWER))
    assert c.mechanisms.drawer.qpos[0] > 0.24


class PrimitiveTests(unittest.TestCase):
    def test_every_body(self):
        c = WetCell()
        keys = [k for k, e in c.physical.entities.items() if e.kind == "free"]
        self.assertEqual(len(keys), 20)
        with patch.object(c.world, "bind", side_effect=AssertionError("virtual grip")):
            for key in keys:
                with self.subTest(key=key):
                    c.reset()
                    if key == "marker":
                        opening(c)
                    initial = c.position(key)
                    execute(c, action("pick", key))
                    c.advance(50)
                    self.assertTrue(c.grasp().stable, c.error)
                    self.assertEqual(c.held, key)
                    self.assertGreater(c.position(key)[2], initial[2] + 35)
                    self.assertTrue(c.touch["right"].opposed)
                    ratio = c.touch["right"].support / weight(c, key)
                    self.assertGreater(ratio, 0.65)
                    if key in ITEMS:
                        execute(c, action("place", key, x=float(initial[0]), y=float(initial[1])))
                    else:
                        execute(c, action("place", key))
                    self.assertIsNone(c.held)
                    self.assertGreater(
                        support_force(c, "table" if key in ITEMS else "counter", key),
                        0.90 * weight(c, key),
                    )
                    print(key, round(ratio, 4), c.position(key).round(1), flush=True)

    def test_support_and_insert(self):
        c = WetCell()
        opening(c)
        execute(c, action("support", DRAWER, arm="left"))
        self.assertIn("left_arm", c.skills.arbiter.locks)
        shared = []

        def check(cell):
            if cell.held and cell.seq % 20 == 0:
                shared.append(load(cell, DRAWER, "left")[0][2])

        execute(c, action("pick", "marker"), observe=check)
        self.assertGreater(len(shared), 15)
        self.assertLess(max(shared), -0.05)
        self.assertTrue(c.grasp().stable)
        execute(c, action("support", DRAWER, arm="left", action="release"))
        self.assertIsNone(c.support)
        self.assertNotIn("left_arm", c.skills.arbiter.locks)
        result = execute(c, action("insert", "marker", target=DRAWER))
        self.assertGreaterEqual(result["support_n"], weight(c, "marker") * 0.95)
        self.assertIn("marker", contents(c, DRAWER))

    def test_open_container(self):
        c = WetCell()
        execute(c, action("pick", "vial_5"), action("insert", "vial_5", target="dish_10"))
        self.assertEqual(c.state()["mechanisms"]["dish_10"]["contents"], ["vial_5"])
        self.assertIsNone(c.held)
        self.assertGreaterEqual(support_force(c, "dish_10", "vial_5"), 0.95 * weight(c, "vial_5"))

    def test_tangential_surface(self):
        c = WetCell()
        report = execute(c, action("compliant_move", "vial_2", distance_mm=3.0, speed_mm_s=12.0))
        self.assertGreater(report["peak_n"], 0)
        self.assertAlmostEqual(report["travel_mm"], 3.0, delta=0.03)

    def test_contact_modes(self):
        c = WetCell()
        result = execute(c, action("approach_contact", "button", force_n=0.15))
        self.assertGreater(result["peak_n"], 0.1)
        for op in ("apply_wrench", "compliant_move"):
            n = c.mechanisms.activations
            result = execute(c, action(op, "button"))
            self.assertGreater(result["peak_n"], 0)
            self.assertEqual(c.mechanisms.activations, n + 1)
            self.assertFalse(c.mechanisms.pressed)
        for key in (DOOR, "dial", CART):
            with self.subTest(key=key):
                c.reset()
                result = execute(c, action("slide" if key == CART else "rotate", key))
                self.assertGreater(result["peak_n"], 0)
                if key == DOOR:
                    execute(c, action("rotate", DOOR, action="close"))
                    self.assertLess(abs(c.mechanisms.door.qpos[0]), 0.001)


if __name__ == "__main__":
    unittest.main()
