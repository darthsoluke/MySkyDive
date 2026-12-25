import unittest

from articulated import CART, DOOR, DRAWER
from test_primitives import action, execute, opening
from wet_cell import WetCell


class MissTests(unittest.TestCase):
    def test_miss(self):
        c = WetCell()
        for op, key, offset in (
            ("slide", DRAWER, [0, 0, 50]),
            ("apply_wrench", "button", [40, 0, 0]),
            ("rotate", "dial", [0, 0, 60]),
            ("rotate", DOOR, [0, 0, 60]),
            ("slide", CART, [0, 0, 60]),
        ):
            with self.subTest(key=key):
                c.reset()
                execute(c, action(op, key, offset_mm=offset), expect=False)
                self.assertEqual(c.primitive.stage, "LostContact", c.error)
                m = c.mechanisms
                self.assertEqual(m.activations, 0)
                if key == DRAWER:
                    self.assertLess(abs(m.drawer.qpos[0]), 0.001)
                if key == "dial":
                    self.assertLessEqual(abs(m.dial.qpos[0]), 1e-6)
                if key == DOOR:
                    self.assertLess(abs(m.door.qpos[0]), 1e-6)
                if key == CART:
                    self.assertLess(abs(m.travel.qpos[0]), 0.001)

    def test_off_axis_tool(self):
        c = WetCell()
        opening(c)
        execute(c, action("pick", "marker"))
        result = execute(
            c, action("tool_use", "marker", target="button", offset_mm=[40, 0, 0]), expect=False
        )
        self.assertEqual(result["peak_n"], 0.0)
        self.assertTrue(c.grasp().stable)
        self.assertEqual(c.mechanisms.activations, 0)


if __name__ == "__main__":
    unittest.main()
