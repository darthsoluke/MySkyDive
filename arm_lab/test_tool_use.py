import unittest

from articulated import DRAWER
from test_primitives import action, execute, opening
from wet_cell import WetCell


class ToolTests(unittest.TestCase):
    def test_press(self):
        c = WetCell()
        opening(c)
        execute(c, action("pick", "marker"))

        def check(c):
            for side in ("left", "right"):
                self.assertFalse(list(c.contacts.hand_links("button", side)))

        result = execute(c, action("tool_use", "marker", target="button"), observe=check)
        self.assertGreaterEqual(result["stroke_mm"], 5)
        self.assertGreater(result["peak_n"], 0)
        self.assertEqual(c.mechanisms.activations, 1)
        self.assertFalse(c.mechanisms.pressed)
        self.assertTrue(c.grasp().stable)
        print(result)
        execute(c, action("place", "marker"), action("slide", DRAWER, action="close"))
        self.assertIsNone(c.held)
        self.assertLess(abs(c.mechanisms.drawer.qpos[0]), 0.001)

    def test_push(self):
        c = WetCell()
        execute(c, action("pick", "rod_14"))
        initial = c.position("cap_13")
        result = execute(c, action("tool_use", "rod_14", target="cap_13"))
        self.assertGreater(result["peak_n"], 0)
        self.assertGreater(c.position("cap_13")[0] - initial[0], 10)
        self.assertFalse(result["direct"])
        self.assertTrue(c.grasp().stable)
        print(result)


if __name__ == "__main__":
    unittest.main()
