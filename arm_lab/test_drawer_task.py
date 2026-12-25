import unittest
from unittest.mock import patch

import numpy as np
from articulated import DRAWER
from mechanism_observer import contents, support_force, weight
from test_primitives import action, execute
from wet_cell import WetCell


class DrawerTask(unittest.TestCase):
    def test_sequence(self):
        c = WetCell()
        self.assertEqual(contents(c, DRAWER), ["marker"])
        path = []

        def record(c):
            path.append(c.position("marker"))
            self.assertIsNone(c.world.carried)

        with patch.object(c.world, "bind", side_effect=AssertionError):
            execute(
                c,
                action("navigate", DRAWER),
                action("slide", DRAWER),
                action("inspect", DRAWER),
                action("pick", "marker"),
                action("place", "marker"),
                action("slide", DRAWER, action="close"),
                observe=record,
            )
        self.assertLess(np.linalg.norm(np.diff(path, axis=0), axis=1).max(), 5)
        self.assertGreater(np.max(np.asarray(path)[:, 2]), 180)
        self.assertLess(abs(c.mechanisms.drawer.qpos[0]), 0.001)
        self.assertFalse(contents(c, DRAWER))
        self.assertGreater(support_force(c, "counter", "marker"), 0.95 * weight(c, "marker"))
        self.assertIsNone(c.held)
        print("marker mm / closed mm", c.position("marker"), c.mechanisms.drawer.qpos[0] * 1000)


if __name__ == "__main__":
    unittest.main()
