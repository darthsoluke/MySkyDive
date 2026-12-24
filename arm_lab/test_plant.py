import json
import unittest
from pathlib import Path

import numpy as np
from plant import DEFAULT, Cell


class CellTest(unittest.TestCase):
    def setUp(self):
        self.cell = Cell()

    def perform(self, action):
        self.cell.command(action)
        while self.cell.active:
            self.cell.advance(16)
        self.cell.advance(250)

    def test_recorded_actions(self):
        for step in json.loads(Path(__file__).with_name("sample.json").read_text()):
            self.perform(step["cmd"])
        self.assertTrue(self.cell.success)
        self.assertGreater(self.cell.peak, 70)
        self.assertFalse(self.cell.gripped)
        self.assertLess(np.linalg.norm(self.cell.block[:2] - self.cell.goal), 2)

    def test_empty_grasp_does_not_move_cube(self):
        self.perform({"op": "close"})
        self.perform({"op": "move", "x": 150, "y": -40, "z": 145})
        self.assertFalse(self.cell.ever_lifted)
        np.testing.assert_allclose(self.cell.block[:2], DEFAULT[0], atol=0.1)
        self.assertFalse(self.cell.success)

    def test_rejects_sweeps_and_overreach(self):
        self.perform({"op": "move", "x": 0, "y": -45, "z": 23})
        with self.assertRaises(ValueError):
            self.cell.command({"op": "move", "x": 120, "y": -45, "z": 23})
        with self.assertRaises(ValueError):
            self.cell.command({"op": "move", "x": 900, "y": -45, "z": 140})

    def test_block_starting_on_target_is_not_a_pick(self):
        self.cell.reset(((160, -100), (160, -100)))
        self.cell.advance(500)
        self.assertFalse(self.cell.success)


if __name__ == "__main__":
    unittest.main()
