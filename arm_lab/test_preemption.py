"""Exercise real contacts and generator boundaries without hardware or cloud access."""

import unittest
from dataclasses import asdict

import numpy as np
from agent_session import Session
from execution import ActionCandidate, ExecutionCommand, HaltReason, HaltRequest, State
from wet_cell import WetCell


class Preemption(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = WetCell()

    def setUp(self):
        self.c.reset()

    def until(self, predicate, limit=13000):
        for _ in range(limit):
            if predicate():
                return
            if self.c.error:
                self.fail(self.c.error)
            self.c.step_control()
        self.fail(self.c.status)

    def execute(self, *actions):
        self.c.start(actions)
        self.until(lambda: not self.c.busy)
        self.assertIsNone(self.c.error)

    def halt(self, hard=False):
        c = self.c
        before = c.d.qpos.copy()
        c.request_halt(HaltRequest(c.epoch + 1, HaltReason.STOP if hard else HaltReason.PREEMPT))
        np.testing.assert_array_equal(before, c.d.qpos)
        self.until(lambda: not c.busy)
        self.assertIsNone(c.active)
        self.assertIsNone(c._plan)
        self.assertFalse(c.d.xfrc_applied.any())
        self.assertFalse(c.d.qfrc_applied.any())

    def test_100_redirects(self):
        c = self.c
        rng = np.random.default_rng(420)
        self.execute({"op": "pick", "object": "bottle"})
        for i in range(100):
            # Alternate direction and interrupt at an unrelated time on each segment.
            x, y = max([(0, 1400), (1600, 0)], key=lambda xy: np.linalg.norm(c.body_axes[:2] - xy))
            c.start([{"op": "drive", "x": x, "y": y}, {"op": "open"}])
            c.advance(int(rng.integers(8, 240)))
            self.assertEqual(c.step_index, 0)
            self.assertTrue(c.busy)
            self.halt()
            self.assertEqual(c.held, "bottle")
            self.assertIsNone(c.error)
            xy = c.body_axes.copy()
            c.advance(20)
            np.testing.assert_allclose(c.body_axes, xy, atol=1e-6)
        self.assertFalse(any(e.kind == "grasp_lost" for e in c.drain_events()))
        print("100 redirects, final", c.grasp())

    def test_route_third_leg_and_record(self):
        c = self.c
        self.execute({"op": "pick", "object": "bottle"}, {"op": "drive", "x": 950, "y": 150})
        c.drain_events()
        actions = [
            {"op": "wait", "seconds": 0.02},
            dict(op="drive", **c.bench_parking()["far"]),
            {"op": "open"},
        ]
        c.start(actions)
        self.until(lambda: c.route_index == 3)
        c.advance(200)
        self.halt()
        self.assertEqual(c.held, "bottle")
        self.assertEqual(len(c.route_points), 4)
        s = Session.__new__(Session)
        s.steps = []
        s.record(
            c,
            {"plan": actions, "state": c.state(), "events": [asdict(e) for e in c.drain_events()]},
        )
        self.assertEqual([r["action"]["op"] for r in s.steps], ["wait"])
        self.execute({"op": "transfer", "object": "bottle", "target": "station_a"})
        self.assertEqual(c.occupant("station_a"), "bottle")

    def test_arm_torso_and_item_holds(self):
        c = self.c
        self.execute({"op": "pick", "object": "bottle"})
        for action in (
            {"op": "move", "x": 130, "y": 15, "z": 165, "duration": 0.8},
            {"op": "body", "lift": 390, "yaw": 20, "duration": 1.3},
        ):
            c.start([action, {"op": "open"}])
            c.advance(160)
            self.halt()
            self.assertEqual(c.held, "bottle")
            self.assertFalse(c.releasing)
            self.assertIsNone(c.error)
        c.reset()
        self.execute({"op": "pick", "object": "measure_beaker"})
        c.start([{"op": "drive", "x": 950, "y": 150}, {"op": "open"}])
        c.advance(120)
        self.halt()
        self.assertEqual(c.grasp().object_id, "measure_beaker")
        self.assertEqual(c.grasp().source, "prop")

    def test_candidate_commits_once(self):
        c = self.c
        wait = ({"op": "wait", "seconds": 0.02},)
        first = ExecutionCommand(wait, c.epoch + 1)
        self.assertTrue(c.submit(first).accepted)
        self.until(lambda: not c.busy)
        second = ExecutionCommand(wait, c.epoch, action_id=2)
        self.assertFalse(
            c.commit_candidate(ActionCandidate(second, 1, c.scene_revision - 1)).accepted
        )
        candidate = ActionCandidate(second, 1, c.scene_revision)
        self.assertTrue(c.commit_candidate(candidate).accepted)
        self.until(lambda: not c.busy)
        self.assertFalse(c.commit_candidate(candidate).accepted)

    def test_stop_and_guard(self):
        c = self.c
        cmd = ExecutionCommand(({"op": "drive", "x": 950, "y": 150}, {"op": "open"}), c.epoch + 1)
        self.assertTrue(c.submit(cmd).accepted)
        c.advance(230)
        seq = c.seq
        self.halt(True)
        self.assertLessEqual(c.seq - seq, 2)
        axes = c.body_axes.copy()
        self.assertFalse(c.submit(cmd).accepted)
        self.assertFalse(c.commit_candidate(ActionCandidate(cmd, 1, c.scene_revision)).accepted)
        self.execute({"op": "wait", "seconds": 0.2})
        np.testing.assert_array_equal(axes, c.body_axes)
        self.assertNotIn(
            "open",
            [e.detail["action"]["op"] for e in c.drain_events() if e.kind == "action_started"],
        )

    def test_measuring(self):
        c = self.c
        for op in ("weigh", "optical"):
            c.reset()
            c.start([{"op": op, "object": "jar"}])
            self.until(lambda op=op: c.measuring == op)
            c.advance(120)
            self.halt()
            c.advance(300)
            self.assertFalse(c.results)
            self.assertIsNone(c.measuring)
            self.assertNotIn("measurement", [e.kind for e in c.drain_events()])

    def test_cube(self):
        c = self.c
        for hard in (False, True):
            c.reset()
            c.precision("puzzle")
            cube = c.dex.cube
            c.start([{"op": "twist", "face": "F", "turns": 2}])
            self.until(lambda cube=cube: abs(cube.angle) > 0.35)
            self.halt(hard)
            self.assertEqual(len(cube.history), int(not hard))
            self.assertEqual(c.recovery_required, hard)
            if hard:
                self.assertFalse(
                    c.submit(
                        ExecutionCommand(({"op": "twist", "face": "F", "turns": 1},), c.epoch + 1)
                    ).accepted
                )
            else:
                self.assertEqual(cube.angle, 0)

    def test_pen(self):
        c = self.c
        c.precision("pen", 3)
        c.start([{"op": "spin", "degrees": 120}])
        c.advance(156)
        c.dex.pen.disturb()
        c.advance(1)
        self.halt()
        self.assertFalse(c.dex.pen.pulse_ticks)
        self.assertFalse(c.dex.pen.d.xfrc_applied.any())
        c.advance(500)
        self.assertEqual(c.grasp().stable, bool(c.dex.pen.stable >= 6 and not c.dex.pen.lost))
        self.assertTrue(c.grasp().stable or c.dex.pen.lost)

    def test_furniture_and_force(self):
        c = self.c
        c.start([{"op": "interact", "object": "jar", "action": "push"}])
        c.advance(12)
        self.assertTrue(c.d.xfrc_applied.any())
        self.halt()
        for action in ("push", "break"):
            rev = c.scene_revision
            old = np.asarray(c.obstacles)
            c.start([{"op": "interact", "object": "cart", "action": action}])
            c.advance(100)
            self.halt()
            self.assertGreater(c.scene_revision, rev)
            self.assertFalse(np.array_equal(old, np.asarray(c.obstacles)))

    def test_loss_and_collision_modes(self):
        c = self.c
        self.execute({"op": "pick", "object": "bottle"})
        before = c.m.geom_conaffinity.copy()
        with self.assertRaises(ValueError):
            c.hands["right"].independent(True)
        np.testing.assert_array_equal(before, c.m.geom_conaffinity)
        self.assertTrue(c.grasp().right.stable)
        self.assertEqual(c.grasp().owners, ("right",))
        c.d.xfrc_applied[c.bodies["bottle"].id, 0] = 60
        self.until(lambda: c.phase == State.FAULT, 200)
        self.assertIsNone(c.held)
        self.assertIn("grasp_lost", [e.kind for e in c.drain_events()])

    def test_cloth(self):
        c = self.c
        c.start([{"op": "fold", "object": "shirt", "part": "left"}])
        self.until(lambda: c.shirt.attached)
        self.halt()
        c.advance(60)
        self.assertTrue(c.shirt.attached)

    def test_throw(self):
        c = self.c
        for released in (False, True):
            c.reset()
            c.start([{"op": "throw", "object": "jar"}])
            self.until(lambda: c.status == "挥臂释放")
            if released:
                self.until(lambda: c.releasing)
            self.halt()
            c.advance(700)
            if released:
                self.assertIsNotNone(c.last_throw)
                self.assertIsNone(c.held)
            else:
                self.assertEqual(c.held, "jar")


if __name__ == "__main__":
    unittest.main()
