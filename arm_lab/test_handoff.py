"""Real free-body transfers. Only initial conditions are perturbed."""

import os
import unittest
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np
from robot_backend import SimulationBackend
from test_robot_runtime import wait
from wet_cell import ITEMS, WetCell


def action(k, s):
    return {"op": "handoff", "object": k, "from": s, "to": "left" if s == "right" else "right"}


def trial(i):
    rng = np.random.default_rng(61023 + i)
    c = WetCell()
    k = ("bottle", "jar", "cube")[i % 3]
    side = ("right", "left")[i % 2]
    name = ITEMS[k].body
    bid = c.m.body(name).id
    scale = rng.uniform(0.95, 1.05)
    c.m.body_mass[bid] *= scale
    c.m.body_inertia[bid] *= scale
    c.m.geom_friction[c.m.geom_bodyid == bid] *= rng.uniform(0.9, 1.1)
    mj.mj_setConst(c.m, c.d)
    c.reset()
    joint = c.jmap.free_body(name)
    xy = c.position(k)[:2].copy()
    if side == "left":
        xy[0] = c.wbc.mirror_x - xy[0]
    c.d.qpos[joint.qpos[:2]] = (xy + rng.uniform(-5, 5, 2)) * 0.001
    mj.mj_forward(c.m, c.d)
    c.start([{"op": "pick", "arm": side, "object": k}])
    while c.busy:
        c.advance(4)
    if c.error:
        return i, c.error, 0, 0
    source_motors = c.jmap.side(side).hand.ctrl
    initial = c.d.ctrl[source_motors]
    step = action(k, side)
    c.start([step])
    last = c.position(k)
    duration = 0
    for _ in range(9000):
        if not c.busy:
            break
        c.step_control()
        h = c.handoff
        pos = c.position(k)
        assert not c.world.carried and not c.m.neq
        assert np.linalg.norm(last - pos) < 5, (i, last, pos)
        last = pos
        if h and h.phase == "ReceiverStable":
            duration += 1
        if h and h.proof is None:
            assert np.array_equal(initial, c.d.ctrl[source_motors]), "unapproved donor command"
        if h and h.release_permitted:
            stable, load, ratio, angle = h.proof
            assert stable >= 25 and load >= 50 and ratio >= 0.95 and angle <= 5
    if c.error or not c.received:
        return i, c.error or "timeout", 0, 0
    h = c.received
    assert duration >= 1000 and h.drift <= 5 and h.peak_tilt <= 5
    assert c.held == k and c.grasp().owners == (step["to"],)
    assert c.touch[side].key != k and c.touch[step["to"]].opposed
    return i, None, h.drift, h.peak_tilt


class Handoff(unittest.TestCase):
    def test_random(self):
        with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 1)) as pool:
            results = []
            for row in pool.map(trial, range(100)):
                results.append(row)
                if row[1] or row[0] % 10 == 9:
                    print(row, flush=True)
        passed = [row for row in results if not row[1]]
        print(
            "R>L / L>R",
            [sum(row[0] % 2 == i for row in passed) for i in range(2)],
            "drift/tilt P95",
            np.percentile([r[2:] for r in passed], 95, axis=0),
            flush=True,
        )
        self.assertGreaterEqual(len(passed), 90)

    def test_runtime(self):
        with SimulationBackend() as b:
            b.start([{"op": "pick", "object": "bottle"}])
            wait(b, lambda s: not s.robot["busy"])
            b.metrics(True)
            b.start([action("bottle", "right")])
            s = wait(b, lambda s: not s.robot["busy"], 40)
            stats = b.metrics()
            print("handoff", stats, flush=True)
            self.assertIsNone(s.execution.error)
            self.assertEqual(s.grasp.owners, ("left",))
            self.assertLessEqual(stats["compute_ms"]["p99"], 2)


if __name__ == "__main__":
    unittest.main()
