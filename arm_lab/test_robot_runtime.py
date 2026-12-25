"""Wall-clock integration tests against a real, isolated Process C."""

import os
import subprocess
import sys
import time
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
from execution import State
from robot_backend import SimulationBackend


def wait(b, condition, timeout=20):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        snap = b.latest()
        if condition(snap):
            return snap
        time.sleep(0.02)
    raise AssertionError((snap.execution, snap.robot["status"]))


class RuntimeTests(unittest.TestCase):
    def test_real_holding_and_model_stall(self):
        with SimulationBackend() as b:
            self.assertNotEqual(b.process.pid, os.getpid())
            b.start([{"op": "pick", "object": "bottle"}])
            wait(b, lambda s: s.execution.state == State.HOLDING)
            b.metrics(True)
            start = b.latest()
            time.sleep(2)
            during = b.latest()
            self.assertGreater(during.sim_time_ns - start.sim_time_ns, 1_900_000_000)
            self.assertTrue(during.grasp.stable)
            # The caller runs no model replies or Qt event loop for this entire interval.
            time.sleep(28.1)
            end = b.latest()
            wall = (end.monotonic_ns - start.monotonic_ns) / 1e9
            sim = (end.sim_time_ns - start.sim_time_ns) / 1e9
            metrics = b.metrics()
            print("HOLDING wall/sim", wall, sim, metrics, flush=True)
            self.assertGreaterEqual(sim, 30)
            self.assertLessEqual(abs(sim / wall - 1), 0.01)
            self.assertLessEqual(metrics["compute_ms"]["p99"], 2)
            self.assertEqual(end.grasp.object_id, "bottle")
            self.assertTrue(end.grasp.stable)
            self.assertNotIn("grasp_lost", [e.kind for e in b.poll_events()])
            b.pause(True)
            frozen = b.latest().sim_time_ns
            time.sleep(0.1)
            self.assertEqual(frozen, b.latest().sim_time_ns)
            b.pause(False)
            wait(b, lambda s: s.sim_time_ns > frozen)
        self.assertEqual(b.process.poll(), 0)
        self.assertFalse(b.reader.is_alive())

    def test_frames_and_stop(self):
        with SimulationBackend() as b:
            first = b.latest()
            with self.assertRaises(FrozenInstanceError):
                first.epoch = 0
            with self.assertRaises(TypeError):
                first.robot["body"]["x"] = 1
            with self.assertRaises(TypeError):
                first.objects[0]["id"] = "a"
            for a in (first.poses, first.obstacles):
                self.assertFalse(a.flags.writeable)
                with self.assertRaises(ValueError):
                    a.setflags(write=True)
            b.start([{"op": "drive", "x": 950, "y": 150}, {"op": "open"}])
            wait(b, lambda s: s.execution.route_index == 1)
            b.stop()
            stop = b.latest()
            self.assertEqual(stop.execution.state, State.STOPPED)
            time.sleep(0.12)
            self.assertEqual(stop.robot["body"], b.latest().robot["body"])
            self.assertFalse(np.shares_memory(first.poses, stop.poses))
            events = b.poll_events()
            self.assertEqual([e.kind for e in events], ["action_started", "halted"])
            self.assertFalse(b.poll_events())

    def test_loads(self):
        with SimulationBackend() as b:
            for mode, plan in [
                ("pen", {"op": "spin", "degrees": 120}),
                ("cloth", {"op": "fold", "object": "shirt", "part": "left"}),
                ("puzzle", {"op": "twist", "face": "F", "turns": 1}),
            ]:
                b.reset()
                b.prepare(mode, seed=3)
                b.metrics(True)
                b.start([plan])
                end = wait(b, lambda s: not s.robot["busy"])
                print(mode, end.robot["status"], b.metrics(), flush=True)
                self.assertIsNone(end.execution.error)
                if mode == "cloth":
                    self.assertFalse(end.garment.flags.writeable)

    def test_parent_exit(self):
        # Hold a real OS process handle across the abrupt parent exit.
        code = """from robot_backend import SimulationBackend
import os,sys
b=SimulationBackend()
print(b.process.pid,flush=True)
sys.stdin.readline()
os._exit(0)"""
        with subprocess.Popen(
            [sys.executable, "-c", code],
            cwd=Path(__file__).parent,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as parent:
            pid = int(parent.stdout.readline())
            if os.name == "nt":
                import _winapi

                handle = _winapi.OpenProcess(0x100000, False, pid)
            parent.communicate("\n", timeout=4)
            if os.name == "nt":
                try:
                    self.assertEqual(_winapi.WaitForSingleObject(handle, 4000), 0)
                finally:
                    _winapi.CloseHandle(handle)
            else:
                for _ in range(80):
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.05)
                else:
                    self.fail("orphan runtime")


if __name__ == "__main__":
    unittest.main()
