"""Deterministic Live calls through the same admission path as Qt, real C and D."""

import os
import threading
import time
import unittest
from unittest.mock import Mock

os.environ["QT_QPA_PLATFORM"] = "offscreen"
import numpy as np
from coordinator import Coordinator
from execution import State
from live_context import LiveContext
from PyQt6.QtWidgets import QApplication
from robot_backend import SimulationBackend
from sensor_runtime import SensorClient
from test_robot_runtime import wait
from visual_servo import VisualServo


class LiveDuplex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.b = b = self.enterContext(SimulationBackend())
        self.planner = Mock()
        self.planner.submit.return_value = 17
        self.coord = Coordinator(b, self.planner, Mock(), Mock())

        def plan(intent):
            self.coord.submit_intent(intent)
            self.coord.request({"model": "deep", "prompt": intent.text, "kind": "foreground"})

        self.ctx = LiveContext(b, self.coord, plan, Mock())
        self.ctx.connect(1)
        self.cid = 0

    def make(self, name, **args):
        self.ctx.publish(self.b.latest())
        self.cid += 1
        return dict(self.ctx.header(), name=name, arguments=args, call_id=str(self.cid))

    def call(self, name, **args):
        return self.ctx.dispatch(self.make(name, **args))

    def test_five_acts(self):
        b = self.b
        with SensorClient(b) as sensor:
            sensor.servo = VisualServo()
            self.call("gaze", head_pitch=55)
            wait(b, lambda f: f.robot["body"]["head_pitch"] == 55)
            for _ in range(5):
                sensor.next_frame()
            self.assertTrue(sensor.observation.valid)
            self.call("reach", x=80, y=-180, z=120)
            prev = b.latest().revisions["motion"]
            old = self.make("amend", delta_position_mm=[1, 0, 0])
            for i in range(5):
                self.call("amend", delta_position_mm=[1, 0, 0])
                self.call("slow", speed_scale=0.8)
            self.assertGreater(b.latest().revisions["motion"], prev)
            with self.assertRaises(ValueError):
                self.ctx.dispatch(old)
            self.call("hold")
            wait(b, lambda f: not f.robot["busy"])
            self.ctx.dispatch(self.make("track", target_id="tracking_tray"), sensor.observation)
            wait(b, lambda f: np.linalg.norm(np.asarray(f.robot["tcp_mm"]) - [85, -205, 116]) < 2)
            self.assertTrue(b.external_target([60, -175, 6]).accepted)
            wait(b, lambda f: np.linalg.norm(np.asarray(f.robot["tcp_mm"]) - [60, -175, 116]) < 2)
            self.call("hold")
            wait(b, lambda f: not f.robot["busy"])
            b.start([{"op": "pick", "object": "bottle"}])
            wait(b, lambda f: f.execution.state == State.HOLDING)
            before = b.latest()
            time.sleep(2)
            self.assertGreater(b.latest().sim_time_ns - before.sim_time_ns, 1_900_000_000)
            self.assertTrue(b.latest().grasp.stable)
            self.assertTrue(b.external_target([95, -205, 6]).accepted)
            with self.assertRaises(ValueError):
                self.call("request_release", target_id="tracking_tray")
            self.assertIn("release_denied", [e.kind for e in b.poll_events()])
            self.assertEqual(b.latest().grasp.object_id, "bottle")
            self.call("reach", x=0, y=-95, z=140)
            wait(b, lambda f: not f.robot["busy"])
            self.call("request_plan", text="继续称重")
            epoch = self.coord.epoch
            self.call("hold")
            self.planner.cancel_epoch.assert_called_with(epoch)
            self.assertFalse(self.coord.on_plan_result({"epoch": epoch}, {"id": 17}))
            self.assertEqual(b.latest().grasp.object_id, "bottle")
            self.assertEqual(self.ctx.generation, 1)

    def test_disconnect_stop(self):
        self.call("reach", x=80, y=-180, z=120)
        old = self.make("slow", speed_scale=0.5)
        self.ctx.disconnect()
        held = wait(self.b, lambda s: not s.robot["busy"])
        self.ctx.connect(2)
        self.ctx.publish(held)
        with self.assertRaises(ValueError):
            self.ctx.dispatch(old)
        self.call("reach", x=-100, y=-80, z=130)
        stop = []
        t = threading.Thread(target=lambda: stop.append(self.b.live_stop()))
        t.start()
        time.sleep(0.2)
        t.join()
        received, revoked = stop[0]
        self.assertLessEqual(revoked - received, 2)
        after = self.b.latest()
        self.assertGreater(after.sim_time_ns, held.sim_time_ns)
        self.assertEqual(after.execution.state, State.STOPPED)


if __name__ == "__main__":
    unittest.main()
