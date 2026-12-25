"""Offline + protocol verification for SkyDive continuous visual-motor streaming."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from coordinator import Coordinator
from robot_backend import SimulationBackend
from skydive_stream import SkyDiveStream


class SkyDiveStreamTests(unittest.TestCase):
    def _make_controller(self, backend):
        planner = Mock()
        planner.submit.side_effect = [101, 102, 103, 104]
        coord = Coordinator(backend, planner, Mock(), Mock())
        view = SimpleNamespace(
            rgba=np.full((600, 960, 4), 128, dtype=np.uint8),
            cell=backend,
            catalog=lambda: {row["id"]: row for row in backend.objects()},
            render_frame=lambda: None,
        )
        traces = []
        statuses = []
        ctrl = SkyDiveStream(
            backend,
            coord,
            planner,
            get_view=lambda: view,
            get_provider_model=lambda: ("deepseek", "deepseek-flash"),
            on_trace=lambda tag, msg: traces.append((tag, msg)),
            on_status=lambda msg, err=False: statuses.append((msg, err)),
            on_track=Mock(),
            on_signal=Mock(),
            on_select=Mock(),
        )
        return ctrl, planner, traces, statuses

    def test_1_streaming_parallel_left_right_arms_and_hands_execute_immediately(self):
        with SimulationBackend() as b:
            ctrl, planner, traces, _ = self._make_controller(b)
            ctrl.submit("双手抬高并切换手型")
            self.assertTrue(ctrl.active)
            self.assertEqual(ctrl.in_flight_id, 101)
            payload = planner.submit.call_args.args[0]
            self.assertEqual(payload["op"], "stream_step")
            self.assertEqual(payload["effort"], "none")
            self.assertEqual((payload["width"], payload["height"]), (512, 320))
            self.assertIn("bottle", payload["state"]["bench_objects"])

            # Simulate token-by-token streamed action_delta lines arriving BEFORE turn finishes!
            ctx = {
                "op": "stream_step",
                "session_id": ctrl.session_id,
                "epoch": ctrl.epoch,
                "model": "deepseek-flash",
            }
            f0 = b.latest()
            l0 = f0.robot["left_tcp_mm"]
            r0 = f0.robot["tcp_mm"]
            ctrl.on_action_delta(
                ctx,
                {
                    "index": 0,
                    "ms": 310,
                    "action": {
                        "op": "reach",
                        "arm": "left",
                        "x": l0[0] - 25.0,
                        "y": l0[1] - 20.0,
                        "z": l0[2] + 35.0,
                    },
                },
            )
            ctrl.on_action_delta(
                ctx,
                {
                    "index": 1,
                    "ms": 355,
                    "action": {
                        "op": "reach",
                        "arm": "right",
                        "x": r0[0] + 25.0,
                        "y": r0[1] - 20.0,
                        "z": r0[2] + 35.0,
                    },
                },
            )
            ctrl.on_action_delta(
                ctx,
                {
                    "index": 2,
                    "ms": 390,
                    "action": {"op": "hand_posture", "arm": "left", "posture": "hook"},
                },
            )
            now = b.latest()
            self.assertIn("left", now.robot["arm_channels"])
            self.assertIn("right", now.robot["arm_channels"])
            self.assertTrue(any(tag == "流控首动" for tag, _ in traces))

            # Mid-flight human barge-in cancels in-flight HTTP request and immediately sends fresh frame!
            ctrl.submit("算了改放 C 区")
            planner.cancel.assert_called_once_with(101)
            self.assertEqual(ctrl.in_flight_id, 102)
            self.assertEqual(ctrl.goal, "算了改放 C 区")

            # Model finishes turn with done -> cleanly stops continuous loop.
            ctx2 = {
                "op": "stream_step",
                "session_id": ctrl.session_id,
                "epoch": ctrl.epoch,
                "model": "deepseek-flash",
            }
            ctrl.on_turn_done(
                ctx2,
                {"type": "result", "status": "done", "message": "已完成", "actions": [], "ms": 420},
            )
            self.assertFalse(ctrl.active)

    def test_2_hidden_drawer_contents_redacted_and_blocked(self):
        with SimulationBackend() as b:
            ctrl, planner, _, _ = self._make_controller(b)
            ctrl.submit("抓记号笔")
            payload = planner.submit.call_args.args[0]
            self.assertNotIn("marker", payload["state"]["bench_objects"])
            ok, reason = ctrl.execute_action({"op": "pick", "object": "marker"})
            self.assertFalse(ok)
            self.assertIn("抽屉", reason)

    def test_3_rejected_stream_lines_feed_error_into_recent_and_prevent_false_done(self):
        with SimulationBackend() as b:
            ctrl, planner, traces, _ = self._make_controller(b)
            ctrl.submit("拿起来转两圈")
            payload = planner.submit.call_args.args[0]
            self.assertIn("arm_workspace", payload["state"])
            self.assertIn("palm_hold", payload["state"])

            ctx = {
                "op": "stream_step",
                "session_id": ctrl.session_id,
                "epoch": ctrl.epoch,
                "model": "deepseek-flash",
            }
            # Suppose model emitted an invalid line + premature done with 0 valid actions:
            ctrl.on_turn_done(
                ctx,
                {
                    "type": "result",
                    "status": "done",
                    "message": "正在抓取",
                    "actions": [],
                    "rejected": [
                        {
                            "action": {"op": "pick", "object": "unknown_jar"},
                            "error": "计划中包含未知场景对象",
                        }
                    ],
                    "ms": 510,
                },
            )
            # Must NOT stop on false done; must record rejection in `recent` and wake immediately!
            self.assertTrue(ctrl.active)
            self.assertTrue(ctrl._wake_immediate)
            self.assertEqual(len(ctrl.recent), 1)
            self.assertFalse(ctrl.recent[-1]["ok"])
            self.assertIn("未知场景对象", ctrl.recent[-1]["detail"])
            self.assertTrue(any(tag == "流控校验拒绝" for tag, _ in traces))


if __name__ == "__main__":
    unittest.main()
