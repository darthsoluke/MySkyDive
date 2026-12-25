"""Real Qt key handling and Process C, with a deterministic offline model."""

import os
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
from g1_app import Lab
from planner_client import PlannerClient
from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from render_scene import RenderScene


class Surface(RenderScene):
    def render(self, *args):
        self.buffer.fill(0)

    def close(self):
        pass


class Duplex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.temp = tempfile.TemporaryDirectory()
        cls.sent = []

        def send(_, payload):
            cls.sent.append(payload)
            return len(cls.sent)

        settings = QSettings(str(Path(cls.temp.name) / "lab.ini"), QSettings.Format.IniFormat)
        cls.patches = [
            patch("viewport.Renderer", Surface),
            patch("g1_app.QSettings", return_value=settings),
            patch.object(PlannerClient, "submit", send),
        ]
        for p in cls.patches:
            p.start()
        cls.w = Lab()
        cls.w.show()
        cls.w.receive(
            {"op": "providers"},
            {
                "type": "result",
                "providers": [
                    {
                        "id": "deepseek",
                        "ready": True,
                        "model": "alpha",
                        "models": ["alpha", "beta"],
                        "hint": "",
                    }
                ],
            },
        )

    @classmethod
    def tearDownClass(cls):
        cls.w.close()
        for p in cls.patches:
            p.stop()
        cls.temp.cleanup()

    def setUp(self):
        self.w.reset()
        self.w.look.setChecked(True)
        self.w.toggle_lookahead(True)
        self.w.coordinator.latency.clear()
        self.w.model.setCurrentText("alpha")
        self.w.choose_model()
        self.sent.clear()

    def wait(self, cond):
        end = time.monotonic() + 6
        while not cond() and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.004)
        self.assertTrue(cond(), self.w.message.text())

    def enter(self, text, append=False):
        w = self.w
        w.prompt.setFocus()
        w.prompt.setText(text)
        QTest.keyClick(
            w.prompt,
            Qt.Key.Key_Return,
            Qt.KeyboardModifier.ShiftModifier if append else Qt.KeyboardModifier.NoModifier,
        )
        self.assertEqual(w.prompt.text(), "")

    def reply(self, i, *plan, error=None):
        ctx = self.sent[i - 1]
        self.w.dispatch_result(
            ctx,
            {
                "id": i,
                "type": "result" if not error else "error",
                "model": ctx["model"],
                "message": "OK",
                "ms": 100,
                "plan": list(plan),
                "error": error,
            },
        )

    def test_ten_replacements_and_stop(self):
        w = self.w
        for i in range(10):
            self.enter(f"change-{i}")
        for i in range(1, 10):
            self.reply(i, {"op": "open"})
        self.assertTrue(w.pending)
        self.assertFalse(w.cell.busy)
        self.reply(10, {"op": "wait", "seconds": 2})
        self.assertTrue(w.cell.busy)
        self.assertTrue(w.go.isEnabled() and not w.prompt.isReadOnly())
        self.enter("立即改道")
        self.assertFalse(w.cell.route_points)
        self.assertEqual(self.sent[-1]["interjection"]["mode"], "replace")
        self.assertIn(self.sent[-1]["observed"]["phase"], ["Braking", "Holding"])
        w.stop()
        self.reply(11, {"op": "open"})
        self.assertFalse(w.cell.busy)
        self.assertIsNone(w.session)

    def test_early_plan_waits_for_brake(self):
        self.enter("move")
        self.reply(1, {"op": "drive", "x": 950, "y": 150})
        self.wait(lambda: self.w.cell.body_axes[0] > 20)
        self.enter("改道")
        self.reply(2, {"op": "wait", "seconds": 1})
        self.assertIsNotNone(self.w.coordinator.deferred)
        self.wait(
            lambda: (
                self.w.cell.frame.execution.active_action
                and self.w.cell.frame.execution.active_action["op"] == "wait"
            )
        )
        self.assertFalse(self.w.cell.route_points)

    def test_append_revokes_staged(self):
        self.enter("first")
        self.reply(1, {"op": "wait", "seconds": 1.1})
        self.w.coordinator.latency["alpha"].append(2)
        self.wait(lambda: len(self.sent) == 2)
        self.assertEqual(self.sent[1]["kind"], "speculative")
        self.reply(2, {"op": "drive", "turn": 45})
        self.assertTrue(self.w.coordinator.staged)
        self.enter("追加", True)
        self.assertTrue(self.w.cell.busy)
        self.wait(lambda: len(self.sent) == 3)
        self.assertEqual(self.sent[-1]["interjection"]["mode"], "append")
        self.assertEqual(len(self.sent[-1]["feedback"]["steps"]), 1)
        self.assertEqual(self.w.cell.body_axes[2], 0)
        self.reply(3)

    def test_unsafe_prediction_recomputes(self):
        self.enter("first")
        self.reply(1, {"op": "wait", "seconds": 1})
        self.w.coordinator.latency["alpha"].append(2)
        self.wait(lambda: len(self.sent) == 2)
        self.reply(2, {"op": "open"})
        self.wait(lambda: len(self.sent) == 3)
        self.assertEqual(self.sent[2]["kind"], "foreground")
        self.assertNotIn("predicted", self.sent[2])
        self.assertEqual(self.sent[2]["feedback"]["steps"][0]["action"]["op"], "wait")

    def test_switch_while_inflight(self):
        w = self.w
        self.enter("保持静止")
        self.assertTrue(w.model.isEnabled())
        w.model.setCurrentText("beta")
        w.choose_model()
        self.assertEqual(self.sent[-1]["model"], "beta")
        self.reply(1, {"op": "open"})
        self.assertTrue(w.pending)
        self.assertFalse(w.cell.busy)
        self.reply(2)
        self.assertFalse(w.pending)

    def test_discard_and_recompute_from_real_feedback(self):
        self.enter("first")
        self.reply(1, {"op": "wait", "seconds": 1.2})
        self.w.coordinator.latency["alpha"].append(2)
        self.wait(lambda: len(self.sent) == 2)
        rid, pred, model = self.w.coordinator.spec
        self.w.coordinator.spec = (rid, replace(pred, base=(9999, 9999)), model)
        self.reply(2, {"op": "drive", "turn": 45})
        self.wait(lambda: len(self.sent) == 3)
        self.assertEqual(self.sent[2]["kind"], "foreground")
        self.assertEqual(self.sent[2]["state"]["body"]["yaw"], 0)
        self.assertNotIn("predicted", self.sent[2])

    def test_resume_and_model_change(self):
        self.enter("first")
        self.reply(1, {"op": "wait", "seconds": 0.2})
        self.wait(lambda: len(self.sent) == 2)
        self.reply(2, error="offline")
        self.w.model.setCurrentText("beta")
        self.w.choose_model()
        self.w.resume_plan()
        self.assertEqual(self.sent[-1]["model"], "beta")
        self.assertEqual(len(self.sent[-1]["feedback"]["steps"]), 1)
        self.reply(2, {"op": "open"})
        self.assertTrue(self.w.pending)
        self.w.prompt.setText("draft")
        self.reply(3)
        self.assertEqual(self.w.prompt.text(), "draft")
        self.assertEqual(len(self.w.history[-1]["plan"]), 1)

    def test_camera_selection_and_tray(self):
        w = self.w
        self.enter("pick")
        self.reply(1, {"op": "pick", "object": "bottle"})
        epoch = w.epoch
        w.view.camera.travel(1, 0, 0, 3)
        w.select("measuring_set")
        self.assertEqual(w.epoch, epoch)
        self.wait(lambda: len(self.sent) == 2)
        self.reply(2)
        self.enter("放到左边托盘")
        self.reply(3, {"op": "transfer", "object": "bottle", "target": "station_a"})
        self.assertEqual(w.cell.held, "bottle")
        self.assertFalse(w.cell.busy)
        self.assertIn("托盘", w.message.text())


if __name__ == "__main__":
    unittest.main()
