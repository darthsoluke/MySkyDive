"""Offline JSONL transport tests. The child deliberately replies after cancellation."""

import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from planner_client import PlannerClient
from PyQt6.QtCore import QCoreApplication


def fixture():
    buf = []
    out = sys.stdout.buffer
    for line in sys.stdin.buffer:
        msg = json.loads(line)
        test = msg.get("case")
        if test == "exit":
            return
        if test == "bad":
            out.write(b"garbage\n")
            out.flush()
            continue
        if test == "hold":
            continue
        if msg.get("op") == "cancel":
            msg.update(type="cancel_ack", accepted=True)
        else:
            msg.update(type="result", message="收到指令", plan=[{"op": "pick"}])

        def encode(value):
            return (json.dumps(value, ensure_ascii=False) + "\n").encode()

        data = encode(msg)
        if test == "burst":
            buf.append(data)
            if len(buf) < 100:
                continue
            data = b"".join(reversed(buf))
        elif test == "split":
            pos = data.index("收".encode()) + 1
            out.write(data[:pos])
            out.flush()
            time.sleep(0.03)
            data = data[pos:]
        elif test == "late":
            time.sleep(0.1)
        elif test == "stale":
            data = encode(dict(msg, epoch=msg["epoch"] - 1)) + data
        elif test == "progress":
            data = encode(dict(msg, type="accepted")) + encode(dict(msg, type="streaming")) + data
        out.write(data)
        out.flush()


class PlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QCoreApplication.instance() or QCoreApplication([])

    def setUp(self):
        self.client = PlannerClient(
            sys.executable, ["-u", str(Path(__file__).resolve()), "--fixture"]
        )
        self.addCleanup(self.client.close)
        self.results = []
        self.acks = []
        self.client.finished.connect(lambda ctx, msg: self.results.append(msg))
        self.client.cancel_ack.connect(self.acks.append)

    def wait(self, done):
        deadline = time.monotonic() + 6
        while not done() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.002)
        self.assertTrue(done())

    def test_cancel_hundred_same_pid(self):
        self.client.submit({})
        self.wait(lambda: len(self.results) == 1)
        pid = self.client.process.processId()
        self.assertGreater(pid, 0)
        targets = []
        for epoch in range(100):
            rid = self.client.submit({"epoch": epoch})
            targets.append(rid)
            self.assertTrue(self.client.cancel(rid))
            self.assertFalse(self.client.cancel(rid))
        self.wait(lambda: len(self.acks) == 100)
        self.assertEqual([m["target_id"] for m in self.acks], targets)
        self.assertEqual(len(self.results), 1)
        self.assertEqual(pid, self.client.process.processId())
        self.assertFalse(self.client.pending)

    def test_burst(self):
        ids = [self.client.submit({"case": "burst"}) for _ in range(100)]
        self.wait(lambda: len(self.results) == 100)
        self.assertEqual([m["id"] for m in self.results], ids[::-1])

    def test_utf8_and_events(self):
        events = []
        self.client.progress.connect(events.append)
        self.client.submit({"case": "split"})
        self.client.submit({"case": "progress"})
        self.wait(lambda: len(self.results) == 2)
        self.assertEqual(self.results[0]["message"], "收到指令")
        self.assertEqual([e["type"] for e in events], ["accepted", "streaming"])

    def test_cancel_epoch_and_stale_packets(self):
        self.client.submit({"case": "late", "epoch": 1})
        self.client.submit({"case": "hold", "epoch": 1, "kind": "speculative"})
        meta = self.client.submit({"op": "models", "epoch": 1})
        current = self.client.submit({"epoch": 2, "case": "stale"})
        self.client.cancel_epoch(1)
        self.wait(lambda: len(self.acks) == 2)
        self.assertEqual([(r["id"], r["epoch"]) for r in self.results], [(meta, 1), (current, 2)])

    def test_gui_epoch_fence_rejects_already_queued_result(self):
        from g1_app import Lab

        lab = MagicMock()
        lab.pending = True
        lab.epoch = 8
        lab.session = SimpleNamespace(session_id="s", observation_seq=5, provider="chatgpt")
        lab.view.catalog.return_value = {"bottle": {}}
        ctx = {
            "op": "plan",
            "provider": "chatgpt",
            "kind": "foreground",
            "session_id": "s",
            "epoch": 8,
            "observation_seq": 5,
        }
        result = {
            "type": "result",
            "model": "test",
            "message": "pick",
            "ms": 5,
            "plan": [{"op": "pick", "object": "bottle"}],
        }
        for change in (
            {"epoch": 7},
            {"session_id": "old"},
            {"observation_seq": 4},
            {"kind": "speculative"},
        ):
            Lab.receive(lab, ctx | change, result)
            self.assertTrue(lab.pending)
            lab.execute.assert_not_called()
        Lab.receive(lab, ctx, result)
        Lab.receive(lab, ctx, result)
        lab.execute.assert_called_once()
        lab.prompt.clear.assert_not_called()
        lab.callback_error.assert_not_called()

    def test_close_reaps_pending_child(self):
        self.client.submit({"case": "hold"})
        proc = self.client.process
        self.wait(lambda: proc.processId() > 0)
        self.client.close()
        self.assertEqual(proc.processId(), 0)
        self.assertFalse(self.client.pending)
        self.assertFalse(self.results)

    def test_deadlines(self):
        old = self.client.submit({"case": "late"}, timeout_ms=30)
        new = self.client.submit({}, timeout_ms=5000)
        self.wait(lambda: len(self.acks) == 1)
        self.assertEqual(
            [(r["id"], r["type"]) for r in self.results], [(old, "error"), (new, "result")]
        )
        self.assertEqual(self.acks[0]["target_id"], old)

    def test_crash_and_protocol_failure_restart(self):
        for mode in ["exit", "bad"]:
            self.results.clear()
            self.client.submit({"case": "hold"})
            self.client.submit({"case": mode})
            self.wait(lambda: len(self.results) == 2)
            self.assertEqual([m["type"] for m in self.results], ["error", "error"])
            self.client.submit({})
            self.wait(lambda: len(self.results) == 3)
            self.assertEqual(self.results[-1]["type"], "result")
            self.assertFalse(self.client.pending)


if __name__ == "__main__":
    if sys.argv[1:] == ["--fixture"]:
        fixture()
    else:
        unittest.main()
