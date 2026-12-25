"""Black-box v1 checks. No endpoint injection, credential or recording device."""

import json
import os
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace

from live_context import LiveContext

PROGRAM = (
    Path(__file__).resolve().parents[1]
    / "target"
    / "release"
    / ("myskydive.exe" if os.name == "nt" else "myskydive")
)


def run(*messages):
    raw = "".join(json.dumps({"v": 1, **m}, ensure_ascii=False) + "\n" for m in messages)
    proc = subprocess.run(
        [str(PROGRAM), "lab-live"],
        input=raw,
        capture_output=True,
        encoding="utf8",
        timeout=8,
        check=True,
    )
    return [json.loads(line) for line in proc.stdout.splitlines()]


class BridgeTests(unittest.TestCase):
    def test_providers_and_close(self):
        p, end = run({"op": "live_providers"}, {"op": "live_close"})
        self.assertEqual(p["v"], 1)
        self.assertEqual(
            set(p["models"]),
            {"gemini-live-1", "gemini-4-live", "gemini-live-duplex-1", "gpt-realtime-2.1"},
        )
        self.assertEqual(end["type"], "closed")

    def test_scopes(self):
        scopes = ["speech", "response", "action", "task"] * 25
        events = run(*({"op": "live_interrupt", "scope": s} for s in scopes), {"op": "live_close"})
        self.assertEqual([e["scope"] for e in events[:-1]], scopes)
        self.assertTrue(all(e["type"] == "interrupted" for e in events[:-1]))
        for stop in [
            {"op": "live_interrupt", "scope": "stop"},
            {"op": "live_text", "text": "紧急停止"},
        ]:
            self.assertEqual([e["type"] for e in run(stop)], ["local_stop", "closed"])

    def test_no_secrets(self):
        for k in ("url", "proxy", "api_key", "token", "endpoint"):
            (event,) = run(
                {"op": "live_open", "live_id": "test", "model": "gemini-4-live", k: "private"}
            )
            self.assertEqual(event["type"], "error")
            self.assertNotIn("private", str(event))

    def test_generation_and_replay(self):
        # Attach the actual Python tool dispatcher without a network session.
        s = SimpleNamespace(
            session_id="a",
            epoch=1,
            execution=SimpleNamespace(action_id=2, paused=False),
            revisions={},
            tray_revision=1,
            robot={"busy": False},
            grasp=SimpleNamespace(object_id=None),
        )
        ctx = LiveContext(SimpleNamespace(latest=lambda: s), SimpleNamespace(epoch=1), None, None)
        ctx.connect(1)
        ctx.key = ctx.signature(s)
        call = dict(**ctx.header(), name="report", call_id="one", arguments={"text": "ok"})
        self.assertEqual(ctx.dispatch(call)["text"], "ok")
        with self.assertRaises(ValueError):
            ctx.dispatch(call)
        ctx.disconnect()
        ctx.connect(2)
        ctx.key = ctx.signature(s)
        with self.assertRaises(ValueError):
            ctx.dispatch(call)


if __name__ == "__main__":
    unittest.main()
