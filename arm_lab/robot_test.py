"""Local, memory-only MSD robot I/O loopback and failure tests. No hardware dependencies."""

import json
import sys
import time
import unittest
from pathlib import Path


def mock(mode="normal"):
    # Intentionally stdlib-only: the subprocess performs no SDK, file or network I/O.
    q = [[0.0] * 29 for _ in range(2)]
    lease = counter = last = 0
    for line in sys.stdin.buffer:
        request = json.loads(line)
        op = request["op"]
        now = time.monotonic_ns()
        if now >= request["deadline_ns"] or (lease and now >= lease):
            return
        if mode == "blocked":
            time.sleep(5)
        if mode == "eof":
            return
        if mode == "oversize":
            print("!" * 16400, flush=True)
            return
        record = {"v": 1, "id": request["id"], "stamp_ns": now}
        if mode == "wrong_id":
            record["id"] += 1
        if op == "read":
            counter += 1
            if mode == "stale":
                record["stamp_ns"] -= 10_000_000_000
            if mode == "future":
                record["stamp_ns"] += 10_000_000_000
            record.update(
                op="state",
                seq=1 if mode == "duplicate" else counter,
                q=q,
                dq=[[0.0] * 29 for _ in range(2)],
                enabled=bool(lease),
                estop=mode == "estop" or (mode == "trip" and bool(lease)),
            )
        else:
            accepted = False
            if op in ("enable", "heartbeat"):
                accepted = (op == "enable") == (not lease)
                lease = request["lease_until_ns"]
            elif op == "target":
                if mode == "no_ack":
                    time.sleep(5)
                seq = request["target_seq"]
                accepted = bool(lease and seq > last and request["state_seq"] == counter)
                if accepted:
                    q = request["q"]
                    last = seq
                record["target_seq"] = seq + 1 if mode == "bad_ack" else seq
            elif op == "estop":
                accepted = True
                lease = 0
            record.update(op="ack", accepted=accepted)
            record["for"] = op
        print(json.dumps(record, separators=(",", ":")), flush=True)
        if op == "estop":
            return


if __name__ == "__main__" and sys.argv[1:2] == ["--mock"]:
    mock(*sys.argv[2:])
    sys.exit()


def _driver(mode="normal"):
    return [sys.executable, str(Path(__file__).resolve()), "--mock", mode]


class RobotIOTests(unittest.TestCase):
    def writable(self, mode="normal", **options):
        # Synthetic fixture values only. Never sent to a real controller.
        import numpy as np
        from robot_io import JointLimits, RobotIO

        ones = np.ones((2, 29))
        settings = {
            "allow_write": True,
            "limits": JointLimits(-ones, ones, ones),
            "timeout_ms": 1000,
            "max_age_ms": 500,
            "deadman_ms": 500,
        }
        return RobotIO(_driver(mode), **(settings | options))

    def test_read_only(self):
        from robot_io import JointTarget, RobotError, RobotIO

        with RobotIO(_driver(), timeout_ms=1000) as robot:
            s = robot.read()
            self.assertEqual(s.q.shape, (2, 29))
            self.assertFalse(s.q.flags.writeable)
            self.assertIs(s, robot.latest)
            self.assertRaises(RobotError, robot.enable)
            self.assertRaises(RobotError, robot.send, JointTarget(1, time.monotonic_ns(), s.q))
            self.assertFalse(robot.read().enabled)
            json.dumps(s.as_dict())
        self.assertRaises(RobotError, robot.open)
        self.assertRaises(ValueError, RobotIO, _driver(), allow_write=True)
        self.assertRaises(ValueError, RobotIO, "shell string")

    def test_write_ack_and_stop(self):
        import numpy as np
        from robot_io import JointTarget, RobotError

        with self.writable() as robot:
            robot.read()
            self.assertEqual(robot.enable().op, "enable")
            state = robot.read()
            self.assertTrue(state.enabled)
            self.assertEqual(robot.heartbeat().op, "heartbeat")
            q = state.q.copy()
            q[0, 0], q[1, -1] = 1.0e-6, -1.0e-6
            target = JointTarget(1, time.monotonic_ns(), q)
            q[:] = 0
            ack = robot.send(target)
            self.assertEqual(ack.target_seq, 1)
            np.testing.assert_array_equal(robot.read().q, target.q)
            self.assertEqual(robot.estop().op, "estop")
            self.assertRaises(RobotError, robot.heartbeat)
            self.assertRaises(RobotError, robot.send, target)

    def test_feedback_faults(self):
        from robot_io import RobotError, RobotIO

        for mode in ("eof", "oversize", "stale", "future", "duplicate", "wrong_id"):
            with self.subTest(mode=mode), RobotIO(_driver(mode), timeout_ms=1000) as robot:
                if mode == "duplicate":
                    robot.read()
                self.assertRaises(RobotError, robot.read)
                self.assertTrue(robot.fault)
                self.assertRaises(RobotError, robot.read)

    def test_deadline_and_deadman(self):
        from robot_io import RobotError, RobotIO

        with RobotIO(_driver("blocked"), timeout_ms=100) as robot:
            start = time.monotonic()
            self.assertRaises(RobotError, robot.read)
            self.assertLess(time.monotonic() - start, 0.6)
        with self.writable(deadman_ms=50) as robot:
            robot.read()
            robot.enable()
            robot.read()
            time.sleep(0.12)
            self.assertTrue(robot.fault)
            self.assertRaises(RobotError, robot.heartbeat)

    def test_interlocks(self):
        from robot_io import RobotError

        with self.writable("estop") as robot:
            self.assertTrue(robot.read().estop)
            self.assertRaises(RobotError, robot.enable)
        with self.writable("trip") as robot:
            robot.read()
            robot.enable()
            self.assertRaises(RobotError, robot.read)
        with self.writable() as robot:
            self.assertRaises(RobotError, robot.enable)

    def test_invalid_targets(self):
        import numpy as np
        from robot_io import JointTarget, RobotError

        for invalid in (np.zeros(29), np.full((2, 29), np.nan), np.full((2, 29), np.inf)):
            self.assertRaises(ValueError, JointTarget, 1, time.monotonic_ns(), invalid)
        for mode in ("limit", "velocity", "old", "future_target", "repeated", "bad_ack", "no_ack"):
            with self.subTest(mode=mode), self.writable(mode) as robot:
                robot.read()
                robot.enable()
                q = robot.read().q.copy()
                if mode == "repeated":
                    robot.send(JointTarget(1, time.monotonic_ns(), q))
                q[1, 28] = {"limit": 2, "velocity": 0.9}.get(mode, 0.0)
                timestamp = time.monotonic_ns() + {
                    "old": -1_000_000_000,
                    "future_target": 1_000_000_000,
                }.get(mode, 0)
                target = JointTarget(1, timestamp, q)
                self.assertRaises(RobotError, robot.send, target)
                self.assertRaises(RobotError, robot.send, target)

    def test_camera(self):
        import numpy as np
        from robot_io import LatestFrame

        mailbox = LatestFrame()
        self.assertIsNone(mailbox.get())
        source = np.zeros((8, 16, 3), np.uint8)
        old = mailbox.publish(source, time.monotonic_ns() - 1_000_000_000)
        self.assertIsNone(mailbox.get())
        source[:] = 7
        frame = mailbox.publish(source[:, ::-1])
        self.assertTrue(frame.image.flags.c_contiguous)
        self.assertFalse(frame.image.flags.writeable)
        self.assertFalse(old.image.any())
        self.assertIs(mailbox.get(after=old.seq), frame)
        self.assertIsNone(mailbox.get(after=frame.seq))
        self.assertRaises(ValueError, mailbox.publish, source, old.stamp_ns)


def benchmark():
    import numpy as np
    from robot_io import JointTarget, RobotIO

    for phase in ("state", "state_target"):
        samples = []
        session = (
            RobotIO(_driver(), timeout_ms=1000) if phase == "state" else RobotIOTests().writable()
        )
        with session as robot:
            robot.read()
            if phase == "state_target":
                robot.enable()
            for i in range(2050):
                then = time.monotonic_ns()
                state = robot.read()
                if phase == "state_target":
                    if i % 100 == 0:
                        robot.heartbeat()
                    robot.send(JointTarget(i + 1, time.monotonic_ns(), state.q))
                samples.append(time.monotonic_ns() - then)
        sample_us = np.asarray(samples[50:]) / 1000
        print(
            phase,
            "Hz",
            round(1.0e6 / sample_us.mean()),
            "p50/p95/p99 us",
            np.percentile(sample_us, [50, 95, 99]).round(1).tolist(),
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        benchmark()
    else:
        unittest.main()
