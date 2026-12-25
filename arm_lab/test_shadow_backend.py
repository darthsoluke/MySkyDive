"""M8 tests: read-only ShadowBackend digital twin, hardware write refusal, and residual metrics."""

import sys
import unittest
from pathlib import Path
from time import monotonic_ns

import numpy as np
from robot_io import SHAPE, JointLimits, JointState, RobotError, RobotIO
from shadow_backend import ShadowBackend

TWIN = [sys.executable, str(Path(__file__).with_name("twin_driver.py"))]


class ShadowBackendTests(unittest.TestCase):
    def test_refuses_writable_robot_io_and_all_write_calls(self):
        # ShadowBackend must refuse any RobotIO configured with allow_write=True.
        limits = JointLimits(
            np.full(SHAPE, -10.0), np.full(SHAPE, 10.0), np.full(SHAPE, 20.0)
        )
        with (
            RobotIO(TWIN, limits=limits, allow_write=True, startup_ms=10000) as writable,
            self.assertRaises(RobotError),
        ):
            ShadowBackend(writable)

        # Even in read-only mode, ShadowBackend itself must refuse all actuation RPCs.
        with ShadowBackend() as shadow:
            for op in ("steer", "submit", "commit_candidate", "send_target", "enable", "external_target"):
                with self.assertRaises(RobotError):
                    getattr(shadow, op)({})

    def test_live_readonly_twin_mirror_and_residual_quantification(self):
        """Consume real read-only RobotIO(allow_write=False) stream from twin_driver.py."""
        with (
            RobotIO(TWIN, allow_write=False, startup_ms=10000, timeout_ms=500) as io,
            ShadowBackend(io, history_limit=128) as shadow,
        ):
            self.assertFalse(io._write)
            for _ in range(25):
                res = shadow.poll_once()
                self.assertFalse(res.estop)
                self.assertFalse(res.enabled)
                self.assertLess(res.q_rms_deg, 1.0)
                self.assertLess(res.right_tcp_err_mm, 2.0)
            summary = shadow.summary()
            self.assertTrue(summary["read_only"])
            self.assertEqual(summary["samples"], 25)
            self.assertEqual(summary["estop_events"], 0)

    def test_injected_residual_and_bounded_memory_long_run(self):
        """Quantify known injected joint offset and verify O(1) memory over 300 frames."""
        rng = np.random.default_rng(808)
        with ShadowBackend(history_limit=100) as shadow:
            base_q = shadow.reference.d.qpos[shadow._pos].copy()
            zero_dq = np.zeros_like(base_q)
            stamp = monotonic_ns()
            for seq in range(1, 301):
                stamp += 2_000_000
                # Inject a known 2.0 deg arm-joint residual on right shoulder joint.
                noisy_q = base_q.copy()
                noisy_q[1, 0] += np.radians(2.0)
                noisy_q += rng.normal(0.0, np.radians(0.05), size=noisy_q.shape)
                res = shadow.ingest_state(
                    JointState(seq, stamp, noisy_q, zero_dq, estop=(seq == 300), enabled=False),
                    reference_q=base_q,
                )
                self.assertGreater(res.q_max_deg, 1.7)
                self.assertGreater(res.right_tcp_err_mm, 5.0)
            summary = shadow.summary()
            self.assertEqual(summary["samples"], 300)
            self.assertEqual(summary["retained"], 100)  # Bounded ring buffer, no leak!
            self.assertEqual(summary["estop_events"], 1)
            self.assertGreater(summary["right_tcp_p95_mm"], 5.0)
            self.assertLess(summary["left_tcp_p95_mm"], 2.0)


if __name__ == "__main__":
    unittest.main()
