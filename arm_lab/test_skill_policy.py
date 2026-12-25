"""M8 tests: pluggable SkillPolicy, safety/timeout guards, demo recorder, and domain randomization."""

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from demo_recorder import DemoRecorder, load_episode
from policy_eval import DomainRandomization, PolicyEvaluator
from skill_policy import (
    ActionChunk,
    PolicyObservation,
    PolicyRunner,
    ReplayChunkPolicy,
    ResidualChunkPolicy,
)
from wet_cell import WetCell


class SlowPolicy:
    name = "slow_policy"

    def reset(self, task_spec: dict) -> None:
        pass

    def predict(self, obs: PolicyObservation) -> ActionChunk:
        time.sleep(0.15)
        return ActionChunk(deltas_mm=((1.0, 0.0, 0.0),), source_policy=self.name)


class MaliciousNaNPolicy:
    name = "nan_policy"

    def reset(self, task_spec: dict) -> None:
        pass

    def predict(self, obs: PolicyObservation) -> ActionChunk:
        return ActionChunk(deltas_mm=((float("nan"), 0.0, 0.0),), source_policy=self.name)


class OversizedPolicy:
    name = "oversized_policy"

    def reset(self, task_spec: dict) -> None:
        pass

    def predict(self, obs: PolicyObservation) -> ActionChunk:
        return ActionChunk(deltas_mm=((250.0, 0.0, 0.0),), source_policy=self.name)


class SkillPolicyTests(unittest.TestCase):
    def test_residual_policy_amend_and_preemption(self):
        c = WetCell()
        try:
            start = c.tcp.copy()
            goal = start + np.array([32.0, -18.0, 12.0])
            policy = ResidualChunkPolicy(chunk_len=2, step_mm=8.0)

            # 1. Online amend mid-rollout shifts final target cleanly without restarting.
            amend_shift = np.array([0.0, -12.0, 6.0])
            amended = [False]

            def on_step(idx, _obs):
                if idx == 1 and not amended[0]:
                    amended[0] = True
                    return {"amend_mm": amend_shift.tolist()}
                return None

            with PolicyRunner(policy, max_latency_ms=100.0) as runner:
                res = runner.run_on_cell(c, goal, arm="right", max_chunks=25, on_step=on_step)
            self.assertEqual(res.status, "reached", res)
            self.assertEqual(res.safety_fallbacks, 0)
            self.assertLess(res.final_error_mm, 3.0)
            np.testing.assert_allclose(c.tcp, goal + amend_shift, atol=3.5)

            # 2. Mid-rollout preemption stops immediately.
            c.reset()
            with PolicyRunner(policy, max_latency_ms=100.0) as runner:
                pre = runner.run_on_cell(
                    c,
                    c.tcp + np.array([45.0, -25.0, 15.0]),
                    arm="right",
                    on_step=lambda i, _o: {"stop": True} if i == 1 else None,
                )
            self.assertEqual(pre.status, "preempted")
            self.assertEqual(pre.reason, "stop")
            self.assertIsNone(c.error)
        finally:
            c.close()

    def test_timeout_and_malformed_policy_fallback_to_safe_hold(self):
        c = WetCell()
        try:
            goal = c.tcp + np.array([25.0, -10.0, 10.0])
            with PolicyRunner(SlowPolicy(), max_latency_ms=30.0) as r1:
                out1 = r1.run_on_cell(c, goal)
            self.assertEqual(out1.status, "safe_hold")
            self.assertEqual(out1.safety_fallbacks, 1)
            self.assertIn("timeout", out1.reason)

            with PolicyRunner(MaliciousNaNPolicy(), max_latency_ms=100.0) as r2:
                out2 = r2.run_on_cell(c, goal)
            self.assertEqual(out2.status, "safe_hold")
            self.assertEqual(out2.safety_fallbacks, 1)

            with PolicyRunner(OversizedPolicy(), max_latency_ms=100.0) as r3:
                out3 = r3.run_on_cell(c, goal)
            self.assertEqual(out3.status, "safe_hold")
            self.assertEqual(out3.safety_fallbacks, 1)
        finally:
            c.close()

    def test_demo_record_reload_replay_and_domain_randomized_eval(self):
        with tempfile.TemporaryDirectory() as td:
            ep_dir = Path(td) / "demo_ep"
            c = WetCell()
            try:
                goal = c.tcp + np.array([30.0, -20.0, 14.0])
                rec = DemoRecorder("reach_demo", seed=7)
                with PolicyRunner(ResidualChunkPolicy(chunk_len=2, step_mm=8.0)) as runner:
                    res = runner.run_on_cell(c, goal, arm="right", recorder=rec)
                self.assertEqual(res.status, "reached")
                rec.save(ep_dir, success=True)
            finally:
                c.close()

            manifest, data = load_episode(ep_dir)
            self.assertTrue(manifest["success"])
            self.assertGreater(manifest["steps"], 2)
            self.assertEqual(data["q_pos"].shape[1], 58)
            self.assertEqual(data["tactile_right_n"].shape[1], 5)
            self.assertEqual(data["wrist_right_ft"].shape[1], 6)

            # Replay recorded demonstration waypoints with ReplayChunkPolicy!
            replay = ReplayChunkPolicy(data["tcp_right_mm"], step_mm=10.0)
            c2 = WetCell()
            try:
                with PolicyRunner(replay) as runner:
                    rep_res = runner.run_on_cell(c2, data["tcp_right_mm"][-1], max_chunks=35)
                self.assertEqual(rep_res.status, "reached")
                self.assertLess(rep_res.final_error_mm, 3.0)
            finally:
                c2.close()

            # Domain-randomized evaluation across 4 held-out seeds.
            evaluator = PolicyEvaluator(
                ResidualChunkPolicy(chunk_len=2, step_mm=9.0),
                randomization=DomainRandomization(goal_jitter_mm=15.0),
            )
            eval_dir = Path(td) / "eval_runs"
            report = evaluator.evaluate(
                goal, seeds=(201, 202, 203, 204), arm="right", record_dir=eval_dir
            )
            self.assertEqual(report["total"], 4)
            self.assertEqual(report["passed"], 4, report)
            self.assertEqual(report["safety_fallbacks"], 0)
            self.assertTrue((eval_dir / "seed_201" / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
