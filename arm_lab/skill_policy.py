"""Pluggable SkillPolicy interface, bounded action chunks, and latency-safe runner."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from time import monotonic_ns
from typing import Protocol

import numpy as np

MAX_STEP_MM = 25.0
MAX_HORIZON_MM = 120.0
MIN_GAP_MM = 0.0
MAX_GAP_MM = 94.0


@dataclass(frozen=True, slots=True)
class PolicyObservation:
    seq: int
    stamp_ns: int
    arm: str
    tcp_mm: tuple[float, float, float]
    left_tcp_mm: tuple[float, float, float]
    q_arm: tuple[float, ...]
    tactile_normal_n: tuple[float, ...]
    wrist_wrench: tuple[float, ...]
    goal_mm: tuple[float, float, float]
    amend_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    held: str | None = None
    slip_risk: float = 0.0
    head_rgb_shape: tuple[int, int, int] | None = None


@dataclass(frozen=True, slots=True)
class ActionChunk:
    """Bounded sequence of Cartesian delta waypoints (mm) and gripper aperture."""

    deltas_mm: tuple[tuple[float, float, float], ...]
    grip_gap_mm: float | None = None
    rate_hz: float = 25.0
    confidence: float = 1.0
    source_policy: str = "unknown"
    stamp_ns: int = 0

    def validate(self) -> "ActionChunk":
        if not self.deltas_mm or len(self.deltas_mm) > 64:
            raise ValueError("ActionChunk horizon must be in 1..64")
        if not np.isfinite(self.rate_hz) or not 1.0 <= self.rate_hz <= 100.0:
            raise ValueError("ActionChunk rate_hz out of range")
        if not np.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("ActionChunk confidence out of range")
        if self.grip_gap_mm is not None and (
            not np.isfinite(self.grip_gap_mm)
            or not MIN_GAP_MM <= self.grip_gap_mm <= MAX_GAP_MM
        ):
            raise ValueError("ActionChunk grip_gap_mm out of range")
        arr = np.asarray(self.deltas_mm, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3 or not np.isfinite(arr).all():
            raise ValueError("ActionChunk deltas_mm must be finite Nx3")
        step_norms = np.linalg.norm(arr, axis=1)
        if float(step_norms.max()) > MAX_STEP_MM:
            raise ValueError(f"ActionChunk step {step_norms.max():.2f} mm exceeds {MAX_STEP_MM} mm")
        if float(np.linalg.norm(arr.sum(axis=0))) > MAX_HORIZON_MM:
            raise ValueError("ActionChunk cumulative delta exceeds horizon limit")
        return self


class SkillPolicy(Protocol):
    name: str

    def reset(self, task_spec: dict) -> None: ...

    def predict(self, obs: PolicyObservation) -> ActionChunk: ...


class ResidualChunkPolicy:
    """Closed-loop bounded proportional + tactile-slip-damped action-chunk policy."""

    def __init__(self, name: str = "residual_chunk_v1", *, chunk_len: int = 4, step_mm: float = 8.0):
        self.name = name
        self.chunk_len = max(1, min(16, int(chunk_len)))
        self.step_mm = min(MAX_STEP_MM, max(1.0, float(step_mm)))
        self.task_spec: dict = {}

    def reset(self, task_spec: dict) -> None:
        self.task_spec = dict(task_spec)

    def predict(self, obs: PolicyObservation) -> ActionChunk:
        cur = np.asarray(obs.left_tcp_mm if obs.arm == "left" else obs.tcp_mm, dtype=float)
        target = np.asarray(obs.goal_mm, dtype=float) + np.asarray(obs.amend_mm, dtype=float)
        rem = target - cur
        # Dampen speed automatically when tactile slip risk rises.
        slip_scale = max(0.25, 1.0 - 0.7 * float(obs.slip_risk))
        max_step = self.step_mm * slip_scale
        deltas = []
        pos = cur.copy()
        for _ in range(self.chunk_len):
            err = target - pos
            dist = float(np.linalg.norm(err))
            if dist < 0.25:
                deltas.append((0.0, 0.0, 0.0))
                continue
            move = err * min(1.0, max_step / dist)
            pos += move
            deltas.append((float(move[0]), float(move[1]), float(move[2])))
        return ActionChunk(
            deltas_mm=tuple(deltas),
            grip_gap_mm=self.task_spec.get("grip_gap_mm"),
            rate_hz=25.0,
            confidence=float(min(1.0, 0.5 + 0.5 / (1.0 + float(np.linalg.norm(rem)) / 100.0))),
            source_policy=self.name,
            stamp_ns=monotonic_ns(),
        ).validate()


class ReplayChunkPolicy:
    """Replays demonstration TCP waypoints with bounded closed-loop residual correction."""

    def __init__(self, waypoints_mm: np.ndarray, *, name: str = "demo_replay_v1", step_mm: float = 10.0):
        pts = np.asarray(waypoints_mm, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
            raise ValueError("waypoints_mm must be non-empty Nx3")
        self.name = name
        self.waypoints = pts
        self.step_mm = min(MAX_STEP_MM, max(1.0, float(step_mm)))
        self.cursor = 0

    def reset(self, task_spec: dict) -> None:
        self.cursor = 0

    def predict(self, obs: PolicyObservation) -> ActionChunk:
        cur = np.asarray(obs.left_tcp_mm if obs.arm == "left" else obs.tcp_mm, dtype=float)
        amend = np.asarray(obs.amend_mm, dtype=float)
        while self.cursor + 1 < len(self.waypoints):
            wp = self.waypoints[self.cursor] + amend
            if float(np.linalg.norm(wp - cur)) < 4.0:
                self.cursor += 1
            else:
                break
        target = self.waypoints[self.cursor] + amend
        err = target - cur
        dist = float(np.linalg.norm(err))
        move = err * min(1.0, self.step_mm / max(dist, 1e-9)) if dist >= 0.2 else np.zeros(3)
        return ActionChunk(
            deltas_mm=((float(move[0]), float(move[1]), float(move[2])),),
            rate_hz=25.0,
            confidence=0.95,
            source_policy=self.name,
            stamp_ns=monotonic_ns(),
        ).validate()


@dataclass(slots=True)
class RolloutResult:
    status: str  # reached | safe_hold | preempted | max_chunks
    chunks_executed: int
    final_error_mm: float
    p95_infer_ms: float
    safety_fallbacks: int
    reason: str = ""


class PolicyRunner:
    """Executes any SkillPolicy inside strict latency, collision, and preemption bounds."""

    def __init__(self, policy: SkillPolicy, *, max_latency_ms: float = 80.0):
        self.policy = policy
        self.max_latency_ms = float(max_latency_ms)
        self._pool = ThreadPoolExecutor(max_workers=1)

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _observe(self, cell, arm: str, goal_mm, amend_mm) -> PolicyObservation:
        touch = cell.touch[arm]
        return PolicyObservation(
            seq=int(cell.seq),
            stamp_ns=monotonic_ns(),
            arm=arm,
            tcp_mm=tuple(float(v) for v in cell.tcp),
            left_tcp_mm=tuple(float(v) for v in cell.wbc.pose(cell, "left")[:3]),
            q_arm=tuple(float(v) for v in cell.d.qpos[cell.jmap.side(arm).arm.qpos]),
            tactile_normal_n=tuple(float(v) for v in touch.force),
            wrist_wrench=tuple(float(v) for v in touch.wrench),
            goal_mm=tuple(float(v) for v in goal_mm),
            amend_mm=tuple(float(v) for v in amend_mm),
            held=cell.held,
            slip_risk=float(touch.risk),
        )

    def _infer_bounded(self, obs: PolicyObservation) -> tuple[ActionChunk | None, float, str]:
        t0 = monotonic_ns()
        fut = self._pool.submit(self.policy.predict, obs)
        try:
            chunk = fut.result(timeout=self.max_latency_ms / 1000.0)
            elapsed_ms = (monotonic_ns() - t0) / 1e6
            if elapsed_ms > self.max_latency_ms:
                return None, elapsed_ms, f"inference latency {elapsed_ms:.1f} ms > {self.max_latency_ms:.1f} ms"
            return chunk.validate(), elapsed_ms, ""
        except FutureTimeout:
            return None, (monotonic_ns() - t0) / 1e6, "policy inference timeout"
        except (ValueError, TypeError, RuntimeError, ArithmeticError) as exc:
            return None, (monotonic_ns() - t0) / 1e6, f"invalid policy output: {exc}"

    def run_on_cell(
        self,
        cell,
        goal_mm,
        *,
        arm: str = "right",
        max_chunks: int = 30,
        tol_mm: float = 3.0,
        ticks_per_step: int = 25,
        on_step: Callable[[int, PolicyObservation], dict | None] | None = None,
        recorder=None,
    ) -> RolloutResult:
        """Drive a live WetCell via ActionEnvelope steering + 500 Hz WBC safety envelope."""
        self.policy.reset({"arm": arm, "goal_mm": list(goal_mm)})
        amend = np.zeros(3, dtype=float)
        latencies: list[float] = []
        fallbacks = 0
        executed = 0

        for idx in range(max_chunks):
            obs = self._observe(cell, arm, goal_mm, amend)
            if on_step is not None:
                hook = on_step(idx, obs)
                if hook:
                    if hook.get("stop") or hook.get("hold"):
                        op = "stop" if hook.get("stop") else "hold"
                        cell.steer(cell.skills.envelope({"op": op, "arm": arm}))
                        cell.advance(20)
                        cur = np.asarray(
                            cell.wbc.pose(cell, arm)[:3], dtype=float
                        )
                        err = float(np.linalg.norm(np.asarray(goal_mm) + amend - cur))
                        return RolloutResult(
                            status="preempted",
                            chunks_executed=executed,
                            final_error_mm=err,
                            p95_infer_ms=float(np.percentile(latencies, 95)) if latencies else 0.0,
                            safety_fallbacks=fallbacks,
                            reason=op,
                        )
                    if "amend_mm" in hook:
                        amend = amend + np.asarray(hook["amend_mm"], dtype=float)
                        obs = self._observe(cell, arm, goal_mm, amend)

            cur = np.asarray(obs.left_tcp_mm if arm == "left" else obs.tcp_mm, dtype=float)
            target = np.asarray(goal_mm, dtype=float) + amend
            err = float(np.linalg.norm(target - cur))
            if err <= tol_mm:
                return RolloutResult(
                    status="reached",
                    chunks_executed=executed,
                    final_error_mm=err,
                    p95_infer_ms=float(np.percentile(latencies, 95)) if latencies else 0.0,
                    safety_fallbacks=fallbacks,
                )

            chunk, infer_ms, err_msg = self._infer_bounded(obs)
            latencies.append(infer_ms)
            if chunk is None:
                fallbacks += 1
                cell.steer(cell.skills.envelope({"op": "hold", "arm": arm}))
                cell.advance(10)
                return RolloutResult(
                    status="safe_hold",
                    chunks_executed=executed,
                    final_error_mm=err,
                    p95_infer_ms=float(np.percentile(latencies, 95)),
                    safety_fallbacks=fallbacks,
                    reason=err_msg,
                )

            # Execute bounded Cartesian chunk via SkillRuntime + WBC + CollisionGuard.
            from action_constraints import LIMITS, min_duration

            waypoint = cur.copy()
            for delta in chunk.deltas_mm:
                step_vec = np.asarray(delta, dtype=float)
                if float(np.linalg.norm(step_vec)) < 1e-4:
                    continue
                waypoint = waypoint + step_vec
                now_tcp = np.asarray(cell.wbc.pose(cell, arm)[:3], dtype=float)
                dist_mm = float(np.linalg.norm(waypoint - now_tcp))
                min_s = min_duration(dist_mm, LIMITS["tcp_derivatives_mm"])
                duration = max(0.18, min_s * 1.25, ticks_per_step * cell.m.opt.timestep)
                step_ticks = max(ticks_per_step, int(np.ceil(duration / cell.m.opt.timestep)) + 4)
                cmd = cell.skills.envelope(
                    {
                        "op": "reach",
                        "arm": arm,
                        "x": float(waypoint[0]),
                        "y": float(waypoint[1]),
                        "z": float(waypoint[2]),
                        "duration": duration,
                    }
                )
                reply = cell.steer(cmd)
                if not reply.accepted:
                    fallbacks += 1
                    cell.steer(cell.skills.envelope({"op": "hold", "arm": arm}))
                    cell.advance(10)
                    return RolloutResult(
                        status="safe_hold",
                        chunks_executed=executed,
                        final_error_mm=err,
                        p95_infer_ms=float(np.percentile(latencies, 95)),
                        safety_fallbacks=fallbacks,
                        reason=reply.reason,
                    )
                cell.advance(step_ticks)
                if cell.error:
                    fallbacks += 1
                    return RolloutResult(
                        status="safe_hold",
                        chunks_executed=executed,
                        final_error_mm=err,
                        p95_infer_ms=float(np.percentile(latencies, 95)),
                        safety_fallbacks=fallbacks,
                        reason=cell.error,
                    )
                if recorder is not None:
                    recorder.capture_cell(cell, action={"arm": arm, "delta_mm": list(delta)})
            executed += 1

        cur = np.asarray(cell.wbc.pose(cell, arm)[:3], dtype=float)
        final_err = float(np.linalg.norm(np.asarray(goal_mm) + amend - cur))
        return RolloutResult(
            status="reached" if final_err <= tol_mm else "max_chunks",
            chunks_executed=executed,
            final_error_mm=final_err,
            p95_infer_ms=float(np.percentile(latencies, 95)) if latencies else 0.0,
            safety_fallbacks=fallbacks,
        )
