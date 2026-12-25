"""Pure prediction and commit checks shared by Qt and Process C."""

import math
from dataclasses import dataclass

import numpy as np
from execution import State

PREDICTABLE = frozenset(("drive", "navigate", "wait", "body", "joints", "move"))


@dataclass(frozen=True, slots=True)
class PredictedOutcome:
    session_id: str
    epoch: int
    parent_action_id: int
    scene_revision: int
    measurement_version: int
    held: str | None
    source: str
    base: tuple
    yaw: float
    tcp: tuple
    orientation: tuple
    remaining_s: float
    grasp_revision: int = 0
    owners: tuple = ()


@dataclass(frozen=True, slots=True)
class GuardDecision:
    accepted: bool
    reason: str = ""


def angular_error(a, b):
    def rotation(angles):
        x, y, z = map(math.radians, angles)
        c, s = math.cos, math.sin
        return (
            np.array([[c(z), -s(z), 0], [s(z), c(z), 0], [0, 0, 1]])
            @ np.array([[c(y), 0, s(y)], [0, 1, 0], [-s(y), 0, c(y)]])
            @ np.array([[1, 0, 0], [0, c(x), -s(x)], [0, s(x), c(x)]])
        )

    return math.degrees(math.acos(np.clip((np.trace(rotation(a).T @ rotation(b)) - 1) / 2, -1, 1)))


class Lookahead:
    @staticmethod
    def predict(snapshot):
        e = snapshot.execution
        g = snapshot.grasp
        target = e.expected
        op = (e.active_action or {}).get("op")
        if (
            snapshot.robot.get("support")
            or bool(snapshot.robot.get("arm_channels"))
            or op not in PREDICTABLE
            or not target
            or e.state != State.EXECUTING
            or e.paused
            or e.error
            or e.recovery_required
            or snapshot.robot["workspace"] != "wet"
            or g.transfer_phase
            or g.releasing
            or g.lost_ticks
            or (g.object_id and not g.stable)
            or (g.contacts and not g.object_id)
            or (op in ("move", "joints", "body") and (g.object_id or g.contacts))
        ):
            return None
        return PredictedOutcome(
            snapshot.session_id,
            snapshot.epoch,
            e.action_id,
            snapshot.scene_revision,
            len(snapshot.measurements),
            g.object_id,
            g.source,
            tuple(target["base"]),
            target["yaw"],
            tuple(target["tcp"]),
            tuple(target["orientation"]),
            e.remaining_s,
            g.revision,
            g.owners,
        )

    @staticmethod
    def schedule(prediction, latency_stats):
        p90 = (
            float(np.percentile(latency_stats, 90, method="higher")) if len(latency_stats) else 3.0
        )
        return 0.1 < prediction.remaining_s <= min(8.0, max(0.4, p90 + 0.15))

    @staticmethod
    def safe(plan, held):
        if len(plan) != 1:
            return False
        if "arm" in plan[0]:
            return False
        op = plan[0].get("op")
        return op in ("wait", "drive", "navigate") or (
            not held and op in ("body", "move", "joints")
        )

    @staticmethod
    def validate(candidate, actual):
        p = candidate.prediction
        e = actual.execution
        g = actual.grasp
        r = actual.robot
        if not p or not Lookahead.safe(candidate.command.plan, g.object_id):
            return GuardDecision(False, "候选动作需要实际观测确认")
        if (p.session_id, p.epoch, p.parent_action_id) != (
            actual.session_id,
            actual.epoch,
            e.action_id,
        ):
            return GuardDecision(False, "父动作已过期")
        if e.state != State.COMPLETED or e.error or e.paused or e.recovery_required:
            return GuardDecision(False, "父动作未成功")
        if p.scene_revision != actual.scene_revision or p.measurement_version != len(
            actual.measurements
        ):
            return GuardDecision(False, "场景或读数已变化")
        if (
            (g.object_id, g.source, g.revision, g.owners)
            != (p.held, p.source, p.grasp_revision, p.owners)
            or g.transfer_phase
            or g.releasing
            or g.lost_ticks
            or (g.object_id and not g.stable)
            or (not g.object_id and g.contacts)
        ):
            return GuardDecision(False, "接触状态变化")
        errors = (
            math.dist(r["base_center_mm"], p.base),
            abs((r["body"]["yaw"] - p.yaw + 180) % 360 - 180),
            math.dist(r["tcp_mm"], p.tcp),
            angular_error(r["orientation_deg"], p.orientation),
        )
        if not all(
            math.isfinite(v) and v <= limit + 1e-7 for v, limit in zip(errors, (10, 2, 5, 3))
        ):
            return GuardDecision(False, "位姿偏差超限")
        return GuardDecision(True)
