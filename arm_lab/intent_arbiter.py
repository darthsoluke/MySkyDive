"""Trusted command admission. Priority and locks are derived locally, never from model JSON."""

import time
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from uuid import uuid4

import numpy as np


class Priority(IntEnum):
    P0_HARDWARE_SAFETY = 0
    P1_LOCAL_STOP = 1
    P2_CONTACT_PROTECT = 2
    P3_HUMAN_STEER = 3
    P4_ACTIVE_SKILL = 4
    P5_DEEP_PLAN = 5
    P6_LOOKAHEAD = 6


class CommandSource(StrEnum):
    SAFETY = "safety"
    STOP = "stop"
    CONTACT = "contact"
    HUMAN = "human"
    SKILL = "skill"
    PLANNER = "planner"
    LOOKAHEAD = "lookahead"


RANK = dict(zip(CommandSource, Priority, strict=True))
RESOURCES = frozenset(("base", "torso", "head", "left_arm", "right_arm", "left_hand", "right_hand"))


ARM_OPS = frozenset(("move", "reach", "track", "amend", "slow", "hold", "cancel", "stop"))


def arm_group(action):
    if "arm" in action and action["op"] in ARM_OPS:
        return action["arm"] + "_arm"
    return None


def resources(action):
    if group := arm_group(action):
        return (group,)
    op = action["op"]
    arm = action.get("arm", "right")
    if op == "support":
        return ("left_arm", "left_hand")
    if op == "handoff":
        return ("left_arm", "right_arm", "left_hand", "right_hand", "torso")
    if op == "gaze":
        return ("head",)
    if op in ("drive", "navigate"):
        return ("base",)
    if op == "body":
        return tuple(
            group
            for group, fields in (
                ("base", ("x", "y", "yaw")),
                ("torso", ("waist", "lift")),
                ("head", ("head_yaw", "head_pitch")),
            )
            if any(k in action for k in fields)
        )
    if op in ("reach", "track", "move", "joints", "_cast"):
        return (arm + "_arm",)
    if op in ("dual_reach", "bimanual_move"):
        return ("left_arm", "right_arm")
    if op in ("hand", "hand_posture", "request_release", "maintain_grasp", "grip", "open", "close"):
        return (arm + "_hand",)
    if op in ("external_target", "wait"):
        return ()
    if op == "stop":
        return tuple(sorted(RESOURCES))
    return ("base", "torso", arm + "_arm", arm + "_hand")


@dataclass(frozen=True, slots=True)
class ActionEnvelope:
    command_id: str
    session_id: str
    epoch: int
    action_id: int
    revision: int
    source: CommandSource
    priority: Priority
    resources: tuple[str, ...]
    observation_seq: int
    target_track_id: str | None
    target_revision: int | None
    issued_ns: int
    expires_ns: int
    action: dict
    constraints: str = "simulation"
    grasp_revision: int | None = None

    @classmethod
    def create(
        cls,
        action,
        session_id,
        epoch,
        action_id,
        revision,
        observation_seq,
        *,
        source=CommandSource.HUMAN,
        locks=None,
        ttl_ms=200,
        grasp_revision=None,
    ):
        now = time.monotonic_ns()
        return cls(
            uuid4().hex,
            session_id,
            epoch,
            action_id,
            revision,
            source,
            RANK[source],
            resources(action) if locks is None else tuple(locks),
            observation_seq,
            action.get("target_id"),
            action.get("target_revision"),
            now,
            now + int(ttl_ms * 1e6),
            action.copy(),
            grasp_revision=grasp_revision,
        )


class IntentArbiter:
    def __init__(self):
        self.locks = {}
        self.revisions = {}
        self.seen = {}

    @staticmethod
    def compose_contact(nominal, delta, low, high):
        """Superimpose the local P2 correction without acquiring or revoking P4 locks."""
        return np.clip(nominal + delta, low, high)

    def revision(self, group):
        return self.revisions.get(group, 0)

    def check(self, cmd, group, session, epoch, action_id, seq, required):
        now = time.monotonic_ns()
        if (
            cmd.source not in RANK
            or cmd.priority != RANK[cmd.source]
            or cmd.constraints != "simulation"
        ):
            raise ValueError("权限无效")
        if (
            cmd.command_id in self.seen
            or not cmd.issued_ns <= now < cmd.expires_ns
            or cmd.expires_ns - cmd.issued_ns > 1_000_000_000
        ):
            raise ValueError("重复或已超时的指令")
        if (cmd.session_id, cmd.epoch, cmd.action_id) != (
            session,
            epoch,
            action_id,
        ) or not 0 <= seq - cmd.observation_seq <= 100:
            raise ValueError("任务或观测已过期")
        if (
            cmd.revision != self.revision(group)
            or cmd.action.get("expected_revision", cmd.revision) != cmd.revision
        ):
            raise ValueError("动作版本已过期")
        if set(cmd.resources) != set(required) or not set(required) <= RESOURCES:
            raise ValueError("资源范围无效")
        if cmd.priority <= Priority.P1_LOCAL_STOP and cmd.action["op"] == "stop":
            return
        for resource in required:
            owner = self.locks.get(resource)
            if (
                owner
                and owner[0] == "motion"
                and group in ("left_arm", "right_arm")
                and cmd.action["op"] in ("hold", "cancel", "stop")
            ):
                continue
            if owner and owner[0] == "grasp" and cmd.action["op"] == "handoff":
                # Transfer this one lease only when all other resources are available.
                continue
            if owner and owner[0] != group and owner[1] <= cmd.priority:
                raise ValueError("资源被占用")
        if cmd.priority <= Priority.P1_LOCAL_STOP and cmd.action["op"] != "stop":
            raise ValueError("停止通道禁止运动")

    def acquire(self, cmd, group, session, epoch, action_id, seq, required):
        self.check(cmd, group, session, epoch, action_id, seq, required)
        now = time.monotonic_ns()
        self.seen = {k: t for k, t in self.seen.items() if t > now}
        self.seen[cmd.command_id] = cmd.expires_ns
        if cmd.priority <= Priority.P1_LOCAL_STOP:
            self.revoke_all()
            return
        victims = {self.locks[r][0] for r in required if r in self.locks}
        for name in victims - {group}:
            self.release(name)
        self.release(group)
        for resource in required:
            self.locks[resource] = (group, cmd.priority)
        return self.revision(group)

    def release(self, group):
        self.locks = {k: v for k, v in self.locks.items() if v[0] != group}
        self.revisions[group] = self.revision(group) + 1

    def revoke_all(self):
        for group in set(self.revisions) | {v[0] for v in self.locks.values()}:
            self.release(group)
