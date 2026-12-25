"""Resolve independently ordered MuJoCo state, velocity and motor addresses once at load."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import mujoco as mj
import numpy as np
from physical_world import CATALOG

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
HAND_ORDER = (
    "thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    *(
        f"{finger}_{joint}"
        for finger in ("index", "middle", "ring")
        for joint in ("MCP_FE", "MCP_AA", "PIP", "DIP")
    ),
    "pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
)


def indices(values):
    out = np.array(values, dtype=np.intp)
    out.flags.writeable = False
    return out


@dataclass(frozen=True, slots=True)
class JointGroup:
    names: tuple[str, ...]
    joint_ids: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray

    @classmethod
    def motors(cls, model, names):
        ids = indices([model.joint(name).id for name in names])
        motors = []
        for jid in ids:
            matched = np.flatnonzero(
                (model.actuator_trntype == mj.mjtTrn.mjTRN_JOINT)
                & (model.actuator_trnid[:, 0] == jid)
            )
            if len(matched) != 1 or model.jnt_type[jid] != mj.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"Expected a single motor on hinge {model.joint(jid).name}")
            motors.append(matched[0])
        return cls(
            names,
            ids,
            indices(model.jnt_qposadr[ids]),
            indices(model.jnt_dofadr[ids]),
            indices(motors),
        )

    @classmethod
    def wave(cls, model, side):
        return cls.motors(model, tuple(f"{side}_{name}" for name in HAND_ORDER))


@dataclass(frozen=True, slots=True)
class ArmMap:
    arm: JointGroup
    hand: JointGroup
    palm_body: int
    wrist_body: int
    tcp_site: int
    force_sensor: int
    torque_sensor: int
    tips: np.ndarray
    bodies: np.ndarray

    @classmethod
    def build(cls, model, side, prefix):
        arm = JointGroup.motors(model, tuple(f"{prefix}q{i}" for i in range(1, 8)))
        hand = JointGroup.wave(model, side)
        palm = model.body(f"{side}_hand_C_MC").id
        wrist = model.body(f"{prefix}r7").id
        if model.body_parentid[palm] != wrist or model.body_mocapid[palm] != -1:
            raise ValueError("Wave palm must be rigidly mounted on its own wrist")
        return cls(
            arm,
            hand,
            palm,
            wrist,
            model.site(f"{prefix}tcp").id,
            model.sensor(f"{side}_force").id,
            model.sensor(f"{side}_torque").id,
            indices([model.geom(f"{side}_{finger}_elastomer").id for finger in FINGERS]),
            indices([palm, *model.jnt_bodyid[hand.joint_ids]]),
        )


@dataclass(frozen=True, slots=True)
class FreeBody:
    body_id: int
    qpos: np.ndarray
    qvel: np.ndarray

    @classmethod
    def build(cls, model, name):
        body = model.body(name)
        jid = body.jntadr[0]
        if jid < 0 or model.jnt_type[jid] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError(f"{name} requires a free joint")
        return cls(
            body.id,
            indices(model.jnt_qposadr[jid] + np.arange(7)),
            indices(model.jnt_dofadr[jid] + np.arange(6)),
        )


@dataclass(frozen=True, slots=True)
class RobotJointMap:
    passive: Mapping[str, int]
    arms: Mapping[str, ArmMap]
    objects: Mapping[str, FreeBody]
    mocaps: Mapping[str, int]
    robot_dofs: np.ndarray

    @classmethod
    def build(cls, model):
        arms = {s: ArmMap.build(model, s, p) for s, p in (("left", "aux_"), ("right", ""))}
        objects = {
            name: FreeBody.build(model, name)
            for spec in CATALOG.values()
            if spec["kind"] == "free"
            for name in spec["bodies"]
        }
        passive = {
            name: model.joint(name).id for spec in CATALOG.values() for name in spec["joints"]
        }
        mocaps = {model.body(i).name: int(x) for i, x in enumerate(model.body_mocapid) if x >= 0}
        robot_dofs = indices(
            np.concatenate([g.qvel for a in arms.values() for g in (a.arm, a.hand)])
        )
        return cls(
            MappingProxyType(passive),
            MappingProxyType(arms),
            MappingProxyType(objects),
            MappingProxyType(mocaps),
            robot_dofs,
        )

    def side(self, arm: str) -> ArmMap:
        return self.arms[arm]

    def free_body(self, name: str) -> FreeBody:
        return self.objects[name]

    def mocap(self, name: str) -> int:
        return self.mocaps[name]
