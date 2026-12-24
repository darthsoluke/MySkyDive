"""Sharpa Wave link geometry and forward kinematics in the manufacturer's MJCF frames."""

from functools import cache
from pathlib import Path

import mujoco as mj
import numpy as np

HANDS = ("left", "right")
FIRST_HAND = 54  # slots 49–53 are the room, liquid, two instruments and the garment
REFLECT = np.diag([1.0, -1.0, 1.0])


@cache
def hand_model(side):
    name = side + "_sharpa_wave"
    return mj.MjModel.from_xml_path(str(Path(__file__).parent / "sharpa" / name / (name + ".xml")))


class HandKinematics:
    """Compute a pose override for a hand at a given palm pose, in metres and radians."""

    def __init__(self, side="right"):
        self.model = m = hand_model(side)
        self.data = mj.MjData(m)
        self.body_names = tuple(m.body(i).name for i in range(1, m.nbody))
        self.joint_names = tuple(m.joint(i).name for i in range(m.njnt))
        self.limits = m.jnt_range.copy()

    def poses(self, palm_position_m, palm_rotation3x3, joint_angles22):
        self.data.qpos[:] = np.clip(joint_angles22, *self.limits.T)
        mj.mj_kinematics(self.model, self.data)
        rotation = np.asarray(palm_rotation3x3)
        points = self.data.xpos[1:] @ rotation.T + palm_position_m
        frames = rotation @ self.data.xmat[1:].reshape(-1, 3, 3)
        return dict(zip(self.body_names, zip(points, frames)))


def _mesh(m, mesh_id):
    """Expand the indexed MuJoCo mesh once. Its recentering lives in the geom pose."""
    first = m.mesh_faceadr[mesh_id]
    faces = slice(first, first + m.mesh_facenum[mesh_id])
    v = m.mesh_vert[m.mesh_vertadr[mesh_id] + m.mesh_face[faces]]
    n = m.mesh_normal[m.mesh_normaladr[mesh_id] + m.mesh_facenormal[faces]]
    return np.concatenate((v * [100, -100, 100], n * [1, -1, 1]), axis=2).astype("f4")


def _adapter(scene, link, sign, steel, joint, pad):
    """Turn the 65 mm wrist extension along the seventh joint's local Y axis."""
    for start, end, base, tip, finish in (
        (-0.12, 0.45, 2.82, 2.82, steel),
        (0.45, 0.88, 2.78, 2.78, joint),
        (0.88, 5.6, 2.64, 2.30, steel),
        (5.6, 5.85, 2.41, 2.41, pad),
        (5.85, 6.55, 2.45, 2.45, joint),
    ):
        scene.taper(
            (0, sign * (start + end) / 2, 0),
            base,
            tip,
            end - start,
            finish,
            rotation=(0, 0, sign * 90),
            link=link,
        )


def register_hands(scene):
    """Append both articulated hands in physics order. Return the first free GPU slot."""
    shell = scene.finish(0xD6DDE1, 0.235, 0.21, surface="enamel")
    joint = scene.finish(0x2E3742, 0.27, 0.42, surface="polymer")
    steel = scene.finish(0xAAB5BD, 0.26, 0.86, surface="brushed")
    pad = scene.finish(0x218D7D, 0.44, 0.01, surface="polymer")
    first = FIRST_HAND
    for side, wrist, sign, key, label in (
        ("left", 10, -1, "g1_left_grip", "左"),
        ("right", 29, 1, "g1_grip", "右"),
    ):
        scene.tag(key, f"Sharpa Wave {label}手", "五指灵巧手，22 个独立关节，指尖带弹性触垫。")
        _adapter(scene, wrist, sign, steel, joint, pad)
        m = hand_model(side)
        for geom in np.flatnonzero(m.geom_group == 1):
            mesh_id = m.geom_dataid[geom]
            name = m.mesh(mesh_id).name
            asset = f"wave_{side}_{mesh_id}"
            if asset not in scene.meshes:
                scene.meshes[asset] = _mesh(m, mesh_id)
            if "elastomer" in name:
                paint = pad
            elif "_VL_" in name:
                paint = joint
            else:
                paint = shell
            rotation = np.empty(9)
            mj.mju_quat2Mat(rotation, m.geom_quat[geom])
            scene.add(
                asset,
                m.geom_pos[geom] * [100, -100, 100],
                1,
                paint,
                first + int(m.geom_bodyid[geom]) - 1,
                REFLECT @ rotation.reshape(3, 3) @ REFLECT,
            )
        first += m.nbody - 1
    return first
