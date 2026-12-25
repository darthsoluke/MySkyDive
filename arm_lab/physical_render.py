"""Shared dry-station mesh registration and table-metre pose conversion."""

from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from lab_world import BASIS, ORIGIN


@dataclass(frozen=True, slots=True)
class PhysicalSceneSnapshot:
    seq: int
    _poses: bytes
    button_on: bool

    @classmethod
    def capture(cls, c):
        ids = c.physical.body_ids
        block = np.column_stack((c.d.xpos[ids], c.d.xmat[ids]))
        # Immutable backing survives pickling through both IPC boundaries.
        return cls(c.seq, block.tobytes(), bool(c.mechanisms.power))

    @property
    def poses(self):
        return np.frombuffer(self._poses, dtype=np.float64).reshape(-1, 12)

    def fill(self, matrices):
        poses = self.poses
        matrices[:, :3, 3] = ORIGIN + poses[:, :3] @ BASIS.T * 100
        matrices[:, :3, :3] = BASIS @ poses[:, 3:].reshape(-1, 3, 3) @ BASIS.T


def register_station(scene):
    """Compile only the station assets, never a second live physics state."""
    from physical_world import CATALOG, RENDER_BODIES

    base = Path(__file__).parent
    m = mj.MjModel.from_xml_string(
        '<mujoco><compiler angle="radian"/><include file="dry_station.xml"/>'
        '<include file="wet_physics.xml"/></mujoco>',
        assets={
            name: (base / name).read_bytes() for name in ("dry_station.xml", "wet_physics.xml")
        },
    )
    owners = {name: key for key, obj in CATALOG.items() for name in obj["bodies"]}
    steel = scene.finish(0xA4B0BE, 0.29, 0.8, surface="brushed")
    dark = scene.finish(0x213441, 0.33, 0.15)
    enamel = scene.finish(0xB7C4C5, 0.33, surface="enamel")
    orange = scene.finish(0xFF7338, 0.34)
    yellow = scene.finish(0xFFC212, 0.38)
    teal = scene.finish(0x087D83, 0.32)
    scene.latch_material = scene.finish(0x37FFBC, 0.33, 0, 3.0)
    scene.physical_geoms = {}
    for name in ("cheek0", "cheek1", "sill", "shelf", "control_box"):
        scene.tag("oven_2" if name == "shelf" else "dry_bench")
        geom = m.geom(name)
        scene.box(
            ORIGIN + BASIS @ geom.pos * 100,
            abs(BASIS) @ geom.size * 200,
            dark if name == "control_box" else steel,
        )

    for i, name in enumerate(RENDER_BODIES):
        key = owners[name]
        meta = CATALOG[key]
        link = scene.physical_start + i
        scene.tag(key, meta["name"], meta["name"])
        body = m.body(name)
        if meta["kind"] == "free":
            scene.objects[key]["role"] = "movable"
        for g in np.flatnonzero(m.geom_bodyid == body.id):
            geom = m.geom(g)
            material = steel
            if name == "marker":
                material = yellow
            elif name == "button" or geom.name == "fin":
                material = orange
            elif name == "dial" or geom.name in ("panel", "bumper"):
                material = dark
            elif name == "dry_bench_4_top" and geom.name != "handle":
                material = enamel
            elif name.startswith("vial"):
                material = teal if geom.name.endswith("top") else scene.glass
            elif name.startswith(("cup", "dish", "cylinder")):
                material = scene.glass
            elif name.startswith("axle"):
                material = dark
            rot = np.empty(9)
            mj.mju_quat2Mat(rot, geom.quat)
            R = BASIS @ rot.reshape(3, 3) @ BASIS.T
            centre = BASIS @ geom.pos * 100
            radius, half, _ = geom.size * 100
            if m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX:
                mesh, size = "box", abs(BASIS) @ geom.size * 200
            elif m.geom_type[g] in (mj.mjtGeom.mjGEOM_CYLINDER, mj.mjtGeom.mjGEOM_CAPSULE):
                mesh, size = 1.0, (radius, radius, half * 2)
            else:
                raise ValueError(f"Unsupported station shape: {geom.name}")
            scene.add(mesh, centre, size, material, link, R)
            batch = (scene.materials[material][6] < 1, mesh)
            scene.physical_geoms[geom.name] = (batch, len(scene.instances[batch]) - 1)
            if m.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE:
                for sign in (-1, 1):
                    scene.ball(centre + R[:, 2] * half * sign, 2 * radius, material, link=link)
        if name == "marker":
            for x in (-5.8, 5.8):
                scene.box((x, 0, 0), (1.5, 2.22, 2.22), dark, link=link)
        elif name == "dial":
            scene.box((0, -2, 2.83), (0.42, 1.25, 0.08), enamel, link=link)
            center = ORIGIN + BASIS @ body.pos * 100
            top = m.geom("control_box")
            center[2] = ORIGIN[2] + (top.pos[2] + top.size[2]) * 100 + 0.05
            for j, theta in enumerate(np.linspace(-np.pi / 2, np.pi / 2, 13)):
                xy = center - np.array([np.sin(theta), np.cos(theta), 0]) * 3.65
                scene.box(
                    xy,
                    (0.13, 0.8 if j % 3 == 0 else 0.42, 0.07),
                    enamel,
                    rotation=(0, -np.degrees(theta), 0),
                    link=49,
                )
        elif name == "button":
            scene.cylinder((0, 0, 0.65), 0.85, 0.08, scene.latch_material, link=link)
        elif name == "oven_2_door":
            scene.box((32, -2.14, 6), (48, 0.1, 30), steel, link=link)
            scene.box((32, -2.23, 6), (47, 0.1, 29), scene.glass, link=link)
        elif name.startswith("vial"):
            scene.cylinder((0, 0, -0.4), 2.04, 2.4, enamel, link=link)
            scene.cylinder((0, 0, -0.8), 2.06, 0.43, orange if i % 2 else teal, link=link)
        elif name.startswith("axle"):
            for x in (-8.12, 8.12):
                scene.box((0, x, 1), (0.3, 0.06, 1.6), orange, link=link)
    scene.tag()
