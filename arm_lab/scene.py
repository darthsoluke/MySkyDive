"""Geometry and material registry. Units are centimetres in the display frame."""

import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent


def axes(angles):
    p, y, r = map(math.radians, angles)
    cp, cy, cr = map(math.cos, (p, y, r))
    sp, sy, sr = map(math.sin, (p, y, r))
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
            [sp, -cp * sr, cp * cr],
        ]
    )


def unit(a):
    return a / np.linalg.norm(a)


def revolve(profile, segments=36):
    # Each profile vertex specifies radius, height and a normal in section.
    u = np.arange(segments + 1) * (2 * np.pi / segments)
    circle = np.column_stack((np.cos(u), np.sin(u), np.zeros_like(u)))
    rings = np.array(
        [
            np.column_stack((circle * r + [0, 0, z], circle * n + [0, 0, k]))
            for r, z, n, k in profile
        ]
    )
    a, b = rings[:-1], rings[1:]
    return np.stack([a[:, :-1], a[:, 1:], b[:, 1:], b[:, 1:], b[:, :-1], a[:, :-1]], 2).reshape(
        -1, 6
    )


def taper_mesh(top):
    n = unit(np.array([1.0, 1.0 - top]))
    return revolve(
        [
            (0, -0.5, 0, -1),
            (1, -0.5, 0, -1),
            (1, -0.5, *n),
            (top, 0.5, *n),
            (top, 0.5, 0, 1),
            (0, 0.5, 0, 1),
        ]
    )


def cube_mesh():
    faces = []
    for i in range(3):
        for sign in (-1, 1):
            for a, b in [(-1, -1), (1, -1), (1, 1), (1, 1), (-1, 1), (-1, -1)]:
                faces.append(np.r_[np.roll([sign, a * sign, b], i) * 0.5, np.roll([sign, 0, 0], i)])
    return np.array(faces)


class Scene:
    def __init__(self):
        self.materials = []
        self.objects = {}
        self.groups = {}
        self.props = {}
        self.bounds = {}
        self.parts = {}
        self._mesh_bounds = {}
        self.instances = defaultdict(list)
        self.tag()
        self.glass = self.finish(0x9DD4DC, 0.072, 0, 0, 0.23, "glass")
        self.aqua = self.finish(0x009DB3, 0.08, 0.025, alpha=0.34, surface="liquid")
        self.meshes = {"box": cube_mesh()}
        self.meshes["ball"] = revolve(
            [
                (0.5 * math.cos(a), 0.5 * math.sin(a), math.cos(a), math.sin(a))
                for a in np.linspace(-np.pi / 2, np.pi / 2, 17)
            ],
            24,
        )
        with np.load(ROOT / "geometry.npz") as data:
            self.meshes["round"] = data["RoundBox"]
            self.robot(data)
        import wet_room
        import worktop

        worktop.build(self)
        self.tag()
        wet_room.build(self)
        self.tracking_group = self.groups["tracking_tray"]
        self.cloth()
        import catch_bin
        from dexterity import register_props
        from garment import Garment
        from sharpa_visual import register_hands

        catch_bin.build(self)
        register_props(self, register_hands(self))
        from physical_render import register_station

        self.physical_start = 1 + max(row[18] for batch in self.instances.values() for row in batch)
        register_station(self)
        # The last mesh has a dedicated, updatable acceleration structure.
        shirt = Garment()
        self.tag("shirt", "棉质 T 恤", "动态布料，可抓取和折叠。")
        self.shirt_faces = shirt.faces[np.argsort(~shirt.trim_faces)]
        self.meshes["shirt"] = self.garment_vertices(shirt.positions)
        self.add(
            "shirt",
            (0, 0, 0),
            1,
            self.finish(shirt.color, 0.83, float(shirt.trim_faces.sum()), surface="jersey"),
            53,
        )

    def garment_vertices(self, points):
        pos = points * [0.1, 0.1, 0.1]
        pos = np.column_stack((-pos[:, 1] + 36.5, 19.5 - pos[:, 0], 79 + pos[:, 2]))
        tri = pos[self.shirt_faces]
        normals = np.cross(tri[:, 2] - tri[:, 0], tri[:, 1] - tri[:, 0])
        n = np.zeros_like(pos)
        for corner in self.shirt_faces.T:
            np.add.at(n, corner, normals)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
        return np.ascontiguousarray(
            np.column_stack((pos, n))[self.shirt_faces], dtype="f4"
        ).reshape(-1, 6)

    def tag(self, key=None, name=None, description=None):
        self.group = 0
        self.part()
        if key:
            self.group = self.groups.setdefault(key, len(self.groups) + 1)
            self.objects.setdefault(
                key,
                {
                    "id": key,
                    "name": name,
                    "description": description,
                    "role": "robot" if key.startswith("g1") else "fixture",
                },
            )

    def portable(
        self,
        key,
        name,
        description,
        pos,
        diameter,
        height,
        grasp,
        material="glass",
        parent=None,
        size=None,
    ):
        self.tag(key, name, description)
        self.objects[key]["role"] = "movable"
        self.props[key] = {
            "base": np.asarray(pos, float),
            "diameter": diameter,
            "height": height,
            "grasp": grasp,
            "material": material,
            "parent": parent,
            "size": size,
        }

    def part(self, kind=None, delta=(0, 0, 0)):
        self._part = 0
        if kind:
            token = (self.group, kind, tuple(delta))
            self._part = self.parts.setdefault(token, len(self.parts) + 1)

    def finish(self, rgb, rough=0.36, metal=0, emit=0, alpha=1, surface="plain"):
        linear = [((rgb >> i & 255) / 255) ** 2.2 for i in (16, 8, 0)]
        layer = (
            "plain",
            "enamel",
            "brushed",
            "slate",
            "fabric",
            "liquid",
            "amber",
            "polymer",
            "glass",
            "tile",
            "jersey",
        ).index(surface)
        self.materials.append((*linear, rough, metal, emit, alpha, layer))
        return len(self.materials) - 1

    def add(self, key, pos, size, mat, link=-1, rot=None):
        m = np.eye(4)
        m[:3, 3] = pos
        m[:3, :3] = (np.eye(3) if rot is None else rot) * size
        if link < 0 and self.group:
            if key not in self._mesh_bounds:
                verts = self.meshes[key].reshape(-1, 6)[:, :3]
                self._mesh_bounds[key] = verts.min(0), verts.max(0)
            low, high = self._mesh_bounds[key]
            mid = m[:3, :3] @ ((low + high) / 2) + pos
            half = abs(m[:3, :3]) @ ((high - low) / 2)
            lo, hi = self.bounds.get(self.group, (mid, mid))
            self.bounds[self.group] = np.minimum(lo, mid - half), np.maximum(hi, mid + half)
        kind = self.materials[mat][6] < 1
        self.instances[(kind, key)].append(
            [*m.T.flatten(), mat, self.group, 49 if link < 0 else link, self._part]
        )

    def box(self, pos, size, material, soft=False, rotation=(0, 0, 0), link=-1):
        self.add("round" if soft else "box", pos, size, material, link, axes(rotation))

    def cylinder(self, pos, radius, height, material, rotation=(0, 0, 0), link=-1):
        self.taper(pos, radius, radius, height, material, rotation, link)

    def cone(self, pos, radius, height, material, rotation=(0, 0, 0), link=-1):
        self.taper(pos, radius, 0, height, material, rotation, link)

    def taper(self, pos, bottom_radius, top_radius, height, material, rotation=(0, 0, 0), link=-1):
        key = round(top_radius / bottom_radius, 5)
        if key not in self.meshes:
            self.meshes[key] = taper_mesh(key)
        self.add(key, pos, (bottom_radius, bottom_radius, height), material, link, axes(rotation))

    def ball(self, pos, size, material, link=-1):
        self.add("ball", pos, size, material, link)

    def rod(self, start, end, radius, material):
        a, b = map(np.asarray, (start, end))
        z = unit(b - a)
        x = unit(np.cross([1, 0, 0] if abs(z[0]) < 0.9 else [0, 1, 0], z))
        if 1.0 not in self.meshes:
            self.meshes[1.0] = taper_mesh(1.0)
        self.add(
            1.0,
            (a + b) / 2,
            (radius, radius, np.linalg.norm(b - a)),
            material,
            rot=np.array([x, np.cross(z, x), z]).T,
        )

    def cloth(self):
        # A pleated cloth at the outside edge, away from the robot work envelope.
        self.tag("cloth", "实验台擦拭布", "折叠的织物搭在台边，保持静态褶皱。")
        u, v = np.meshgrid(np.linspace(-1, 1, 52), np.linspace(-1, 1, 44))
        angle = np.clip((v + 0.10) * 8, 0, np.pi * 0.5)
        overhang = np.maximum(0, v - 0.09635) * 13
        pleat = (0.42 * np.cos(11 * u + 0.13 * v) + 0.17 * np.sin(19 * u + 1.5 * v)) * (1 + v)
        x = 75.5 + 10 * np.minimum(v + 0.1, 0) + (1.95 + pleat) * np.sin(angle)
        y = -21 + 7 * u + 0.37 * v
        z = 77.7 + (1.95 + pleat * 0.65) * np.cos(angle) - overhang + 0.29 * np.sin(5 * u)
        points = np.stack((x, y, z), -1)
        normals = np.cross(*np.gradient(points, axis=(0, 1)))
        normals /= np.linalg.norm(normals, axis=2, keepdims=True)
        mesh = np.concatenate((points, normals), axis=2)
        self.meshes["cloth"] = np.stack(
            (
                mesh[:-1, :-1],
                mesh[1:, :-1],
                mesh[1:, 1:],
                mesh[1:, 1:],
                mesh[:-1, 1:],
                mesh[:-1, :-1],
            ),
            2,
        ).reshape(-1, 6)
        self.add("cloth", (0, 0, 0), 1, self.finish(0x297E87, 0.91, surface="fabric"))
        self.tag()

    def robot(self, data):
        paints = {
            "Ivory": self.finish(0xD7D8D4, 0.265, 0.08, surface="enamel"),
            "Carbon": self.finish(0x353B43, 0.32, 0.47, surface="polymer"),
            "Steel": self.finish(0xB2B7BA, 0.235, 0.91, surface="brushed"),
            "Visor": self.finish(0x101623, 0.105, 0.42),
            "Signal": self.finish(0xFF5818, 0.27, 0.06),
        }
        groups = [
            (0, "g1", "智元精灵 G1", "轮式双臂机器人，可移动底盘、升降、俯身和转头。"),
            (3, "g1_left", "G1 左臂", "七轴机械臂，连接左侧 Sharpa Wave 灵巧手。"),
            (22, "g1_right", "G1 右臂", "七轴机械臂，负责对准、提起和搬运。"),
            (41, "g1_head", "视觉模组", "支持独立转头和俯仰。"),
        ]
        for i, (link, paint) in enumerate(data["parts"]):
            link = int(link)
            if 11 <= link <= 21 or 30 <= link <= 40:
                continue  # the original parallel grippers have been removed from both wrist flanges
            self.tag(*next(g[1:] for g in reversed(groups) if link >= g[0]))
            key = f"G1_{i:02d}"
            self.meshes[key] = data[key]
            self.add(key, (0, 0, 0), 1, paints[paint], link)


SHOTS = [
    ((194, 91, 151), (25, 7, 111), 3.1),
    ((105, 44, 121), (43, 19.5, 88), 5),
    ((59, 19.5, 149), (44, 19.5, 79), 7),
    ((365, 275, 284), (-35, -18, 108), 9),
    ((167, -42, 172), (-222, -100, 115), 8),
    ((58, -7, 92), (41, 21, 97), 9),
    ((75, 40, 99), (42, 19, 87), 9),
    ((-95, 130, 165), (35, 275, 92), 7),
]


class Camera:
    fov = 55

    def __init__(self, index=0):
        self.reset(index)

    def reset(self, index):
        eye, at, self.aperture = SHOTS[index]
        self.eye = np.array(eye, float)
        self.at = np.array(at, float)
        self.index = index

    def travel(self, forward, side, vertical, distance):
        right, _, back = self.basis()
        direction = side * right - forward * back + np.array([0, 0, vertical])
        delta = direction * distance / max(1.0, np.linalg.norm(direction))
        position = self.eye + delta
        self.at += position - self.eye
        self.eye = position

    def basis(self):
        forward = unit(self.at - self.eye)
        right = unit(np.cross([0.0, 0.0, 1.0], forward))
        up = np.cross(forward, right)
        return np.array([right, up, -forward])

    def look(self, dx, dy):
        v = self.at - self.eye
        a = math.atan2(v[1], v[0]) + dx * 0.004
        h = np.clip(math.asin(v[2] / np.linalg.norm(v)) - dy * 0.004, -1.556, 1.556)
        self.at = self.eye + np.linalg.norm(v) * np.array(
            [math.cos(h) * math.cos(a), math.cos(h) * math.sin(a), math.sin(h)]
        )
