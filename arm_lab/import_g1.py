"""Run from the MSD root with usd-core installed. Convert GenieSim G1_120s into link-local vertex buffers."""

import itertools
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

s = Usd.Stage.Open("target/genie/G1_120s/robot.usda")
w = UsdGeom.XformCache()


def mat(p):
    return np.array(w.GetLocalToWorldTransform(p)).T


ps = list(Usd.PrimRange.Stage(s, Usd.TraverseInstanceProxies()))

geometry = {}
links = {}
parts = []


def export(name, v, n):
    normals = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    keep = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1) > 1e-12
    geometry[name] = np.concatenate((v * [100, -100, 100], normals * [1, -1, 1]), axis=-1)[
        keep
    ].astype("<f4")


for p in ps:
    path = str(p.GetPath())
    if not p.IsA(UsdGeom.Mesh) or "collision" in path.lower():
        continue
    link = path.split("/")[2]
    pivot = mat(s.GetPrimAtPath("/G1/" + link))[:3, 3]
    links[link] = pivot.round(7).tolist()
    m = UsdGeom.Mesh(p)
    a = mat(p)
    points = np.array(m.GetPointsAttr().Get()) @ a[:3, :3].T + a[:3, 3] - pivot
    v = points[np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
    n = np.array(m.GetNormalsAttr().Get()).reshape(-1, 3, 3) @ np.linalg.inv(a[:3, :3])
    groups = {
        c.GetName().lower(): np.array(UsdGeom.Subset(c).GetIndicesAttr().Get())
        for c in p.GetChildren()
        if c.IsA(UsdGeom.Subset)
    }
    if not groups:
        color = "Ivory"
        if link.startswith("gripper"):
            color = "Steel" if link.endswith(("link1", "link2", "link3")) else "Carbon"
        if link == "body_link1" or link.endswith("_end_link"):
            color = "Carbon"
        groups[color] = slice(None)
    for group, indices in groups.items():
        color = {
            "white_001": "Ivory",
            "white_002": "Ivory",
            "white_003": "Ivory",
            "black_002": "Carbon",
            "black_003": "Carbon",
            "rad_002": "Signal",
            "subset_3___default": "Visor",
        }.get(group, group)
        name = f"G1_{len(parts):02d}"
        export(name, v[indices], n[indices])
        parts.append((list(links).index(link), color))
Path("arm_lab/g1_links.json").write_text(json.dumps(links, indent=1))

# One metre unit cube with rounded edges for the enclosure and the test piece.
faces = []
r = 0.047
grid = np.r_[np.linspace(-0.5, -0.5 + r, 6), np.linspace(0.5 - r, 0.5, 6)]
for i in range(3):
    for sign in [-1, 1]:
        for a, b in itertools.pairwise(grid):
            for c, d in itertools.pairwise(grid):
                q = np.roll(
                    [[0.5 * sign, x, y] for x, y in [(a, c), (b, c), (b, d), (a, d)]], i, axis=1
                )
                faces.extend(q[[[0, 1, 2], [2, 3, 0]]][:, ::sign])
v = np.array(faces)
core = v.clip(-0.5 + r, 0.5 - r)
n = v - core
export("RoundBox", core + r * n / np.linalg.norm(n, axis=-1, keepdims=True), n)

geometry["RoundBox"][..., :3] *= 0.01
np.savez_compressed("arm_lab/geometry.npz", parts=np.array(parts), **geometry)
