"""GPU-local scene buffers and conservative per-camera frustum culling."""

import numpy as np
from render_scene import RenderScene


def simplify(key, mesh):
    # Cluster within one mesh only. Small primitives, handles, pads and
    # fiducial boxes retain the original topology.
    if key == "shirt" or mesh.size < 180 * 18 or "elastomer" in str(key):
        return mesh
    v = mesh.reshape(-1, 6)
    step = np.ptp(v[:, :3], axis=0).max() / (18 if isinstance(key, str) else 9)
    _, indices = np.unique(np.rint(v[:, :3] / step).astype(int), axis=0, return_inverse=True)
    indices = indices.ravel()
    counts = np.bincount(indices)
    verts = np.stack([np.bincount(indices, x) / counts for x in v.T], axis=-1)
    faces = indices.reshape(-1, 3)
    valid = (faces != np.roll(faces, 1, axis=1)).all(axis=1)
    return verts[faces[valid]].astype("f4") if valid.any() else mesh


class SensorAssets(RenderScene):
    def __init__(self, ctx, program, lod):
        super().__init__()
        self.instances = np.empty((len(self.links), 15), "f4")
        self.instances[:, 12:] = self.palette[self.material_ids, :3]
        self.mid = np.empty((len(self.links), 3), "f4")
        self.half = np.empty_like(self.mid)
        self.draws = []
        self.vbo = {}
        for b in self.batches:
            _, key, batch = b
            mesh = self.scene.meshes[key]
            if key not in self.vbo:
                data = (
                    self.scene.meshes["box"]
                    if key == "round" and lod
                    else simplify(key, mesh)
                    if lod or isinstance(key, str)
                    else mesh
                )
                self.vbo[key] = ctx.buffer(np.ascontiguousarray(data, "f4"))
            vertices = mesh.reshape(-1, 6)[:, :3]
            lo, hi = vertices.min(axis=0), vertices.max(axis=0)
            self.mid[batch] = (hi + lo) / 2
            self.half[batch] = (hi - lo) / 2
            if key == "shirt":
                self.cloth = batch
            ib = ctx.buffer(reserve=60 * (batch.stop - batch.start))
            va = ctx.vertex_array(
                program,
                [
                    (self.vbo[key], "3f 12x", "pos"),
                    (ib, "4f 4f 4f 3f /i", "r0", "r1", "r2", "tint"),
                ],
            )
            self.draws.append((batch, ib, va))

    def prepare(self, s):
        self.visual.sync(s.visual, s.mode)
        self.garment = s.garment
        if self.garment is not None:
            vertices = self.scene.garment_vertices(self.garment)
            self.vbo["shirt"].write(vertices)
            xyz = vertices.reshape(-1, 6)[:, :3]
            lo, hi = xyz.min(axis=0), xyz.max(axis=0)
            self.mid[self.cloth] = (lo + hi) / 2
            self.half[self.cloth] = (hi - lo) / 2
        m = self.transforms(s.poses, 1 / 60, s.measuring, s.physical_scene)
        self.previous = s.poses
        self.instances[:, :12] = m.reshape(-1, 12)
        self.centres = np.einsum("nij,nj->ni", m[:, :, :3], self.mid) + m[:, :, 3]
        self.extents = np.einsum("nij,nj->ni", abs(m[:, :, :3]), self.half)

    def draw_view(self, vp):
        planes = np.vstack((vp[3] + vp[:3], vp[3] - vp[:3])).astype("f4")
        normals = planes[:, :3].T
        keep = (self.centres @ normals + planes[:, 3] + self.extents @ abs(normals) >= 0).all(
            axis=1
        )
        for batch, ib, va in self.draws:
            selected = self.instances[batch][keep[batch]]
            if len(selected):
                ib.write(selected)
                va.render(instances=len(selected))
