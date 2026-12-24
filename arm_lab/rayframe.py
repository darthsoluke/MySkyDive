"""Hardware-accelerated ray queries over the lab and live robot poses."""

import ctypes as ct
from math import radians, tan
from pathlib import Path

import numpy as np
from render_scene import H, RenderScene, W

BIN = Path(__file__).parent / "dxr"


def check(message):
    if message:
        raise RuntimeError(message.decode("utf8", errors="replace"))


class Renderer(RenderScene):
    def __init__(self, world=None):
        super().__init__(world)
        vertices = []
        mesh_id = {}
        ranges = []
        total = 0
        for key, mesh in self.scene.meshes.items():
            a = mesh.reshape(-1, 6)
            mesh_id[key] = (len(ranges), total)
            vertices.append(a)
            ranges.append((total, len(a)))
            total += len(a)
        vertices = np.concatenate(vertices).astype("f4")
        ranges = np.array(ranges, "u4")
        metadata = np.empty((len(self.links), 4), "u4")
        for _, key, batch in self.batches:
            metadata[batch, :2] = mesh_id[key]
        metadata[:, 2] = self.material_ids
        metadata[:, 3] = self.groups
        palette = self.palette
        shader = (BIN / "trace.dxil").read_bytes()
        post = (BIN / "finish.dxil").read_bytes()
        smooth = (BIN / "denoise1.dxil").read_bytes()
        detail = (BIN / "denoise3.dxil").read_bytes()
        dll = ct.CDLL(str(BIN / "msd_rt.dll"))
        p, u = ct.c_void_p, ct.c_uint32
        dll.init.restype = ct.c_char_p
        dll.init.argtypes = [u, u] + [p, u] * 8
        dll.draw.restype = ct.c_char_p
        dll.draw.argtypes = [p, p, p]
        dll.shutdown.restype = None
        dll.shutdown.argtypes = []
        check(
            dll.init(
                W,
                H,
                vertices.ctypes.data,
                len(vertices),
                ranges.ctypes.data,
                len(ranges),
                metadata.ctypes.data,
                len(metadata),
                palette.ctypes.data,
                len(palette),
                shader,
                len(shader),
                post,
                len(post),
                smooth,
                len(smooth),
                detail,
                len(detail),
            )
        )
        dll.deform.argtypes = [p, u]
        dll.deform.restype = ct.c_char_p
        self.native = dll

    def render(self, transforms, camera, vertices, moving):
        if vertices is not None:
            check(self.native.deform(vertices.ctypes.data, len(vertices)))
        right, up, back = camera.basis()
        params = np.zeros((16, 4), "f4")
        params[0] = [*camera.eye, tan(radians(camera.fov) * 0.5)]
        params[1] = [*right, np.linalg.norm(camera.at - camera.eye)]
        params[2] = [*up, 2.25 / camera.aperture]
        params[3, :3] = -back
        params[3, 3] = self.scene.groups["shirt"]
        params[4] = [W, H, 0, 0]
        params[5] = [0, moving, 0, 0.71]
        params[6] = self.lamps
        check(self.native.draw(transforms.ctypes.data, params.ctypes.data, self.buffer.ctypes.data))

    def close(self):
        self.native.shutdown()
