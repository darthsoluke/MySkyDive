"""GL 3.3 sensor-only pass. All graphics resources belong to the worker main thread."""

import ctypes as ct
import sys
import time

import moderngl as gl
import numpy as np
from sensor_assets import SensorAssets
from sensor_camera import RIG, rig
from sensor_transport import SensorFramePacket

VERT = """#version 330 core
uniform mat4 view,vp;
in vec3 pos,tint;
in vec4 r0,r1,r2;
out vec3 colour;
out float z;
void main(){
    vec4 v=vec4(pos,1.);
    vec4 p=vec4(dot(v,r0),dot(v,r1),dot(v,r2),1.);
    gl_Position=vp*p;
    z=(view*p).z;
    colour=tint;
}
"""
FRAG = """#version 330 core
in vec3 colour;
in float z;
layout(location=0) out vec4 rgb;
layout(location=1) out float depth_m;
void main(){rgb=vec4(pow(max(colour,vec3(0)),vec3(1./2.2)),1);depth_m=z;}
"""


def context():
    if sys.platform == "darwin":
        from PyQt6.QtGui import (
            QGuiApplication,
            QOffscreenSurface,
            QOpenGLContext,
            QSurfaceFormat,
        )

        app = QGuiApplication.instance() or QGuiApplication([])
        fmt = QSurfaceFormat()
        fmt.setVersion(4, 1)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        q = QOpenGLContext()
        q.setFormat(fmt)
        if not q.create():
            raise RuntimeError("OpenGL 4.1 unavailable")
        surface = QOffscreenSurface()
        surface.setFormat(q.format())
        surface.create()
        if not q.makeCurrent(surface):
            raise RuntimeError("Sensor surface unavailable")
        gl.init_context()
        return gl.get_context(), (app, q, surface)
    if sys.platform.startswith("linux"):
        try:
            return gl.create_standalone_context(require=330, backend="egl"), None
        except Exception:  # noqa: BLE001 - glcontext raises plain Exception for missing EGL
            return gl.create_standalone_context(require=330), None
    return gl.create_standalone_context(require=330), None


class SensorRenderer:
    def __init__(self):
        ctx, self.qt = context()
        self.ctx = ctx
        self.device = ctx.info["GL_RENDERER"]
        self.software = any(
            x in self.device.lower() for x in ("llvmpipe", "softpipe", "software", "swrast")
        )

        def function(name, ret, *args):
            addr = (
                int(self.qt[1].getProcAddress(name.encode()))
                if self.qt
                else ctx.mglo._context.load(name)
            )
            if not addr:
                raise RuntimeError(name)
            return ct.CFUNCTYPE(ret, *args)(addr)

        self.fence = function("glFenceSync", ct.c_void_p, ct.c_uint, ct.c_uint)
        self.wait = function("glClientWaitSync", ct.c_uint, ct.c_void_p, ct.c_uint, ct.c_uint64)
        self.delete = function("glDeleteSync", None, ct.c_void_p)
        self.flush = function("glFlush", None)
        self.program = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.assets = SensorAssets(ctx, self.program, self.software)
        self.views = {}
        for name, s in RIG["cameras"].items():
            size = (s["width"], s["height"])
            colors = [ctx.texture(size, 4)]
            if name == "head":
                colors.append(ctx.texture(size, 1, dtype="f4"))
            self.views[name] = ctx.framebuffer(colors, ctx.depth_renderbuffer(size))
        self.free = [
            {
                k: ctx.buffer(reserve=v.width * v.height * 4)
                for k, v in {**self.views, "depth": self.views["head"]}.items()
            }
            for _ in range(3)
        ]
        self.queries = {id(slot): ctx.query(time=True) for slot in self.free}
        self.pending = []
        ctx.enable_only(gl.DEPTH_TEST)
        self.drops = 0
        self.frame_seq = time.monotonic_ns()

    def submit(self, s):
        if not self.free:
            self.drops += 1
            return False
        start = time.monotonic_ns()
        buffers = self.free.pop(0)
        cameras = rig(s.mounts)
        self.assets.prepare(s)
        with self.queries[id(buffers)]:
            self.render(cameras, buffers)

        fence = self.fence(0x9117, 0)
        if not fence:
            raise RuntimeError("glFenceSync failed")
        self.flush()
        self.pending.append((fence, buffers, cameras, s, start, time.monotonic_ns() - start))
        return True

    def render(self, cameras, buffers):
        for name, cam in cameras.items():
            view, vp = cam.matrices()
            f = self.views[name]
            f.use()
            f.clear(0, 0, 0, 0, depth=1.0)
            self.program["view"].write(view.T.astype("f4").tobytes())
            self.program["vp"].write(vp.T.astype("f4").tobytes())
            self.assets.draw_view(vp)
        for name, f in self.views.items():
            f.read_into(buffers[name], components=4, alignment=4)
        self.views["head"].read_into(buffers["depth"], components=1, attachment=1, dtype="f4")

    def poll(self):
        ready = None
        while self.pending:
            status = self.wait(self.pending[0][0], 0, 0)
            if status == 0x911B:
                break
            if status == 0x911D:
                raise RuntimeError("glClientWaitSync failed")
            if ready:
                self.free.append(ready[1])
                self.drops += 1
            ready = self.pending.pop(0)
            self.delete(ready[0])
        if not ready:
            return None
        t = time.monotonic_ns()
        _, buffers, cameras, s, start, render = ready
        rgba = {
            k: np.frombuffer(buffers[k].read(), "u1").reshape(f.height, f.width, 4)
            for k, f in self.views.items()
        }
        z = np.frombuffer(buffers["depth"].read(), "f4").reshape(rgba["head"].shape[:2])
        mask = z > 0
        self.free.append(buffers)
        end = time.monotonic_ns()
        self.frame_seq += 1
        return SensorFramePacket(
            self.frame_seq,
            s.capture_ns,
            end - start,
            cameras,
            rgba,
            z,
            mask,
            s.revision,
            render + end - t,
            self.queries[id(buffers)].elapsed,
        )

    def close(self):
        for slot in self.pending:
            self.delete(slot[0])
        self.pending.clear()
        self.ctx.release()
        if self.qt:
            _, q, surface = self.qt
            q.doneCurrent()
            surface.destroy()
