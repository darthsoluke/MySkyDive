"""Versioned bindings for Process C. Views never outlive their owning arrays."""

import ctypes as ct
import os
import sys
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np

ABI = 1
CAP = 4096


class Config(ct.Structure):
    _fields_ = [("version", ct.c_uint32), ("geoms", ct.c_uint32), ("capacity", ct.c_uint32)]


class View(ct.Structure):
    _fields_ = [
        ("ptr", ct.c_void_p),
        ("length", ct.c_size_t),
        ("stride_bytes", ct.c_size_t),
        ("kind", ct.c_size_t),
    ]


KINDS = {np.dtype(np.float64): 1, np.dtype(np.int32): 2, np.dtype(np.uint8): 3}


class Frame(ct.Structure):
    _fields_ = [("n", ct.c_size_t), ("m", ct.c_size_t), ("views", View * 32)]

    def __init__(self, *arrays):
        super().__init__()
        self.refs = [None] * 32
        self.slots = list(self.views)
        self.bind(0, *arrays)

    def bind(self, start, *arrays, rows=False):
        for k, x in enumerate(arrays, start):
            if x is None:
                continue
            if not x.flags.aligned or (
                not x.flags.c_contiguous
                and not (rows and x.strides[0] > 0 and (x.ndim == 1 or x.strides[1] == x.itemsize))
            ):
                raise ValueError("invalid control buffer")
            v = self.slots[k]
            v.ptr = x.ctypes.data
            v.length = x.size
            v.stride_bytes = x.strides[0]
            v.kind = KINDS[x.dtype]
            self.refs[k] = x

    def contacts(self, d):
        self.n = d.ncon
        self.m = d.nefc
        a = d.contact
        self.bind(0, a.geom, a.dim, a.efc_address, a.pos, a.frame, rows=True)


def indices(a):
    x = np.asarray(a)
    if x.dtype.kind not in "iu" or (x.size and (x.min() < -2147483648 or x.max() > 2147483647)):
        raise ValueError("invalid control index")
    return np.ascontiguousarray(x, dtype=np.int32)


def check(rc):
    if rc:
        message = {
            1: "invalid input",
            2: "capacity exceeded",
            3: "non-finite value",
            4: "factorization failed",
            5: "infeasible constraint",
            6: "panic",
        }.get(rc, "unknown")
        raise ValueError(f"control kernel {rc} ({message})")


def library_path():
    name = {
        "win32": "skydive_control_fast.dll",
        "darwin": "libskydive_control_fast.dylib",
        "linux": "libskydive_control_fast.so",
    }[sys.platform]
    custom = os.getenv("MSD_CONTROL_FAST_LIB")
    if custom:
        path = Path(custom)
        if not path.is_absolute():
            raise ValueError("MSD_CONTROL_FAST_LIB must be absolute")
        return path
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / name
    return (
        Path(
            os.environ.get("CARGO_TARGET_DIR", Path(__file__).resolve().parents[1] / "target")
        ).resolve()
        / "release"
        / name
    )


Ptr = ct.c_void_p


@lru_cache
def load(path):
    lib = ct.CDLL(str(path))
    lib.msd_control_abi_version.argtypes = []
    lib.msd_control_abi_version.restype = ct.c_uint32
    if lib.msd_control_abi_version() != ABI:
        raise RuntimeError("Incompatible control ABI")
    lib.msd_control_create.argtypes = [ct.POINTER(Config), ct.POINTER(Ptr)]
    lib.msd_control_reset.argtypes = [Ptr]
    lib.msd_control_destroy.argtypes = [Ptr]
    lib.msd_control_destroy.restype = None
    for f in (
        lib.msd_contacts_step,
        lib.msd_motion_bias,
        lib.msd_collision_prepare,
        lib.msd_wbc_step,
    ):
        f.argtypes = [Ptr, ct.POINTER(Frame), ct.POINTER(Frame)]
        f.restype = ct.c_int
    return lib


def create(c):
    backend = os.environ.get("MSD_CONTROL_BACKEND", "native")
    if backend == "python":
        return None
    if backend != "native":
        raise ValueError("unknown control backend")
    return ControlContext(c.m.ngeom)


class ControlContext:
    def __init__(self, geoms, capacity=CAP):
        path = library_path()
        self.lib = load(path)
        self.info = {"backend": "native", "abi": ABI, "path": str(path)}
        self.ptr = Ptr()
        self.capacity = capacity
        check(self.lib.msd_control_create(Config(ABI, geoms, capacity), ct.byref(self.ptr)))

    def reset(self):
        check(self.lib.msd_control_reset(self.ptr))

    def close(self):
        if getattr(self, "ptr", None):
            self.lib.msd_control_destroy(self.ptr)
            self.ptr = Ptr()

    __del__ = close


class FastContacts:
    def __init__(self, c, touch):
        self.ctx = c.fast
        n = self.ctx.capacity
        routes = np.full((c.m.ngeom, 4), -1, np.int32)
        routes[:, 3] = touch.item_ids
        wrist = []
        for side, hand in touch.hands:
            active = hand.finger >= 0
            routes[active, 0] = side
            routes[active, 1] = hand.finger[active]
            routes[active, 2] = hand.kind[active]
            wrist.extend(
                (
                    hand.orientation,
                    hand.raw_f,
                    hand.raw_t,
                    hand.com,
                    hand.site.xpos,
                    hand.bias_force,
                )
            )
        self.src = Frame(*([None] * 8), routes, *wrist)
        self.codes = np.empty(n, np.int32)
        self.pairs = np.empty(n, np.int32)
        self.data = np.zeros((2, 74))
        self.lambdas = np.empty(n * 16)
        self.ix = np.empty(2 * n, np.int32)
        self.ids = np.empty_like(self.ix)
        self.dst = Frame(self.codes, self.pairs, self.data, self.lambdas, self.ix, self.ids)
        for s, h in touch.hands:
            row = self.data[s]
            h.raw, h.wrench, h.force, h.tangent = row[:6], row[6:12], row[12:17], row[17:22]
            h.components, h.xyz, h.centre = (row[k : k + 15].reshape(5, 3) for k in (22, 37, 52))
        self.pending = False

    def scan(self, d):
        self.src.contacts(d)
        self.src.bind(5, d.contact.friction, rows=True)
        self.src.bind(6, d.efc_force, d.efc_vel)
        check(self.ctx.lib.msd_contacts_step(self.ctx.ptr, self.src, self.dst))
        self.pending = True

    def apply(self, c, touch):
        from contact_estimator import fingertip_rotation

        d = c.d
        if not self.pending:
            self.scan(d)
        self.pending = False
        n, m = self.src.n, self.src.m
        for s, h in touch.hands:
            row = self.data[s]
            if not row[68]:
                h.clear()
                continue
            key = touch.keys[int(row[67])]
            if key != h.key:
                h.rotation.fill(0)
                h.ticks = 0
            h.key = key
            h.ticks += 1
            h.points = int(row[68])
            h.opposed = bool(row[69])
            h.saturated, h.slip_speed, h.risk = map(float, row[70:73])
            h.support = float(h.xyz[:, 2].sum())
            if not h.opposed:
                h.rotation.fill(0)
            elif h.ticks % 5 == 0:
                count = int(row[73])
                if count >= 3:
                    sel = slice(s * n, s * n + count)
                    h.rotation[:] = fingertip_rotation(
                        d, h.root, c.m.geom_bodyid[self.ids[sel]], d.contact.pos[self.ix[sel]]
                    )
                else:
                    h.rotation.fill(0)
            mj.mj_mulJacTVec(c.m, d, touch.tau, self.lambdas[s * m : (s + 1) * m])
            h.torque[:] = touch.tau[h.hand_dofs]


class MotionBias:
    def __init__(self, c):
        self.ctx = c.fast
        self.rotation = np.eye(3)
        self.params = np.array([c.m.opt.timestep, 0.0, 0.0])
        self.src = Frame(
            *([None] * 5),
            c._on_mount.astype(np.uint8),
            self.rotation,
            None,
            None,
            c._twist,
            self.params,
        )
        self.velocity = np.empty(self.ctx.capacity * 8)
        self.aref = np.empty_like(self.velocity)
        self.dst = Frame(self.velocity, self.aref)

    def apply(self, c, prev, rotation):
        d = c.d
        self.params[1] = rotation is None
        self.params[2] = bool(c.skills.channels)
        if rotation is not None:
            self.rotation[:] = rotation
        self.src.contacts(d)
        self.src.bind(7, prev, c.shift)
        self.src.bind(11, d.efc_vel, d.efc_aref, d.efc_KBIP)
        check(self.ctx.lib.msd_motion_bias(self.ctx.ptr, self.src, self.dst))
        d.efc_vel[:] = self.velocity[: d.nefc]
        d.efc_aref[:] = self.aref[: d.nefc]


class FastCollision:
    def __init__(self, c, g):
        self.ctx = c.fast
        self.call = c.fast.lib.msd_collision_prepare
        self.span = np.array([g.span, 0.0, 0.0])
        self.mask = np.zeros(len(g.scene), np.uint8)
        self.region = Frame(
            indices(g.scene),
            c.d.geom_xpos,
            g.radii,
            self.span,
            *g.shoulders,
            np.empty(0, np.int32),
            None,
            c.m.geom_rbound,
        )
        self.load = None
        self.region.n = len(g.scene)
        self.out = Frame(self.mask)
        self.base = c.d.xpos[g.mount]
        self.turn = c.d.xmat[g.mount]
        self.cert = Frame(
            None, c.d.geom_xpos, c.d.geom_xmat, None, None, None, None, self.base, self.turn
        )
        self.cert.m = 1
        self.aabb = Frame()
        self.aabb.m = 2
        self.boxes_out = Frame()
        self.candidates = Frame()
        self.candidates.m = 3
        self.padding = np.zeros(1)
        self.hits = np.empty((c.m.ngeom + 1) ** 2, np.int32)
        self.result = Frame(self.hits)
        self.cache = {}
        self.probe_boxes = Frame(
            np.arange(c.m.ngeom, dtype=np.int32),
            g.probe.geom_xpos,
            g.probe.geom_xmat,
            g.local,
            g.size,
        )
        self.probe_boxes.m = 2
        self.probe_boxes.n = c.m.ngeom
        self.probe_pairs = {}

    def active(self, c, g, owner, pad):
        load = (owner, c.held)
        if self.load != load:
            self.load = load
            self.span[1:] = g.wrist_span[owner] if owner else 0.0, pad
            self.region.bind(
                6,
                indices(g.items[c.held]) if owner else np.empty(0, np.int32),
                c.d.xpos[c.jmap.side(owner).wrist_body] if owner else None,
            )
        check(self.call(self.ctx.ptr, self.region, self.out))
        return self.mask.view(bool), bool(self.out.n)

    def update(self, g):
        self.cache.clear()
        self.probe_pairs.clear()
        self.dynamic = indices(g.dynamic)
        self.cert.n = len(self.dynamic)
        self.cert.bind(0, self.dynamic)
        self.cert.bind(5, g.dynamic_lever)
        self.boxes_out.bind(0, g.mid, g.ext)
        self.candidates.bind(2, g.mid, g.ext)
        for a, b in (*g.pairs.values(), g.cross):
            self.cache[id(a)] = (a, b, indices(a), indices(b))

    def certify(self, g):
        self.cert.bind(3, g._pos, g._rot)
        self.cert.bind(6, g.dynamic_margin)
        self.cert.bind(9, g._base, g._mount_rot, g._margin[g.torso : g.torso + 1])

    def valid(self):
        check(self.call(self.ctx.ptr, self.cert, self.out))
        return bool(self.out.n)

    def boxes(self, g, d, ids, local, size):
        self.aabb.n = len(ids)
        self.aabb.bind(
            0,
            self.dynamic if ids is g.dynamic else indices(ids),
            d.geom_xpos,
            d.geom_xmat,
            local,
            size,
        )
        check(self.call(self.ctx.ptr, self.aabb, self.boxes_out))

    def handoff(self, g, side, key):
        # Probe every environment geometry, including distant dynamic props.
        # Only the payload and the moving arm itself may be excluded.
        check(self.call(self.ctx.ptr, self.probe_boxes, self.boxes_out))
        tag = (side, key)
        if tag not in self.probe_pairs:
            a = g.gids[side]
            b = np.setdiff1d(np.arange(len(g.mid)), np.concatenate((a, g.items[key])))
            first, second = indices(np.repeat(a, len(b))), indices(np.tile(b, len(a)))
            self.probe_pairs[tag] = (first, second)
            self.cache[id(first)] = (first, second, first, second)
        return self.probe_pairs[tag]

    def overlap(self, a, b, pad):
        pair = self.cache.get(id(a))
        if pair and pair[1] is b:
            left, right = pair[2:]
        else:
            left = indices(a)
            right = indices(b) if not np.isscalar(b) else np.full(len(a), b, np.int32)
        if np.isscalar(pad):
            self.padding[0] = pad
            pad = self.padding
        self.candidates.n = len(a)
        self.candidates.bind(0, left, right)
        self.candidates.bind(4, pad)
        check(self.call(self.ctx.ptr, self.candidates, self.result))
        return self.hits[: self.result.n]


class FastWBC:
    def __init__(self, c, w):
        self.ctx = c.fast
        self.params = np.zeros(21)
        self.params[:4] = w.dt, w.vmax, w.amax, w.jmax
        self.params[20] = w.reg[0, 0]
        self.targets = np.zeros((2, 12))
        self.previous = self.targets.copy()
        self.sites = self.targets.copy()
        self.jac = np.zeros((2, 6, c.m.nv))
        self.rest = np.zeros(14)
        self.ctrl = np.empty(14)
        self.q = np.empty(14)
        self.qids = indices(np.concatenate([w.groups[s].arm.qpos for s in ("right", "left")]))
        self.rows = np.empty((8, 20))
        self.src = Frame(
            self.params,
            self.targets,
            self.previous,
            self.sites,
            self.jac,
            indices(w.indices),
            self.ctrl,
            self.q,
            self.rest,
            np.concatenate([w.lag["right"], w.lag["left"]]),
            w.max_q,
            w.velocity,
            w.acceleration,
            self.rows,
        )
        self.src.m = c.m.nv
        self.result = np.empty(52)
        self.dst = Frame(self.result)

    def run(self, w, c, targets, previous_axes):
        from whole_body_control import AXIS_UNITS, HOME, _orientation

        p = self.params
        p[4] = 0
        p[5] = (1 if c.gripper.side == "right" else 2) if c.held else 0
        p[6:11] = (c.body_axes[:5] - previous_axes[:5]) * AXIS_UNITS / w.dt
        p[11:14], p[14:17], p[17:20] = w.base, w.pivot, w.axis
        np.take(c.d.ctrl, w.motors, out=self.ctrl)
        np.take(c.d.qpos, self.qids, out=self.q)
        for s, side in enumerate(("right", "left")):
            if side not in targets:
                continue
            p[4] += 1 << s
            site = w.sites[side]
            self.sites[s, :3] = site.xpos
            self.sites[s, 3:] = site.xmat
            j = self.jac[s]
            mj.mj_jacSite(c.m, c.d, j[:3], j[3:], w.groups[side].tcp_site)
            goal = np.asarray(targets[side], float)
            key = goal[3:].tobytes()
            if side not in w.target_rotation or w.target_rotation[side][0] != key:
                w.target_rotation[side] = key, _orientation(goal[3:]) @ HOME[side]
            self.targets[s, :3] = goal[:3] * 0.001
            self.targets[s, 3:] = w.target_rotation[side][1].ravel()
            if side not in w.previous:
                self.previous[s] = self.targets[s]
                self.rest[s * 7 : s * 7 + 7] = self.ctrl[s * 7 : s * 7 + 7]
        rows = c.collision.barriers(c, lambda body, p: w._point(c, body, p))
        self.src.n = len(rows)
        for j, (row, rhs) in enumerate(rows):
            self.rows[j, :19] = row
            self.rows[j, 19] = rhs
        check(self.ctx.lib.msd_wbc_step(self.ctx.ptr, self.src, self.dst))
        self.previous[:] = self.targets
        for side in targets:
            w.previous[side] = True
        w.velocity[:] = self.result[:19]
        w.acceleration[:] = self.result[19:38]
        c.d.ctrl[w.motors] = self.result[38:]
