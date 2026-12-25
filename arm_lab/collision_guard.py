"""Conservative table-frame clearance queries for both physical Wave arms (SI).

The torso is kinematic, so a capsule follows the two shoulder mounts. MuJoCo
capsules and convex hulls are queried directly even for pairs which share
a contact mask. Only the scratch MjData is touched during admission.
"""

import mujoco as mj
import numpy as np

MIN_DISTANCE = 0.006
HORIZON = 0.032
CERTIFICATE = 0.052
PAIR_HORIZON = 0.115
GAIN = 8.0


class CollisionGuard:
    def __init__(self, c):
        m = self.m = c.m
        self.probe = mj.MjData(m)
        self.orientation = np.empty((m.ngeom, 3, 3))
        for g in range(m.ngeom):
            mj.mju_quat2Mat(self.orientation[g].reshape(9), m.geom_quat[g])
        self.body = m.geom_bodyid.copy()
        self.size = m.geom_aabb[:, 3:].copy()
        self.local = m.geom_aabb[:, :3].copy()
        self.mount = m.body("mount").id
        self.names = ("right", "left")
        self.gids = {}
        self.tips = {}
        self.bounds = {}
        self.allowed = {}
        roots = m.body_rootid[self.body]
        for side, pre in zip(self.names, ("", "aux_")):
            group = c.jmap.side(side)
            geoms = np.flatnonzero(roots == m.body(pre + "mount").id)
            self.gids[side] = geoms
            self.tips[side] = np.isin(self.body, self.body[group.tips])
            # Upper bound of each geometry's radius about each arm joint
            # for all postures. Follow the link chain, including the fingers.
            reach = np.zeros((m.ngeom, 7))
            joints = m.jnt_bodyid[group.arm.joint_ids]
            for g in geoms:
                b = self.body[g]
                r = np.linalg.norm(m.geom_pos[g]) + m.geom_rbound[g]
                while b:
                    reach[g, joints == b] = r
                    r += np.linalg.norm(m.body_pos[b])
                    b = m.body_parentid[b]
            self.bounds[side] = reach
        self.robot = np.concatenate(list(self.gids.values()))
        self.items = {k: np.flatnonzero(self.body == b.id) for k, b in c.bodies.items()}
        self.scene = np.setdiff1d(np.arange(m.ngeom), self.robot)
        self.torso = m.ngeom
        self._lever = 3 * m.geom_rbound[:, None]
        self.room = None
        self.body = np.r_[self.body, self.mount]
        self.fromto = np.empty(6)
        self._groups = None
        self._pairs(c)

    def allow(self, c, side, key):
        """Authorize only the designated hand's fingers on one rigid target."""
        if side not in self.names or (key is not None and key not in self.items):
            raise ValueError("未知手臂或接触目标")
        self.allowed[side] = key
        self._groups = None

    def _pairs(self, c):
        held = c.held
        owner = c.gripper.side if held else None
        if self._groups == (held, owner) and self.room is c.obstacles:
            return
        self.room = c.obstacles
        self._groups = held, owner
        self._certified = False
        self._sweep_key = None
        self.cargo = self.items[held] if held else np.array([], int)
        self.movable = {}
        self.attached = {}
        self.lookup = self.body.copy()
        if held:
            self.lookup[self.cargo] = c.jmap.side(owner).wrist_body
        R, L = self.names
        for side in self.names:
            ids = self.gids[side]
            self.movable[side] = np.r_[ids, self.cargo] if side == owner else ids
            self.attached[side] = self.bounds[side].copy()
            if side == owner:
                self.attached[side][self.cargo] = self.bounds[side].max(axis=0) + 0.1
        # Box proxy for walls and remote furniture. The table, bin, tray
        # and vessels already have exact shapes in the dynamics model.
        boxes = []
        for footprint in c.obstacles:
            x, y, a, b = np.asarray(footprint) * 0.001
            if x >= -0.48 and a <= 0.59 and y >= -0.79 and b <= 0.1:
                continue
            boxes.append(((x + a) * 0.5, (y + b) * 0.5, 0.3, (a - x) * 0.5, (b - y) * 0.5, 1.1))
        boxes = np.array(boxes).reshape(-1, 6)
        self.mid = np.zeros((self.torso + 1 + len(boxes), 3))
        self.ext = np.zeros_like(self.mid)
        self.mid[self.torso + 1 :] = boxes[:, :3]
        self.ext[self.torso + 1 :] = boxes[:, 3:]
        self.lookup = np.r_[self.lookup, np.zeros(len(boxes), int)]
        env = np.r_[np.setdiff1d(self.scene, self.cargo), np.arange(self.torso, len(self.mid))]
        first, second = self.movable[R], self.movable[L]
        self.cross = np.repeat(first, len(second)), np.tile(second, len(first))
        self.left_root = self.m.body("aux_mount").id
        self.pairs = {}
        for side, opp in ((R, L), (L, R)):
            ids = self.movable[side]
            # Remote boxes are only needed when within physical arm span.
            fixed = env[env <= self.torso]
            others = np.r_[self.movable[opp], fixed]
            a = np.repeat(ids, len(others))
            b = np.tile(others, len(ids))
            key = self.allowed.get(side)
            if key:
                mask = ~(np.isin(a, np.flatnonzero(self.tips[side])) & np.isin(b, self.items[key]))
                a, b = a[mask], b[mask]
            self.pairs[side] = (a, b)
        a, b = self.pairs[R]
        i, j = self.pairs[L]
        keep = ~np.isin(j, first)
        self.pairs[None] = (np.r_[a, i[keep]], np.r_[b, j[keep]])
        self.window = np.full(len(self.pairs[None][0]), CERTIFICATE)
        self.window[np.isin(self.pairs[None][1], second)] += PAIR_HORIZON - HORIZON

    def _boxes(self, d):
        n = self.torso
        rot = d.geom_xmat.reshape(-1, 3, 3)
        self.mid[:n] = d.geom_xpos + np.einsum("ijk,ik->ij", rot, self.local)
        self.ext[:n] = np.einsum("ijk,ik->ij", abs(rot), self.size)
        R = d.xmat[self.mount].reshape(3, 3)
        self.mid[n] = d.xpos[self.mount] + R @ [0.195, 0.234, 0.345]
        self.axis = R[:, 2]
        self.ext[n] = 0.105 + 0.2 * abs(self.axis)

    def _candidates(self, a, b, pad):
        x, y, z = self.mid.T
        w, h, t = self.ext.T
        test = (
            (abs(x[a] - x[b]) <= w[a] + w[b] + pad)
            & (abs(y[a] - y[b]) <= h[a] + h[b] + pad)
            & (abs(z[a] - z[b]) <= t[a] + t[b] + pad)
        )
        return np.flatnonzero(test)

    def _distance(self, d, a, b, limit):
        pts = self.fromto.reshape(2, 3)
        if b == self.torso:
            # Closest points between link and trunk centrelines. Hand meshes
            # use conservative bounding spheres near the trunk.
            v = self.axis
            offset = d.geom_xpos[a] - self.mid[b]
            y = offset @ v
            r = self.m.geom_rbound[a]
            if self.m.geom_type[a] == mj.mjtGeom.mjGEOM_CAPSULE:
                r, length = self.m.geom_size[a, :2]
                u = d.geom_xmat[a].reshape(3, 3)[:, 2]
                cos = u @ v
                x = offset @ u
                s = min(length, max(-length, (cos * y - x) / max(1e-12, 1 - cos * cos)))
                t = min(0.2, max(-0.2, y + s * cos))
                s = min(length, max(-length, t * cos - x))
                pts[0] = d.geom_xpos[a] + s * u
            else:
                pts[0] = d.geom_xpos[a]
                t = min(0.2, max(-0.2, y))
            pts[1] = self.mid[b] + v * t
            return np.linalg.norm(pts[1] - pts[0]) - r - 0.105
        if b < self.torso:
            distance = mj.mj_geomDistance(self.m, d, a, b, limit, self.fromto)
            if distance != 0:
                return distance
            # Degenerate convex pairs can yield zero without valid witness
            # points. Only accept separation certified by disjoint AABBs.
        delta = self.mid[b] - self.mid[a]
        gap = abs(delta) - self.ext[a] - self.ext[b]
        axis = int(gap.argmax())
        sign = 1 if delta[axis] >= 0 else -1
        pts[0] = self.mid[a]
        pts[0, axis] += sign * self.ext[a, axis]
        pts[1] = pts[0]
        pts[1, axis] += sign * gap[axis]
        return gap[axis]

    def _near(self, d, side, margin, sweep=None):
        self._boxes(d)
        a, b = self.pairs[side]
        pad = (
            self.window
            if sweep is None and margin == CERTIFICATE
            else margin
            if sweep is None
            else margin + sweep[a]
        )
        for ix in self._candidates(a, b, pad):
            g, h = a[ix], b[ix]
            limit = pad[ix] if not np.isscalar(pad) else pad
            dist = self._distance(d, g, h, limit)
            if dist < limit:
                yield g, h, dist
        # Furniture boxes are static within a scene revision.
        ids = self.robot if side is None else self.movable[side]
        lo = self.torso + 1
        root = d.xpos[self.mount] + [0.195, 0.234, 0.3]
        near = np.flatnonzero((abs(self.mid[lo:] - root) - self.ext[lo:] < 1.45).all(axis=1)) + lo
        for h in near:
            for ix in self._candidates(ids, h, margin if sweep is None else margin + sweep[ids]):
                g = ids[ix]
                limit = margin if sweep is None else margin + sweep[g]
                dist = self._distance(d, g, h, limit)
                if dist < limit:
                    yield g, h, dist

    def barriers(self, c, J):
        self._pairs(c)
        d = c.d
        # A certificate bounds the displacement of *every* point on every
        # mesh by centre travel plus rbound times a matrix norm. Only skip
        # exact distance queries while no barrier can possibly be active.
        if self._certified:
            translation = np.abs(d.geom_xpos - self._pos).max(axis=1)
            change = np.abs(self._lever * (d.geom_xmat - self._rot)).max(axis=1)
            trunk = np.abs(d.xpos[self.mount] - self._base).max()
            turn = np.abs(d.xmat[self.mount] - self._mount_rot).max()
            if (
                1.733 * trunk + 2.4 * turn < self._margin[self.torso]
                and (1.733 * translation + change < self._margin[: self.torso]).all()
            ):
                return []
        closest = {}
        clearance = np.full(len(self.mid), CERTIFICATE - HORIZON)
        for a, b, dist in self._near(c.d, None, CERTIFICATE):
            radius = (
                PAIR_HORIZON
                if b < self.torso
                and self.lookup[b]
                and self.m.body_rootid[self.lookup[b]] == self.left_root
                else HORIZON
            )
            clearance[a] = min(clearance[a], dist - radius)
            clearance[b] = min(clearance[b], dist - radius)
            if dist > radius:
                continue
            key = (self.lookup[a], self.lookup[b])
            if dist < closest.get(key, (np.inf,))[0]:
                closest[key] = (dist, self.fromto.copy())
        self._certified = not closest
        if self._certified:
            self._pos = d.geom_xpos.copy()
            self._rot = d.geom_xmat.copy()
            self._base = d.xpos[self.mount].copy()
            self._mount_rot = d.xmat[self.mount].copy()
            self._margin = clearance * 0.5
            return []
        rows = []
        for (a, b), (dist, w) in sorted(closest.items(), key=lambda item: item[1][0])[:8]:
            if dist <= 0:
                raise ValueError("机械臂接触了禁止区域")
            delta = w[3:] - w[:3]
            n = delta / max(np.linalg.norm(delta), 1e-12)
            rows.append((n @ (J(b, w[3:]) - J(a, w[:3])), -GAIN * (dist - MIN_DISTANCE)))
        return rows

    def clearance(self, c):
        self._pairs(c)
        self._boxes(c.d)
        a, b = self.cross
        lower = (abs(self.mid[a] - self.mid[b]) - self.ext[a] - self.ext[b]).max(axis=1)
        low = 1.0
        for i in np.argsort(lower):
            if lower[i] >= low:
                break
            low = min(low, self._distance(c.d, a[i], b[i], low))
        return low

    def protect(self, c):
        self._pairs(c)
        self._boxes(c.d)
        a, b = self.cross
        for i in self._candidates(a, b, 0.004):
            if self._distance(c.d, a[i], b[i], 0.004) < 0.004:
                raise ValueError("双臂净空不足")
        for i in self._candidates(self.robot, self.torso, 0.004):
            if self._distance(c.d, self.robot[i], self.torso, 0.004) < 0.004:
                raise ValueError("机械臂过于接近躯干")

    def check(self, c, side, q):
        self._pairs(c)
        # Submission, planning and dispatch can validate the very same
        # endpoint on a single tick. Cache only identical geometry and pose.
        key = (
            side,
            c.seq,
            c.scene_revision,
            q.tobytes(),
            c.d.qpos.tobytes(),
            c.d.mocap_pos.tobytes(),
            c.d.mocap_quat.tobytes(),
        )
        if self._sweep_key == key:
            return
        group = c.jmap.side(side)
        ids = group.arm.qpos
        start = c.d.qpos[ids]
        delta = q - start
        radius = self.attached[side] @ abs(delta)
        d = self.probe
        d.qpos[:] = c.d.qpos
        d.mocap_pos[:] = c.d.mocap_pos
        d.mocap_quat[:] = c.d.mocap_quat
        stack = [(0.5, 0.5)]

        # At each midpoint d is Lipschitz in joint arc length. Refine only
        # intervals whose distance lower bound cannot certify clearance.
        def evaluate(u):
            d.qpos[ids] = start + delta * u
            mj.mj_kinematics(self.m, d)
            rotation = d.xmat.reshape(-1, 3, 3)[self.m.geom_bodyid]
            d.geom_xpos[:] = d.xpos[self.m.geom_bodyid] + np.einsum(
                "ijk,ik->ij", rotation, self.m.geom_pos
            )
            d.geom_xmat[:] = (rotation @ self.orientation).reshape(-1, 9)
            if self._groups == (c.held, side):
                wrist = group.wrist_body
                R = d.xmat[wrist].reshape(3, 3) @ c.d.xmat[wrist].reshape(3, 3).T
                d.geom_xpos[self.cargo] = (
                    c.d.geom_xpos[self.cargo] - c.d.xpos[wrist]
                ) @ R.T + d.xpos[wrist]
                d.geom_xmat[self.cargo] = (R @ c.d.geom_xmat[self.cargo].reshape(-1, 3, 3)).reshape(
                    -1, 9
                )

        evaluate(1.0)
        if next(self._near(d, side, MIN_DISTANCE), None) is not None:
            raise ValueError("目标违反碰撞净空")
        for _ in range(64):
            if not stack:
                self._sweep_key = key
                return
            u, width = stack.pop()
            evaluate(u)
            if next(self._near(d, side, MIN_DISTANCE, radius * width), None) is not None:
                if width < 1 / 1024:
                    raise ValueError("双臂或环境扫掠净空不足")
                stack.extend(((u + width / 2, width / 2), (u - width / 2, width / 2)))
        raise ValueError("无法认证扫掠净空")

    def handoff_clearance(self, d, side, key):
        """Certify the two physical hands, arm links and table independently
        of the loaded body's ownership. Only the payload may be shared.
        """
        self._boxes(d)
        a = self.gids[side]
        b = np.r_[
            self.gids["left" if side == "right" else "right"],
            np.setdiff1d(self.scene, self.items[key]),
            self.torso,
        ]
        first, second = np.repeat(a, len(b)), np.tile(b, len(a))
        for ix in self._candidates(first, second, 0.001):
            g, h = first[ix], second[ix]
            dist = self._distance(d, g, h, 0.05)
            if dist < 0.001:
                if h < self.torso and self._mesh_separator(d, g, h):
                    continue
                raise ValueError(f"交接路径净空不足 {g} {h} {dist:.5f}")

    def _mesh_separator(self, d, g, h):
        # A degenerate GJK witness is not evidence of collision or separation.
        # Project every convex vertex on candidate separating axes.
        mesh = self.m.geom_dataid[[g, h]]
        if min(mesh) < 0:
            return False
        axes = d.geom_xmat[[g, h]].reshape(2, 3, 3)
        delta = d.geom_xpos[h] - d.geom_xpos[g]
        normals = np.column_stack((axes[0], axes[1], delta / max(np.linalg.norm(delta), 1e-9)))
        support = []
        for j, i in enumerate(mesh):
            start = self.m.mesh_vertadr[i]
            v = self.m.mesh_vert[start : start + self.m.mesh_vertnum[i]]
            support.append(v @ (axes[j].T @ normals))
        left, right = support
        shift = delta @ normals
        return (right.min(0) + shift - left.max(0) > 0.001).any() or (
            left.min(0) - shift - right.max(0) > 0.001
        ).any()
