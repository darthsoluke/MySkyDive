"""Conservative table-frame clearance queries for both physical Wave arms (SI).

The torso is kinematic, so a capsule follows the two shoulder mounts. MuJoCo
capsules and convex hulls are queried directly even for pairs which share
a contact mask. Only the scratch MjData is touched during admission.
"""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from mobility import NavigationFootprint

MIN_DISTANCE = 0.006
HORIZON = 0.032
CERTIFICATE = 0.052
PAIR_HORIZON = 0.115
GAIN = 8.0


@dataclass(frozen=True, slots=True)
class ContactPermission:
    """A local contact lease for a particular hand, part and force direction."""

    arm: str
    robot_geoms: tuple[str, ...]
    target: str
    target_part: str
    allowed_direction: tuple[float, float, float]
    max_force_n: float
    expires_tick: int


@dataclass(frozen=True, slots=True)
class CollisionGeometry:
    """A collision region is a set of model geom IDs, never a navigation box."""

    robot: tuple[int, ...]
    target: tuple[int, ...]
    permission: ContactPermission | None = None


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
        self.hand_geoms = {}
        self._hand_ids = {}
        self._distal_ids = {}
        self.bounds = {}
        self.allowed = {}
        self._distal_leases = {}
        self._overload_ticks = {}
        roots = m.body_rootid[self.body]
        for side, pre in zip(self.names, ("", "aux_")):
            group = c.jmap.side(side)
            geoms = np.flatnonzero(roots == m.body(pre + "mount").id)
            self.gids[side] = geoms
            self.tips[side] = np.isin(self.body, self.body[group.tips])
            self.hand_geoms[side] = np.isin(self.body, group.bodies)
            self._hand_ids[side] = np.flatnonzero(self.hand_geoms[side])
            wrist_id = m.body(pre + "r7").id
            self._distal_ids[side] = np.r_[
                self._hand_ids[side], np.flatnonzero(self.body == wrist_id)
            ]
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
        self.items = {
            k: np.asarray(entity.geom_ids, dtype=np.intp)
            for k, entity in c.physical.entities.items()
        }
        self.robot_roots = set(roots[self.robot])
        self.scene = np.setdiff1d(np.arange(m.ngeom), self.robot)
        self.wrist_span = {}
        for side in self.names:
            group = c.jmap.side(side)
            b = group.wrist_body
            length = 0.0
            while b != m.jnt_bodyid[group.arm.joint_ids[0]]:
                length += np.linalg.norm(m.body_pos[b])
                b = m.body_parentid[b]
            self.wrist_span[side] = length
        self.shoulders = tuple(
            c.d.xanchor[c.jmap.side(side).arm.joint_ids[0]] for side in self.names
        )
        self.span = max(1.45, *(reach.max() + PAIR_HORIZON for reach in self.bounds.values()))
        self.radii = m.geom_rbound[self.scene]
        self.local_scene = None
        self.torso = m.ngeom
        self._lever = m.geom_rbound / np.sqrt(2.0)
        self.room = None
        self.proxy_boxes = None
        self.body = np.r_[self.body, self.mount]
        self.fromto = np.empty(6)
        from control_fast import FastCollision

        self.fast = FastCollision(c, self) if c.fast else None
        self._groups = None
        self._pairs(c)

    def allow(self, c, side, key):
        """Legacy pick can authorize a free object, never an entire mechanism."""
        if side not in self.names or (
            key is not None and (key not in self.items or c.physical.entities[key].kind != "free")
        ):
            raise ValueError("未知手臂或接触目标")
        self._distal_leases.pop(side, None)
        self._overload_ticks.pop(side, None)
        if key is None:
            self.allowed.pop(side, None)
        else:
            self.allowed[side] = CollisionGeometry(
                tuple(np.flatnonzero(self.tips[side])), tuple(self.items[key])
            )
        self._groups = None
        self._certified = False
        self._sweep_key = None

    def hand_support_force(self, c, side, key):
        """Measure true vertical contact force (N) and contact count between `side` distal hand (wrist heel + palm + fingers) and `key`."""
        if side not in self.names or key not in self.items:
            return 0, 0.0
        hand_set = set(int(g) for g in self._distal_ids[side])
        obj_set = set(int(g) for g in self.items[key])
        wrench = np.zeros(6)
        fz = 0.0
        pts = 0
        for ix in range(c.d.ncon):
            a, b = int(c.d.contact.geom[ix, 0]), int(c.d.contact.geom[ix, 1])
            if (a in hand_set and b in obj_set) or (b in hand_set and a in obj_set):
                mj.mj_contactForce(self.m, c.d, ix, wrench)
                f_world = wrench[:3] @ c.d.contact.frame[ix].reshape(3, 3)
                sign = 1.0 if b in obj_set else -1.0
                fz += sign * f_world[2]
                pts += 1
        return pts, float(fz)

    def _peer_upturned(self, d, opp):
        mc = self.m.body(f"{opp}_hand_C_MC").id
        return bool(d.xmat[mc, 6] > 0.55)

    def allow_distal(self, c, side, limit_n=20.0, expires_tick=None, *, peer_hand=False):
        """Authorize distal hand geoms (and held cargo) to contact scene geoms and upturned/cooperative peer hand."""
        if side not in self.names:
            raise ValueError("未知手臂")
        limit = float(limit_n)
        if not np.isfinite(limit) or not 0 < limit < np.inf:
            raise ValueError("无效接触力上限")
        expiry = int(c.seq) + 10000 if expires_tick is None else int(expires_tick)
        if not c.seq < expiry:
            raise ValueError("接触许可已过期")
        opp = "left" if side == "right" else "right"
        robot_ids = self._hand_ids[side]
        if c.held and c.gripper.side == side and c.held in self.items:
            robot_ids = np.r_[robot_ids, self.items[c.held]]
        peer_ok = bool(
            peer_hand
            or (c.held and c.gripper.side == side)
            or self._peer_upturned(c.d, opp)
            or opp in self._distal_leases
        )
        target_ids = self.scene
        if peer_ok:
            extra = self._distal_ids[opp]
            if c.held and c.gripper.side == opp and c.held in self.items:
                extra = np.r_[extra, self.items[c.held]]
            target_ids = np.r_[target_ids, extra]
        robot = tuple(int(g) for g in robot_ids)
        target = tuple(int(g) for g in target_ids)
        robot_names = tuple(self.m.geom(g).name or f"geom_{g}" for g in robot)
        permission = ContactPermission(
            side,
            robot_names,
            "*",
            "*",
            (0.0, 0.0, 0.0),
            limit,
            expiry,
        )
        self._distal_leases[side] = (limit, expiry)
        self._overload_ticks[side] = 0
        self.allowed[side] = CollisionGeometry(robot, target, permission)
        self._groups = None
        self._certified = False
        self._sweep_key = None

    def authorize(self, c, permission: ContactPermission):
        """Resolve names once and restrict the exception to distal geometry pairs."""
        side = permission.arm
        direction = np.asarray(permission.allowed_direction, float)
        if (
            side not in self.names
            or permission.target not in self.items
            or not permission.robot_geoms
            or not permission.target_part
            or direction.shape != (3,)
            or not np.isclose(direction @ direction, 1.0)
            or not 0 < permission.max_force_n < np.inf
            or not c.seq < permission.expires_tick
        ):
            raise ValueError("无效接触许可")
        try:
            target = self.m.geom(permission.target_part).id
            robot = tuple(self.m.geom(name).id for name in permission.robot_geoms)
        except KeyError as exc:
            raise ValueError("未知接触部件") from exc
        if target not in self.items[permission.target] or not self.tips[side][list(robot)].all():
            raise ValueError("接触部件与手臂或目标不匹配")
        self._distal_leases.pop(side, None)
        self._overload_ticks.pop(side, None)
        self.allowed[side] = CollisionGeometry(robot, (target,), permission)
        self._groups = None
        self._certified = False
        self._sweep_key = None

    def external_contact_force(self, c, side, *, split=False):
        """Net external contact force (N) on `side`'s leased distal region (excluding internal grip on own held cargo)."""
        extra_n = 0.0
        scene_physics = getattr(c, "scene_physics", None)
        if scene_physics is not None:
            force_by_arm = getattr(scene_physics, "force_by_arm", None)
            if force_by_arm is not None and side in force_by_arm:
                extra = force_by_arm[side]
                if extra is not None:
                    extra_n = float(np.linalg.norm(np.asarray(extra, dtype=float)))
        region = self.allowed.get(side)
        robot_set = set(int(g) for g in self._distal_ids[side])
        if region is not None:
            robot_set.update(region.robot)
        own_set = set(int(g) for g in self.gids[side])
        if c.held and c.gripper.side == side and c.held in self.items:
            own_set.update(int(g) for g in self.items[c.held])
        ext_n = 0.0
        has_ext = extra_n > 0.05
        if c.d.ncon:
            wrench = np.zeros(6)
            f_sum = np.zeros(3)
            for ix in range(c.d.ncon):
                ga = int(c.d.contact.geom[ix, 0])
                gb = int(c.d.contact.geom[ix, 1])
                if ga in robot_set and gb not in own_set:
                    has_ext = True
                    mj.mj_contactForce(self.m, c.d, ix, wrench)
                    f_sum -= wrench[:3] @ c.d.contact.frame[ix].reshape(3, 3)
                elif gb in robot_set and ga not in own_set:
                    has_ext = True
                    mj.mj_contactForce(self.m, c.d, ix, wrench)
                    f_sum += wrench[:3] @ c.d.contact.frame[ix].reshape(3, 3)
            ext_n = float(np.linalg.norm(f_sum))
        if split:
            return (ext_n if has_ext else 0.0), extra_n
        return max(ext_n, extra_n) if has_ext else 0.0

    def validate_contacts(self, c):
        for side, region in tuple(self.allowed.items()):
            lease = self._distal_leases.get(side)
            if lease is not None:
                limit_n, expires_tick = lease
                if c.seq >= expires_tick:
                    self.allow(c, side, None)
                    continue
                ext_n, extra_n = self.external_contact_force(c, side, split=True)
                if extra_n > limit_n * 1.5:
                    self.allow(c, side, None)
                    raise ValueError("Blocked · 自由接触超力")
                if ext_n > limit_n * 1.5:
                    cnt = self._overload_ticks.get(side, 0) + 1
                    self._overload_ticks[side] = cnt
                    if cnt >= 5:
                        self.allow(c, side, None)
                        raise ValueError("Blocked · 自由接触超力")
                else:
                    self._overload_ticks[side] = 0
                continue
            p = region.permission
            if p is None:
                continue
            if c.seq >= p.expires_tick:
                self.allow(c, side, None)
                continue
            target = region.target[0]
            load = 0.0
            axial = 0.0
            wrench = np.empty(6)
            for ix in np.flatnonzero((c.d.contact.geom == target).any(axis=1)):
                a, b = c.d.contact.geom[ix]
                if (b if a == target else a) not in region.robot:
                    continue
                mj.mj_contactForce(self.m, c.d, ix, wrench)
                force = wrench[:3] @ c.d.contact.frame[ix].reshape(3, 3)
                load += np.linalg.norm(force)
                axial += (1 if b == target else -1) * (force @ p.allowed_direction)
            if load > p.max_force_n or axial < -0.01:
                self.allow(c, side, None)
                raise ValueError("部件接触超力或方向错误")

    def _pairs(self, c):
        held = c.held
        owner = c.gripper.side if held else None
        if self.room is not c.obstacles:
            # A drawer or trolley can update its navigation footprint every
            # tick. Their actual geoms already move with the MuJoCo state.
            self.room = c.obstacles
            self._certified = False
            self._sweep_key = None
            boxes = tuple(tuple(v) for v in c.obstacles if not isinstance(v, NavigationFootprint))
            if boxes != self.proxy_boxes:
                self.proxy_boxes = boxes
                self._groups = None
        # Project swept reach on the world X axis. Shoulder anchors are
        # invariant under the seven revolute joints. Include the load's
        # actual wrist-relative extent, even during slip. Recheck every
        # environment sphere each tick, including freely moving objects.
        if self.fast:
            mask, changed = self.fast.active(c, self, owner, PAIR_HORIZON)
        else:
            x, y = self.shoulders[0][0], self.shoulders[1][0]
            span = self.span
            if held:
                cargo = self.items[held]
                wrist = c.d.xpos[c.jmap.side(owner).wrist_body]
                offset = c.d.geom_xpos[cargo] - wrist
                extent = (
                    np.sqrt(np.einsum("ij,ij->i", offset, offset)) + self.m.geom_rbound[cargo]
                ).max()
                span = max(span, self.wrist_span[owner] + extent + PAIR_HORIZON)
            centres = c.d.geom_xpos[self.scene, 0]
            mask = (centres + self.radii >= min(x, y) - span) & (
                centres - self.radii <= max(x, y) + span
            )
            changed = not np.array_equal(mask, self.local_scene)
        if self.local_scene is None or changed:
            self.local_scene = mask.copy()
            self._groups = None
        if self._groups == (held, owner):
            return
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
        # Box proxy for walls and remote furniture. Perimeter walls span full room
        # height; interior bench footprints (wall counter, aux bench, cart, stool)
        # stop at actual benchtop height (~0.10 m above central table) so arms can
        # reach over benches and interact with drawers/props anywhere in the lab.
        boxes = []
        for footprint in self.proxy_boxes:
            x, y, a, b = np.asarray(footprint) * 0.001
            if x >= -0.48 and a <= 0.59 and y >= -0.79 and b <= 0.1:
                continue
            dx, dy = a - x, b - y
            is_wall = min(dx, dy) <= 0.15
            if is_wall:
                boxes.append(((x + a) * 0.5, (y + b) * 0.5, 0.3, dx * 0.5, dy * 0.5, 1.1))
            else:
                boxes.append(((x + a) * 0.5, (y + b) * 0.5, -0.35, dx * 0.5, dy * 0.5, 0.45))
        boxes = np.array(boxes).reshape(-1, 6)
        self.mid = np.zeros((self.torso + 1 + len(boxes), 3))
        self.ext = np.zeros_like(self.mid)
        self.mid[self.torso + 1 :] = boxes[:, :3]
        self.ext[self.torso + 1 :] = boxes[:, 3:]
        self.lookup = np.r_[self.lookup, np.zeros(len(boxes), int)]
        active = self.scene[self.local_scene]
        self.active = np.r_[self.robot, active]
        self.dynamic = self.active[self.body[self.active] != 0]
        self.dynamic_lever = self._lever[self.dynamic]
        self.local_dynamic = self.local[self.dynamic]
        self.size_dynamic = self.size[self.dynamic]
        fixed = self.scene[self.body[self.scene] == 0]
        self._update_boxes(c.d, fixed, self.local[fixed], self.size[fixed])
        env = np.r_[np.setdiff1d(active, self.cargo), np.arange(self.torso, len(self.mid))]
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
            region = self.allowed.get(side)
            if region:
                mask = ~(np.isin(a, region.robot) & np.isin(b, region.target))
                a, b = a[mask], b[mask]
            opp_region = self.allowed.get(opp)
            if opp_region:
                mask = ~(np.isin(b, opp_region.robot) & np.isin(a, opp_region.target))
                a, b = a[mask], b[mask]
            self.pairs[side] = (a, b)
        a, b = self.pairs[R]
        i, j = self.pairs[L]
        keep = ~np.isin(j, first)
        self.pairs[None] = (np.r_[a, i[keep]], np.r_[b, j[keep]])
        self.window = np.full(len(self.pairs[None][0]), CERTIFICATE)
        self.window[np.isin(self.pairs[None][1], second)] += PAIR_HORIZON - HORIZON

        if self.fast:
            self.fast.update(self)

    def _update_boxes(self, d, ids, local, size):
        if self.fast and ids is self.dynamic:
            return self.fast.boxes(self, d, ids, local, size)
        rot = d.geom_xmat[ids].reshape(-1, 3, 3)
        self.mid[ids] = d.geom_xpos[ids] + np.einsum("ijk,ik->ij", rot, local)
        self.ext[ids] = np.einsum("ijk,ik->ij", abs(rot), size)

    def _boxes(self, d):
        n = self.torso
        self._update_boxes(d, self.dynamic, self.local_dynamic, self.size_dynamic)
        self._trunk(d, n)

    def _trunk(self, d, n):
        R = d.xmat[self.mount].reshape(3, 3)
        self.mid[n] = d.xpos[self.mount] + R @ [0.195, 0.234, 0.345]
        self.axis = R[:, 2]
        self.ext[n] = 0.105 + 0.2 * abs(self.axis)

    def _candidates(self, a, b, pad):
        if self.fast:
            return self.fast.overlap(a, b, pad)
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

    def _near(self, d, side, margin, sweep=None, allow_distal=False):
        self._boxes(d)
        a, b = self.pairs[side]
        if allow_distal and side is not None and side not in self._distal_leases:
            opp = "left" if side == "right" else "right"
            held, owner = self._groups or (None, None)
            robot_allow = (
                np.r_[self._hand_ids[side], self.cargo]
                if held and owner == side
                else self._hand_ids[side]
            )
            peer_ok = bool(
                (held and owner == side)
                or self._peer_upturned(d, opp)
                or opp in self._distal_leases
            )
            target_allow = (
                np.r_[
                    self.scene,
                    self._distal_ids[opp],
                    self.cargo if held and owner == opp else np.empty(0, int),
                ]
                if peer_ok
                else self.scene
            )
            mask = ~(np.isin(a, robot_allow) & np.isin(b, target_allow))
            a, b = a[mask], b[mask]
        pad = (
            self.window
            if sweep is None and margin == CERTIFICATE
            else margin
            if sweep is None
            else margin + sweep[a]
        )
        if len(a):
            for ix in self._candidates(a, b, pad):
                g, h = a[ix], b[ix]
                limit = pad[ix] if not np.isscalar(pad) else pad
                dist = self._distance(d, g, h, limit)
                if dist < limit:
                    yield g, h, dist
        # Furniture boxes are static within a scene revision.
        ids = self.robot if side is None else self.movable[side]
        if self._distal_leases or (allow_distal and side is not None):
            skip = []
            if side is None:
                for leased in self._distal_leases:
                    skip.append(self._hand_ids[leased])
            elif allow_distal or side in self._distal_leases:
                skip.append(self._hand_ids[side])
                # Also exclude wrist link capsule from coarse navigation-box proxies
                # so the hand can reach handles recessed against bench fronts.
                wrist = self.m.body("r7" if side == "right" else "aux_r7").id
                skip.append(np.flatnonzero(self.m.geom_bodyid == wrist))
            if skip:
                ids = ids[~np.isin(ids, np.concatenate(skip))]
        lo = self.torso + 1
        root = d.xpos[self.mount] + [0.195, 0.234, 0.3]
        near = np.flatnonzero((abs(self.mid[lo:] - root) - self.ext[lo:] < 1.45).all(axis=1)) + lo
        if len(ids):
            for h in near:
                for ix in self._candidates(ids, h, margin if sweep is None else margin + sweep[ids]):
                    g = ids[ix]
                    limit = margin if sweep is None else margin + sweep[g]
                    dist = self._distance(d, g, h, limit)
                    if dist < limit:
                        yield g, h, dist

    def _external_speed(self, d, body, witness, normal):
        if body == 0 or self.m.body_rootid[body] in self.robot_roots:
            return 0.0
        twist = d.cvel[body]
        offset = witness - d.subtree_com[self.m.body_rootid[body]]
        return normal @ (twist[3:] + np.cross(twist[:3], offset))

    def barriers(self, c, J):
        self._pairs(c)
        d = c.d
        # A certificate bounds the displacement of *every* point on every
        # mesh by centre travel plus rbound times a matrix norm. Only skip
        # exact distance queries while no barrier can possibly be active.
        if self._certified and self.fast:
            if self.fast.valid():
                return []
        elif self._certified:
            # For two rotations the two nonzero singular values of R1-R0
            # are equal. Its spectral norm is the Frobenius norm / sqrt(2).
            dp = d.geom_xpos[self.dynamic] - self._pos
            dr = d.geom_xmat[self.dynamic] - self._rot
            travel = np.sqrt(np.einsum("ij,ij->i", dp, dp))
            travel += self.dynamic_lever * np.sqrt(np.einsum("ij,ij->i", dr, dr))
            base = d.xpos[self.mount] - self._base
            turn = d.xmat[self.mount] - self._mount_rot
            # Farthest point of the conservative torso capsule lies within
            # 0.8 m of its mount (centre offset + half-length + radius).
            trunk = np.sqrt(base @ base) + 0.8 * np.sqrt(0.5 * (turn @ turn))
            if trunk < self._margin[self.torso] and (travel < self.dynamic_margin).all():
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
            self._pos = d.geom_xpos[self.dynamic]
            self._rot = d.geom_xmat[self.dynamic]
            self._base = d.xpos[self.mount].copy()
            self._mount_rot = d.xmat[self.mount].copy()
            self._margin = clearance * 0.5
            self.dynamic_margin = self._margin[self.dynamic]
            if self.fast:
                self.fast.certify(self)
            return []
        rows = []
        for (a, b), (dist, w) in sorted(closest.items(), key=lambda item: item[1][0])[:8]:
            if dist <= 0:
                raise ValueError("机械臂接触了禁止区域")
            delta = w[3:] - w[:3]
            n = delta / max(np.linalg.norm(delta), 1e-12)
            closing = self._external_speed(d, a, w[:3], n) - self._external_speed(d, b, w[3:], n)
            rows.append((n @ (J(b, w[3:]) - J(a, w[:3])), closing - GAIN * (dist - MIN_DISTANCE)))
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
        for side in ("right", "left"):
            region = self.allowed.get(side)
            if region:
                if side == "right":
                    keep = ~(np.isin(a, region.robot) & np.isin(b, region.target))
                else:
                    keep = ~(np.isin(b, region.robot) & np.isin(a, region.target))
                a, b = a[keep], b[keep]
        for i in self._candidates(a, b, 0.004):
            if self._distance(c.d, a[i], b[i], 0.004) < 0.004:
                raise ValueError("双臂净空不足")
        for i in self._candidates(self.robot, self.torso, 0.004):
            if self._distance(c.d, self.robot[i], self.torso, 0.004) < 0.004:
                raise ValueError("机械臂过于接近躯干")

    def check(self, c, side, q, allow_distal=False):
        self._pairs(c)
        # Submission, planning and dispatch can validate the very same
        # endpoint on a single tick. Cache only identical geometry and pose.
        key = (
            side,
            bool(allow_distal),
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
        moving = self.movable[side]
        ancestor = (self.attached[side][moving] > 0).astype(float)
        total_arc = abs(delta).sum()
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
        if next(self._near(d, side, MIN_DISTANCE, allow_distal=allow_distal), None) is not None:
            raise ValueError("目标违反碰撞净空")
        for _ in range(64):
            if not stack:
                self._sweep_key = key
                return
            u, width = stack.pop()
            evaluate(u)
            sweep = radius * width
            if total_arc * width < 0.5:
                # Near a handle, elbow and wrist rates often cancel. Bound
                # first-order displacement using the actual spatial twist.
                # Each link offset's second derivative is bounded by its
                # length times squared cumulative joint arc. The sum is at
                # most total_arc * radius for the entire chain.
                joints = group.arm.joint_ids
                axes = delta[:, None] * d.xaxis[joints]
                omega = ancestor @ axes
                origin = ancestor @ np.cross(d.xanchor[joints], axes)
                velocity = origin + np.cross(omega, d.geom_xpos[moving])
                speed = np.linalg.norm(velocity, axis=1)
                speed += np.linalg.norm(omega, axis=1) * self.m.geom_rbound[moving]
                sweep[moving] = np.minimum(
                    sweep[moving], speed * width + 0.5 * total_arc * radius[moving] * width**2
                )
            if (
                next(self._near(d, side, MIN_DISTANCE, sweep, allow_distal=allow_distal), None)
                is not None
            ):
                if width < 1 / 1024:
                    raise ValueError("双臂或环境扫掠净空不足")
                stack.extend(((u + width / 2, width / 2), (u - width / 2, width / 2)))
        raise ValueError("无法认证扫掠净空")

    def handoff_clearance(self, d, side, key):
        """Certify the two physical hands, arm links and table independently
        of the loaded body's ownership. Only the payload may be shared.
        """
        # Handoff probes have independent poses and require the full scene.
        if self.fast and d is self.probe:
            self._trunk(d, self.torso)
            first, second = self.fast.handoff(self, side, key)
        else:
            self._boxes(d)
            remote = self.scene[~self.local_scene]
            self._update_boxes(d, remote, self.local[remote], self.size[remote])
            a = self.gids[side]
            # At each sampled pose cull remote furniture, vessels and mechanisms
            # against the entire arm's envelope before forming the pair product.
            lo = (self.mid[a] - self.ext[a]).min(axis=0) - 0.001
            hi = (self.mid[a] + self.ext[a]).max(axis=0) + 0.001
            b = np.flatnonzero(
                ((self.mid + self.ext >= lo) & (self.mid - self.ext <= hi)).all(axis=1)
            )
            b = b[~np.isin(b, np.concatenate((a, self.items[key])))]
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
