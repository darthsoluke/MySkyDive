"""500 Hz finger contacts and wrist force/torque, in table axes."""

import mujoco as mj
import numpy as np
from contact_estimator import SlipEstimator, fingertip_rotation
from joint_map import FINGERS


class HandTouch:
    def __init__(self, c, side):
        m, d = c.m, c.d
        a = c.jmap.side(side)
        palm = a.palm_body
        self.root = m.body_rootid[palm]
        self.hand_dofs = a.hand.qvel
        self.finger = np.full(m.ngeom, -1, np.int32)
        self.kind = np.zeros(m.ngeom, np.int32)
        for i, body in enumerate(m.geom_bodyid):
            n = m.body(body).name
            for j, finger in enumerate(FINGERS):
                if n.startswith(f"{side}_{finger}_"):
                    self.finger[i] = j
                    self.kind[i] = (
                        0
                        if m.geom(i).name.endswith("_elastomer")
                        else 1
                        if n.endswith("_DP")
                        else 2
                    )
                    break
        self.component = 3 * self.finger + self.kind
        self.bias_force = -m.opt.gravity * m.body_subtreemass[palm]
        self.com = d.subtree_com[palm]
        self.site = d.site(side + "_ft")
        self.orientation = self.site.xmat.reshape(3, 3)
        self.raw_f = d.sensor(a.force_sensor).data
        self.raw_t = d.sensor(a.torque_sensor).data
        self.wrench = np.zeros(6)
        self.raw = np.zeros(6)
        self.bias = np.zeros(6)
        self.bias[:3] = self.bias_force
        self.force = np.zeros(5)
        self.tangent = np.zeros(5)
        self.xyz = np.zeros((5, 3))
        self.components = np.zeros((5, 3))
        self.centre = np.zeros((5, 3))
        self.rotation = np.zeros(3)
        self.torque = np.zeros(22)
        self.estimator = SlipEstimator()
        self.slip_speed = self.saturated = self.risk = self.support = 0.0
        self.opposed = False
        self.key = None
        self.points = 0
        self.ticks = 0

    def wrist(self):
        self.raw[:3] = self.orientation @ self.raw_f
        self.raw[3:] = self.orientation @ self.raw_t
        mj.mju_cross(self.bias[3:], self.com - self.site.xpos, self.bias_force)
        np.subtract(self.raw, self.bias, out=self.wrench)

    def clear(self):
        if self.points:
            for x in (
                self.force,
                self.tangent,
                self.xyz,
                self.components,
                self.centre,
                self.rotation,
                self.torque,
            ):
                x.fill(0.0)
            self.estimator.key = None
            self.key = None
            self.points = self.ticks = 0
            self.opposed = False
            self.slip_speed = self.saturated = self.risk = self.support = 0.0

    def sample(self, c, indices, geoms, other, sign, owner):
        """Aggregate convex multi-contacts by hand, rigid object and finger.

        The elliptic solver stores the same Cartesian contact forces returned
        by mj_contactForce at efc_address. All hand contacts use condim >= 3.
        """
        d = c.d
        rows = d.contact.efc_address[indices]
        active = rows >= 0
        if not active.any():
            self.clear()
            return
        rows = rows[active]
        cols = active.nonzero()[0]
        loads = d.efc_force[rows]
        keys = owner.item_ids[other[cols]]
        weights = np.bincount(keys, weights=loads, minlength=len(owner.keys))
        obj = weights[1:].argmax() + 1
        if weights[obj] <= 0.001:
            obj = 0
        if weights[obj] < 0.001:
            self.clear()
            return
        keep = (keys == obj) & (loads > 0)
        cols = cols[keep]
        rows = rows[keep]
        g = geoms[cols]
        ix = indices[cols]
        fn = loads[keep]
        digit = self.finger[g]
        key = owner.keys[obj]
        self.points = len(fn)
        if key != self.key:
            self.rotation.fill(0)
            self.ticks = 0
        self.ticks += 1
        self.key = key
        self.force[:] = np.bincount(digit, weights=fn, minlength=5)
        self.components[:] = np.bincount(self.component[g], weights=fn, minlength=15).reshape(5, 3)
        frame = d.contact.frame[ix].reshape(-1, 3, 3)
        rt = rows[:, None] + owner.tangent
        ft = d.efc_force[rt]
        self.tangent[:] = np.bincount(digit, weights=np.hypot(ft[:, 0], ft[:, 1]), minlength=5)
        # Positive sign when the object is geom 2. Force is on the object.
        normal = frame[:, 0] * sign[cols, None]
        forces = normal * fn[:, None] + np.einsum("ij,ijk->ik", ft, frame[:, 1:]) * sign[cols, None]
        self.xyz.fill(0)
        np.add.at(self.xyz, digit, forces)
        self.support = float(self.xyz[:, 2].sum())
        thumb = digit == 0
        self.opposed = bool(
            key
            and self.force[0] > 0.05
            and self.force[1:].max() > 0.05
            and (fn[thumb] @ normal[thumb]) @ (fn[~thumb] @ normal[~thumb]) < 0
        )
        pos = d.contact.pos[ix]
        centre = (pos - self.site.xpos) @ self.orientation
        self.centre.fill(0)
        np.add.at(self.centre, digit, centre * fn[:, None])
        self.centre /= np.maximum(self.force[:, None], 1e-8)
        # Tangential demand in anisotropic friction cones, load-weighted.
        demand = ft / d.contact.friction[ix, :2]
        saturated = np.hypot(demand[:, 0], demand[:, 1]) > 0.9 * fn
        self.saturated = float(fn[saturated].sum() / weights[obj])
        speed = d.efc_vel[rt]
        self.slip_speed = float(fn @ np.hypot(speed[:, 0], speed[:, 1]) / weights[obj])
        self.risk = self.estimator.score(self)
        if not self.opposed:
            self.rotation.fill(0)
        elif self.ticks % 5 == 0:
            valid = fn > 0.03
            if valid.sum() >= 3:
                self.rotation[:] = fingertip_rotation(
                    d, self.root, c.m.geom_bodyid[g[valid]], pos[valid]
                )
            else:
                self.rotation.fill(0)
        # For the hand, -J^T lambda_normal points into the object.
        if owner.lambda_n.size < d.nefc:
            owner.lambda_n = np.empty(2 * d.nefc)
        multipliers = owner.lambda_n[: d.nefc]
        multipliers.fill(0)
        multipliers[rows] = -fn
        mj.mj_mulJacTVec(c.m, d, owner.tau, multipliers)
        self.torque[:] = owner.tau[self.hand_dofs]

    def state(self):
        return {
            "object": self.key,
            "wrench": self.wrench.round(5).tolist(),
            "raw_wrench": self.raw.round(5).tolist(),
            "normal_n": self.force.round(4).tolist(),
            "tangential_n": self.tangent.round(4).tolist(),
            "force_xyz_n": self.xyz.round(4).tolist(),
            "soft_n": self.components[:, 0].round(4).tolist(),
            "shell_n": self.components[:, 1].round(4).tolist(),
            "phalanx_n": self.components[:, 2].round(4).tolist(),
            "support_n": round(self.support, 4),
            "slip_risk": round(self.risk, 3),
            "slip_mm_s": round(1000 * self.slip_speed, 3),
            "saturated_fraction": round(self.saturated, 3),
            "contact_points": self.points,
            "opposed": self.opposed,
        }


class Tactile(dict):
    def __init__(self, c):
        if c.m.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC:
            raise ValueError("Wave tactile forces require an elliptic contact cone")
        super().__init__((side, HandTouch(c, side)) for side in ("left", "right"))
        self.item_ids = np.zeros(c.m.ngeom, np.int32)
        self.keys = (None, *c.physical.entities)
        for geom, key in c.physical.geom_keys.items():
            self.item_ids[geom] = self.keys.index(key)
        self.tangent = np.array([1, 2], np.int32)
        self.lambda_n = np.zeros(0)
        self.tau = np.zeros(c.m.nv)
        # Each bit represents one hand. XOR excludes same-hand pairs
        # while retaining BOTH observations for a left/right contact.
        self.sides = (self["left"].finger >= 0).astype(np.uint8)
        self.sides |= (self["right"].finger >= 0).astype(np.uint8) << 1
        self.dispatch = np.empty((3, 128), dtype=np.uint8)
        self.hands = tuple(enumerate(self.values()))
        self.signature = None
        from control_fast import FastContacts

        self.fast = FastContacts(c, self) if c.fast else None

    def _dispatch(self, geom):
        if len(geom) > self.dispatch.shape[1]:
            self.dispatch = np.empty((3, 2 * len(geom)), dtype=np.uint8)
        first, other, hits = self.dispatch[:, : len(geom)]
        np.take(self.sides, geom[:, 0], out=first, mode="clip")
        np.take(self.sides, geom[:, 1], out=other, mode="clip")
        np.bitwise_xor(first, other, out=hits)
        present = np.bitwise_or.reduce(hits)
        contacts = []
        for shift, hand in self.hands:
            bit = 1 << shift
            if not present & bit:
                contacts.append(None)
                continue
            ix = np.flatnonzero(hits if present == bit else hits & bit)
            second = ((first[ix] & bit) == 0).astype(np.int32)
            contacts.append((ix, geom[ix, second], geom[ix, 1 - second], 1 - 2 * second))
        return contacts

    def update(self, c):
        if self.fast:
            return self.fast.apply(c, self)
        geom = c.d.contact.geom
        # Cache only row routing. Addresses, positions and forces are live.
        signature = geom.tobytes()
        if signature != self.signature:
            self.contacts = self._dispatch(geom)
            self.signature = signature
        for shift, hand in self.hands:
            hand.wrist()
            rows = self.contacts[shift]
            if rows is None:
                hand.clear()
            else:
                hand.sample(c, *rows, self)
