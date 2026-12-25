"""Current MuJoCo contacts, deduplicated by geometry pair, in table axes."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np


@dataclass(frozen=True, slots=True)
class ContactEdge:
    # Signed wrench on b about the load-weighted centre of pressure.
    body_a: str
    body_b: str
    geom_a: str
    geom_b: str
    point_mm: tuple
    force_n: tuple
    torque_nm: tuple
    normal_n: float
    tangential_mm_s: float
    impulse_ns: tuple
    age_ticks: int
    points: int


class ContactGraph:
    """Track topology at 500 Hz. Resolve wrenches only for requested links.

    Queries must run on Process C before the next integration. Returned edges
    own their values and can safely outlive the tick.
    """

    def __init__(self, c):
        m = self.m = c.m
        self.d = c.d
        self.width = m.ngeom
        ids = np.arange(self.width, dtype=np.int32)
        self.codes = np.minimum.outer(ids, ids) * self.width + np.maximum.outer(ids, ids)
        self.contact_revision = 0
        self.tick = 0
        self.names = [m.geom(i).name or f"geom_{i}" for i in range(m.ngeom)]
        self.owners = [m.body(i).name if i else self.names[g] for g, i in enumerate(m.geom_bodyid)]
        for key, entity in c.physical.entities.items():
            for g in entity.geom_ids:
                self.owners[g] = key
        self._birth = {}
        self._pairs = np.empty(0, dtype=int)
        self._current = np.empty(0, dtype=int)
        self._wrench = np.empty(6)
        self._cache = {}
        self.update(c, initial=True)

    def update(self, c, initial=False):
        d = self.d
        self.tick += 1
        self._cache.clear()
        fast = c.touch.fast
        if fast:
            if not initial:
                fast.scan(d)
            self._current = fast.codes[: fast.src.n]
            return self._publish(fast.pairs[: fast.dst.n])
        # Elliptic contacts have a single normal multiplier at efc_address.
        # Ignore inactive margins and zero-force candidates. Different points
        # of the same patch may appear and disappear without breaking the edge.
        addr = d.contact.efc_address
        a, b = d.contact.geom.T
        codes = self.codes[a, b]
        if addr.size:
            if d.nefc:
                codes[(addr < 0) | (d.efc_force[addr] <= 1e-6)] = -1
            else:
                codes.fill(-1)
        # Most resting patches retain the same ordered active geometry
        # codes. Wrenches still expire every step, even on the fast path.
        if np.array_equal(codes, self._current):
            return False
        self._current = codes
        pairs = np.unique(codes)
        if pairs.size and pairs[0] < 0:
            pairs = pairs[1:]
        return self._publish(pairs)

    def _publish(self, pairs):
        if np.array_equal(pairs, self._pairs):
            return False
        self._pairs = pairs.copy()
        self._birth = {p: self._birth.get(p, self.tick) for p in pairs.tolist()}
        self.contact_revision += 1
        return True

    def _edge(self, g, h):
        if (g, h) in self._cache:
            return self._cache[g, h]
        d = self.d
        code = min(g, h) * self.width + max(g, h)
        indices = np.flatnonzero(self._current == code)
        force = np.zeros(3)
        moment = np.zeros(3)
        cp = np.zeros(3)
        load = slip = 0.0
        # Accumulate moments at the first contact for numerical stability.
        origin = d.contact.pos[indices[0]]
        for i in indices:
            contact = d.contact[i]
            w = self._wrench
            mj.mj_contactForce(self.m, d, i, w)
            rotation = contact.frame.reshape(3, 3)
            sign = 1 if contact.geom[1] == h else -1
            f = sign * (w[:3] @ rotation)
            force += f
            moment += sign * (w[3:] @ rotation) + np.cross(contact.pos - origin, f)
            load += w[0]
            cp += w[0] * contact.pos
            if contact.dim >= 3:
                j = contact.efc_address
                slip += w[0] * np.hypot(*d.efc_vel[j + 1 : j + 3])
        cp /= load
        moment -= np.cross(cp - origin, force)
        edge = ContactEdge(
            self.owners[g],
            self.owners[h],
            self.names[g],
            self.names[h],
            tuple(cp * 1000),
            tuple(force),
            tuple(moment),
            float(load),
            float(slip * 1000 / load),
            tuple(force * self.m.opt.timestep),
            self.tick - self._birth[code] + 1,
            len(indices),
        )
        self._cache[g, h] = edge
        return edge

    def _links(self, a, b):
        for code in self._birth:
            g, h = divmod(code, self.width)
            if self.owners[g] == a and self.owners[h] == b:
                yield g, h
            elif self.owners[g] == b and self.owners[h] == a:
                yield h, g

    def support_z(self, base, key, part=None):
        """Signed support without computing unused moments for every snapshot."""
        total = 0.0
        for g, h in self._links(base, key):
            if part is not None and self.names[g] != part:
                continue
            code = min(g, h) * self.width + max(g, h)
            for i in np.flatnonzero(self._current == code):
                pt = self.d.contact[i]
                mj.mj_contactForce(self.m, self.d, i, self._wrench)
                sign = 1 if pt.geom[1] == h else -1
                total += sign * float(self._wrench[:3] @ pt.frame[2::3])
        return total

    def hand_links(self, key, side):
        prefix = side + "_"
        for code in self._birth:
            a, b = divmod(code, self.width)
            if self.owners[b] == key and self.owners[a].startswith(prefix):
                yield a, b
            elif self.owners[a] == key and self.owners[b].startswith(prefix):
                yield b, a

    def between(self, a, b):
        """Edges oriented from entity a to entity b; forces act on b."""
        return tuple(self._edge(g, h) for g, h in self._links(a, b))

    def touching(self, a, b):
        return next(self._links(a, b), None) is not None

    @property
    def edges(self):
        return tuple(self._edge(*divmod(k, self.width)) for k in self._birth)
