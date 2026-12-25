"""Small jersey T-shirt. Particle positions and gripper targets are in table millimetres."""

from math import ceil, cos, pi, sin

import mujoco as mj
import numpy as np


def _pattern():
    """Cut the pattern on a 12 mm lattice, with sloping sleeves and a curved neckline."""
    points, grid = [], {}
    for row in range(18):
        half = 11 if row <= 5 else 6
        for col in range(-half, half + 1):
            grid[row, col] = len(points)
            shoulder = max(0, abs(col) - 6)
            neck = max(0, 1 - (col / 2.55) ** 2) * max(0, 1 - row / 3)
            x = col * (12 + 0.28 * abs(row - 10) / 7)
            x += np.sign(col) * shoulder * (1.15 - row * 0.55)
            y = 43 - 12 * row - shoulder * (5.6 - row * 0.33) - neck * 15
            points.append((x, y, 1.6))

    faces, trim, links = [], [], []
    for (r, c), a in grid.items():
        for dr, dc, stiffness in (
            (1, 0, 1),
            (0, 1, 1),
            (1, 1, 0.66),
            (1, -1, 0.66),
            (0, 2, 0.13),
            (2, 0, 0.13),
        ):
            if (r + dr, c + dc) in grid:
                links.append((a, grid[r + dr, c + dc], stiffness))
        if (r + 1, c + 1) not in grid or (r + 1, c) not in grid:
            continue
        b, d, e = grid[r, c + 1], grid[r + 1, c], grid[r + 1, c + 1]
        faces.extend(((a, d, b), (b, d, e)) if (r + c) % 2 else ((a, d, e), (a, e, b)))
        band = r == 16 or (r == 0 and -3 <= c < 3) or c in (-11, 10)
        trim.extend((band, band))
    return np.asarray(points), np.asarray(faces, np.int32), np.asarray(trim), np.array(links), grid


class Garment:
    color = 0xDF6543
    trim_color = 0xFCDBAC

    def __init__(self):
        self.rest, self.faces, self.trim_faces, links, grid = _pattern()
        self.positions = self.rest.copy()
        self.velocity = np.zeros_like(self.rest)
        self._sites = {"left": grid[2, -11], "right": grid[2, 11], "bottom": grid[17, 0]}
        self._a, self._b = links[:, :2].astype(np.intp).T.copy()
        self._xyz_a = (3 * self._a[:, None] + np.arange(3)).ravel()
        self._xyz_b = (3 * self._b[:, None] + np.arange(3)).ravel()
        self._delta = np.empty((len(self._a), 3))
        self._other = np.empty_like(self._delta)
        self._length = np.linalg.norm(self.rest[self._a] - self.rest[self._b], axis=1)
        self._stiff = links[:, 2].copy()
        self._degree = np.bincount(self._a, self._stiff, len(self.rest)) + np.bincount(
            self._b, self._stiff, len(self.rest)
        )
        self._degree = (1.5 / self._degree)[:, None]
        # Exclude neighbours in the material pattern from layer contacts.
        dx, dy = self.rest[:, :2].T
        self._distant = np.triu(
            np.subtract.outer(dx, dx) ** 2 + np.subtract.outer(dy, dy) ** 2 > 27**2
        )
        self._distance = np.empty_like(self._distant, dtype=float)
        self._grip = None
        self._tcp = None
        self._closed = False

    @property
    def attached(self):
        return self._grip is not None

    @staticmethod
    def finger_target(half_gap, pinch):
        """Adduct the index against the thumb while the other digits stay clear."""
        q = pinch(half_gap * 1000)
        q[[0, 1, 5, 6]] += np.radians([-8, 4, 8, 14])
        q[9:] = pinch(23)[9:]
        return q

    def step_hand(self, dt, hand):
        # Opposing points of the actual elastomer convex hulls. Hysteresis
        # keeps the cloth anchor through small contact solver oscillations.
        tips = hand.sensors[:2]
        pair = np.empty(6)
        gap = mj.mj_geomDistance(hand.m, hand.d, tips[0], tips[1], 0.2, pair)
        centres = hand.d.geom_xpos[tips]
        offsets = pair.reshape(2, 3) - centres
        radii = hand.m.geom_rbound[tips]
        if (
            not np.isfinite(gap)
            or gap == 0
            or gap >= 0.2
            or not np.all(np.einsum("ij,ij->i", offsets, offsets) <= (radii + 1e-6) ** 2)
        ):
            # A degenerate GJK query can put both witnesses outside the pads.
            # Keep integrating cloth without introducing a pinch or release edge.
            anchor = self._tcp if self._tcp is not None else centres.mean(axis=0) * 1000
            self.step(dt, anchor, self._closed)
            return
        anchor = (pair[:3] + pair[3:]) * 500
        self.step(dt, anchor, gap * 1000 <= (7.0 if self.attached else 3.5))

    def fold_path(self, part):
        """Five TCP waypoints with the Wave pinch centre offset in table mm."""
        p = self.positions[self._sites[part]]
        start = (p[:2] + [2, 17.5]).clip((-230, -168), (230, 65))
        end = start.copy()
        if part == "bottom":
            end[1] = 36.5
        else:
            end[0] = -5 if part == "left" else 9
        height = 0.43 * np.linalg.norm(start - end)
        path = []
        for a in np.linspace(0, pi, 5):
            x, y = (start + end) / 2 + (start - end) * cos(a) / 2
            z = max(16, p[2] + 14) + height * sin(a) + 3 * (1 - cos(a))
            path.append((float(x), float(y), float(z)))
        return path

    def _pinch(self, tcp):
        delta = self.positions - tcp
        near = np.sum(delta[:, :2] ** 2, axis=1)
        pick = np.argmin(near + (delta[:, 2] + 11) ** 2)
        if near[pick] <= 15**2 and abs(delta[pick, 2]) <= 16:
            local = self.positions - self.positions[pick]
            self._grip = np.flatnonzero(np.sum(local**2, axis=1) <= 24**2)
            self._offset = self.positions[self._grip].mean(axis=0) - tcp

    def step(self, dt, tcp, grasp):
        tcp = np.asarray(tcp, dtype=float)
        if grasp and not self._closed:
            self._pinch(tcp)
        elif not grasp:
            self._grip = None
        self._closed = grasp
        prev = self._tcp if self._tcp is not None else tcp
        self._tcp = tcp.copy()
        if dt <= 0:
            return
        count = ceil(dt * 120)
        for i in range(count):
            self._solve(dt / count, prev + (tcp - prev) * ((i + 1) / count))

    def _solve(self, h, tcp):
        p, v = self.positions, self.velocity
        old = p.copy()
        v[:, 2] -= h * 9810
        p += h * v
        a, b = self._a, self._b
        for _ in range(6):
            # Jacobi projections of stretch, bias shear and second-neighbour bending.
            # Fixed mesh indices. Gather into the same workspace on each projection.
            d = self._delta
            np.take(p, a, axis=0, out=d, mode="clip")
            np.take(p, b, axis=0, out=self._other, mode="clip")
            d -= self._other
            length = np.sqrt(np.einsum("ij,ij->i", d, d) + 1e-10)
            d *= (self._stiff * (self._length / length - 1))[:, None]
            flat = d.ravel()
            corr = (
                np.bincount(self._xyz_a, flat, p.size) - np.bincount(self._xyz_b, flat, p.size)
            ).reshape(p.shape)
            p += corr * self._degree
            if self.attached:
                p[self._grip] += tcp + self._offset - p[self._grip].mean(axis=0)
            np.maximum(p[:, 2], 1.6, out=p[:, 2])

        # Resolve overlap between spatially adjacent layers along the table normal.
        x, y, z = p.T
        x = x.copy()
        y = y.copy()
        distance = self._distance
        np.subtract.outer(x, x, out=distance)
        np.abs(distance, out=distance)
        pairs = np.flatnonzero(self._distant & (distance < 11))
        i, j = np.divmod(pairs, len(p))
        d2 = distance[i, j] ** 2 + (y[i] - y[j]) ** 2
        near = d2 < 121
        i, j = i[near], j[near]
        support = z <= 1.60001
        if len(i):
            # Advect layer order from the previous step and feather contact across
            # the cell edge. This avoids a height jump on entering a new triangle.
            below = old[i, 2] < old[j, 2]
            low, high = np.where(below, i, j), np.where(below, j, i)
            thickness = 3.2 * np.clip((121 - d2[near]) / 56, 0, 1)
            floor = z[low] + thickness
            support[high[floor >= z[high]]] = True
            np.maximum.at(z, high, floor)
        friction = np.where(support, 0.78, 0)
        if self.attached:
            friction[self._grip] = 0
        slip = old[:, :2] - p[:, :2]
        friction[(np.einsum("ij,ij->i", slip, slip) < 0.12**2) & (friction > 0)] = 1
        p[:, :2] += slip * friction[:, None]
        v[:] = (p - old) * (0.93 / h)
        v[support, 2] *= 0.48
