"""G1 floor navigation. All floor points are in the table frame, in millimetres."""

from heapq import heappop, heappush
from math import cos, radians, sin, sqrt
from typing import NamedTuple

import numpy as np

BASE = np.array([195.0, 365.0])
RADIUS = 350.0  # 346.9 mm maximum radius of the G1 base, including its bumpers
RETRACT = 120.0


class NavigationFootprint(NamedTuple):
    """Floor-only AABB in mm. Its 3D shape is already present in MuJoCo."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float


def default_obstacles():
    """Footprints from the room model, converted from room cm to table mm."""

    def footprint(x0, y0, x1, y1):
        return (195 - 10 * y1, 365 - 10 * x1, 195 - 10 * y0, 365 - 10 * x0)

    return [
        footprint(-310, -360, -300, 360),
        footprint(435, -360, 445, 360),
        footprint(-300, -360, 435, -350),
        footprint(-300, 350, 435, 360),
        footprint(-300, -324, -210, 324),  # wall counter
        footprint(-167, -350, 253, -274.5),
        NavigationFootprint(*footprint(-167, 274.5, 253, 350)),  # dry bench
        footprint(-108, 55, -51, 136),  # cart
        footprint(26.5, -262.5, 89.5, -199.5),  # stool
        footprint(336, -316, 435, -190),  # cabinets
        footprint(414, -54, 435, 134),  # entry
        footprint(353, 234, 414, 272),  # eyewash
        # The 31 cm high base passes under the worktop between the rear legs.
        # Leave clearance to the upright, 56 mm in front of the chassis centre.
        footprint(47.5, -38, 75, 66),
        footprint(29, -38, 35, -32),
        footprint(29, 60, 35, 66),
        (-225, -780, 225, -440),  # collection bin
    ]


def _project(points):
    x, y = np.moveaxis(points, -1, 0)
    return np.stack((x, y, x + y, x - y), axis=-1)


class _Floor:
    """Visibility graph around furniture inflated by a circumscribed octagon."""

    def __init__(self, obstacles, start):
        self.start = np.asarray(start, float)
        xmin, ymin, xmax, ymax = np.asarray(obstacles, float).reshape(-1, 4).T
        extent = RADIUS * np.array([1, 1, sqrt(2), sqrt(2)])
        self.lo = np.stack((xmin, ymin, xmin + ymin, xmin - ymax), axis=1) - extent
        self.hi = np.stack((xmax, ymax, xmax + ymax, xmax - ymin), axis=1) + extent
        self.nodes = None

    def clear(self, points):
        p = _project(points)[..., None, :]
        return ~np.any(np.all((self.lo <= p) & (p <= self.hi), axis=-1), axis=-1)

    def _limit(self, start, ends):
        a = _project(start)
        delta = (_project(ends) - a)[..., None, :]
        delta = np.where(delta == 0.0, 1.0e-12, delta)
        first, last = (self.lo - a) / delta, (self.hi - a) / delta
        enter = np.maximum(np.minimum(first, last).max(axis=-1), 0.0)
        leave = np.maximum(first, last).min(axis=-1)
        return np.where(enter <= leave, enter, np.inf).min(axis=-1, initial=np.inf)

    def _graph(self):
        r = RADIUS + 2.0
        d = r * (sqrt(2) - 1)
        corners = []
        for low, high in zip(self.lo, self.hi):
            for i, j in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                x = (low[0] if i < 0 else high[0]) - i * RADIUS
                y = (low[1] if j < 0 else high[1]) - j * RADIUS
                corners.extend([(x + i * r, y + j * d), (x + i * d, y + j * r)])
        vertices = np.asarray(corners).reshape(-1, 2)
        self.nodes = np.vstack((self.start, vertices[self.clear(vertices)]))
        self.parent = np.full(len(self.nodes), -1)
        self.cost = np.full(len(self.nodes), np.inf)
        self.cost[0] = 0
        queue = [(0.0, 0)]
        while queue:
            dist, i = heappop(queue)
            if dist > self.cost[i]:
                continue
            costs = dist + np.linalg.norm(self.nodes - self.nodes[i], axis=1)
            possible = np.flatnonzero(costs < self.cost - 1.0e-6)
            for j in possible[self._limit(self.nodes[i], self.nodes[possible]) > 1]:
                self.parent[j] = i
                self.cost[j] = costs[j]
                heappush(queue, (costs[j], j))

    def near(self, point):
        """Reach a free parking position facing an object, independent of hand IK."""
        delta = point - self.start
        distance = np.linalg.norm(delta)
        bearings = np.radians(np.arange(0, 360, 5))
        directions = np.column_stack((np.sin(bearings), -np.cos(bearings)))
        if distance > 0:
            directions = np.vstack((delta / distance, directions))
        for radius in range(540, 1801, 120):
            if 350 <= distance <= radius:
                return [self.start]
            stops = point - radius * directions
            stops = stops[self.clear(stops)]
            # Evaluate the actual route lengths on this ring. A closer point on
            # the far side of a counter may require a much longer drive.
            best, cost = None, np.inf
            distances = np.linalg.norm(stops - self.start, axis=1)
            for i in np.argsort(distances):
                if distances[i] >= cost:
                    break
                path = self.route(stops[i])
                if path is not None:
                    length = np.linalg.norm(np.diff([self.start, *path], axis=0), axis=1).sum()
                    if length < cost:
                        best, cost = path, length
            if best is not None:
                return best
        raise ValueError("目标周围没有可通行的停车位置")

    def route(self, end):
        if self._limit(self.start, end) > 1:
            return [end]
        if not self.clear(end):
            return None
        if self.nodes is None:
            self._graph()
        costs = self.cost + np.linalg.norm(self.nodes - end, axis=1)
        costs[self._limit(end, self.nodes) <= 1] = np.inf
        i = np.argmin(costs)
        if not np.isfinite(costs[i]):
            return None
        path = [end]
        while i > 0:
            path.append(self.nodes[i])
            i = self.parent[i]
        return path[::-1]


def _forward(deg):
    theta = radians(deg)
    return np.array([sin(theta), -cos(theta)])


def _delta(deg):
    return (deg + 180.0) % 360.0 - 180.0


def _stance_candidates(point, angle):
    # A downward wrist must reach both the sample centre and its vertical retreat.
    x, y, z = point
    yaw, waist, sweep, stretch = np.meshgrid(
        np.arange(-180, 180, 15),
        (0, 12, 24, 36, 48, 60, 75, 90),
        (-60, -30, 0, 30, 60),
        (165.0, 260.0, 340.0, 415.0, 493.0),
        indexing="ij",
    )
    pitch, side, turn = np.radians([waist, sweep, yaw])
    tilt = radians(angle)
    rest = -141.5 + 305 * np.cos(pitch) - 389.5 * cos(tilt)
    lift = np.clip(z + RETRACT / 2 - rest, 0, 550)
    height = np.maximum(abs(z - rest - lift), abs(z + RETRACT - rest - lift))
    stretch = np.where(stretch == 493, np.sqrt(np.maximum(0, 499**2 - height**2)), stretch)
    valid = (stretch > 130) & (stretch**2 + height**2 < 500**2)
    forward = 131 + 305 * np.sin(pitch) + stretch * np.cos(side) + 389.5 * sin(tilt)
    left = -213 + stretch * np.sin(side)
    bx = x - forward * np.sin(turn) - left * np.cos(turn)
    by = y + forward * np.cos(turn) - left * np.sin(turn)
    strain = 5 * waist + 2 * abs(sweep) + abs(stretch - 340.0)
    return np.column_stack([a[valid] for a in (bx, by, yaw, lift, waist, strain)])


class Mobility:
    def solve_motion(self, fn, *args):
        if self.worker is None:
            return fn(*args)
        return (yield from self.worker.solve(fn, *args))

    def bench_parking(self):
        """Reachable drive goals along the four normals of the movable island."""
        bench = self.world.objects["bench"]
        if bench.damage or self.world.carried == "bench":
            return {}
        low, high = self.scene.bounds[self.scene.groups["bench"]]
        half = 5 * (np.asarray(high) - low)[[1, 0]]
        return self.parking_from(bench.base[:2], half, self.obstacles, BASE + self.body_axes[:2])

    @staticmethod
    def parking_from(center, half, obstacles, base):
        floor = _Floor(obstacles, base)
        goals = {}
        for side, yaw in (("home", 0), ("far", 180), ("left", -90), ("right", 90)):
            outward = -_forward(yaw)
            edge = center + outward * (half @ abs(outward))
            candidates = edge + np.arange(RADIUS + 45, 1450, 75)[:, None] * outward
            for point in candidates[floor.clear(candidates)]:
                if floor.route(point) is not None:
                    x, y = (point - BASE).round(2).tolist()
                    goals[side] = {"x": x, "y": y, "yaw": yaw}
                    break
        return goals

    def mobility_state(self):
        return {
            "base_center_mm": (BASE + self.body_axes[:2]).round(1).tolist(),
            "route_mm": self.route_points,
            "forward_xy": _forward(self.body_axes[2]).round(4).tolist(),
        }

    def _travel(self, route):
        self.skills.redirected = False
        self.status = "底盘移动"
        self.route_points = np.vstack([BASE + self.body_axes[:2], *route]).round(3).tolist()
        for self.route_index, p in enumerate(route, start=1):
            x, y = p - BASE
            distance = np.linalg.norm([x, y] - self.body_axes[:2])
            if distance > 0.01:
                from action_constraints import LIMITS, min_duration

                duration = max(
                    distance / 520.0,
                    sqrt(5.78 * distance / 1500.0),
                    0.18,
                    min_duration(distance, LIMITS["base_derivatives_mm"]),
                )
                yield {"op": "body", "x": float(x), "y": float(y), "duration": float(duration)}
                if self.skills.redirected:
                    return

    def drive_base(self, step):
        x, y, yaw = self.body_axes[:3]
        destination = BASE + [
            x if step.get("x") is None else step["x"],
            y if step.get("y") is None else step["y"],
        ]
        forward = _forward(yaw)
        destination += forward * (step.get("forward") or 0)
        destination += np.array([forward[1], -forward[0]]) * (step.get("right") or 0)
        heading = yaw + (step.get("turn") or 0) if step.get("yaw") is None else step["yaw"]
        floor = _Floor(self.obstacles, BASE + self.body_axes[:2])
        route = yield from self.solve_motion(floor.route, destination)
        if route is None:
            raise ValueError("目标点被占用或通道不通，底盘未移动。靠近物体请用“驶向这里”。")
        travel_dist = float(np.linalg.norm(route[-1] - (BASE + self.body_axes[:2])))
        restore_lift = None
        if (
            travel_dist > 180.0
            and self.support is None
            and not self.skills.channels
            and self.body_axes[3] < 415.0
        ):
            restore_lift = float(self.body_axes[3])
            self.status = "抬臂避让台面"
            yield {"op": "body", "waist": 0.0, "lift": 415.0}
        yield from self._travel(route)
        if self.skills.redirected:
            return
        if abs(heading - yaw) > 1.0e-6:
            self.status = "底盘转向"
            yield {"op": "body", "yaw": float(heading)}
        if restore_lift is not None and abs(restore_lift - self.body_axes[3]) > 0.01:
            yield {"op": "body", "lift": restore_lift}

    def _dock(self, path, yaw, lift, waist):
        travel_dist = float(np.linalg.norm(path[-1] - BASE - self.body_axes[:2]))
        if travel_dist > 1:
            transit_lift = 415.0 if (travel_dist > 180.0 and self.support is None and not self.skills.channels) else 300.0
            if self.body_axes[3] < transit_lift or self.body_axes[4] != 0:
                self.status = "收起躯干"
                yield {
                    "op": "body",
                    "waist": 0.0,
                    "lift": float(max(transit_lift, self.body_axes[3])),
                }
            yield from self._travel(path)
            if self.skills.redirected:
                return
        turn = _delta(yaw - self.body_axes[2])
        if abs(turn) > 0.01:
            self.status = "底盘转向"
            yield {"op": "body", "yaw": float(self.body_axes[2] + turn)}
        if abs(lift - self.body_axes[3]) + abs(waist - self.body_axes[4]) > 0.01:
            self.status = "调整躯干"
            yield {"op": "body", "lift": float(lift), "waist": float(waist)}

    def park(self):
        self.approach_angles = {}
        path = yield from self.solve_motion(
            _Floor(self.obstacles, BASE + self.body_axes[:2]).route, BASE
        )
        if path is None:
            raise ValueError("返回中央台的通道被挡住")
        yield from self._dock(path, 0, 300, 0)

    def navigate(self, point):
        floor = _Floor(self.obstacles, BASE + self.body_axes[:2])
        route = yield from self.solve_motion(floor.near, point[:2].copy())
        dx, dy = point[:2] - route[-1]
        heading = np.degrees(np.arctan2(dx, -dy))
        yield from self._dock(route, heading, max(300, self.body_axes[3]), 0)

    def approach(self, point):
        self.approach_angles = {}
        point = np.asarray(point, float)
        center = BASE + self.body_axes[:2]
        yaw, lift, waist = self.body_axes[2:5]
        f = _forward(yaw)
        shoulder = center + f * (131 + 305 * sin(radians(waist))) + [213 * f[1], -213 * f[0]]
        delta = point[:2] - shoulder
        dz = point[2] - (lift - 531 + 305 * cos(radians(waist)))
        horizontal = np.linalg.norm(delta)
        far = np.hypot(horizontal, max(abs(dz), abs(dz + RETRACT)))
        if horizontal > 135 and delta @ f > 70 and far <= 478:
            return
        if 135 < np.linalg.norm(point[:2] - [-18, 234]) < 455 and -60 <= point[2] <= 115:
            yield from self.park()
            return
        floor = _Floor(self.obstacles, center)
        path, heading, height, tilt, angle = yield from self.solve_motion(
            self._stance, floor, point.copy(), center, yaw, lift
        )
        if angle:
            self.approach_angles = {"roll": -angle, "pitch": 0.0, "yaw": float(heading)}
        yield from self._dock(path, heading, height, tilt)

    @staticmethod
    def _stance(floor, point, center, yaw, lift):
        # Prefer a vertical grip. Reach deeper shelves with an inclined tool,
        # retaining both the 120 mm withdrawal and the physical joint lengths.
        for angle in (0, 30, 55, 75, 90, 105, 120, 135, 150):
            candidates = _stance_candidates(point, angle)
            candidates = candidates[floor.clear(candidates[:, :2])]
            scores = (
                np.linalg.norm(candidates[:, :2] - center, axis=1)
                + 3 * abs(_delta(candidates[:, 2] - yaw))
                + 0.4 * abs(candidates[:, 3] - lift)
                + candidates[:, 5]
            )
            order = np.argsort(scores)
            while len(order):
                x, y, heading, height, tilt, _ = candidates[order[0]]
                end = np.array([x, y])
                path = floor.route(end)
                if path is not None:
                    return path, heading, height, tilt, angle
                # This entire line-of-sight region is disconnected from the base.
                order = order[1:]
                order = order[floor._limit(end, candidates[order, :2]) <= 1]
        raise ValueError("目标周围没有底盘可到达且满足夹爪行程的位置")
