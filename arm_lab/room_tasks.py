"""Robot operations on the instrument and loose-part layer of the lab."""

import numpy as np
from lab_world import LabWorld
from mobility import Mobility, NavigationFootprint, default_obstacles
from physical_world import STATION
from plant import OPEN
from scene import Scene


def goto(p):
    return {"op": "move", "x": float(p[0]), "y": float(p[1]), "z": float(p[2])}


class RoomTasks(Mobility):
    def __init__(self):
        self.scene = Scene()
        self.world = LabWorld(self.scene)
        self.approach_angles = {}
        super().__init__()

    def impulse(self, key, action):
        self.status = "旋转物品" if action == "rotate" else "推动物品"
        body = self.bodies[key]
        force = self.d.xfrc_applied[body.id]
        try:
            for _ in self._phases(0.1):
                if action == "rotate":
                    force[5] = 0.021
                else:
                    force[:3] = self.chassis @ np.array(
                        [0.0, -2.0 if action == "push" else 2.0, 0.0]
                    )
                yield None
        finally:
            force[:] = 0
        yield {"op": "wait", "seconds": 0.65}

    def update_obstacles(self):
        baseline = default_obstacles()
        current = []
        for i, box in enumerate(baseline):
            key = {
                7: "cart",
                8: "stool",
                9: "storage",
                11: "eyewash",
                12: "bench",
                13: "bench",
                14: "bench",
                15: "bin",
            }.get(i)
            if key:
                obj = self.world.objects[key]
                if obj.damage:
                    continue
                dx, dy = (obj.base - obj.home)[:2]
                box = np.array(box) + [dx, dy, dx, dy]
            current.append(box)
        current.extend(NavigationFootprint(*box) for box in self.mechanisms.footprints())
        self.obstacles = current
        self.scene_revision = getattr(self, "scene_revision", 0) + 1

    def room_target(self, key):
        if key in self.physical.entities:
            return self.position(key)
        if key.startswith("g1"):
            return self.tcp
        if key == "shirt":
            return np.array([0.0, -40.0, 30.0])
        if key.startswith("station_"):
            return next(np.array(r["position_mm"]) for r in self.objects() if r["id"] == key)
        return self.world.target(key)

    def room_pick(self, key):
        self.world.require_virtual(key)
        world = self.world
        if world.carried == key:
            return
        if self.held or world.carried or self.shirt.attached:
            raise ValueError("夹爪已有物品，先松开再取下一件")
        obj = world.objects[key]
        if obj.damage:
            raise ValueError("该物体已损坏，可先修复")
        self.workspace(False)
        point = world.target(key)
        yield from self.approach(point)
        self.status = "对准" + self.scene.objects[key]["name"]
        if self.jaw != OPEN:
            yield {"op": "open"}
        top = point + [0, 0, 120]
        yield {**goto(top), **self.approach_angles}
        yield {**goto(point), **self.approach_angles}
        self.status = "夹取" + self.scene.objects[key]["name"]
        gap = float(np.clip(obj.width * 0.72, 10, 65))
        yield {"op": "grip", "gap": gap}
        error = np.linalg.norm(point - self.tcp)
        if error > 14:
            raise ValueError(f"夹爪与抓取点相距 {error:.0f} mm，请调整姿态")
        world.bind(key, self.tcp)
        self.status = "抬升" + self.scene.objects[key]["name"]
        yield {**goto(top), **self.approach_angles}

    def room_place(self, key, destination):
        yield from self.room_pick(key)
        obj = self.world.objects[key]
        point = np.asarray(destination, float) + [0.0, 0.0, max(obj.grasp, 22.0)]
        yield from self.approach(point)
        self.status = "搬运至放置点"
        yield {**goto(point + [0, 0, 120]), **self.approach_angles}
        self.status = "放置" + self.scene.objects[key]["name"]
        yield {**goto(point + [0, 0, 1]), **self.approach_angles}
        yield {"op": "open"}
        self.status = "撤离夹爪"
        yield {**goto(point + [0, 0, 120]), **self.approach_angles}
        yield {"op": "wait", "seconds": 0.45}

    def room_task(self, step):
        op = step["op"]
        key = step.get("object")
        world = self.world
        if op == "drive":
            yield from self.drive_base(step)
            return
        if key not in world.objects:
            raise ValueError("找不到目标物体")
        if op == "navigate":
            yield from self.navigate(self.room_target(key))
            return
        if key in STATION or key == "tracking_tray":
            world.require_virtual(key)
        if op == "interact":
            action = step["action"]
            if action == "break" and key == self.held:
                yield {"op": "open"}
            if action == "break" and key == "shirt" and self.shirt.attached:
                yield {"op": "open"}
            if key in self.bodies and action in ("push", "pull", "rotate", "lift", "detach"):
                if action in ("lift", "detach"):
                    yield from self.park()
                    yield from self._pick(key)
                else:
                    yield from self.impulse(key, action)
                return
            if key in self.bodies and action in ("restore", "repair"):
                b = self.bodies[key]
                free = self.jmap.free_body(b.name)
                self.d.qpos[free.qpos] = (*self.homes[key] * 0.001, 1, 0, 0, 0)
                self.d.qvel[free.qvel] = 0.0
                self.m.geom_contype[self.m.geom_bodyid == b.id] = 1
                self.m.geom_conaffinity[self.m.geom_bodyid == b.id] = 3
            if key in self.bodies and action == "break":
                self.m.geom_contype[self.m.geom_bodyid == self.bodies[key].id] = 0
                self.m.geom_conaffinity[self.m.geom_bodyid == self.bodies[key].id] = 0
            if key in self.bodies:
                if action not in ("break", "repair", "restore"):
                    raise ValueError("该刚体操作需要真实接触")
                world.objects[key].damage = float(action == "break")
                world.changed.add(key)
                self.update_obstacles()
                return
            try:
                yield from world.animate(self, key, action)
            finally:
                self.update_obstacles()
            return
        if op == "pick":
            yield from self.room_pick(key)
        elif op in ("drop", "throw") or step.get("target") == "bin":
            if world.carried != key:
                yield from self.room_pick(key)
            if op == "drop":
                self.status = "松开物体"
                yield {"op": "open"}
            else:
                yield from self.park()
                yield from self.free_throw(step)
            yield {"op": "wait", "seconds": 1.15}
            x, y, z = world.position(key)
            if op != "drop":
                self.last_throw = {
                    "object": key,
                    "position_mm": [round(float(t), 1) for t in (x, y, z)],
                    "in_bin": bool(abs(x) < 210 and -765 < y < -455 and z < -275),
                }
        elif op in ("transfer", "place", "return"):
            if op == "return":
                destination = world.objects[key].home
            elif op == "place":
                destination = [step["x"], step["y"], step.get("z") or 0.0]
            else:
                destination = self.room_target(step["target"]).copy()
                if step["target"] in self.bodies:
                    destination[2] *= 2
            if op == "transfer" and step["target"].startswith("station_"):
                occupant = self.occupant(step["target"])
                if occupant and occupant != key:
                    raise ValueError("该放置位已被占用")
            yield from self.room_place(key, destination)
            if op == "return" and world.objects[key].parent:
                obj = world.objects[key]
                obj.detached = False
                obj.base = obj.home.copy()
        else:
            raise ValueError("该物体不支持这项仪器测量，试试抓取、移动或拆卸")
