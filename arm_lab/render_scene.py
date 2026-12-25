"""Shared simulation-to-renderer transforms, selection IDs and camera contract."""

import numpy as np
from scene import Scene, axes
from sharpa_visual import FIRST_HAND

W, H = 1920, 1200


class RenderScene:
    def __init__(self, world=None):
        from lab_world import VisualScene

        self.scene = Scene()
        self.visual = VisualScene(self.scene)
        self.names = [None, *self.scene.groups]
        if len(self.names) > 256:
            raise ValueError("Too many scene groups for the picking buffer")

        # Scene, LabWorld.apply and both GPU backends share this instance order.
        self.batches = []
        rows = []
        for (glass, key), batch in self.scene.instances.items():
            start = len(rows)
            rows.extend(batch)
            self.batches.append((glass, key, slice(start, len(rows))))
        rows = np.asarray(rows, dtype="f4")
        self.links = rows[:, 18].astype(int)
        self.local = rows[:, :16].reshape(-1, 4, 4).transpose(0, 2, 1)
        self.material_ids = rows[:, 16].astype("u4")
        self.groups = rows[:, 17].astype("u4")
        self.tray_instances = self.groups == self.scene.tracking_group
        self.palette = np.asarray(self.scene.materials, dtype="f4")
        self.buffer = np.empty((2, H, W), "u4")
        self.garment = self.previous = None
        self.velocity = np.zeros(3)
        self.tilt = np.zeros(3)
        self.lamps = np.ones(4, "f4")

    def transforms(self, poses, dt, measuring):
        # 49 is the room. 50–53 are liquid, instrument overlays and cloth.
        # The remaining slots contain all Wave joints, the pen and the puzzle.
        model = np.tile(np.eye(4, dtype="f4"), (FIRST_HAND + len(poses) - 49, 1, 1))
        for dst, src in ((model[:49], poses[:49]), (model[FIRST_HAND:], poses[49:])):
            dst[:, :3, 3] = src[:, :3]
            dst[:, :3, :3] = src[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
        center = model[44, :3, 3]
        dt = np.clip(dt, 0.008, 0.065)
        if self.previous is not None:
            speed = (center - self.previous[44, :3]) / dt
            acceleration = (speed - self.velocity) / dt
            self.tilt += (np.clip(acceleration * 0.045, -6, 6) - self.tilt) * dt * 11
            self.velocity = speed
        model[50, :3, :3] = axes((self.tilt[0], 0, -self.tilt[1]))
        model[50, :3, 3] = center + model[44, :3, 2] * 0.47
        for index, station, op in [(51, 48, "optical"), (52, 47, "weigh")]:
            model[index] = model[station]
            if measuring != op:
                model[index, 2, 3] = -100
        if self.garment is None:
            model[53, 2, 3] = -250
        if self.garment is not None or (self.visual and self.visual.precision):
            model[43:49, 2, 3] = -250
            model[50:53, 2, 3] = -250
        mats = np.ascontiguousarray((model[self.links] @ self.local)[:, :3, :])
        if self.visual:
            self.visual.apply(mats)
            if self.garment is not None or self.visual.precision:
                mats[self.tray_instances, 2, 3] = -300
            for i in range(4):
                lamp = self.visual.objects[f"ceiling_light_{i + 1}"]
                self.lamps[i] = lamp.power * (1.0 - lamp.damage)
        return mats

    def draw(self, poses, camera, selected=None, dt=1 / 60, measuring=None, garment=None):
        changed = not np.array_equal(self.garment, garment)
        if changed:
            self.garment = None if garment is None else garment.copy()
        vertices = self.scene.garment_vertices(garment) if changed and garment is not None else None
        transforms = self.transforms(poses, dt, measuring)
        moving = changed or not np.array_equal(self.previous, poses)
        self.previous = poses.copy()
        self.render(transforms, camera, vertices, moving)

    def pick(self, x, y):
        return self.names[self.buffer[1, int(y), int(x)] & 255]

    def rgba(self):
        return self.buffer[0].view(np.uint8).reshape(H, W, 4)
