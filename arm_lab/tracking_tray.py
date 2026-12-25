"""Passive XY guide with a force-limited drag handle. Table coordinates in mm."""

import mujoco as mj
import numpy as np

TRAY = "tracking_tray"
HOME = (85.0, -205.0)
TOP = 6.0
HALF = (47.0, 39.0)
MARKERS = ((-35, -27), (35, -27), (35, 27), (-35, 27))


def build_tray(scene):
    import cv2
    from lab_world import display

    scene.tag(TRAY, "跟踪空托盘", "Alt + 左键拖动。四角标记 0–3，实际承托面高 6 mm。")
    white = scene.finish(0xFFFFFF, 0.8)
    black = scene.finish(0x050505, 0.9)
    scene.box(display((*HOME, TOP / 2)), (7.8, 9.4, 0.6), scene.finish(0x168F95, 0.46))
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for i, (x, y) in enumerate(MARKERS):
        xy = np.array(HOME) + [x, y]
        scene.box(display((*xy, 6.05)), (2.2, 2.2, 0.01), white)
        bits = cv2.aruco.generateImageMarker(dictionary, i, 6)
        for row, col in np.argwhere(bits == 0):
            scene.box(
                display((*(xy + [(col - 2.5) * 2.75, (2.5 - row) * 2.75]), 6.15)),
                (0.276, 0.276, 0.01),
                black,
            )


class TrackingTray:
    def __init__(self, c):
        self.body = c.d.body(TRAY)
        self.geom = c.m.geom("tray_support").id
        self.force = self.body.xfrc_applied
        self.target = None
        self.revision = 0
        self.last = np.array(HOME)
        self.obj = c.world.objects[TRAY]
        c.world.changed.add(TRAY)
        self.obj.base[:2] = HOME

    @property
    def xy(self):
        return self.body.xpos[:2] * 1000

    @property
    def velocity(self):
        return self.body.cvel[3:5] * 1000

    def drag(self, c, point):
        self.target = np.array(point[:2], float)
        self.revision += 1
        c.scene_revision += 1
        c.discard_candidate("托盘移动")

    def step(self):
        if self.target is None:
            return
        delta = self.target - self.xy
        vel = self.velocity
        f = delta * 0.065 - vel * 0.003
        self.force[:2] = f / max(1, np.linalg.norm(f) / 1.5)
        if np.linalg.norm(delta) < 0.65 and np.linalg.norm(vel) < 1:
            self.stop()

    def stop(self):
        self.target = None
        self.force[:] = 0

    def update(self, c):
        xy = self.xy
        self.obj.base[:2] = xy
        if abs(xy[0] - self.last[0]) > 0.25 or abs(xy[1] - self.last[1]) > 0.25:
            self.last = xy
            c.scene_revision += 1
            c.discard_candidate("承托面位置变化")

    def supports(self, c):
        supported = set()
        for i, contact in enumerate(c.d.contact):
            a, b = contact.geom
            if self.geom not in (a, b):
                continue
            other = b if self.geom == a else a
            key = c._geom_item.get(other)
            if key:
                wrench = np.empty(6)
                mj.mj_contactForce(c.m, c.d, i, wrench)
                if wrench[0] > 0.001 and abs(contact.frame[2]) > 0.8:
                    supported.add(key)
        return supported
