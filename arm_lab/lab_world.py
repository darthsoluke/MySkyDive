"""Scene-level mechanics in table millimetres, independent of camera coordinates."""

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from physical_world import CATALOG, STATION
from scene import axes

OPENING = {"door", "lid", "drawer", "blind", "sash", "slide"}
POWER = {"light", "screen", "switch", "water", "rotor"}
VERBS = {
    "open": "打开",
    "close": "关闭",
    "on": "启动",
    "off": "关停",
    "push": "推动",
    "pull": "拉近",
    "rotate": "旋转",
    "fill": "注入",
    "empty": "倒空",
    "break": "破坏",
    "repair": "修复",
    "restore": "复位",
    "detach": "拆卸",
    "lift": "升起",
    "lower": "放低",
    "turn": "转动",
    "toggle": "切换",
}
ORIGIN = np.array([36.5, 19.5, 79.0])
BASIS = np.array([[0.0, -1, 0], [-1, 0, 0], [0, 0, 1.0]])


def table(point):
    return BASIS @ (np.asarray(point) - ORIGIN) * 10


def display(point):
    return ORIGIN + BASIS @ point * 0.1


@dataclass
class ObjectState:
    home: np.ndarray
    base: np.ndarray
    height: float
    grasp: float
    width: float
    parent: str | None
    parts: set
    angle: float = 0
    opened: float = 0
    power: float = 0
    liquid: float = 1
    dial: float = 0
    damage: float = 0
    detached: bool = False
    velocity: np.ndarray | None = None
    fragments: dict = field(default_factory=dict)


class SceneLayout:
    def __init__(self, scene):
        self.scene = scene
        self.tokens = defaultdict(set)
        self.members = defaultdict(list)
        self.slots = defaultdict(list)
        self.parts = {}
        for (group, name, delta), slot in scene.parts.items():
            self.tokens[group].add(name)
            self.parts[slot] = (group, name, np.asarray(delta))
        for i, r in enumerate(row for batch in scene.instances.values() for row in batch):
            self.members[r[17]].append(i)
            if r[19]:
                self.slots[r[19]].append(i)
        self.keys = {i: k for k, i in scene.groups.items()}
        self.reset()

    def reset(self):
        self.objects = {}
        self.carried = None
        self.pushed = {}
        self.push_targets = []
        self.moving = set()
        self.changed = set()
        self._static_catalog = {}
        self.bind_delta = np.zeros(3)
        self.attached = set()
        for key, g in self.scene.groups.items():
            if key in self.scene.props:
                data = self.scene.props[key]
                home = table(data["base"])
                height = data["height"] * 10
                width = data["diameter"] * 10
                grasp = data["grasp"] * 10
                parent = data["parent"]
            elif g in self.scene.bounds:
                lo, hi = self.scene.bounds[g]
                home = table(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]))
                height = (hi[2] - lo[2]) * 10
                width = min(hi[0] - lo[0], hi[1] - lo[1]) * 10
                grasp = min(950, max(25, height * 0.62))
                parent = None
            else:
                home = np.zeros(3)
                height = width = grasp = 0.0
                parent = None
            parts = self.tokens[g]
            on = bool(parts & {"screen", "light"} and "water" not in parts)
            self.objects[key] = ObjectState(
                home, home.copy(), height, grasp, width, parent, parts, power=float(on)
            )
            if parent:
                self.attached.add(key)

    def position(self, key):
        obj = self.objects[key]
        p = obj.base.copy()
        if obj.parent in self.objects and not obj.detached:
            parent = self.objects[obj.parent]
            p = parent.base + axes((0, parent.angle, 0)) @ (p - parent.home)
        return p


class LabWorld(SceneLayout):
    physical = None

    @staticmethod
    def require_virtual(key):
        if key in CATALOG:
            raise ValueError(f"{key} 由 MuJoCo 驱动，不能使用虚拟道具操作")

    def position(self, key):
        if self.physical and key in CATALOG:
            return self.physical.position(key)
        return super().position(key)

    def visual(self):
        return {
            k: (o.base.copy(), o.angle, o.opened, o.power, o.liquid, o.dial, o.damage, o.detached)
            for k in self.changed
            for o in (self.objects[k],)
        }

    def actions(self, key):
        if key in STATION:
            return ["navigate"]
        if key == "tracking_tray":
            return ["navigate", "external_target"]
        o = self.objects[key]
        if o.damage > 0:
            return ["repair", "restore"]
        ops = []
        if o.parts & OPENING:
            ops += ["close" if o.opened else "open"]
        if o.parts & POWER:
            ops += ["off" if o.power else "on"]
        if "liquid" in o.parts:
            ops += ["empty" if o.liquid else "fill"]
        if "lift" in o.parts:
            ops += ["lower" if o.opened else "lift"]
        if "dial" in o.parts:
            ops += ["turn"]
        if key in ("jar", "cube", "bottle"):
            ops += ["weigh", "optical"]
        if key.startswith("g1"):
            ops += ["drive", "joints", "grip", "body"]
        elif key == "shirt":
            ops += ["fold", "unfold", "pick"]
        elif key.startswith("station_"):
            ops += ["navigate", "lift", "lower"]
        else:
            ops += ["navigate", "pick", "push", "pull", "rotate", "detach"]
            if self.scene.objects[key]["role"] == "movable" or key in ("cube", "jar", "bottle"):
                ops += ["place", "drop", "throw", "return"]
        return ops + ["break", "restore"]

    def target(self, key):
        o = self.objects[key]
        return self.position(key) + [0, 0, max(22.0, o.grasp)]

    def catalog(self, only=None):
        records = []
        keys = (only,) if only else self.scene.objects
        for key in keys:
            if (
                key in self._static_catalog
                and key not in self.changed
                and self.objects[key].parent not in self.changed
            ):
                records.append(self._static_catalog[key].copy())
                continue
            meta = self.scene.objects[key]
            obj = self.objects[key]
            flags = []
            if obj.damage:
                flags.append("已破坏")
            elif obj.detached:
                flags.append("已拆离")
            if "lift" in obj.parts:
                flags.append("升起" if obj.opened else "落下")
            if obj.parts & OPENING:
                flags.append("已开启" if obj.opened else "已合上")
            if obj.parts & POWER:
                flags.append("运行" if obj.power else "关停")
            if "liquid" in obj.parts:
                flags.append("有液体" if obj.liquid else "已空")
            if obj.dial:
                flags.append(f"旋钮 {obj.dial:.0f}°")
            if obj.angle:
                flags.append(f"{obj.angle:.0f}°")
            if obj.damage:
                flags = ["已破坏"]
            row = dict(
                meta,
                actions=self.actions(key),
                state=" · ".join(flags) or "就绪",
                held=key == self.carried,
            )
            if self.physical and key in CATALOG:
                row["position_mm"] = self.position(key).round(2).tolist()
                records.append(row)
                continue
            if self.scene.groups[key] in self.scene.bounds:
                row["position_mm"] = (
                    (self.position(key) + [0, 0, obj.height * 0.5]).round(1).tolist()
                )
            if key not in self.changed and obj.parent not in self.changed:
                self._static_catalog[key] = row.copy()
            records.append(row)
        return records

    def detach(self, key):
        self.require_virtual(key)
        o = self.objects[key]
        o.base = self.position(key)
        o.detached = True
        self.changed.add(key)

    def bind(self, key, tcp):
        self.require_virtual(key)
        self.detach(key)
        self.carried = key
        self.bind_delta = self.objects[key].base - tcp

    def release(self, velocity):
        self.require_virtual(self.carried)
        key = self.carried
        self.objects[key].velocity = np.asarray(velocity, float)
        self.moving.add(key)
        self.carried = None

    def floor(self, key):
        o = self.objects[key]
        x, y, _z = o.base
        if abs(x) < 210 and -765 < y < -455:
            return -740.0
        if np.linalg.norm(o.base[:2] - o.home[:2]) < 35:
            return o.home[2]
        if -485 < x < 595 and -400 < y < 90:
            return 0.0
        for parent in ("casework", "aux_bench", "aux_left", "aux_right", "cart", "reagent_rack"):
            if parent not in self.objects:
                continue
            lo, hi = self.scene.bounds[self.scene.groups[parent]]
            p = display(o.base)
            if np.all((lo[:2] <= p[:2]) & (hi[:2] >= p[:2])):
                return 130.0
        return -790.0

    def begin_sweep(self, cell, side):
        # The extra props use finite cylindrical contact envelopes. Compute
        # current support-relative positions at the start of each manual sweep.
        self.push_targets = [
            k
            for k in self.scene.props
            if k not in CATALOG and not self.objects[k].damage and k != self.carried
        ]
        self.push_centers = np.array([self.position(k) for k in self.push_targets])
        self.push_radius = np.array([self.objects[k].width * 0.5 + 7.5 for k in self.push_targets])
        self.push_height = np.array([self.objects[k].height for k in self.push_targets])
        self.tip_ids = cell.hands[side].sensors
        self.previous_tips = cell.d.geom_xpos[self.tip_ids] * 1000

    def sweep(self, cell):
        if not CATALOG.keys().isdisjoint(self.push_targets):
            raise ValueError("真实物体不能使用虚拟扫掠")
        tips = cell.d.geom_xpos[self.tip_ids] * 1000
        delta = tips - self.previous_tips
        self.previous_tips = tips
        if np.max(abs(delta[:, :2])) < 0.002:
            return
        center = self.push_centers
        low = tips.min(0)
        high = tips.max(0)
        nearby = (
            np.all(
                (center[:, :2] + self.push_radius[:, None] >= low[:2])
                & (center[:, :2] - self.push_radius[:, None] <= high[:2]),
                axis=1,
            )
            & (center[:, 2] <= high[2] + 7)
            & (center[:, 2] + self.push_height >= low[2] - 7)
        )
        for i in np.flatnonzero(nearby):
            key = self.push_targets[i]
            if key in self.moving:
                continue
            displacement = center[i] - tips
            vertical = displacement[:, 2]
            span = (vertical <= 7) & (vertical >= -self.push_height[i] - 7)
            dif = displacement[:, :2]
            dist = np.linalg.norm(dif, axis=1)
            normal = dif / np.maximum(dist[:, None], 0.001)
            stroke = np.minimum(self.push_radius[i] - dist, (normal * delta[:, :2]).sum(1))
            stroke[~span] = 0.0
            j = stroke.argmax()
            if stroke[j] <= 0:
                continue
            if not self.objects[key].detached:
                self.detach(key)
            center[i, :2] += normal[j] * stroke[j]
            self.objects[key].base = center[i].copy()
            self.pushed[key] = center[i].round(1).tolist()
            if center[i, 2] > self.floor(key) + 25:
                self.objects[key].velocity = delta[j] / cell.m.opt.timestep
                self.moving.add(key)

    def advance(self, cell):
        if self.push_targets and not self.carried and not cell.held and not cell.fabric:
            self.sweep(cell)

        if self.carried:
            self.require_virtual(self.carried)
            obj = self.objects[self.carried]
            obj.base = cell.tcp + self.bind_delta
            if cell.releasing and cell.gap > min(76.0, obj.width * 0.68) + 2:
                self.release(cell.motion_state()["tcp_velocity_mm_s"])
        dt = cell.m.opt.timestep
        for key in tuple(self.moving):
            self.require_virtual(key)
            o = self.objects[key]
            o.velocity[2] -= 9810 * dt
            o.base += o.velocity * dt
            ground = self.floor(key)
            if o.base[2] <= ground:
                o.base[2] = ground
                o.velocity[2] *= -0.16
                o.velocity[:2] *= 0.6
                if np.linalg.norm(o.velocity) < 18:
                    self.moving.remove(key)
                    o.velocity = None

    def animate(self, cell, key, action):
        self.require_virtual(key)
        return self._animate(cell, key, action)

    def _animate(self, cell, key, action):
        o = self.objects[key]
        if action == "toggle" and "lift" in o.parts:
            action = "lower" if o.opened else "lift"
        if action == "toggle":
            action = (
                ("off" if o.power else "on")
                if o.parts & POWER
                else ("close" if o.opened else "open")
            )
        if action in ("on", "off") and not o.parts & POWER and o.parts & OPENING:
            action = "open" if action == "on" else "close"
        if action in ("open", "close") and not o.parts & OPENING and o.parts & POWER:
            action = "on" if action == "open" else "off"
        if o.damage and action not in ("repair", "restore"):
            raise ValueError("物体已损坏，可以修复或重置")
        if key == self.carried and action in ("break", "restore", "repair"):
            self.carried = None
        if action in ("fill", "empty") and "liquid" not in o.parts:
            raise ValueError("所选物体没有可调液面")
        if action in ("on", "off") and not o.parts & POWER:
            raise ValueError("所选物体没有开关")
        self.changed.add(key)
        cell.status = VERBS[action] + self.scene.objects[key]["name"]
        if (
            action in ("push", "pull", "lift", "lower", "detach", "rotate")
            and "lift" not in o.parts
        ):
            self.detach(key)
        base = o.base.copy()
        initial = o.angle, o.opened, o.power, o.liquid, o.dial
        if action in ("repair", "restore"):
            self.moving.discard(key)
            o.velocity = None
        for u in cell._phases(0.72 if action == "break" else 0.46):
            f = u * u * (3 - 2 * u)
            if action == "break":
                o.damage = u
            elif action in ("restore", "repair"):
                o.damage = 0

                o.base = base + (o.home - base) * f
                o.angle = initial[0] * (1 - f)
                o.opened = initial[1] * (1 - f)
                o.dial = initial[4] * (1 - f)
                o.power = float(bool(o.parts & {"light", "screen"} and "water" not in o.parts))
                o.liquid = 1
                o.detached = False
            elif action in ("lift", "lower") and "lift" in o.parts:
                o.opened = initial[1] + (float(action == "lift") - initial[1]) * f
            elif action in ("lift", "lower", "detach"):
                o.base = base + [0, 0, (85 if action != "lower" else -85) * f]
            elif action in ("push", "pull"):
                forward = cell.chassis @ np.array([0.0, -1.0, 0.0])
                o.base = base + forward * (165 if action == "push" else -165) * f
            elif action in ("turn", "rotate"):
                if "dial" in o.parts and action == "turn":
                    o.dial = initial[4] + 90 * f
                else:
                    o.angle = initial[0] + 45 * f
            elif action in ("open", "close"):
                o.opened = initial[1] + (float(action == "open") - initial[1]) * f
                if not o.parts & OPENING:
                    o.base = base + [0, 0, (60 if action == "open" else -60) * f]
            elif action in ("on", "off"):
                o.power = initial[2] + (float(action == "on") - initial[2]) * f
            elif action in ("empty", "fill"):
                o.liquid = initial[3] + (float(action == "fill") - initial[3]) * f
            yield None


class VisualScene(SceneLayout):
    """Renderer-local layout and debris cache, with no physics references."""

    def sync(self, visual, mode):
        if self.changed.difference(visual):
            self.reset()
        self.precision = mode
        self.changed = set(visual)
        for key, values in visual.items():
            o = self.objects[key]
            if values[6] < o.damage or not values[6]:
                o.fragments.clear()
            o.base, o.angle, o.opened, o.power, o.liquid, o.dial, o.damage, o.detached = values

    def apply(self, mats):
        for slot, (g, kind, delta) in self.parts.items():
            key = self.keys[g]
            o = self.objects[key]
            if key not in self.changed and kind not in (
                "water",
                "screen",
                "light",
                "switch",
                "rotor",
                "lever",
            ):
                continue
            ix = self.slots[slot]
            if kind in OPENING or kind == "lift":
                mats[ix, :, 3] += delta * o.opened
            if kind in ("water", "light", "screen") and o.power < 0.5:
                mats[ix, 2, 3] = -300
            if kind in ("switch", "lever"):
                mats[ix, :, 3] += delta * o.power
            if kind == "dial":
                mats[ix, :, 3] += delta * math.sin(math.radians(o.dial))
            if kind == "rotor" and o.power:
                mats[ix, 2, 3] += 1.6 * o.power
            if kind == "liquid":
                bottom = display(o.home)[2]
                mats[ix, 2, 3] = bottom + (mats[ix, 2, 3] - bottom) * o.liquid
                mats[ix, 2, :3] *= max(0.001, o.liquid)
                if o.liquid < 0.001:
                    mats[ix, 2, 3] = -300
        changed = self.changed.copy()
        for k in self.attached:
            o = self.objects[k]
            if o.parent in self.changed and not o.detached:
                changed.add(k)
        for key in changed:
            o = self.objects[key]
            ix = self.members[self.scene.groups[key]]
            if not ix:
                continue
            if o.damage and not o.detached and o.parent not in changed:
                self.fracture(mats, ix, o)
                continue
            if (
                not o.detached
                and o.parent not in changed
                and not o.angle
                and np.array_equal(o.base, o.home)
            ):
                continue
            pivot = display(o.home)
            rotation = axes((0, -o.angle, 0))
            shift = display(self.position(key))
            if o.parent in changed and not o.detached:
                rotation = axes((0, -self.objects[o.parent].angle, 0))
            mats[ix, :, 3] = (mats[ix, :, 3] - pivot) @ rotation.T + shift
            mats[ix, :, :3] = rotation @ mats[ix, :, :3]
            if o.damage:
                self.fracture(mats, ix, o)

    def fracture(self, mats, ix, o):
        # Keep the pieces pickable under the original ID for repair.
        if not o.fragments:
            block = mats[ix].copy()
            sizes = np.linalg.norm(block[:, :, :3], axis=1).max(axis=1)
            seed = np.random.default_rng(ix[0] + 51)
            kick = seed.uniform(-1, 1, (len(ix), 3)) * np.clip(sizes[:, None], 7, 35)
            kick[:, 2] = abs(kick[:, 2]) + 4
            floor = np.where(
                (block[:, 0, 3] >= 28)
                & (block[:, 0, 3] <= 76)
                & (abs(block[:, 1, 3] - 14) <= 54)
                & (block[:, 2, 3] >= 78),
                79.0,
                0.0,
            )
            if o.height > 0 and o.height < 420 and o.base[2] > 0:
                floor[:] = max(0, display(o.home)[2])
            o.fragments.update(
                block=block, kick=kick, floor=floor, turns=seed.uniform(-178, 178, (len(ix), 3))
            )
        f = o.fragments
        if "settled" in f:
            mats[ix] = f["settled"]
            return
        u = o.damage
        m = f["block"].copy()
        m[:, :, 3] += u * f["kick"]
        m[:, 2, 3] = np.maximum(f["floor"] + 0.25, m[:, 2, 3] - 260 * u * u)
        m[:, :, :3] = np.array([axes(a * u) for a in f["turns"]]) @ m[:, :, :3] * [0.63, 0.38, 0.32]
        if u >= 1:
            f["settled"] = m
        mats[ix] = m
