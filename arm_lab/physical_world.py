"""Semantic identities resolved against one compiled WetLab model."""

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

CATALOG = json.loads(Path(__file__).with_name("physical_catalog.json").read_text(encoding="utf8"))
LEGACY = frozenset(("cube", "jar", "bottle", "tracking_tray"))
STATION = tuple(k for k in CATALOG if k not in LEGACY)
RENDER_BODIES = tuple(name for k in STATION for name in CATALOG[k]["bodies"])


@dataclass(frozen=True, slots=True)
class PhysicalEntity:
    key: str
    kind: str
    name: str
    body_ids: tuple[int, ...]
    geom_ids: tuple[int, ...]
    joint_ids: tuple[int, ...]


class PhysicalWorld:
    def __init__(self, m, d):
        self.d = d
        entities = {}
        self.geom_keys = {}
        for key, spec in CATALOG.items():
            bodies = tuple(m.body(name).id for name in spec["bodies"])
            geoms = tuple(map(int, np.flatnonzero(np.isin(m.geom_bodyid, bodies))))
            joints = tuple(m.joint(name).id for name in spec["joints"])
            if spec["kind"] == "free":
                joints = (int(m.body_jntadr[bodies[0]]),)
            if not geoms or any(m.jnt_bodyid[j] not in bodies for j in joints):
                raise ValueError(f"Invalid physics catalog entry: {key}")
            entities[key] = PhysicalEntity(key, spec["kind"], spec["name"], bodies, geoms, joints)
            self.geom_keys.update(dict.fromkeys(geoms, key))
        self.entities = MappingProxyType(entities)
        self.body_ids = np.array([m.body(name).id for name in RENDER_BODIES], dtype=np.intp)
        self.body_ids.flags.writeable = False
        self.primary = np.array([entities[key].body_ids[0] for key in STATION])
        self.rows = {}
        self.static = {
            k: {
                "id": k,
                "name": entities[k].name,
                "role": "movable" if entities[k].kind == "free" else "fixture",
                "physical": True,
                "kind": entities[k].kind,
                "actions": ["navigate", "pick", "place", "insert"]
                if entities[k].kind == "free"
                else [
                    "navigate",
                    "slide"
                    if k in ("dry_bench_4_top", "trolley")
                    else "apply_wrench"
                    if k == "button"
                    else "rotate",
                ],
                "held": False,
                "state": "就绪",
                "description": entities[k].name,
            }
            for k in STATION
        }

    def position(self, key):
        return self.d.xpos[self.entities[key].body_ids[0]] * 1000

    def catalog(self, mechanisms, held=None):
        xyz = (self.d.xpos[self.primary] * 1000).round(2)
        for key, point in zip(STATION, xyz.tolist()):
            previous = self.rows.get(key)
            state = mechanisms.get(key)
            if (
                previous
                and previous["held"] == (key == held)
                and point == previous["position_mm"]
                and previous.get("mechanism") == state
            ):
                continue
            row = self.rows[key] = dict(self.static[key], position_mm=point, held=key == held)
            if state is None:
                continue
            row["mechanism"] = state
            if "position_mm" not in state and "angle_deg" not in state:
                row["state"] = "、".join(state["contents"]) or "空"
            elif "angle_deg" in state:
                row["state"] = f"{state['angle_deg']:.1f}°"
            elif "power" in state:
                row["state"] = "开启" if state["power"] else "关闭"
            else:
                row["state"] = f"{state['position_mm']:.1f} mm"
        return self.rows
