"""Fast 500 Hz real-contact physics layer for all non-CATALOG lab scene objects.

Every non-CATALOG interactive object in LabWorld (drawers, doors, sashes,
blinds, lids, lifts, dials, switches, and loose movable props) responds ONLY
to physical contact with G1's fingertips, palms, or held MuJoCo tools — with
Newton's 3rd-law reaction wrenches applied back onto the contacting hand/tool
bodies and zero telekinetic motion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from joint_map import FINGERS
from lab_world import BASIS, POWER, table
from physical_world import CATALOG

SKIP_KEYS = frozenset(CATALOG) | frozenset(("room", "shirt", "pen", "puzzle"))
CULL_MARGIN_MM = 120.0
HANDLE_ZONE_MM = 28.0
HANDLE_ZONE_SQ = HANDLE_ZONE_MM * HANDLE_ZONE_MM
MAX_FORCE_PER_GEOM_N = 12.0
MAX_FORCE_PER_ARM_N = 28.0
SWITCH_FORCE_ON_N = 1.5
SWITCH_FORCE_OFF_N = 0.5
SWITCH_HOLD_TICKS = 5
GRASP_OPPOSE_FORCE_N = 0.8
GRAVITY_M_S2 = 9.81
MAX_FD_STEP_MM = 60.0

_MECHANISM_KINDS = {
    "drawer": "drawer",
    "door": "door",
    "slide": "door",
    "sash": "sash",
    "blind": "sash",
    "lift": "sash",
    "lid": "lid",
}


@dataclass(frozen=True, slots=True)
class SceneContact:
    arm: str
    finger: str
    object_id: str
    point_mm: tuple[float, float, float]
    force_n: tuple[float, float, float]
    normal_n: float
    state_value: float


@dataclass
class SceneEntity:
    key: str
    name: str
    kind: str
    home_min_mm: np.ndarray
    home_max_mm: np.ndarray
    delta_mm: np.ndarray
    travel_mm: float
    axis: np.ndarray
    handle_home_mm: np.ndarray
    pos_mm: float = 0.0
    vel_mm_s: float = 0.0
    angle_deg: float = 0.0
    vel_deg_s: float = 0.0
    lin_vel_mm_s: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    grasp_arm: str | None = None
    grasp_offset_mm: np.ndarray | None = None
    grasp_gap_mm: float = 0.0
    grasp_cmd_gap_mm: float = 0.0
    latched: bool = False
    press_ticks: int = 0
    mass_kg: float = 1.2
    damping: float = 14.0
    friction_n: float = 1.2
    home_base_mm: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    dial_axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=float))
    width_mm: float = 60.0
    sub_boxes: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None
    has_liquid: bool = False
    carrier_key: str | None = None
    support_z_mm: float = 0.0
    grasp_up_local: np.ndarray | None = None


def _bounds_to_table_mm(lo_cm, hi_cm) -> tuple[np.ndarray, np.ndarray]:
    p0 = table(lo_cm)
    p1 = table(hi_cm)
    return np.minimum(p0, p1).astype(np.float64), np.maximum(p0, p1).astype(np.float64)


def _leading_handle_point(
    home_min_mm: np.ndarray, home_max_mm: np.ndarray, axis: np.ndarray
) -> np.ndarray:
    center = 0.5 * (home_min_mm + home_max_mm)
    half = 0.5 * (home_max_mm - home_min_mm)
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-6:
        return center
    t_vals = [float(half[i] / abs(axis[i])) for i in range(3) if abs(axis[i]) > 1e-6]
    t_face = min(t_vals) if t_vals else 0.0
    return center + axis * t_face


def _compute_slot_bounds(
    scene, sub_groups: set[int] | None = None
) -> tuple[
    dict[int, tuple[np.ndarray, np.ndarray]],
    dict[int, tuple[tuple[np.ndarray, np.ndarray], ...]],
]:
    """Precompute table-frame 3D AABBs for part slots and optional hollow container groups."""
    lo_map: dict[int, np.ndarray] = {}
    hi_map: dict[int, np.ndarray] = {}
    group_boxes: dict[int, list[tuple[np.ndarray, np.ndarray]]] = (
        {g: [] for g in sub_groups} if sub_groups else {}
    )
    mesh_bounds = scene._mesh_bounds
    for (_, mesh_key), batch in scene.instances.items():
        if mesh_key not in mesh_bounds:
            continue
        low, high = mesh_bounds[mesh_key]
        mid0 = 0.5 * (low + high)
        half0 = 0.5 * (high - low)
        for row in batch:
            slot = int(row[19])
            grp = int(row[17])
            need_slot = slot > 0
            need_grp = grp in group_boxes
            if not need_slot and not need_grp:
                continue
            mat = np.asarray(row[:16], dtype=np.float64).reshape(4, 4).T
            rot_scale = mat[:3, :3]
            mid = rot_scale @ mid0 + mat[:3, 3]
            half = np.abs(rot_scale) @ half0
            bmin = mid - half
            bmax = mid + half
            if need_slot:
                if slot in lo_map:
                    np.minimum(lo_map[slot], bmin, out=lo_map[slot])
                    np.maximum(hi_map[slot], bmax, out=hi_map[slot])
                else:
                    lo_map[slot] = bmin.copy()
                    hi_map[slot] = bmax.copy()
            if need_grp:
                group_boxes[grp].append(_bounds_to_table_mm(bmin, bmax))
    slots_mm = {slot: _bounds_to_table_mm(lo_map[slot], hi_map[slot]) for slot in lo_map}
    groups_mm = {g: tuple(b) for g, b in group_boxes.items() if b}
    return slots_mm, groups_mm


def _aabb_contact(
    p_mm: np.ndarray,
    r_mm: float,
    bmin: np.ndarray,
    bmax: np.ndarray,
    *,
    is_obb: bool = False,
    rot: np.ndarray | None = None,
    aabb_half_mm: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (penetration_mm, normal_into_obj, contact_point_mm)."""
    q = np.clip(p_mm, bmin, bmax)
    diff = p_mm - q
    dist = float(np.linalg.norm(diff))
    if dist > 1e-6:
        n_out = diff / dist
        r_eff = (
            float(np.abs(rot.T @ n_out) @ aabb_half_mm)
            if is_obb and rot is not None and aabb_half_mm is not None
            else r_mm
        )
        return r_eff - dist, -n_out, q

    # Center lies inside the AABB: exit along the shallowest face normal.
    d_lo = p_mm - bmin
    d_hi = bmax - p_mm
    best_k = 0
    best_d = float(d_lo[0])
    best_sign = -1.0
    for k in range(3):
        if float(d_lo[k]) < best_d:
            best_d = float(d_lo[k])
            best_k = k
            best_sign = -1.0
        if float(d_hi[k]) < best_d:
            best_d = float(d_hi[k])
            best_k = k
            best_sign = 1.0
    n_out = np.zeros(3, dtype=np.float64)
    n_out[best_k] = best_sign
    r_eff = (
        float(np.abs(rot.T @ n_out) @ aabb_half_mm)
        if is_obb and rot is not None and aabb_half_mm is not None
        else r_mm
    )
    contact_pt = p_mm.copy()
    contact_pt[best_k] = bmin[best_k] if best_sign < 0.0 else bmax[best_k]
    return r_eff + best_d, -n_out, contact_pt


class ScenePhysicsPool:
    """500 Hz passive contact physics for every non-CATALOG interactive lab entity."""

    def __init__(self, cell) -> None:
        self._cell = cell
        scene = cell.scene
        world = cell.world
        m = cell.m

        parent_keys = {o.parent for o in world.objects.values() if o.parent}
        hollow_groups = {
            scene.groups[k]
            for k in parent_keys
            if k in scene.groups and scene.objects.get(k, {}).get("role") == "movable"
        }
        slot_bounds, group_sub_boxes = _compute_slot_bounds(scene, hollow_groups)
        parts_by_group: dict[int, list[tuple[str, tuple[float, float, float], int]]] = {}
        for (grp, pname, delta_cm), slot in scene.parts.items():
            parts_by_group.setdefault(grp, []).append((pname, delta_cm, slot))

        self.entities: dict[str, SceneEntity] = {}
        self._entity_list: list[SceneEntity] = []
        self._key_to_idx: dict[str, int] = {}

        for key, meta in scene.objects.items():
            if key in SKIP_KEYS or key.startswith(("g1", "station_")):
                continue
            group = scene.groups.get(key)
            if group is None or group not in scene.bounds:
                continue
            obj = world.objects[key]
            group_parts = parts_by_group.get(group, [])
            part_names = {p[0] for p in group_parts}
            role = meta.get("role", "fixture")

            entity = self._build_entity(
                key,
                meta["name"],
                role,
                group,
                obj,
                group_parts,
                part_names,
                scene,
                slot_bounds,
                group_sub_boxes.get(group),
            )
            if entity is None:
                continue
            idx = len(self._entity_list)
            self._entity_list.append(entity)
            self.entities[key] = entity
            self._key_to_idx[key] = idx

        n = len(self._entity_list)
        self._home_min = np.empty((n, 3), dtype=np.float64)
        self._home_max = np.empty((n, 3), dtype=np.float64)
        self._home_handle = np.empty((n, 3), dtype=np.float64)
        for i, ent in enumerate(self._entity_list):
            self._home_min[i] = ent.home_min_mm
            self._home_max[i] = ent.home_max_mm
            self._home_handle[i] = ent.handle_home_mm
        self._live_min = self._home_min.copy()
        self._live_max = self._home_max.copy()
        self._live_handle = self._home_handle.copy()
        self._movable_indices = np.array(
            [i for i, e in enumerate(self._entity_list) if e.kind == "movable"], dtype=np.intp
        )
        self._drawer_indices = np.array(
            [i for i, e in enumerate(self._entity_list) if e.kind == "drawer"], dtype=np.intp
        )
        self._tray_indices = np.array(
            [
                i
                for i, e in enumerate(self._entity_list)
                if e.kind == "movable" and e.sub_boxes is not None
            ],
            dtype=np.intp,
        )
        self._liquid_indices = np.array(
            [i for i, e in enumerate(self._entity_list) if e.has_liquid], dtype=np.intp
        )

        # Collect robot distal contact geoms dynamically via cell.jmap (never hardcoded).
        hand_gids: list[int] = []
        hand_bodies: list[int] = []
        hand_roots: list[int] = []
        hand_arms: list[str] = []
        hand_fingers: list[str] = []
        hand_radii: list[float] = []
        hand_filter_r: list[float] = []
        hand_is_palm: list[bool] = []
        hand_aabb_c: list[np.ndarray] = []
        hand_aabb_h: list[np.ndarray] = []

        self._side_slices: dict[str, slice] = {}
        self._side_tip_indices: dict[str, np.ndarray] = {}
        self._tcp_sites: dict[str, int] = {}
        self._palm_bodies: dict[str, int] = {}

        for side in ("left", "right"):
            am = cell.jmap.side(side)
            self._tcp_sites[side] = int(am.tcp_site)
            self._palm_bodies[side] = int(am.palm_body)
            start = len(hand_gids)
            tip_indices = []
            for finger_name, gid in zip(FINGERS, am.tips):
                g = int(gid)
                b = int(m.geom_bodyid[g])
                r_mm = float(m.geom_rbound[g]) * 1000.0
                tip_indices.append(len(hand_gids))
                hand_gids.append(g)
                hand_bodies.append(b)
                hand_roots.append(int(m.body_rootid[b]))
                hand_arms.append(side)
                hand_fingers.append(finger_name)
                hand_radii.append(r_mm)
                hand_filter_r.append(r_mm)
                hand_is_palm.append(False)
                hand_aabb_c.append(m.geom_aabb[g, :3].copy() * 1000.0)
                hand_aabb_h.append(m.geom_aabb[g, 3:].copy() * 1000.0)
            for gid in np.flatnonzero(m.geom_bodyid == am.palm_body):
                g = int(gid)
                b = int(am.palm_body)
                r_mm = float(m.geom_rbound[g]) * 1000.0
                aabb_c = m.geom_aabb[g, :3].copy() * 1000.0
                aabb_h = m.geom_aabb[g, 3:].copy() * 1000.0
                hand_gids.append(g)
                hand_bodies.append(b)
                hand_roots.append(int(m.body_rootid[b]))
                hand_arms.append(side)
                hand_fingers.append("palm")
                hand_radii.append(r_mm)
                hand_filter_r.append(r_mm + float(np.linalg.norm(aabb_c)))
                hand_is_palm.append(True)
                hand_aabb_c.append(aabb_c)
                hand_aabb_h.append(aabb_h)
            self._side_slices[side] = slice(start, len(hand_gids))
            self._side_tip_indices[side] = np.array(tip_indices, dtype=np.intp)

        self._hand_gids = np.array(hand_gids, dtype=np.intp)
        self._hand_bodies = np.array(hand_bodies, dtype=np.intp)
        self._hand_roots = np.array(hand_roots, dtype=np.intp)
        self._hand_arms = tuple(hand_arms)
        self._hand_fingers = tuple(hand_fingers)
        self._hand_radii = np.array(hand_radii, dtype=np.float64)
        self._hand_filter_r_sq = np.square(np.array(hand_filter_r, dtype=np.float64))
        self._hand_is_palm = np.array(hand_is_palm, dtype=bool)
        self._hand_aabb_c = np.array(hand_aabb_c, dtype=np.float64)
        self._hand_aabb_h = np.array(hand_aabb_h, dtype=np.float64)

        self._prev_hand_pos = np.zeros((len(hand_gids), 3), dtype=np.float64)
        self._prev_tool_pos: dict[int, np.ndarray] = {}
        self._prev_valid = False
        self._last_time = -1.0

        self._applied_bodies: set[int] = set()
        self._applied_forces: dict[int, np.ndarray] = {}
        self._pending_wrenches: dict[int, np.ndarray] = {}
        self._active_dynamic: set[int] = set()
        self._any_moved = False

        self.active_contacts: list[SceneContact] = []
        self.last_pour: dict | None = None
        self.force_by_arm: dict[str, np.ndarray] = {
            "left": np.zeros(3, dtype=np.float64),
            "right": np.zeros(3, dtype=np.float64),
        }

        self.reset()

    @staticmethod
    def _build_entity(
        key: str,
        name: str,
        role: str,
        group: int,
        obj,
        group_parts: list[tuple[str, tuple[float, float, float], int]],
        part_names: set[str],
        scene,
        slot_bounds: dict[int, tuple[np.ndarray, np.ndarray]],
        sub_boxes: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None,
    ) -> SceneEntity | None:
        gmin, gmax = _bounds_to_table_mm(*scene.bounds[group])
        home_base = obj.home.astype(np.float64).copy()

        # 1. Loose movable props (beakers, flasks, bottles, vials, tubes, racks, tools...)
        if role == "movable":
            extent = gmax - gmin
            vol_l = max(1e-4, float(extent[0] * extent[1] * extent[2]) * 1e-6)
            mass_kg = float(np.clip(0.15 + 0.25 * vol_l, 0.12, 1.4))
            width_mm = float(obj.width) if obj.width > 1.0 else float(min(extent[0], extent[1]))
            handle_mm = 0.5 * (gmin + gmax)
            return SceneEntity(
                key=key,
                name=name,
                kind="movable",
                home_min_mm=gmin,
                home_max_mm=gmax,
                delta_mm=np.zeros(3, dtype=np.float64),
                travel_mm=0.0,
                axis=np.zeros(3, dtype=np.float64),
                handle_home_mm=handle_mm,
                mass_kg=mass_kg,
                damping=3.0,
                friction_n=0.35 * mass_kg * GRAVITY_M_S2,
                home_base_mm=home_base,
                width_mm=width_mm,
                sub_boxes=sub_boxes,
                has_liquid="liquid" in part_names,
                support_z_mm=float(home_base[2]),
            )

        # 2. Fixture mechanisms: drawers, doors, sashes, blinds, slides, lids, lifts
        mech_parts = [p for p in group_parts if p[0] in _MECHANISM_KINDS]
        if mech_parts:
            # Prefer a part with non-zero displacement.
            chosen = max(mech_parts, key=lambda p: float(np.linalg.norm(p[1])))
            pname, delta_cm, slot = chosen
            kind = _MECHANISM_KINDS[pname]
            bmin, bmax = slot_bounds.get(slot, (gmin, gmax))
            delta_mm = (BASIS @ np.asarray(delta_cm, dtype=np.float64)) * 10.0
            travel_mm = float(np.linalg.norm(delta_mm))
            axis = delta_mm / travel_mm if travel_mm > 1e-6 else np.zeros(3, dtype=np.float64)
            handle_mm = _leading_handle_point(bmin, bmax, axis)
            mass_kg = 0.8 if kind == "lid" else (1.5 if kind in ("door", "sash") else 1.2)
            return SceneEntity(
                key=key,
                name=name,
                kind=kind,
                home_min_mm=bmin,
                home_max_mm=bmax,
                delta_mm=delta_mm,
                travel_mm=travel_mm,
                axis=axis,
                handle_home_mm=handle_mm,
                mass_kg=mass_kg,
                damping=14.0,
                friction_n=1.2,
                home_base_mm=home_base,
            )

        # 3. Fixture dials (stirrer knob, sink faucet handwheels)
        dial_parts = [p for p in group_parts if p[0] == "dial"]
        if dial_parts:
            _, delta_cm, slot = dial_parts[0]
            bmin, bmax = slot_bounds.get(slot, (gmin, gmax))
            delta_mm = (BASIS @ np.asarray(delta_cm, dtype=np.float64)) * 10.0
            norm = float(np.linalg.norm(delta_mm))
            dial_axis = delta_mm / norm if norm > 1e-6 else np.array([0.0, 0.0, 1.0])
            return SceneEntity(
                key=key,
                name=name,
                kind="dial",
                home_min_mm=bmin,
                home_max_mm=bmax,
                delta_mm=delta_mm,
                travel_mm=0.0,
                axis=dial_axis,
                handle_home_mm=0.5 * (bmin + bmax),
                mass_kg=0.2,
                damping=1.0,
                friction_n=0.2,
                home_base_mm=home_base,
                dial_axis=dial_axis,
            )

        # 4. Fixture switches, levers, and power panels (lights, screens, eyewash lever, entry)
        switch_parts = [p for p in group_parts if p[0] in ("switch", "lever")]
        if not switch_parts and (part_names & POWER):
            switch_parts = [p for p in group_parts if p[0] in POWER]
        if switch_parts:
            _, delta_cm, slot = switch_parts[0]
            bmin, bmax = slot_bounds.get(slot, (gmin, gmax))
            delta_mm = (BASIS @ np.asarray(delta_cm, dtype=np.float64)) * 10.0
            norm = float(np.linalg.norm(delta_mm))
            axis = delta_mm / norm if norm > 1e-6 else np.zeros(3, dtype=np.float64)
            return SceneEntity(
                key=key,
                name=name,
                kind="switch",
                home_min_mm=bmin,
                home_max_mm=bmax,
                delta_mm=delta_mm,
                travel_mm=0.0,
                axis=axis,
                handle_home_mm=0.5 * (bmin + bmax),
                mass_kg=0.2,
                damping=1.0,
                friction_n=0.5,
                home_base_mm=home_base,
            )

        return None

    def clear_wrenches(self, d) -> None:
        if not self._applied_bodies:
            return
        xfrc = d.xfrc_applied
        for b, force in self._applied_forces.items():
            # Guard against mj_resetData or halt having already zeroed xfrc_applied externally.
            if xfrc[b, 0] != 0.0 or xfrc[b, 1] != 0.0 or xfrc[b, 2] != 0.0:
                xfrc[b, :3] -= force
        self._applied_bodies.clear()
        self._applied_forces.clear()

    def apply_wrenches(self, d) -> None:
        if not self._pending_wrenches:
            return
        xfrc = d.xfrc_applied
        for b, force in self._pending_wrenches.items():
            xfrc[b, :3] += force
            self._applied_bodies.add(b)
            prev = self._applied_forces.get(b)
            if prev is None:
                self._applied_forces[b] = force.copy()
            else:
                prev += force

    def _clear_applied_wrenches(self, d) -> None:
        self.clear_wrenches(d)

    def _apply_reaction(self, d, body_id: int, arm: str, reaction_n: np.ndarray) -> None:
        prev_pending = self._pending_wrenches.get(body_id)
        if prev_pending is None:
            self._pending_wrenches[body_id] = reaction_n.copy()
        else:
            prev_pending += reaction_n
        if arm in self.force_by_arm:
            self.force_by_arm[arm] += reaction_n

    def _sync_entity_aabb(self, idx: int, ent: SceneEntity, world) -> None:
        if ent.travel_mm > 1.0:
            offset = ent.axis * ent.pos_mm
        elif ent.kind == "movable":
            offset = world.position(ent.key) - ent.home_base_mm
        else:
            return
        self._live_min[idx] = self._home_min[idx] + offset
        self._live_max[idx] = self._home_max[idx] + offset
        self._live_handle[idx] = self._home_handle[idx] + offset

    def live_bounds(self, key: str) -> tuple[np.ndarray, np.ndarray]:
        idx = self._key_to_idx[key]
        return self._live_min[idx].copy(), self._live_max[idx].copy()

    def live_handle(self, key: str) -> np.ndarray:
        idx = self._key_to_idx[key]
        return self._live_handle[idx].copy()

    def reset(self) -> None:
        if getattr(self, "_cell", None) is not None:
            self._clear_applied_wrenches(self._cell.d)
        for ent in self._entity_list:
            ent.pos_mm = 0.0
            ent.vel_mm_s = 0.0
            ent.angle_deg = 0.0
            ent.vel_deg_s = 0.0
            ent.lin_vel_mm_s.fill(0.0)
            ent.grasp_arm = None
            ent.grasp_offset_mm = None
            ent.grasp_gap_mm = 0.0
            ent.grasp_cmd_gap_mm = 0.0
            ent.grasp_up_local = None
            ent.carrier_key = None
            ent.support_z_mm = float(ent.home_base_mm[2])
            ent.latched = False
            ent.press_ticks = 0
        np.copyto(self._live_min, self._home_min)
        np.copyto(self._live_max, self._home_max)
        np.copyto(self._live_handle, self._home_handle)
        self._pending_wrenches.clear()
        self._active_dynamic.clear()
        self._prev_tool_pos.clear()
        self._prev_valid = False
        self._last_time = -1.0
        self._any_moved = False
        self._last_world_carried: str | None = None
        self.active_contacts.clear()
        self.last_pour = None
        self.force_by_arm["left"].fill(0.0)
        self.force_by_arm["right"].fill(0.0)

    def _geom_velocity_mm_s(
        self,
        d,
        geom_pos_m: np.ndarray,
        geom_pos_mm: np.ndarray,
        prev_pos_mm: np.ndarray | None,
        body_id: int,
        root_id: int,
        dt: float,
    ) -> np.ndarray:
        if prev_pos_mm is not None:
            dp = geom_pos_mm - prev_pos_mm
            step_mm = float(np.linalg.norm(dp))
            if 1e-6 < step_mm < MAX_FD_STEP_MM:
                return dp / dt
        cvel = d.cvel[body_id]
        r = geom_pos_m - d.subtree_com[root_id]
        return (cvel[3:] + np.cross(cvel[:3], r)) * 1000.0

    def step(self, cell, *, inject_wrenches: bool = True) -> list[SceneContact]:
        d = cell.d
        m = cell.m
        world = cell.world
        dt = float(m.opt.timestep)
        now = float(d.time)

        # Auto-resync if the underlying simulator or LabWorld was reset externally.
        if now < self._last_time or (self._any_moved and not world.changed):
            self.reset()
        else:
            self.clear_wrenches(d)

        self._pending_wrenches.clear()
        carried_now = getattr(world, "carried", None)
        if self._last_world_carried and self._last_world_carried != carried_now:
            prev_idx = self._key_to_idx.get(self._last_world_carried)
            if prev_idx is not None:
                prev_ent = self._entity_list[prev_idx]
                prev_ent.grasp_arm = None
                prev_ent.lin_vel_mm_s.fill(0.0)
                self._sync_entity_aabb(prev_idx, prev_ent, world)
                self._update_carrier(
                    prev_idx, prev_ent, world.position(prev_ent.key), world
                )
        if carried_now:
            c_idx = self._key_to_idx.get(carried_now)
            if c_idx is not None:
                c_ent = self._entity_list[c_idx]
                c_ent.grasp_arm = None
                c_ent.grasp_offset_mm = None
                c_ent.lin_vel_mm_s.fill(0.0)
                self._sync_entity_aabb(c_idx, c_ent, world)
                self._active_dynamic.discard(c_idx)
        self._last_world_carried = carried_now
        self.active_contacts.clear()
        self.last_pour = None
        self.force_by_arm["left"].fill(0.0)
        self.force_by_arm["right"].fill(0.0)

        # 1. Read all hand contact geom positions in one vectorized gather.
        hand_pos_m = d.geom_xpos[self._hand_gids]
        hand_pos_mm = hand_pos_m * 1000.0

        # 2. Fast vectorized spatial culling around left hand, right hand, and held tool.
        l_pts = hand_pos_mm[self._side_slices["left"]]
        r_pts = hand_pos_mm[self._side_slices["right"]]
        l_lo = l_pts.min(axis=0) - CULL_MARGIN_MM
        l_hi = l_pts.max(axis=0) + CULL_MARGIN_MM
        r_lo = r_pts.min(axis=0) - CULL_MARGIN_MM
        r_hi = r_pts.max(axis=0) + CULL_MARGIN_MM

        lmin = self._live_min
        lmax = self._live_max
        mask = (
            (lmax[:, 0] >= l_lo[0])
            & (lmin[:, 0] <= l_hi[0])
            & (lmax[:, 1] >= l_lo[1])
            & (lmin[:, 1] <= l_hi[1])
            & (lmax[:, 2] >= l_lo[2])
            & (lmin[:, 2] <= l_hi[2])
        ) | (
            (lmax[:, 0] >= r_lo[0])
            & (lmin[:, 0] <= r_hi[0])
            & (lmax[:, 1] >= r_lo[1])
            & (lmin[:, 1] <= r_hi[1])
            & (lmax[:, 2] >= r_lo[2])
            & (lmin[:, 2] <= r_hi[2])
        )

        # Optional held MuJoCo rigid tool geoms.
        tool_geoms: list[tuple[str, int, int, int, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]] = []
        held_key = getattr(cell, "held", None)
        if held_key and held_key in cell.physical.entities:
            held_ent = cell.physical.entities[held_key]
            held_arm = getattr(cell.gripper, "side", None) or "right"
            t_gids = np.asarray(held_ent.geom_ids, dtype=np.intp)
            t_pos_m = d.geom_xpos[t_gids]
            t_pos_mm = t_pos_m * 1000.0
            t_r = m.geom_rbound[t_gids] * 1000.0
            pad = float(t_r.max()) + CULL_MARGIN_MM if t_r.size else CULL_MARGIN_MM
            t_lo = t_pos_mm.min(axis=0) - pad
            t_hi = t_pos_mm.max(axis=0) + pad
            mask |= (
                (lmax[:, 0] >= t_lo[0])
                & (lmin[:, 0] <= t_hi[0])
                & (lmax[:, 1] >= t_lo[1])
                & (lmin[:, 1] <= t_hi[1])
                & (lmax[:, 2] >= t_lo[2])
                & (lmin[:, 2] <= t_hi[2])
            )
            for k_i, g_val in enumerate(t_gids):
                g_id = int(g_val)
                b_id = int(m.geom_bodyid[g_id])
                tool_geoms.append(
                    (
                        held_arm,
                        g_id,
                        b_id,
                        int(m.body_rootid[b_id]),
                        t_pos_m[k_i],
                        t_pos_mm[k_i],
                        float(t_r[k_i]),
                        m.geom_aabb[g_id, :3] * 1000.0,
                        m.geom_aabb[g_id, 3:] * 1000.0,
                    )
                )

        cand_ix = np.flatnonzero(mask)
        if cand_ix.size == 0 and not self._active_dynamic:
            np.copyto(self._prev_hand_pos, hand_pos_mm)
            self._prev_valid = True
            self._last_time = now
            if tool_geoms:
                self._prev_tool_pos = {tg[1]: tg[5].copy() for tg in tool_geoms}
            elif self._prev_tool_pos:
                self._prev_tool_pos.clear()
            return self.active_contacts

        if self._active_dynamic:
            candidates = sorted(set(cand_ix.tolist()) | self._active_dynamic)
        else:
            candidates = cand_ix.tolist()

        # Lazy per-geom velocity cache (computed only for geoms that actually hit).
        vel_cache: dict[int, np.ndarray] = {}

        def get_hand_vel(j: int) -> np.ndarray:
            v = vel_cache.get(j)
            if v is None:
                prev_p = self._prev_hand_pos[j] if self._prev_valid else None
                v = self._geom_velocity_mm_s(
                    d,
                    hand_pos_m[j],
                    hand_pos_mm[j],
                    prev_p,
                    int(self._hand_bodies[j]),
                    int(self._hand_roots[j]),
                    dt,
                )
                vel_cache[j] = v
            return v

        for idx in candidates:
            ent = self._entity_list[idx]
            obj = world.objects[ent.key]
            if obj.damage:
                self._active_dynamic.discard(idx)
                continue

            # Keep externally carried/moving movables synced without double-integrating.
            if ent.kind == "movable" and (world.carried == ent.key or ent.key in world.moving):
                self._sync_entity_aabb(idx, ent, world)
                continue

            bmin = lmin[idx]
            bmax = lmax[idx]
            handle_live = self._live_handle[idx]
            is_mech = ent.travel_mm > 1.0

            # Fast vectorized rejection of all 12 hand geoms against this entity.
            clamped = np.clip(hand_pos_mm, bmin, bmax)
            d2 = np.sum((hand_pos_mm - clamped) ** 2, axis=1)
            hit_mask = d2 < self._hand_filter_r_sq
            if is_mech:
                dh2 = np.sum((hand_pos_mm - handle_live) ** 2, axis=1)
                hit_mask |= (~self._hand_is_palm) & (dh2 < HANDLE_ZONE_SQ)

            hit_hand_js = np.flatnonzero(hit_mask)
            if (
                hit_hand_js.size == 0
                and not tool_geoms
                and idx not in self._active_dynamic
                and ent.press_ticks == 0
                and not ent.latched
            ):
                continue

            self._solve_entity(
                cell,
                idx,
                ent,
                obj,
                bmin,
                bmax,
                handle_live,
                hit_hand_js,
                hand_pos_mm,
                get_hand_vel,
                tool_geoms,
                dt,
            )

        if self._active_dynamic:
            self._resolve_prop_collisions(world)

        np.copyto(self._prev_hand_pos, hand_pos_mm)
        self._prev_valid = True
        self._last_time = now
        if tool_geoms:
            self._prev_tool_pos = {tg[1]: tg[5].copy() for tg in tool_geoms}
        elif self._prev_tool_pos:
            self._prev_tool_pos.clear()
        if inject_wrenches:
            self.apply_wrenches(d)
        return self.active_contacts

    def _solve_entity(
        self,
        cell,
        idx: int,
        ent: SceneEntity,
        obj,
        bmin: np.ndarray,
        bmax: np.ndarray,
        handle_live: np.ndarray,
        hit_hand_js: np.ndarray,
        hand_pos_mm: np.ndarray,
        get_hand_vel,
        tool_geoms: list,
        dt: float,
    ) -> None:
        d = cell.d
        world = cell.world
        is_mech = ent.travel_mm > 1.0

        ent_vel_mm_s = (
            ent.axis * ent.vel_mm_s
            if is_mech
            else (ent.lin_vel_mm_s if ent.kind == "movable" else np.zeros(3, dtype=np.float64))
        )
        center = 0.5 * (bmin + bmax)

        total_f_obj = np.zeros(3, dtype=np.float64)
        total_normal_n = 0.0
        total_dial_tau = 0.0
        has_contact = False

        # For opposing-finger grasp detection on loose movables.
        thumb_f = {"left": 0.0, "right": 0.0}
        thumb_n = {"left": np.zeros(3, dtype=np.float64), "right": np.zeros(3, dtype=np.float64)}
        other_f = {"left": 0.0, "right": 0.0}
        other_n = {"left": np.zeros(3, dtype=np.float64), "right": np.zeros(3, dtype=np.float64)}

        # Assemble active contact geom descriptors (hand hits + close tool geoms).
        geom_items = []
        for j_val in hit_hand_js:
            j = int(j_val)
            is_palm = bool(self._hand_is_palm[j])
            g_id = int(self._hand_gids[j])
            p_eff = hand_pos_mm[j]
            rot = None
            aabb_h = None
            if is_palm:
                rot = d.geom_xmat[g_id].reshape(3, 3)
                p_eff = p_eff + rot @ self._hand_aabb_c[j]
                aabb_h = self._hand_aabb_h[j]
            geom_items.append(
                (
                    self._hand_arms[j],
                    self._hand_fingers[j],
                    int(self._hand_bodies[j]),
                    p_eff,
                    float(self._hand_radii[j]),
                    is_palm,
                    rot,
                    aabb_h,
                    get_hand_vel(j),
                )
            )

        for arm, g_id, b_id, r_id, pos_m, pos_mm, r_mm, aabb_c, aabb_h in tool_geoms:
            clamped = np.clip(pos_mm, bmin, bmax)
            d2 = float(np.sum((pos_mm - clamped) ** 2))
            dh2 = float(np.sum((pos_mm - handle_live) ** 2)) if is_mech else 1e12
            rad_lim = r_mm + float(np.linalg.norm(aabb_c))
            if d2 >= rad_lim * rad_lim and dh2 >= HANDLE_ZONE_SQ:
                continue
            rot = d.geom_xmat[g_id].reshape(3, 3) if r_mm > 22.0 else None
            p_eff = pos_mm + rot @ aabb_c if rot is not None else pos_mm
            v_mm_s = self._geom_velocity_mm_s(
                d, pos_m, pos_mm, self._prev_tool_pos.get(g_id), b_id, r_id, dt
            )
            geom_items.append(
                (
                    arm,
                    "tool",
                    b_id,
                    p_eff,
                    r_mm,
                    False,
                    rot,
                    aabb_h if rot is not None else None,
                    v_mm_s,
                )
            )

        pending_by_arm: dict[str, list[tuple]] = {"left": [], "right": []}
        sub_offset = bmin - ent.home_min_mm if ent.sub_boxes else None
        is_world_carried = getattr(world, "carried", None) == ent.key
        active_act = getattr(cell, "action", None) or {}
        active_obj = active_act.get("object") if isinstance(active_act, dict) else None
        picking_child_from_tray = (
            ent.sub_boxes is not None
            and isinstance(active_obj, str)
            and active_obj in world.objects
            and world.objects[active_obj].parent == ent.key
            and active_act.get("op") in ("pick", "transfer", "place", "return")
        )

        for arm, finger, body_id, p_eff, r_mm, is_palm, rot, aabb_h, v_geom in geom_items:
            if is_world_carried and arm == "right" and finger != "tool":
                continue
            if picking_child_from_tray and arm == "right":
                continue
            if ent.sub_boxes:
                pen_aabb = -1.0
                n_in = np.zeros(3, dtype=np.float64)
                contact_pt = p_eff
                for sb_min, sb_max in ent.sub_boxes:
                    s_pen, s_n, s_pt = _aabb_contact(
                        p_eff,
                        r_mm,
                        sb_min + sub_offset,
                        sb_max + sub_offset,
                        is_obb=rot is not None,
                        rot=rot,
                        aabb_half_mm=aabb_h,
                    )
                    if s_pen > pen_aabb:
                        pen_aabb = s_pen
                        n_in = s_n
                        contact_pt = s_pt
            else:
                pen_aabb, n_in, contact_pt = _aabb_contact(
                    p_eff,
                    r_mm,
                    bmin,
                    bmax,
                    is_obb=rot is not None,
                    rot=rot,
                    aabb_half_mm=aabb_h,
                )

            f_geom = np.zeros(3, dtype=np.float64)
            f_n_report = 0.0
            aabb_fn = 0.0

            if pen_aabb > 0.0:
                v_rel = v_geom - ent_vel_mm_s
                v_n = float(np.dot(v_rel, n_in))
                f_n = float(
                    np.clip(0.8 * pen_aabb + 0.03 * v_n, 0.0, MAX_FORCE_PER_GEOM_N)
                )
                if f_n > 0.0:
                    v_t = v_rel - v_n * n_in
                    speed_t = float(np.linalg.norm(v_t))
                    if speed_t > 1e-3:
                        mu = 0.65
                        f_t_mag = min(mu * f_n, 0.05 * speed_t)
                        f_t = (v_t / speed_t) * f_t_mag
                    else:
                        f_t = np.zeros(3, dtype=np.float64)
                    f_geom = f_n * n_in + f_t
                    f_n_report = f_n
                    aabb_fn = f_n

            # 28 mm pull-handle capture zone for drawers/doors/sashes/lids (fingertips or tool).
            if is_mech and not is_palm:
                d_handle = float(np.linalg.norm(p_eff - handle_live))
                if d_handle < HANDLE_ZONE_MM:
                    v_geom_ax = float(np.dot(v_geom, ent.axis))
                    v_rel_ax = v_geom_ax - ent.vel_mm_s
                    s_ax = float(np.dot(p_eff - handle_live, ent.axis))
                    engage = 0.4 + 0.6 * (1.0 - d_handle / HANDLE_ZONE_MM)
                    f_hook = 0.0
                    if v_geom_ax > 2.0 and (v_rel_ax > 0.0 or s_ax > 0.0):
                        f_hook = (
                            0.12 * max(0.0, v_rel_ax) + 1.2 * max(0.0, s_ax)
                        ) * engage
                    elif v_geom_ax < -2.0 and (v_rel_ax < 0.0 or s_ax < 0.0):
                        f_hook = (
                            0.12 * min(0.0, v_rel_ax) + 1.2 * min(0.0, s_ax)
                        ) * engage
                    if abs(f_hook) > 1e-4:
                        f_hook = float(
                            np.clip(f_hook, -MAX_FORCE_PER_GEOM_N, MAX_FORCE_PER_GEOM_N)
                        )
                        f_geom = f_geom + f_hook * ent.axis
                        f_n_report = max(f_n_report, abs(f_hook))
                        if pen_aabb <= 0.0:
                            contact_pt = handle_live.copy()

            f_mag = float(np.linalg.norm(f_geom))
            if f_mag > MAX_FORCE_PER_GEOM_N:
                scale_g = MAX_FORCE_PER_GEOM_N / f_mag
                f_geom *= scale_g
                f_n_report *= scale_g
                aabb_fn *= scale_g
                f_mag = MAX_FORCE_PER_GEOM_N

            if f_mag > 1e-4:
                pending_by_arm.setdefault(arm, []).append(
                    (finger, body_id, is_palm, contact_pt, n_in, f_geom, f_n_report, aabb_fn)
                )

        # Enforce realistic net per-arm contact force budget while preserving Newton's 3rd law.
        for arm, items in pending_by_arm.items():
            if not items:
                continue
            arm_sum = np.zeros(3, dtype=np.float64)
            for item in items:
                arm_sum += item[5]
            existing_on_env = (
                -self.force_by_arm[arm]
                if arm in self.force_by_arm
                else np.zeros(3, dtype=np.float64)
            )
            combined_mag = float(np.linalg.norm(existing_on_env + arm_sum))
            arm_scale = 1.0
            if combined_mag > MAX_FORCE_PER_ARM_N:
                existing_mag = float(np.linalg.norm(existing_on_env))
                arm_mag = float(np.linalg.norm(arm_sum))
                avail = max(0.0, MAX_FORCE_PER_ARM_N - existing_mag)
                arm_scale = avail / max(arm_mag, 1e-9)

            for finger, body_id, is_palm, contact_pt, n_in, f_geom, f_n_report, aabb_fn in items:
                if arm_scale < 1.0:
                    f_geom = f_geom * arm_scale
                    f_n_report *= arm_scale
                    aabb_fn *= arm_scale
                if float(np.linalg.norm(f_geom)) <= 1e-4:
                    continue
                has_contact = True
                total_f_obj += f_geom
                total_normal_n += f_n_report
                self._apply_reaction(d, body_id, arm, -f_geom)

                if aabb_fn > 0.0 and ent.kind == "movable" and not is_palm and finger != "tool":
                    if finger == "thumb":
                        thumb_f[arm] += aabb_fn
                        thumb_n[arm] += aabb_fn * n_in
                    else:
                        other_f[arm] += aabb_fn
                        other_n[arm] += aabb_fn * n_in

                if aabb_fn > 0.0 and ent.kind == "dial":
                    r_vec_m = (contact_pt - center) * 0.001
                    tau = float(np.dot(np.cross(r_vec_m, f_geom), ent.dial_axis))
                    omega = d.cvel[body_id, :3]
                    w_rel = float(np.dot(omega, ent.dial_axis)) - math.radians(ent.vel_deg_s)
                    tau_twist = float(
                        np.clip(0.006 * w_rel, -0.65 * aabb_fn * 0.018, 0.65 * aabb_fn * 0.018)
                    )
                    total_dial_tau += tau + tau_twist

                state_val = self._entity_state_value(ent, obj, world)
                self.active_contacts.append(
                    SceneContact(
                        arm=arm,
                        finger=finger,
                        object_id=ent.key,
                        point_mm=(
                            float(contact_pt[0]),
                            float(contact_pt[1]),
                            float(contact_pt[2]),
                        ),
                        force_n=(float(f_geom[0]), float(f_geom[1]), float(f_geom[2])),
                        normal_n=float(f_n_report),
                        state_value=state_val,
                    )
                )

        # Integrate passive mechanism / dial / switch / movable ODE.
        if is_mech:
            self._integrate_mechanism(idx, ent, obj, world, total_f_obj, dt)
        elif ent.kind == "dial":
            self._integrate_dial(idx, ent, obj, world, total_dial_tau, dt)
        elif ent.kind == "switch":
            self._integrate_switch(ent, obj, world, total_normal_n)
        elif ent.kind == "movable":
            self._integrate_movable(
                cell,
                idx,
                ent,
                obj,
                world,
                total_f_obj,
                thumb_f,
                thumb_n,
                other_f,
                other_n,
                has_contact,
                dt,
            )

    @staticmethod
    def _entity_state_value(ent: SceneEntity, obj, world) -> float:
        if ent.travel_mm > 1.0:
            return float(obj.opened)
        if ent.kind == "dial":
            return float(obj.dial)
        if ent.kind == "switch":
            return float(obj.power)
        return float(np.linalg.norm(world.position(ent.key) - ent.home_base_mm))

    def _integrate_mechanism(
        self, idx: int, ent: SceneEntity, obj, world, total_f_obj: np.ndarray, dt: float
    ) -> None:
        f_axis = float(np.dot(total_f_obj, ent.axis))
        v_m = ent.vel_mm_s * 0.001

        if abs(v_m) < 1e-4:
            if abs(f_axis) <= ent.friction_n:
                ent.vel_mm_s = 0.0
                self._active_dynamic.discard(idx)
                return
            f_net = f_axis - math.copysign(ent.friction_n, f_axis)
            v_new = (f_net / ent.mass_kg) * dt
        else:
            f_visc = ent.damping * v_m
            f_fric = math.copysign(ent.friction_n, v_m)
            f_net = f_axis - f_visc - f_fric
            v_new = v_m + (f_net / ent.mass_kg) * dt
            if (f_axis == 0.0 and v_m * v_new <= 0.0) or (
                abs(v_new) < 1e-4 and abs(f_axis) <= ent.friction_n
            ):
                v_new = 0.0

        ent.vel_mm_s = float(np.clip(v_new * 1000.0, -1500.0, 1500.0))
        new_pos = ent.pos_mm + ent.vel_mm_s * dt
        if new_pos <= 0.0:
            new_pos = 0.0
            ent.vel_mm_s = max(ent.vel_mm_s, 0.0)
        elif new_pos >= ent.travel_mm:
            new_pos = ent.travel_mm
            ent.vel_mm_s = min(ent.vel_mm_s, 0.0)

        if abs(new_pos - ent.pos_mm) > 1e-9:
            step_mm = ent.axis * (new_pos - ent.pos_mm)
            ent.pos_mm = new_pos
            obj.opened = float(ent.pos_mm / ent.travel_mm)
            world.changed.add(ent.key)
            self._any_moved = True
            self._sync_entity_aabb(idx, ent, world)
            if ent.kind == "drawer":
                self._propagate_carried(ent.key, step_mm, world)

        if abs(ent.vel_mm_s) > 1e-3:
            self._active_dynamic.add(idx)
        else:
            self._active_dynamic.discard(idx)

    def _integrate_dial(
        self, idx: int, ent: SceneEntity, obj, world, tau_nm: float, dt: float
    ) -> None:
        inertia = 0.0008
        damping_rot = 0.015
        tau_fric = 0.012
        w_rad = math.radians(ent.vel_deg_s)

        if abs(w_rad) < 1e-4:
            if abs(tau_nm) <= tau_fric:
                ent.vel_deg_s = 0.0
                self._active_dynamic.discard(idx)
                return
            tau_net = tau_nm - math.copysign(tau_fric, tau_nm)
            w_new = (tau_net / inertia) * dt
        else:
            tau_net = tau_nm - damping_rot * w_rad - math.copysign(tau_fric, w_rad)
            w_new = w_rad + (tau_net / inertia) * dt
            if tau_nm == 0.0 and w_rad * w_new <= 0.0:
                w_new = 0.0

        ent.vel_deg_s = float(np.clip(math.degrees(w_new), -720.0, 720.0))
        new_angle = ent.angle_deg + ent.vel_deg_s * dt
        if abs(new_angle - ent.angle_deg) > 1e-6:
            ent.angle_deg = new_angle
            obj.dial = float(ent.angle_deg)
            world.changed.add(ent.key)
            self._any_moved = True

        if abs(ent.vel_deg_s) > 0.05:
            self._active_dynamic.add(idx)
        else:
            self._active_dynamic.discard(idx)

    def _integrate_switch(self, ent: SceneEntity, obj, world, normal_n: float) -> None:
        if normal_n >= SWITCH_FORCE_ON_N:
            ent.press_ticks += 1
            if not ent.latched and ent.press_ticks >= SWITCH_HOLD_TICKS:
                obj.power = 0.0 if obj.power >= 0.5 else 1.0
                world.changed.add(ent.key)
                self._any_moved = True
                ent.latched = True
        elif normal_n < SWITCH_FORCE_OFF_N:
            ent.press_ticks = 0
            ent.latched = False

    def _integrate_movable(
        self,
        cell,
        idx: int,
        ent: SceneEntity,
        obj,
        world,
        total_f_obj: np.ndarray,
        thumb_f: dict[str, float],
        thumb_n: dict[str, np.ndarray],
        other_f: dict[str, float],
        other_n: dict[str, np.ndarray],
        has_contact: bool,
        dt: float,
    ) -> None:
        d = cell.d
        cur_base = world.position(ent.key)

        # If currently carried by LabWorld.bind (room_pick), do not fight with gravity or self-contacts.
        if getattr(world, "carried", None) == ent.key:
            ent.grasp_arm = None
            ent.grasp_offset_mm = None
            ent.lin_vel_mm_s.fill(0.0)
            self._sync_entity_aabb(idx, ent, world)
            self._active_dynamic.discard(idx)
            return

        # Check opposing-finger pinch capture on either hand.
        if ent.grasp_arm is None and has_contact:
            for arm in ("left", "right"):
                if thumb_f[arm] >= GRASP_OPPOSE_FORCE_N and other_f[arm] >= GRASP_OPPOSE_FORCE_N:
                    hand = cell.hands[arm] if hasattr(cell, "hands") else None
                    if hand is not None and not hand.manual and float(hand.gap_mm) >= 76.0:
                        continue
                    tn = thumb_n[arm] / max(float(np.linalg.norm(thumb_n[arm])), 1e-8)
                    on = other_n[arm] / max(float(np.linalg.norm(other_n[arm])), 1e-8)
                    if float(np.dot(tn, on)) < -0.25:
                        tip_ix = self._side_tip_indices[arm]
                        tips_mm = d.geom_xpos[self._hand_gids[tip_ix]] * 1000.0
                        min_pinch_gap = float(
                            np.min(np.linalg.norm(tips_mm[1:] - tips_mm[0], axis=1))
                        )
                        tcp_mm = d.site(self._tcp_sites[arm]).xpos * 1000.0
                        tcp_rot = d.site(self._tcp_sites[arm]).xmat.reshape(3, 3)
                        ent.grasp_arm = arm
                        ent.grasp_offset_mm = cur_base - tcp_mm
                        ent.grasp_gap_mm = min_pinch_gap
                        ent.grasp_cmd_gap_mm = (
                            float(hand.gap_mm) if hand is not None else min_pinch_gap
                        )
                        ent.grasp_up_local = tcp_rot.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
                        ent.carrier_key = None
                        ent.lin_vel_mm_s.fill(0.0)
                        break

        # Follow grasping hand until fingers open.
        if ent.grasp_arm is not None:
            arm = ent.grasp_arm
            tip_ix = self._side_tip_indices[arm]
            tips_mm = d.geom_xpos[self._hand_gids[tip_ix]] * 1000.0
            min_pinch_gap = float(np.min(np.linalg.norm(tips_mm[1:] - tips_mm[0], axis=1)))
            opposing_now = (
                thumb_f[arm] >= GRASP_OPPOSE_FORCE_N and other_f[arm] >= GRASP_OPPOSE_FORCE_N
            )
            hand = cell.hands[arm] if hasattr(cell, "hands") else None
            commanded_open = (
                hand is not None
                and not hand.manual
                and float(hand.gap_mm) >= max(ent.grasp_cmd_gap_mm + 16.0, 76.0)
            )
            physically_opened = min_pinch_gap > ent.grasp_gap_mm + 16.0
            lost_hold = not opposing_now and min_pinch_gap > ent.grasp_gap_mm + 10.0
            if commanded_open or physically_opened or lost_hold:
                ent.grasp_arm = None
                ent.grasp_offset_mm = None
                ent.grasp_gap_mm = 0.0
                ent.grasp_cmd_gap_mm = 0.0
                ent.grasp_up_local = None
                self._update_carrier(idx, ent, cur_base, world)
            else:
                tcp_mm = d.site(self._tcp_sites[arm]).xpos * 1000.0
                target_base = tcp_mm + ent.grasp_offset_mm
                step_vec = target_base - cur_base
                ent.lin_vel_mm_s = np.clip(step_vec / dt, -1500.0, 1500.0)
                if float(np.linalg.norm(step_vec)) > 1e-9:
                    if obj.parent and not obj.detached:
                        obj.base = cur_base.copy()
                        obj.detached = True
                    obj.base = target_base
                    world.changed.add(ent.key)
                    self._any_moved = True
                    self._sync_entity_aabb(idx, ent, world)
                    if ent.sub_boxes is not None:
                        self._propagate_carried(ent.key, step_vec, world)
                if ent.has_liquid and obj.liquid > 1e-3 and ent.grasp_up_local is not None:
                    self._step_liquid_pour(d, arm, ent, obj, target_base, world, dt)
                # Apply held prop gravity load onto the grasping hand palm body.
                self._apply_reaction(
                    d,
                    self._palm_bodies[arm],
                    arm,
                    np.array([0.0, 0.0, -ent.mass_kg * GRAVITY_M_S2], dtype=np.float64),
                )
                self._active_dynamic.add(idx)
                return

        # Free surface sliding + gravity settling onto dynamic support (drawer/tray/bench).
        if ent.carrier_key is not None or cur_base[2] > float(ent.home_base_mm[2]) + 2.0:
            self._update_carrier(idx, ent, cur_base, world)
        support_z = float(ent.support_z_mm)
        on_support = cur_base[2] <= support_z + 0.5
        weight_n = ent.mass_kg * GRAVITY_M_S2
        f_xy = total_f_obj[:2]
        n_load = max(0.0, weight_n - float(total_f_obj[2])) if on_support else 0.0
        f_surf = 0.35 * n_load

        v_xy = ent.lin_vel_mm_s[:2] * 0.001
        speed_xy = float(np.linalg.norm(v_xy))
        if speed_xy < 1e-4:
            f_xy_mag = float(np.linalg.norm(f_xy))
            if f_xy_mag <= f_surf:
                v_xy_new = np.zeros(2, dtype=np.float64)
            else:
                f_eff = f_xy * (1.0 - f_surf / f_xy_mag)
                v_xy_new = (f_eff / ent.mass_kg) * dt
        else:
            f_fric = -(v_xy / speed_xy) * f_surf
            f_drag = -ent.damping * v_xy
            v_xy_new = v_xy + ((f_xy + f_fric + f_drag) / ent.mass_kg) * dt
            if float(np.linalg.norm(f_xy)) == 0.0 and float(np.dot(v_xy, v_xy_new)) <= 0.0:
                v_xy_new = np.zeros(2, dtype=np.float64)

        v_z = float(ent.lin_vel_mm_s[2]) * 0.001
        if on_support and float(total_f_obj[2]) <= weight_n and v_z <= 0.0:
            v_z_new = 0.0
            new_z = support_z
        else:
            a_z = (float(total_f_obj[2]) - weight_n) / ent.mass_kg
            v_z_new = v_z + a_z * dt
            new_z = float(cur_base[2]) + v_z_new * 1000.0 * dt
            if new_z <= support_z:
                new_z = support_z
                v_z_new = 0.0
                v_xy_new *= 0.6

        new_base = np.array(
            [
                cur_base[0] + v_xy_new[0] * 1000.0 * dt,
                cur_base[1] + v_xy_new[1] * 1000.0 * dt,
                new_z,
            ],
            dtype=np.float64,
        )
        ent.lin_vel_mm_s = np.clip(
            np.array([v_xy_new[0], v_xy_new[1], v_z_new], dtype=np.float64) * 1000.0,
            -2000.0,
            2000.0,
        )

        if float(np.linalg.norm(new_base - cur_base)) > 1e-9:
            step_vec = new_base - cur_base
            if obj.parent and not obj.detached:
                obj.base = cur_base.copy()
                obj.detached = True
            obj.base = new_base
            world.changed.add(ent.key)
            self._any_moved = True
            self._sync_entity_aabb(idx, ent, world)
            if ent.sub_boxes is not None:
                self._propagate_carried(ent.key, step_vec, world)
            self._update_carrier(idx, ent, new_base, world)

        if float(np.linalg.norm(ent.lin_vel_mm_s)) > 0.1 or new_z > support_z + 0.5:
            self._active_dynamic.add(idx)
        else:
            self._active_dynamic.discard(idx)

    def _update_carrier(
        self, idx: int, ent: SceneEntity, base_mm: np.ndarray, world
    ) -> None:
        """Detect dynamic containment inside an open drawer or support on a movable tray."""
        if ent.sub_boxes is not None:
            ent.carrier_key = None
            ent.support_z_mm = float(ent.home_base_mm[2])
            return
        x, y, z = float(base_mm[0]), float(base_mm[1]), float(base_mm[2])
        # 1. Check open drawers (dynamic containment).
        for d_idx_val in self._drawer_indices:
            d_idx = int(d_idx_val)
            d_ent = self._entity_list[d_idx]
            if d_ent.pos_mm < 25.0 and ent.carrier_key != d_ent.key:
                continue
            dmin = self._live_min[d_idx]
            dmax = self._live_max[d_idx]
            if (
                dmin[0] + 10.0 <= x <= dmax[0] - 10.0
                and dmin[1] + 10.0 <= y <= dmax[1] - 10.0
                and dmin[2] - 25.0 <= z <= dmax[2] + 35.0
            ):
                ent.carrier_key = d_ent.key
                ent.support_z_mm = float(dmin[2] + 12.0)
                return

        # 2. Check movable trays (skip static un-detached children already moved by VisualScene).
        obj = world.objects[ent.key]
        for t_idx_val in self._tray_indices:
            t_idx = int(t_idx_val)
            if t_idx == idx:
                continue
            t_ent = self._entity_list[t_idx]
            if obj.parent == t_ent.key and not obj.detached:
                continue
            tmin = self._live_min[t_idx]
            tmax = self._live_max[t_idx]
            tray_floor = float(tmin[2] + 3.0)
            if (
                tmin[0] + 8.0 <= x <= tmax[0] - 8.0
                and tmin[1] + 8.0 <= y <= tmax[1] - 8.0
                and tray_floor - 15.0 <= z <= tray_floor + 45.0
            ):
                ent.carrier_key = t_ent.key
                ent.support_z_mm = tray_floor
                return

        ent.carrier_key = None
        ent.support_z_mm = float(ent.home_base_mm[2])

    def _propagate_carried(self, carrier_key: str, delta_mm: np.ndarray, world) -> None:
        """Move any movable prop resting inside/on carrier_key along with it."""
        if float(np.linalg.norm(delta_mm)) <= 1e-9:
            return
        for m_idx_val in self._movable_indices:
            m_idx = int(m_idx_val)
            m_ent = self._entity_list[m_idx]
            if m_ent.carrier_key != carrier_key or m_ent.grasp_arm is not None:
                continue
            m_obj = world.objects[m_ent.key]
            if m_obj.damage:
                continue
            cur = world.position(m_ent.key)
            if m_obj.parent and not m_obj.detached:
                m_obj.base = cur.copy()
                m_obj.detached = True
            m_obj.base = cur + delta_mm
            m_ent.support_z_mm += float(delta_mm[2])
            world.changed.add(m_ent.key)
            self._any_moved = True
            self._sync_entity_aabb(m_idx, m_ent, world)

    def _resolve_prop_collisions(self, world) -> None:
        """Elastic-damped horizontal momentum transfer between active loose movables."""
        active_movables = [
            idx
            for idx in self._active_dynamic
            if self._entity_list[idx].kind == "movable"
            and self._entity_list[idx].sub_boxes is None
            and self._entity_list[idx].grasp_arm is None
        ]
        if not active_movables or self._movable_indices.size < 2:
            return
        lmin = self._live_min
        lmax = self._live_max
        m_ix = self._movable_indices
        resolved_pairs: set[tuple[int, int]] = set()
        restitution = 0.25

        for i in active_movables:
            ent_i = self._entity_list[i]
            obj_i = world.objects[ent_i.key]
            if obj_i.damage:
                continue
            if float(np.hypot(ent_i.lin_vel_mm_s[0], ent_i.lin_vel_mm_s[1])) < 8.0:
                continue
            bi_min = lmin[i]
            bi_max = lmax[i]
            overlap_mask = (
                (lmax[m_ix, 0] > bi_min[0])
                & (lmin[m_ix, 0] < bi_max[0])
                & (lmax[m_ix, 1] > bi_min[1])
                & (lmin[m_ix, 1] < bi_max[1])
                & (lmax[m_ix, 2] > bi_min[2] + 4.0)
                & (lmin[m_ix, 2] < bi_max[2] - 4.0)
            )
            hit_js = m_ix[np.flatnonzero(overlap_mask)]
            for j_val in hit_js:
                j = int(j_val)
                if j == i:
                    continue
                pair = (i, j) if i < j else (j, i)
                if pair in resolved_pairs:
                    continue
                resolved_pairs.add(pair)
                ent_j = self._entity_list[j]
                if ent_j.sub_boxes is not None or ent_j.grasp_arm is not None:
                    continue
                obj_j = world.objects[ent_j.key]
                if obj_j.damage:
                    continue

                bj_min = lmin[j]
                bj_max = lmax[j]
                ox = min(float(bi_max[0]), float(bj_max[0])) - max(
                    float(bi_min[0]), float(bj_min[0])
                )
                oy = min(float(bi_max[1]), float(bj_max[1])) - max(
                    float(bi_min[1]), float(bj_min[1])
                )
                if ox <= 0.1 or oy <= 0.1:
                    continue

                ci = 0.5 * (bi_min + bi_max)
                cj = 0.5 * (bj_min + bj_max)
                # Use vessel diameter radii so narrow tall glassware never collides via wide base flanges.
                r_sum = 0.52 * (max(ent_i.width_mm, 24.0) + max(ent_j.width_mm, 24.0))
                d_xy = cj[:2] - ci[:2]
                dist_xy = float(np.linalg.norm(d_xy))
                if dist_xy >= r_sum:
                    continue
                if ox <= oy:
                    sign = 1.0 if cj[0] >= ci[0] else -1.0
                    normal = np.array([sign, 0.0], dtype=np.float64)
                    pen = min(ox, r_sum - dist_xy)
                else:
                    sign = 1.0 if cj[1] >= ci[1] else -1.0
                    normal = np.array([0.0, sign], dtype=np.float64)
                    pen = min(oy, r_sum - dist_xy)

                # Only resolve genuine approaching impacts (never shove stationary/separating neighbors).
                v_rel_n = float(np.dot(ent_j.lin_vel_mm_s[:2] - ent_i.lin_vel_mm_s[:2], normal))
                if v_rel_n >= -15.0:
                    continue

                inv_mi = 1.0 / max(ent_i.mass_kg, 0.05)
                inv_mj = 1.0 / max(ent_j.mass_kg, 0.05)
                inv_sum = inv_mi + inv_mj

                # Positional separation along minimum XY overlap axis.
                sep = pen + 0.25
                shift_i = -normal * (sep * inv_mi / inv_sum)
                shift_j = normal * (sep * inv_mj / inv_sum)

                for idx_k, ent_k, obj_k, shift_xy in (
                    (i, ent_i, obj_i, shift_i),
                    (j, ent_j, obj_j, shift_j),
                ):
                    cur_k = world.position(ent_k.key)
                    if obj_k.parent and not obj_k.detached:
                        obj_k.base = cur_k.copy()
                        obj_k.detached = True
                    obj_k.base = np.array(
                        [cur_k[0] + shift_xy[0], cur_k[1] + shift_xy[1], cur_k[2]],
                        dtype=np.float64,
                    )
                    world.changed.add(ent_k.key)
                    self._any_moved = True
                    self._sync_entity_aabb(idx_k, ent_k, world)

                # Impulse exchange (normal points from i toward j).
                j_imp = -(1.0 + restitution) * v_rel_n / inv_sum
                ent_i.lin_vel_mm_s[:2] -= (j_imp * inv_mi) * normal
                ent_j.lin_vel_mm_s[:2] += (j_imp * inv_mj) * normal
                self._active_dynamic.add(j)

    def _step_liquid_pour(
        self,
        d,
        arm: str,
        ent: SceneEntity,
        obj,
        src_base: np.ndarray,
        world,
        dt: float,
    ) -> None:
        """Tilt-driven liquid draining and catching by any liquid vessel below."""
        tcp_rot = d.site(self._tcp_sites[arm]).xmat.reshape(3, 3)
        world_up = tcp_rot @ ent.grasp_up_local
        cos_tilt = float(world_up[2])
        thresh = math.cos(math.radians(50.0))
        if cos_tilt >= thresh:
            return
        pour_rate = float(np.clip(0.55 * (thresh - cos_tilt) / 0.65, 0.12, 0.85))
        dv = min(float(obj.liquid), pour_rate * dt)
        if dv <= 1e-6:
            return
        obj.liquid = max(0.0, float(obj.liquid) - dv)
        world.changed.add(ent.key)
        self._any_moved = True

        # Find nearest liquid-bearing receiver directly beneath the tilted vessel.
        best_recv = None
        best_dist = 95.0
        for r_idx_val in self._liquid_indices:
            r_idx = int(r_idx_val)
            r_ent = self._entity_list[r_idx]
            if r_ent.key == ent.key:
                continue
            r_obj = world.objects[r_ent.key]
            if r_obj.damage or r_obj.liquid >= 0.999:
                continue
            r_base = world.position(r_ent.key)
            if r_base[2] >= src_base[2] - 10.0:
                continue
            xy_dist = float(np.linalg.norm(r_base[:2] - src_base[:2]))
            if xy_dist < best_dist:
                best_dist = xy_dist
                best_recv = (r_ent, r_obj)

        recv_key = None
        recv_liq = None
        if best_recv is not None:
            r_ent, r_obj = best_recv
            r_obj.liquid = min(1.0, float(r_obj.liquid) + dv)
            world.changed.add(r_ent.key)
            recv_key = r_ent.key
            recv_liq = round(float(r_obj.liquid), 3)

        self.last_pour = {
            "source": ent.key,
            "target": recv_key,
            "source_liquid": round(float(obj.liquid), 3),
            "target_liquid": recv_liq,
        }

    def describe_nearby(
        self, cell, radius_mm: float = 1600.0, limit: int = 18
    ) -> list[dict]:
        """Return compact sorted nearest interactive objects (CATALOG + ScenePhysicsPool)."""
        d = cell.d
        m = cell.m
        world = cell.world
        left_tcp = d.site(self._tcp_sites["left"]).xpos * 1000.0
        right_tcp = d.site(self._tcp_sites["right"]).xpos * 1000.0

        def dist_to_aabb(bmin: np.ndarray, bmax: np.ndarray) -> float:
            dl = float(np.linalg.norm(left_tcp - np.clip(left_tcp, bmin, bmax)))
            dr = float(np.linalg.norm(right_tcp - np.clip(right_tcp, bmin, bmax)))
            return min(dl, dr)

        records: list[tuple[float, dict]] = []

        # 1. CATALOG MuJoCo physical entities
        mech_states = cell.mechanisms.state() if hasattr(cell, "mechanisms") else {}
        for key, pe in cell.physical.entities.items():
            g = np.asarray(pe.geom_ids, dtype=np.intp)
            rot = d.geom_xmat[g].reshape(-1, 3, 3)
            p = d.geom_xpos[g] + np.einsum("nij,nj->ni", rot, m.geom_aabb[g, :3])
            r = np.einsum("nij,nj->ni", np.abs(rot), m.geom_aabb[g, 3:])
            bmin = (p - r).min(axis=0) * 1000.0
            bmax = (p + r).max(axis=0) * 1000.0
            dist = dist_to_aabb(bmin, bmax)
            if dist > radius_mm:
                continue

            center = 0.5 * (bmin + bmax)
            row: dict = {
                "id": key,
                "name": pe.name,
                "kind": pe.kind,
                "bbox_min_mm": [round(float(v), 1) for v in bmin],
                "bbox_max_mm": [round(float(v), 1) for v in bmax],
                "handle_mm": [round(float(v), 1) for v in center],
                "distance_mm": round(dist, 1),
            }
            mstate = mech_states.get(key)
            if pe.kind in ("drawer", "trolley", "button") and pe.joint_ids:
                jid = pe.joint_ids[0]
                axis = d.xaxis[jid].astype(np.float64)
                lo_r, hi_r = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
                travel = max(0.0, (hi_r - lo_r) * 1000.0)
                q_mm = (float(d.qpos[m.jnt_qposadr[jid]]) - lo_r) * 1000.0
                opened = float(np.clip(q_mm / travel, 0.0, 1.0)) if travel > 1e-6 else 0.0
                handle = _leading_handle_point(bmin, bmax, axis)
                row["handle_mm"] = [round(float(v), 1) for v in handle]
                row["axis"] = [round(float(v), 3) for v in axis]
                row["travel_mm"] = round(travel, 1)
                row["opened"] = round(opened, 3)
                if mstate and "power" in mstate:
                    row["state"] = "on" if mstate["power"] else "off"
                else:
                    row["state"] = f"{q_mm:.1f}/{travel:.0f} mm"
            elif pe.kind in ("door", "dial") and pe.joint_ids:
                jid = pe.joint_ids[0]
                axis = d.xaxis[jid].astype(np.float64)
                row["axis"] = [round(float(v), 3) for v in axis]
                row["travel_mm"] = 0.0
                deg = float(mstate.get("angle_deg", 0.0)) if mstate else 0.0
                row["opened"] = (
                    round(float(np.clip(deg / max(float(mstate.get("travel_deg", 90.0)), 1.0), 0.0, 1.0)), 3)
                    if pe.kind == "door" and mstate
                    else 0.0
                )
                row["state"] = f"{deg:.1f} deg"
            else:
                row["travel_mm"] = 0.0
                row["opened"] = 0.0
                row["state"] = "held" if getattr(cell, "held", None) == key else "free"
            records.append((dist, row))

        # 2. ScenePhysicsPool non-CATALOG entities
        for idx, ent in enumerate(self._entity_list):
            obj = world.objects[ent.key]
            if obj.damage:
                continue
            bmin = self._live_min[idx]
            bmax = self._live_max[idx]
            dist = dist_to_aabb(bmin, bmax)
            if dist > radius_mm:
                continue
            handle = self._live_handle[idx]
            row = {
                "id": ent.key,
                "name": ent.name,
                "kind": ent.kind,
                "bbox_min_mm": [round(float(v), 1) for v in bmin],
                "bbox_max_mm": [round(float(v), 1) for v in bmax],
                "handle_mm": [round(float(v), 1) for v in handle],
                "distance_mm": round(dist, 1),
            }
            if ent.travel_mm > 1.0:
                row["axis"] = [round(float(v), 3) for v in ent.axis]
                row["travel_mm"] = round(float(ent.travel_mm), 1)
                row["opened"] = round(float(obj.opened), 3)
                row["state"] = f"opened {obj.opened * 100:.0f}% ({ent.pos_mm:.0f}/{ent.travel_mm:.0f} mm)"
            elif ent.kind == "dial":
                row["axis"] = [round(float(v), 3) for v in ent.dial_axis]
                row["travel_mm"] = 0.0
                row["opened"] = 0.0
                row["state"] = f"dial {obj.dial:.1f} deg"
            elif ent.kind == "switch":
                row["travel_mm"] = 0.0
                row["opened"] = float(obj.power)
                row["state"] = "on" if obj.power >= 0.5 else "off"
            else:
                disp = float(np.linalg.norm(world.position(ent.key) - ent.home_base_mm))
                row["travel_mm"] = 0.0
                row["opened"] = 0.0
                if ent.carrier_key:
                    row["carrier"] = ent.carrier_key
                if ent.has_liquid:
                    row["liquid"] = round(float(obj.liquid), 3)
                row["state"] = (
                    f"grasped({ent.grasp_arm})"
                    if ent.grasp_arm
                    else (f"moved {disp:.0f} mm" if disp > 1.0 else "at_home")
                )
            records.append((dist, row))

        records.sort(key=lambda item: item[0])
        return [row for _, row in records[:limit]]

    def contact_summary(self) -> list[dict]:
        """Return JSON-serializable summary of current active contacts."""
        return [
            {
                "arm": c.arm,
                "finger": c.finger,
                "object_id": c.object_id,
                "point_mm": [round(float(v), 1) for v in c.point_mm],
                "force_n": [round(float(v), 3) for v in c.force_n],
                "normal_n": round(float(c.normal_n), 3),
                "state_value": round(float(c.state_value), 4),
            }
            for c in self.active_contacts
        ]
