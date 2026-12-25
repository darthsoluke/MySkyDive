"""Contact-driven G1 wet bench. Coordinates are millimetres relative to the table."""

from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from action_constraints import ActionConstraints
from articulated import Articulated
from body_motion import BodyMotion
from contact_graph import ContactGraph
from dexterity import Dexterity
from execution import Execution, HaltReason, HaltRequest, State
from free_motion import FreeMotion
from g1 import G1, MIRROR, ORIGIN, WORLD, joint_angles
from garment import Garment
from grasp_controller import GraspController
from joint_map import RobotJointMap
from perception_mode import PerceptionMode, parse_mode
from physical_world import STATION, PhysicalWorld
from plant import HOME, OPEN
from room_tasks import RoomTasks
from skill_runtime import SkillRuntime
from tactile import Tactile
from tracking_tray import TOP, TRAY, TrackingTray


@dataclass(frozen=True)
class Item:
    name: str
    body: str
    height: int
    grasp: int
    description: str


ITEMS = {
    "cube": Item("橙色校准块", "block", 46, 23, "46 mm 立方体，用于测试夹取和定位。"),
    "jar": Item("青色样品罐", "jar", 60, 26, "直径 50 mm，密封盖，内含模拟液体。"),
    "bottle": Item("琥珀瓶", "bottle", 78, 30, "直径 46 mm，带瓶盖，夹持位置在瓶身。"),
}
STATIONS = {f"station_{k}": np.array([x, -138, 0]) for k, x in zip("abc", (-170, 0, 170))}
STATION_NAMES = {"station_a": "A 放置区", "station_b": "B 天平", "station_c": "C 透光检测区"}
INSTRUMENTS = {"weigh": "station_b", "optical": "station_c"}
# Effective attenuation in inverse millimetres for fictional sample + vessel at 525 nm.
ATTENUATION = {"jar": 0.008, "bottle": 0.046}
CLEAR = 150


def move(x, y, z):
    return {"op": "move", "x": x, "y": y, "z": z}


class WetPlant:
    pack_poses = staticmethod(G1.pack_poses)

    def load_model(self):
        return mj.MjModel.from_xml_path(str(Path(__file__).with_name(self.model)))

    def __init__(self):
        self.m=self.load_model()
        self.d = mj.MjData(self.m)
        self._tcp_site = self.d.site("tcp")
        self.jmap = RobotJointMap.build(self.m)
        self.right = self.jmap.side("right").arm
        import control_fast

        self.fast = control_fast.create(self)
        self.perception_mode = PerceptionMode.SIM_TRUTH
        self.reset()

    def set_perception_mode(self, mode):
        self.perception_mode = parse_mode(mode)
        return self.perception_mode.value

    def rearrange(self, key, dx_mm=0.0, dy_mm=0.0):
        """Test/eval helper: shift a free rigid body on its support surface."""
        entity = self.physical.entities.get(key)
        if entity is None or entity.kind != "free":
            raise ValueError(f"Unknown free body: {key}")
        adr = self.m.jnt_qposadr[self.m.body_jntadr[entity.body_ids[0]]]
        self.d.qpos[adr] += float(dx_mm) * 0.001
        self.d.qpos[adr + 1] += float(dy_mm) * 0.001
        mj.mj_forward(self.m, self.d)
        self.scene_revision += 1

    def close(self):
        if getattr(self, "fast", None) is not None:
            self.fast.close()

    __del__ = close

    @property
    def tcp(self):
        return self._tcp_site.xpos * 1000

    @property
    def gap(self):
        return self.hands["right"].gap_mm


class WetCell(Execution, RoomTasks, BodyMotion, FreeMotion, WetPlant):
    model = "wet.xml"
    worker = None

    def reset(self):
        if hasattr(self, "_plan"):
            self._clear_motion()
        if self.fast:
            self.fast.reset()
        mj.mj_resetData(self.m, self.d)
        self.bodies = {key: self.d.body(item.body) for key, item in ITEMS.items()}
        self._geom_item = {
            i: key
            for key, body in self.bodies.items()
            for i in np.flatnonzero(self.m.geom_bodyid == body.id)
        }
        self.world.reset()
        self.world.physical = self.physical = PhysicalWorld(self.m, self.d)
        for gid in self._geom_item:
            self.m.geom_contype[gid] = 1
            self.m.geom_conaffinity[gid] = 3
        self.route_points = []
        self.route_index = 0
        self.reset_body()
        self.reset_motion()
        self.fabric = False
        self.dex = Dexterity()
        self.world.precision = None
        self.shirt = Garment()
        self.cloth_ticks = 0
        self.last_throw = None
        self.p = np.array(HOME, dtype=float)
        self.jaw = OPEN
        self.d.qpos[self.right.qpos] = self.d.ctrl[self.right.ctrl] = joint_angles(self.p)
        self.d.qpos[self.jmap.free_body("block").qpos[:2]] = [-0.170, 0.008]
        self.reset_hands()
        mj.mj_step(self.m, self.d, nstep=125)
        self.touch = Tactile(self)
        self.touch.update(self)
        self.handoff = self.received = None
        self.gripper = GraspController(self)
        self.homes = {key: self.position(key).round(1) for key in ITEMS}
        self.results = []
        self.measuring = None
        self.step_index = 0
        self.success = self.busy = False
        self.contact_count = self._lost = 0
        self.active = self.error = self.held = self._plan = None
        self.status = "就绪"
        self.reset_execution()
        self.skills = SkillRuntime(self)
        self.guard = ActionConstraints(self)
        from collision_guard import CollisionGuard
        from whole_body_control import WholeBodyController

        self.tray = TrackingTray(self)
        self.m.geom_contype[self.tray.geom] = 1
        self.m.geom_conaffinity[self.tray.geom] = 3
        self._old_ctrl = np.empty_like(self.d.ctrl)
        self.contacts = ContactGraph(self)
        self.mechanisms = Articulated(self)
        from primitives import PrimitiveRuntime
        from scene_physics import ScenePhysicsPool

        self.primitive = PrimitiveRuntime(self)
        if not hasattr(self, "scene_physics"):
            self.scene_physics = ScenePhysicsPool(self)
        else:
            self.scene_physics.reset()
        self._last_scene_contact_objects = frozenset()
        self.support = None
        self.inspected_drawer=None
        self.update_obstacles()
        self.collision = CollisionGuard(self)
        self.wbc = WholeBodyController(self)
        self._catalog_version = None
        self._cube_key = None
        self._hidden = None
        self._station_poses = {
            key: (ORIGIN + WORLD @ p * 0.001, WORLD) for key, p in STATIONS.items()
        }
        self._hand_bodies = np.concatenate([self.hands[side].bodies for side in ("left", "right")])

    def cube_forecast(self):
        from cube_observer import forecast

        return forecast(self.dex.cube)

    def transforms(self, poses=None):
        if poses is None:
            poses = self.robot_poses()
        for key, b in self.bodies.items():
            poses[key] = (ORIGIN + WORLD @ b.xpos, WORLD @ b.xmat.reshape(3, 3))
        poses.update(self._station_poses)
        if self.dex.pen or self.dex.cube.active:
            self._hidden = None
            poses.update(self.dex.poses(self))
            return self.pack_poses(poses)
        # Inactive pen and puzzle have fixed hidden transforms. Keep their
        # packed slots until entering precision mode, and batch both hands.
        if self._hidden is None:
            tail = {"pen": (np.array([0.0, 0.0, -3.0]), np.eye(3))} | self.dex.cube.poses()
            self._hidden = self.pack_poses(tail)
        links = self.pack_poses(poses)
        ids = self._hand_bodies
        out = np.empty((len(links) + len(ids) + len(self._hidden), 12), dtype="<f4")
        out[: len(links)] = links
        out[-len(self._hidden) :] = self._hidden
        hands = out[len(links) : len(links) + len(ids)]
        hands[:, :3] = (self.d.xpos[ids] @ WORLD.T + ORIGIN) * [100, -100, 100]
        rot = WORLD @ self.d.xmat[ids].reshape(-1, 3, 3)
        hands[:, 3:] = (MIRROR @ rot.transpose(0, 2, 1) @ MIRROR).reshape(-1, 9)
        return out

    def position(self, key):
        return self.physical.position(key)

    def occupant(self, target, positions=None):
        xy = STATIONS[target][:2]
        for key, item in ITEMS.items():
            if self.world.objects[key].damage:
                continue
            p = self.position(key) if positions is None else positions[key]
            if p[2] < item.height / 2 + 3 and abs(p[0] - xy[0]) < 56 and abs(p[1] - xy[1]) < 56:
                return key
        for key in self.world.changed:
            obj = self.world.objects[key]
            if (
                key in self.scene.props
                and not obj.damage
                and obj.base[2] < 4
                and np.max(abs(obj.base[:2] - xy)) < 56
            ):
                return key
        return None

    def objects(self, only=None, *, mechanisms=None):
        rows = [
            {
                "id": "shirt",
                "name": "棉质 T 恤",
                "role": "cloth",
                "description": "可抓取和折叠的柔性网格。",
                "held": self.shirt.attached,
                "active": self.fabric,
            }
        ]
        positions = {key: self.position(key) for key in ITEMS}
        for key, item in ITEMS.items():
            rows.append(
                {
                    "id": key,
                    "name": item.name,
                    "role": "movable",
                    "active": not (self.fabric or self.dex.mode),
                    "in_bin": self.in_bin(key),
                    "description": item.description,
                    "position_mm": positions[key].round(1).tolist(),
                    "home_mm": self.homes[key].tolist(),
                    "height_mm": item.height,
                    "grasp_z_mm": item.grasp,
                    "held": self.held == key,
                }
            )
        for key, p in STATIONS.items():
            rows.append(
                {
                    "id": key,
                    "name": STATION_NAMES[key],
                    "role": "target",
                    "description": {
                        "station_a": "112 × 112 mm 定位区，可放置一件物品。",
                        "station_b": "物品稳定后，对支撑力采样 0.5 秒，计算质量。",
                        "station_c": "用 525 nm 模拟光束测量透光率。",
                    }[key],
                    "position_mm": p.tolist(),
                    "occupied_by": self.occupant(key, positions),
                }
            )
        # Static objects are shared until layout changes. Live rows are copied
        # before merging per-frame positions, occupancy and instrument state.
        if only:
            catalog = {row["id"]: row for row in self.world.catalog(only)}
        else:
            if self._catalog_version != self.scene_revision:
                self._catalog = {row["id"]: row for row in self.world.catalog()}
                self._catalog_version = self.scene_revision
            catalog = self._catalog.copy()
            for key in ("pen", "puzzle", "shirt", *ITEMS, *STATIONS):
                catalog[key] = catalog[key].copy()
            for key in self.world.changed | {
                k for k in self.world.attached if self.world.objects[k].parent in self.world.changed
            }:
                catalog[key] = self.world.catalog(key)[0]
        for key, ops in (("pen", ["spin"]), ("puzzle", ["twist", "scramble"])):
            if key in catalog:
                catalog[key].update(
                    active=self.dex.mode == key,
                    actions=ops,
                    state="就绪" if self.dex.mode == key else "可切换",
                )
        for row in rows:
            if row["id"] in catalog:
                catalog[row["id"]].update(row)
        if not only or only in STATION:
            live = self.physical.catalog(
                mechanisms if mechanisms is not None else self.mechanisms.observe(self), self.held
            )
            if only:
                return [live[only]]
            catalog.update(live)
        return list(catalog.values())

    def in_bin(self, key):
        x, y, z = self.position(key)
        return bool(abs(x) < 210 and -765 < y < -455 and -750 < z < -275)

    def telemetry(self):
        cube = self.dex.cube
        if not cube.active:
            return self.dex.telemetry(self)
        # Stickers only change on a discrete layer commit. Contact and angle
        # telemetry still come from the current tick.
        key = (cube.coords.tobytes(), cube.rot.tobytes())
        if key != self._cube_key:
            self._cube_faces = cube.state()["facelets"]
            self._cube_key = key
        hands = self.hand_state()["hands"]
        hands["right"]["force_n"] = cube.force_n.copy()
        return {
            "hands": hands,
            "dex": {
                "mode": "puzzle",
                "facelets": self._cube_faces,
                "is_solved": not cube.angle
                and all(s == f * 9 for f, s in self._cube_faces.items()),
                "history": cube.history.copy(),
                "events": cube.events.copy(),
                "contacts": cube.contacts,
                "fingertip_force_n": cube.force_n.copy(),
                "torque_nm": round(float(cube.torque), 5),
                "layer_angle_deg": round(float(np.degrees(cube.angle)), 2),
            },
        }

    def handoff_state(self, grasp=None):
        g = grasp if grasp is not None else self.grasp()
        weight = (
            self.m.body_mass[self.physical.entities[self.held].body_ids[0]]
            * np.linalg.norm(self.m.opt.gravity)
            if self.held in self.physical.entities
            else 0.0
        )
        data = {
            "owners": g.owners,
            "phase": g.transfer_phase,
            "revision": g.revision,
            "release_permitted": False,
        }
        for arm in ("left", "right"):
            t = self.touch[arm]
            data[arm] = {
                "contacts": int(np.count_nonzero(t.force > 0.05)),
                "support_ratio": float(t.support / weight)
                if weight and t.key == self.held
                else 0.0,
                "slip_risk": float(t.risk),
            }
        if self.handoff is not None:
            data.update(self.handoff.state())
        return data

    def palm_hold_state(self):
        for side in ("left", "right"):
            mc = self.m.body(f"{side}_hand_C_MC").id
            if self.d.xmat[mc, 6] <= 0.55:
                continue
            for key, entity in self.physical.entities.items():
                if key == self.held or entity.kind != "free":
                    continue
                pts, fz = self.collision.hand_support_force(self, side, key)
                if pts > 0 and fz >= 0.35:
                    return {
                        "arm": side,
                        "object": key,
                        "contacts": pts,
                        "support_n": round(fz, 2),
                        "position_mm": self.position(key).round(1).tolist(),
                    }
        return None

    def state(self, *, grasp=None):
        return {
            "handoff": self.handoff_state(grasp),
            "palm_hold": self.palm_hold_state(),
            "grasp_revision": self.gripper.revision,
            "mechanisms": self.mechanisms.observe(self),
            "drawer_inspected": self.inspected_drawer is not None,
            "primitive": self.primitive.stage,
            "failure":self.error,
            "support": "left" if self.support is not None else None,
            "contact_result": self.primitive.last.copy(),
            "active_contacts": self.scene_physics.contact_summary(),
            "nearby_geometry": self.scene_physics.describe_nearby(self),
            "mechanism_revision": self.mechanisms.mechanism_revision,
            "contact_revision": self.contacts.contact_revision,
            "tcp_mm": self.tcp.round(1).tolist(),
            "arm_channels": self.skills.arm_state(),
            "left_orientation_deg": self.wbc.pose(self, "left")[3:].round(2).tolist(),
            "gap_mm": round(float(self.gap), 1),
            "held": "shirt" if self.shirt.attached else self.held or self.world.carried,
            **self.mobility_state(),
            **self.motion_state(),
            **self.telemetry(),
            **self.body_state(),
            "workspace": self.dex.mode or ("cloth" if self.fabric else "wet"),
            "last_throw": self.last_throw,
            "finger_push_mm": self.world.pushed.copy(),
            "damaged": [key for key in self.world.changed if self.world.objects[key].damage],
            "finger_contacts": self.contact_count,
            "grasp_strategy": self.gripper.strategy,
            "grasp_phase": self.gripper.phase,
            "grasp_arm": self.gripper.side if self.held else None,
            "pad_contacts": self.contact_count,
            "jaw_open": self.jaw == OPEN,
            "busy": self.busy,
            "status": self.status,
            "measuring": self.measuring,
            "step_index": self.step_index,
            "results": self.results.copy(),
            "homes_mm": {key: p.tolist() for key, p in self.homes.items()},
        }

    def start(self, plan, *, source=None):
        if self.busy or self.recovery_required:
            raise ValueError("请先停止当前任务或重置魔方")
        try:
            for step in plan:
                self.guard.check(step)
        except (ValueError, KeyError, TypeError) as exc:
            self._fail(str(exc))
            return
        self.route_points = []
        self.route_index = 0
        self.busy = True
        self.error = None
        self.world.pushed.clear()
        self.skills.redirected = False
        self.trim = False
        self._source = source
        self.single = len(plan) == 1
        self._plan = self._sequence(plan)
        self._next()

    def stop(self):
        self.request_halt(HaltRequest(self.epoch + 1, HaltReason.STOP))

    def _fail(self, reason):
        if self.dex.pen and self.dex.pen.lost:
            self.emit("grasp_lost", object="pen")
        interrupted = self.primitive.running
        self._clear_motion()
        if interrupted:
            self.primitive.enter("Blocked" if "力" in reason or "Blocked" in reason else "Fault")
        self.busy = False
        self.error = self.status = reason
        self.phase = State.FAULT
        if self.action:
            self.emit("action_failed", action=self.action, reason=reason, state=self.state())
        self.action = None
        self.emit("fault", reason=reason)

    def _next(self):
        try:
            action = next(self._plan)
            if action is None:
                # A measurement yields once per physics tick while the servos hold still.
                return
            self.guard.check(action, internal=True)
            if (
                action["op"] == "body"
                and any(k in action for k in ("head_pitch", "head_yaw"))
                and self.skills.head
            ):
                raise ValueError("头部控制通道忙")
            self.forecast_motion(action)
            if "arm" in action and action["op"] in ("move", "reach", "track"):
                self.active = self.skills.planned_arm(action)
            elif action["op"] == "hand":
                self.active = self.hand_action(action)
            elif action["op"] == "body" or action.get("arm") == "left":
                self.active = self.body_action(action)
            else:
                self.command(action)
        except StopIteration:
            if self.pending_halt:
                self._clear_motion()
                self._halted()
                return
            self.phase = State.COMPLETED
            self._plan = None
            self.busy = False
            palm = self.palm_hold_state()
            self.status = (
                "已夹持" + self.scene.objects[self.world.carried]["name"]
                if self.world.carried
                else "已夹持衣物"
                if self.shirt.attached
                else f"已夹持{self.physical.entities[self.held].name}"
                if self.held
                else f"{'左手掌' if palm['arm'] == 'left' else '右手掌'}已托住{self.physical.entities[palm['object']].name}"
                if palm
                else "已完成"
            )
            self.apply_staged()
        except ValueError as e:
            self._fail(str(e))

    def precision(self, mode, seed=None, pen=None):
        self._workspace(False, mode, seed, pen)

    def workspace(self, cloth):
        self._workspace(cloth, None)

    def _workspace(self, cloth, precision, seed=None, pen=None):
        if self.fabric == cloth and self.dex.mode == precision:
            return
        if self.held or self.world.carried or self.shirt.attached:
            raise ValueError("请先松开手里的物体再切换台面")
        if not (self.fabric or self.dex.mode):
            self.saved_objects = {}
            for i, item in enumerate(ITEMS.values()):
                group = self.jmap.free_body(item.body)
                self.saved_objects[item.body] = self.d.qpos[group.qpos]
                self.d.qpos[group.qpos[:3]] = [2 + i * 0.2, 1.0, -0.75]
        for item in ITEMS.values():
            group = self.jmap.free_body(item.body)
            if not (cloth or precision):
                self.d.qpos[group.qpos] = self.saved_objects[item.body]
            self.d.qvel[group.qvel] = 0.0
        self.m.geom_contype[self.tray.geom] = 0 if cloth or precision else 1
        self.m.geom_conaffinity[self.tray.geom] = 0 if cloth or precision else 3
        self.fabric = cloth
        self.dex.prepare(precision, seed, pen)
        self.world.precision = precision
        mj.mj_forward(self.m, self.d)

    def _cloth_task(self, step):
        self.workspace(True)
        op = step["op"]
        if op == "unfold":
            self.status = "铺平衣物"
            yield {"op": "open"}
            self.shirt = Garment()
            yield {"op": "wait", "seconds": 0.25}
            return
        if op == "drop":
            self.status = "松开衣物"
            yield {"op": "open"}
            yield {"op": "wait", "seconds": 0.4}
            return
        if op not in ("fold", "pick"):
            raise ValueError("衣物可用夹爪移动、夹起、松开和折叠")
        part = step.get("part") or "all"
        folds = (
            ["left", "right", "bottom"]
            if part == "all" and op == "fold"
            else ["left" if part == "all" else part]
        )
        for fold in folds:
            section = {"left": "左袖", "right": "右袖", "bottom": "下摆"}[fold]
            self.status = "对准" + section
            yield {"op": "open"}
            if self.p[2] < 110:
                yield move(*self.p[:2], 110)
            path = self.shirt.fold_path(fold)
            yield move(*path[0][:2], 110)
            yield move(*path[0])
            self.status = "夹取" + section
            yield {"op": "grip", "gap": 3}
            if not self.shirt.attached:
                raise ValueError("未捏住布面，请调整抓取位置")
            if op == "pick":
                yield move(*path[0][:2], 130)
                return
            self.status = "折叠" + section
            for point in path[1:]:
                yield {**move(*point), "duration": 0.29}
            self.status = "松开" + section
            yield {"op": "open"}
            yield move(*path[-1][:2], 110)

    def _single(self, plan):
        from primitives import handles

        for step in plan:
            op = self._task = step["op"]
            key = step.get("object")
            if handles(self, step):
                yield from self.primitive.run(step)
                continue
            if key in STATION and op not in ("navigate", "inspect"):
                raise ValueError("该物体由真实接触驱动")
            self.world.push_targets = []
            if op == "handoff":
                from bimanual import HandoffSkill

                if self.handoff is None:
                    if (
                        self.held != key
                        or self.gripper.side != step["from"]
                        or not self.grasp().stable
                    ):
                        raise ValueError("交出手尚未稳定持有指定物体")
                    self.handoff = HandoffSkill(self, step)
                yield from self.handoff.run()
                if self.received is not self.handoff:
                    raise ValueError("交接未完成，保持当前夹持")
                self.handoff = None
                continue
            if op in ("transfer", "place") and step.get("target") in (
                "left_palm",
                "right_palm",
                "g1_left",
                "g1_right",
            ):
                from bimanual import place_in_palm

                yield from place_in_palm(self, key, step["target"])
                continue
            if self.received and (
                op in ("place", "transfer", "return")
                or op == "open"
                and step.get("arm", self.gripper.side) == self.gripper.side
            ):
                if key and key != self.held:
                    raise ValueError("接收手持有的物体与命令不符")
                if op == "transfer" and step["target"] not in (*STATIONS, TRAY):
                    raise ValueError("目标无法承托，保持夹持")
                if (
                    op == "transfer"
                    and step["target"] in STATIONS
                    and self.occupant(step["target"]) not in (None, key)
                ):
                    raise ValueError("目标已被占用，保持夹持")
                yield from self.received.place(step)
                continue
            if (
                self.held
                and self.gripper.side == "left"
                and op
                in (
                    "transfer",
                    "return",
                    "throw",
                    "drop",
                    "place",
                    "weigh",
                    "optical",
                )
            ):
                raise ValueError("左手持物，请先使用左手释放")
            if (
                self.received
                and op in ("reach", "move")
                and step.get("arm", "right") == self.gripper.side
            ):
                side = self.gripper.side
                current = self.wbc.pose(self, side)
                yield {**dict(zip(("roll", "pitch", "yaw"), current[3:])), **step, "arm": side}
                continue
            if op in ("reach", "track"):
                data = step.copy()
                if op == "track":
                    point = self.guard.release.target(step.get("target_id"))
                    if "delta_position_mm" in step:
                        point += np.array(step["delta_position_mm"])
                    if step.get("target_id") == TRAY:
                        self.guard.release.required = True
                    data.update(zip("xyz", point))
                self.status = "在线到达"
                yield data
                continue
            if op == "transfer" and step.get("target") in STATIONS:
                self.guard.release.required = False
            if op == "request_release":
                if step.get("target_id") != TRAY:
                    raise ValueError("未指定跟踪托盘")
                self.guard.release.required = True
                yield {"op": "open", "arm": step.get("arm", "right")}
                continue
            if op == "transfer" and step.get("target") == TRAY:
                if not self.held or key != self.held:
                    raise ValueError("请先夹持目标")
                dest = self.guard.release.target(TRAY)
                self.guard.release.required = True
                yield from self._place(key, None, np.array([*dest[:2], TOP - 1.25]))
                continue
            if op == "transfer" and (
                step.get("target") == "measuring_set"
                or (
                    step.get("target") in STATIONS
                    and self.occupant(step["target"]) not in (None, key)
                )
            ):
                raise ValueError("目标无法承托或已被占用，保持夹持")
            if op == "hand_posture":
                from hand_postures import posture_angles_deg

                side = step.get("arm", "right")
                angles = posture_angles_deg(step.get("posture"), step.get("strength", 1.0))
                self.world.begin_sweep(self, side)
                self.status = f"切换手型({step.get('posture')})"
                yield {
                    "op": "hand",
                    "arm": side,
                    "angles": angles,
                    "duration": step.get("duration", 0.32),
                }
                continue
            if op in ("move", "hand", "joints"):
                self.world.begin_sweep(self, step.get("arm") or "right")
            if op in ("spin", "twist", "scramble"):
                yield from self.dex.act(self, step)
                continue
            if self.dex.mode and op != "wait":
                self.workspace(False)
            if op in ("interact", "navigate", "drive"):
                yield from self.room_task(step)
            elif key and self.world.objects[key].damage:
                raise ValueError("该物体已损坏，先修复后再操作")
            elif key == "shirt":
                yield from self.park()
                yield from self._cloth_task(step)
            elif key and key not in ITEMS:
                yield from self.room_task(step)
            elif op in ("pick", "transfer", "return", "weigh", "optical", "throw", "drop", "place"):
                if self.world.carried:
                    raise ValueError("请先松开夹持物")
                if op != "drop" and np.linalg.norm(self.body_axes[:5] - [0, 0, 0, 300, 0]) > 0.1:
                    yield from self.park()
                self.workspace(False)
                if self.held and self.held != key:
                    raise ValueError(
                        f"当前夹持{self.physical.entities[self.held].name}，需要先松手"
                    )
                if op == "pick":
                    yield from self._pick(key)
                elif op in INSTRUMENTS:
                    yield from self._place(key, INSTRUMENTS[op])
                    yield from self._measure(key, op)
                elif op == "throw" or step.get("target") == "bin":
                    if not self.held:
                        yield from self._pick(key)
                    self.last_throw = None
                    yield from self.free_throw(step)
                    self.last_throw = {
                        "object": key,
                        "in_bin": self.in_bin(key),
                        "position_mm": self.position(key).round(1).tolist(),
                    }
                elif op == "drop":
                    if not self.held:
                        yield from self._pick(key)
                    self.status = "自由落下"
                    yield {"op": "open"}
                    yield {"op": "wait", "seconds": 0.85}
                elif op == "place":
                    yield from self._place(
                        key, None, np.array([step["x"], step["y"], step.get("z") or 0.0])
                    )
                elif op == "return":
                    yield from self._place(key, None)
                else:
                    yield from self._place(key, step["target"])
            elif op == "home":
                yield from self.park()
                self.status = "返回初始位姿"
                yield move(*HOME)
            else:
                self.status = {
                    "hand": "手指独立控制",
                    "open": "张开夹爪",
                    "close": "闭合夹爪",
                    "move": "移动夹爪",
                    "grip": "调节开度",
                    "joints": "关节运动",
                    "body": "调整机身",
                    "wait": "等待",
                }[op]
                yield step
                if op in ("open", "grip") and not self.fabric:
                    yield {"op": "wait", "seconds": 0.48}

    def _pick(self, key):
        side = self.action.get("arm", "right") if self.action else "right"
        yield from self._pick_for_arm(key, side)

    def _pick_for_arm(self, key, side):
        item = ITEMS[key]
        if self.held == key:
            return
        vision_only = self.perception_mode == PerceptionMode.SIM_VISION
        perceived = self.action.get("perceived_mm") if self.action else None
        if vision_only and perceived is None:
            raise ValueError("SIM_VISION: 禁止读取真值坐标，请提供视觉估计位姿")
        if not vision_only and self.bodies[key].xmat[8] < 0.995:
            raise ValueError(f"{item.name}倾倒，无法垂直夹取")
        self.status = f"夹取{item.name}"
        self.collision.allow(self, side, key)
        self.active = self.gripper.pick(
            key,
            side,
            self.action.get("strategy") if self.action else None,
            item.grasp + 6,
            CLEAR,
            perceived_mm=perceived,
        )
        try:
            yield None
        finally:
            self.collision.allow(self, side, None)
        if vision_only:
            if self.held != key or not self.grasp().stable:
                raise ValueError("SIM_VISION: 未能经触觉确认稳定抬升物品")
        elif self.held != key or self.position(key)[2] < item.height / 2 + 70:
            raise ValueError("未能稳定抬升物品")

    def _at_rest(self, key, xy):
        body = self.bodies[key]
        p = self.position(key)
        return (
            abs(p[2] - ITEMS[key].height / 2) < 1.5
            and np.linalg.norm(p[:2] - xy) < 15.0
            and body.xmat[8] > 0.992
            and np.linalg.norm(body.cvel[3:]) < 0.008
        )

    def _place(self, key, target, custom=None):
        if target in STATIONS and self.world.objects[target].damage:
            raise ValueError("放置区已损坏，请先修复")
        if target is not None and target not in STATIONS:
            raise ValueError("请指定 A、B、C 区")
        destination = (self.homes[key] if target is None else STATIONS[target])[:2]
        station = STATION_NAMES.get(target, "原位")
        item = ITEMS[key]
        if custom is not None:
            destination = custom[:2]
            station = "指定位置"
        if target in STATIONS and self.occupant(target) not in (None, key):
            raise ValueError(f"{station}已有物品")
        for other, obstacle in ITEMS.items():
            if (
                custom is None
                and not self.world.objects[other].damage
                and other != key
                and np.max(abs(self.position(other)[:2] - destination)) < 56
            ):
                raise ValueError(f"{station}已有{obstacle.name}")
        if custom is None and not self.held and self._at_rest(key, destination):
            if self.p[2] < CLEAR:
                self.status = "撤离夹爪"
                if self.jaw != OPEN:
                    yield {"op": "open"}
                yield move(*self.p[:2], CLEAR)
            return
        yield from self._pick(key)
        # Compensate for measured slip, including the height offset of the bottle.
        self.status = f"搬运至{station}"
        xy = destination + self.tcp[:2] - self.position(key)[:2]
        if np.linalg.norm(self.p[:2] - xy) > 0.5:
            yield move(*xy, CLEAR)
        else:
            xy = self.p[:2].copy()
        self.status = f"放置{item.name}"
        z = self.tcp[2] - self.position(key)[2] + item.height / 2 + 1
        if custom is not None:
            z += custom[2]
        # Recenter just above the support before a slow terminal descent.
        yield move(*xy, z + 13)
        xy = destination + self.tcp[:2] - self.position(key)[:2]
        yield {**move(*xy, z), "duration": 0.56}
        if custom is None:
            # A leaning vessel settles onto its bottom edge. Centre the load
            # before unloading, keeping the actual fingertip contacts.
            delta = destination - self.position(key)[:2]
            if 1.0 < np.linalg.norm(delta) < 22.0:
                xy = xy + delta
                yield {**move(*xy, z), "duration": 0.30}
        yield {"op": "open"}
        self.status = "撤离夹爪"
        yield move(*xy, max(z, CLEAR))
        yield {"op": "wait", "seconds": 0.24}
        if custom is None and not self._at_rest(key, destination):
            raise ValueError(f"{item.name}未稳定放入{station}")

    def _normal_force(self, key):
        # Project the signed contact force onto the bench normal. The wrench acts
        # on geom 2, and multi-contact cylinders can have opposing local normals.
        table = self.m.geom("table").id
        wrench = np.empty(6)
        load = 0.0
        for i, contact in enumerate(self.d.contact):
            a, b = contact.geom
            if table in (a, b) and self._geom_item.get(b if a == table else a) == key:
                mj.mj_contactForce(self.m, self.d, i, wrench)
                vertical = wrench[:3] @ contact.frame[2::3]
                load += vertical if a == table else -vertical
        return load

    def _beam_path(self, key):
        # Opposed rays locate the front and rear interfaces of the sample across the 30 mm slot detector.
        pos_y = float(self.position(key)[1])
        station_c = STATIONS["station_c"]
        beam_y = pos_y if abs(pos_y - float(station_c[1])) < 15.0 else float(station_c[1])
        center = np.array([float(station_c[0]), beam_y, 26.0]) * 0.001
        hit = np.empty(1, dtype=np.int32)
        distance = 0.100
        for direction in (1.0, -1.0):
            ray = np.array([direction, 0.0, 0.0])
            gap = mj.mj_ray(self.m, self.d, center - 0.05 * ray, ray, None, True, -1, hit)
            if gap < 0 or self._geom_item.get(hit[0]) != key:
                raise ValueError("光路未对准待测物，请重新放置")
            distance -= gap
        if distance <= 0:
            raise ValueError("样品未穿过检测光路")
        return distance * 1000

    def _measure(self, key, op):
        station = INSTRUMENTS[op]
        self.measuring = op
        self.status = "天平采样中" if op == "weigh" else "测量透光率"
        count = round(0.5 / self.m.opt.timestep)
        readings = np.empty(count)
        sample = self._normal_force if op == "weigh" else self._beam_path
        for i in range(count):
            yield None
            if not self._at_rest(key, STATIONS[station][:2]) or self.held:
                raise ValueError("样品未稳定放置，测量已停止")
            readings[i] = sample(key)
        self.measuring = None
        result = {
            "object": key,
            "op": op,
            "station": station,
            "samples": count,
            "duration_s": count * self.m.opt.timestep,
        }
        if op == "weigh":
            force = float(readings.mean())
            if force <= 0:
                raise ValueError("天平未检测到接触力")
            mass = force * 1000 / float(np.linalg.norm(self.m.opt.gravity))
            result.update(value=round(mass, 2), unit="g", force_n=round(force, 6))
        else:
            source = 1.0
            received = (
                0.0
                if key == "cube"
                else source * float(np.exp(-ATTENUATION[key] * readings).mean())
            )
            result.update(
                value=round(100 * received / source, 2),
                unit="%",
                wavelength_nm=525,
                path_mm=round(float(readings.mean()), 3),
                source_mw=source,
                received_mw=round(received, 6),
            )
        self.results.append(result)
        self.emit("measurement", result=result.copy())

    def _contacts(self):
        self.touch.update(self)
        if self.handoff is not None:
            self.handoff.feedback()
        else:
            self.gripper.feedback()
        if not self.held:
            self.received = None

    def steer(self, command):
        return self.skills.update(command)

    def observe_target(self, observation):
        return self.guard.release.observe(observation)

    def step_control(self):
        if self.paused:
            return
        self.seq += 1
        if self.phase == State.COMPLETED:
            self.phase = State.HOLDING if self.grasp().object_id else State.READY
        old_body = self.body_axes
        np.copyto(self._old_ctrl, self.d.ctrl)
        try:
            self.tray.step()
            self.drive()
            self.tray.update(self)
            self.contacts.update(self)
            scene_hits = self.scene_physics.step(self, inject_wrenches=False)
            if scene_hits:
                seen = frozenset(hit.object_id for hit in scene_hits)
                for obj_id in seen - self._last_scene_contact_objects:
                    top = max((h for h in scene_hits if h.object_id == obj_id), key=lambda h: h.normal_n)
                    self.emit(
                        "scene_contact",
                        object=obj_id,
                        arm=top.arm,
                        finger=top.finger,
                        peak_n=round(float(top.normal_n), 3),
                        state_value=round(float(top.state_value), 3),
                    )
                self._last_scene_contact_objects = seen
            elif self._last_scene_contact_objects:
                self._last_scene_contact_objects = frozenset()
            if self.support is not None:
                self.primitive.monitor_support()
            if self.collision.allowed:
                self.collision.validate_contacts(self)
            if self.mechanisms.update(self):
                if self.inspected_drawer is not None and abs(self.mechanisms.drawer.qpos[0]-self.inspected_drawer)>.005:self.inspected_drawer=None
                self.update_obstacles()
            np.subtract(self.body_axes, old_body, out=self._delta_body)
            np.subtract(self.d.ctrl, self._old_ctrl, out=self._delta_ctrl)
            if self.fabric:
                self.cloth_ticks += 1
                if self.cloth_ticks == 4:
                    self.shirt.step_hand(4 * self.m.opt.timestep, self.hands["right"])
                    self.cloth_ticks = 0
            pen = self.dex.pen
            if pen and not pen.lost and not (self.busy and self._task == "spin"):
                pen.step()
                if pen.lost:
                    self._fail("笔已脱手")
            self.world.advance(self)
            if self.expected and (
                self.world.pushed
                or self.world.moving
                or self._lost
                or self.contact_count
                and not self.held
            ):
                self.expected = None
                self.discard_candidate("接触或场景发生变化")
            self._contacts()
            if not self.held and not self.world.carried:
                self.guard.release.required = False
            if self._throw_tracking:
                key, until = self._throw_tracking
                if self.seq >= until:
                    pos = self.world.position(key) if key not in self.bodies else self.position(key)
                    self.last_throw = {
                        "object": key,
                        "position_mm": pos.tolist(),
                        "in_bin": bool(
                            abs(pos[0]) < 210 and -765 < pos[1] < -455 and -750 < pos[2] < -275
                        ),
                    }
                    self._throw_tracking = None
            if self.busy and not self.active:
                if self.phase == State.BRAKING:
                    self._halted()
                else:
                    self._next()
        except ValueError as exc:
            # Do not leave an infeasible position demand on the arm servos.
            for arm in self.jmap.arms.values():
                self.d.ctrl[arm.arm.ctrl] = self.d.qpos[arm.arm.qpos]
            self._fail(str(exc))

    def advance(self, ticks):
        for _ in range(ticks):
            self.step_control()
