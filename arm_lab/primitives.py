"""Contact-driven dry station skills. All commands use actuator references."""

import mujoco as mj
import numpy as np
from articulated import CART, DOOR, DRAWER
from collision_guard import ContactPermission
from compliant_control import Admittance
from contact_planner import (
    CONTAINERS,
    MECHANISMS,
    OPS,
    TOOLS,
    blend,
    dock,
    finger,
    servo,
)
from free_motion import _smooth
from g1 import rz
from grasp_controller import CONFIG, synergy
from mechanism_observer import contents, load, support_force, weight
from physical_world import STATION

FREE_OPS = ("approach_contact", "compliant_move", "apply_wrench", "bimanual_move", "dual_reach")


def is_free_contact(a):
    op = a.get("op")
    if op in ("bimanual_move", "dual_reach"):
        return True
    if op not in FREE_OPS:
        return False
    key = a.get("object")
    return (
        key is None
        or (key not in MECHANISMS and key not in STATION)
        or a.get("arm") == "left"
        or bool(a.get("free_pose"))
    )


def _is_num(value):
    return type(value) in (int, float, np.float64, np.float32) and bool(np.isfinite(value))


def _check_vec3(value, nonzero=False):
    x = np.asarray(value, dtype=float)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError("无效向量")
    if nonzero and np.linalg.norm(x) < 1e-8:
        raise ValueError("方向无效")
    return x


def _validate_free_contact(c, a):
    op = a["op"]
    if c.dex.mode or c.fabric:
        raise ValueError("请返回实验台工作区")
    if a.get("arm", "right") not in ("left", "right"):
        raise ValueError("未知手臂")
    if "object" in a and a["object"] is not None and not isinstance(a["object"], str):
        raise ValueError("物理对象标识无效")
    if "free_pose" in a and not isinstance(a["free_pose"], bool):
        raise ValueError("free_pose 必须为布尔值")
    if "mobile_follow" in a and not isinstance(a["mobile_follow"], bool):
        raise ValueError("mobile_follow 必须为布尔值")
    for k in ("direction", "tangent", "delta_mm", "normal", "left_direction", "right_direction"):
        if k in a and a[k] is not None:
            _check_vec3(a[k], nonzero=True)
    for k in ("target_mm", "offset_mm"):
        if k in a:
            x = _check_vec3(a[k])
            if k == "offset_mm" and abs(x).max() > 80:
                raise ValueError("无效向量")

    if op == "approach_contact":
        if "direction" not in a and "target_mm" not in a:
            raise ValueError("需要探测方向或目标位置")
        if "max_distance_mm" in a and (
            not _is_num(a["max_distance_mm"]) or not 5 <= a["max_distance_mm"] <= 450
        ):
            raise ValueError("探测距离超出范围")
        if "speed_mm_s" in a and (not _is_num(a["speed_mm_s"]) or not 5 <= a["speed_mm_s"] <= 250):
            raise ValueError("速度超出范围")
        if "force_n" in a and (not _is_num(a["force_n"]) or not 0.1 <= a["force_n"] <= 20):
            raise ValueError("接触力超出范围")
        if "limit_n" in a and (not _is_num(a["limit_n"]) or not 1 <= a["limit_n"] <= 40):
            raise ValueError("力限超出范围")
    elif op == "compliant_move":
        if not any(k in a for k in ("direction", "tangent", "delta_mm")):
            raise ValueError("需要柔顺运动方向")
        if "distance_mm" in a and (
            not _is_num(a["distance_mm"]) or not 0 < abs(a["distance_mm"]) <= 450
        ):
            raise ValueError("运动距离超出范围")
        if "speed_mm_s" in a and (not _is_num(a["speed_mm_s"]) or not 5 <= a["speed_mm_s"] <= 250):
            raise ValueError("速度超出范围")
        if "force_n" in a and (not _is_num(a["force_n"]) or not 0 <= a["force_n"] <= 25):
            raise ValueError("预紧力超出范围")
        if "limit_n" in a and (not _is_num(a["limit_n"]) or not 0 < a["limit_n"] <= 40):
            raise ValueError("力限超出范围")
        if "stiffness" in a and (not _is_num(a["stiffness"]) or not 0 <= a["stiffness"] <= 5000):
            raise ValueError("刚度超出范围")
    elif op == "dual_reach":
        for k in ("left_x", "left_y", "left_z", "right_x", "right_y", "right_z"):
            if k not in a or not _is_num(a[k]) or abs(float(a[k])) > 5000.0:
                raise ValueError("双臂同步目标坐标无效")
        for k in ("left_roll", "left_pitch", "left_yaw", "right_roll", "right_pitch", "right_yaw"):
            if k in a and (not _is_num(a[k]) or abs(float(a[k])) > 720.0):
                raise ValueError("双臂同步姿态角无效")
        if "duration" in a and (not _is_num(a["duration"]) or not 0.05 <= float(a["duration"]) <= 20.0):
            raise ValueError("双臂同步时长超出范围")
        if "allow_contact" in a and not isinstance(a["allow_contact"], bool):
            raise ValueError("allow_contact 必须为布尔值")
        if "limit_n" in a and (not _is_num(a["limit_n"]) or not 0 < float(a["limit_n"]) <= 40.0):
            raise ValueError("力限超出范围")
    elif op == "apply_wrench":
        if "direction" not in a:
            raise ValueError("需要施力方向")
        if "force_n" in a and (not _is_num(a["force_n"]) or not 0.2 <= a["force_n"] <= 25):
            raise ValueError("施力超出范围")
        if "duration_s" in a and (
            not _is_num(a["duration_s"]) or not 0.05 <= a["duration_s"] <= 5.0
        ):
            raise ValueError("施力时长超出范围")
        if "limit_n" in a and (not _is_num(a["limit_n"]) or not 0 < a["limit_n"] <= 40):
            raise ValueError("力限超出范围")
        if "max_travel_mm" in a and (
            not _is_num(a["max_travel_mm"]) or not 1 <= a["max_travel_mm"] <= 450
        ):
            raise ValueError("最大行程超出范围")
    elif op == "bimanual_move":
        if not any(a.get(k) is not None for k in ("direction", "left_direction", "right_direction")):
            raise ValueError("双臂协同运动需要运动方向")
        for dk in ("distance_mm", "left_distance_mm", "right_distance_mm"):
            if dk in a and (not _is_num(a[dk]) or not 0 <= abs(a[dk]) <= 450):
                raise ValueError("双臂运动距离超出范围")
        if "speed_mm_s" in a and (not _is_num(a["speed_mm_s"]) or not 5 <= a["speed_mm_s"] <= 250):
            raise ValueError("速度超出范围")
        if "squeeze_n" in a and (not _is_num(a["squeeze_n"]) or not 0 <= a["squeeze_n"] <= 15):
            raise ValueError("对捏力超出范围")
        for fk in ("left_force_n", "right_force_n"):
            if fk in a and (not _is_num(a[fk]) or not -15 <= a[fk] <= 15):
                raise ValueError("双臂施力超出范围")
        if "limit_n" in a and (not _is_num(a["limit_n"]) or not 0 < a["limit_n"] <= 40):
            raise ValueError("力限超出范围")
        if "stiffness" in a and (not _is_num(a["stiffness"]) or not 0 <= a["stiffness"] <= 5000):
            raise ValueError("刚度超出范围")
    elif op == "dual_reach":
        for k in ("left_x", "left_y", "left_z", "right_x", "right_y", "right_z"):
            if k not in a or not _is_num(a[k]) or abs(float(a[k])) > 5000.0:
                raise ValueError("双臂同步目标坐标无效")
        for k in ("left_roll", "left_pitch", "left_yaw", "right_roll", "right_pitch", "right_yaw"):
            if k in a and (not _is_num(a[k]) or abs(float(a[k])) > 720.0):
                raise ValueError("双臂同步姿态角无效")
        if "duration" in a and (not _is_num(a["duration"]) or not 0.05 <= float(a["duration"]) <= 20.0):
            raise ValueError("双臂同步时长超出范围")
        if "allow_contact" in a and not isinstance(a["allow_contact"], bool):
            raise ValueError("allow_contact 必须为布尔值")
        if "limit_n" in a and (not _is_num(a["limit_n"]) or not 0 < float(a["limit_n"]) <= 40.0):
            raise ValueError("力限超出范围")


def validate(c, a):
    if is_free_contact(a):
        _validate_free_contact(c, a)
        return
    op = a["op"]
    key = a.get("object", c.held)
    if not isinstance(key, str) or ("part" in a and not isinstance(a["part"], str)):
        raise ValueError("需要物理对象和部件标识")
    if c.dex.mode or c.fabric:
        raise ValueError("请返回实验台工作区")
    if op in ("pick", "place", "return", "insert") and (
        key not in c.physical.entities or c.physical.entities[key].kind != "free"
    ):
        raise ValueError("需要自由刚体")
    if (
        op in ("approach_contact", "compliant_move", "apply_wrench")
        and key not in MECHANISMS
        and not (key in STATION and c.physical.entities[key].kind == "free")
    ):
        raise ValueError("目标没有标定的接触部件")
    if a.get("action") is not None and a["action"] not in ("open", "close", "release", "hold"):
        raise ValueError("未知机构操作")
    if "speed_mm_s" in a and (
        not isinstance(a["speed_mm_s"], (int, float)) or not 5 <= a["speed_mm_s"] <= 350
    ):
        raise ValueError("速度超出范围")
    if "force_n" in a and (not isinstance(a["force_n"], (int, float)) or a["force_n"] <= 0):
        raise ValueError("接触力必须为正")
    if "direction" in a and np.linalg.norm(np.asarray(a["direction"], float)) < 1e-8:
        raise ValueError("方向无效")
    if "torque_nm" in a and (key not in ("dial", DOOR) or op != "apply_wrench"):
        raise ValueError("力矩需要转轴")
    if a.get("target") == key:
        raise ValueError("不能放入自身")
    for field in ("x", "y", "z"):
        if field in a and (
            not isinstance(a[field], (int, float))
            or not np.isfinite(a[field])
            or abs(a[field]) > 5000
        ):
            raise ValueError("无效坐标")
    if key not in c.physical.entities:
        raise ValueError("未知物理目标")
    if a.get("arm", "right") not in ("left", "right"):
        raise ValueError("未知手臂")
    if op == "support":
        if key != DRAWER or a.get("arm", "left") != "left":
            raise ValueError("需要左手支撑抽屉")
    elif a.get("arm", "right") != "right":
        raise ValueError("该工位需要右手")
    if op == "slide" and a.get("distance_mm") == 0:
        raise ValueError("滑移距离不能为零")
    if op == "rotate" and a.get("angle_deg") == 0:
        raise ValueError("转动角度不能为零")
    if op == "slide" and key not in (CART, DRAWER):
        raise ValueError("需要滑轨")
    if op == "rotate" and key not in (DOOR, "dial"):
        raise ValueError("需要转轴")
    if op == "insert" and a.get("target") not in CONTAINERS:
        raise ValueError("需要容器")
    if op == "tool_use" and (key not in TOOLS or a.get("target") not in ("button", "cap_13")):
        raise ValueError("工具或目标无效")
    for k, bound in (
        ("force_n", 20),
        ("limit_n", 40),
        ("distance_mm", 300),
        ("angle_deg", 90),
        ("speed_mm_s", 350),
        ("torque_nm", 2),
    ):
        if k in a and (
            not isinstance(a[k], (int, float))
            or not np.isfinite(a[k])
            or abs(a[k]) > bound
            or k in ("limit_n", "speed_mm_s")
            and a[k] <= 0
        ):
            raise ValueError("原语参数超限")
    for k in ("offset_mm", "direction", "target_mm", "tangent", "perceived_mm"):
        if k in a:
            x = np.asarray(a[k], float)
            if (
                x.shape != (3,)
                or not np.isfinite(x).all()
                or (k == "offset_mm" and abs(x).max() > 80)
            ):
                raise ValueError("无效向量")


def handles(c, a):
    if a.get("target") in ("left_palm", "right_palm", "g1_left", "g1_right"):
        return False
    return (
        a.get("op") in OPS
        or a.get("op") in ("bimanual_move", "dual_reach")
        or (
            a.get("object") in STATION
            and a.get("op") in ("pick", "place", "navigate", "inspect", "return")
        )
        or (a.get("op") == "place" and c.held in STATION)
    )


class PrimitiveRuntime:
    def __init__(self, c):
        self.c = c
        self.stage = "Ready"
        self.running = False
        self.offset = np.zeros(3)
        self.last = {}
        self.home = {}
        self.pose = None
        self.tool_entry = None

    def enter(self, stage):
        self.stage = stage
        self.c.status = stage
        self.c.emit("primitive", stage=stage, object=self.key)

    def solve(self, pos, yaw=-90, roll=0, side="right"):
        return self.c.wbc.solve(self.c, side, np.array([*pos, roll, 0.0, yaw]))

    def go(self, start, end, n, yaw=-90, side="right", roll=0):
        for i in range(n):
            u = _smooth((i + 1) / n)
            p = start + (end - start) * u
            servo(self.c, self.solve(p, yaw, roll, side), side)
            yield None
        if side == "right":
            self.pose = end.copy()

    def run(self, a):
        c = self.c
        free = is_free_contact(a)
        arm = a.get("arm", "right")
        self.key = key = a.get("object") if free else a.get("object", c.held)
        self.op = op = a["op"]
        self.offset = np.array(a.get("offset_mm", [0, 0, 0]), float)
        self.correction = self.offset.copy()
        self.last = {"object": key, "op": op, "peak_n": 0.0}
        if free:
            self.last["arm"] = arm
        self.running = True
        self.enter("Acquire")
        try:
            self.enter("Plan")
            if free:
                if c.held and c.gripper.side == arm and not a.get("free_pose"):
                    raise ValueError("请保持持物并先完成放置")
                import free_contact

                if op == "approach_contact":
                    yield from free_contact.approach_contact(c, a)
                elif op == "compliant_move":
                    yield from free_contact.compliant_move(c, a)
                elif op == "apply_wrench":
                    yield from free_contact.apply_wrench(c, a)
                elif op == "bimanual_move":
                    yield from free_contact.bimanual_move(c, a)
                elif op == "dual_reach":
                    yield from free_contact.dual_reach(c, a)
            else:
                if c.held and op not in (
                    "support",
                    "tool_use",
                    "place",
                    "return",
                    "insert",
                    "inspect",
                ):
                    raise ValueError("请保持持物并先完成放置")
                if op == "navigate":
                    yield from dock(c, key)
                elif op == "inspect":
                    if key == DRAWER:
                        if c.mechanisms.drawer.qpos[0] < 0.240:
                            raise ValueError("Reobserve · 抽屉未充分打开")
                        c.inspected_drawer = float(c.mechanisms.drawer.qpos[0])
                    self.last["contents"] = contents(c, key)
                elif op == "pick":
                    yield from self.pick(key, perceived_mm=a.get("perceived_mm"))
                elif op in ("insert", "place", "return"):
                    yield from self.place(a)
                elif op == "tool_use":
                    from tool_control import use

                    yield from use(self, a)
                elif op == "support":
                    yield from self.support(a)
                elif key in MECHANISMS:
                    yield from self.mechanism(a)
                elif op in ("approach_contact", "apply_wrench", "compliant_move"):
                    yield from self.surface(a)
                else:
                    raise ValueError("需要接触机构")
            self.enter("Complete")
            if op not in ("navigate", "inspect") and a.get("action") != "release":
                c.emit("contact_verified", **self.last)
        except GeneratorExit:
            self.enter("Hold")
            raise
        except ValueError as exc:
            self.enter(
                next((x for x in ("Blocked", "LostContact", "Reobserve") if x in str(exc)), "Fault")
            )
            raise
        finally:
            self.running = False
            if free:
                c.wbc.reset(arm)
                c.collision.allow(c, arm, None)
            else:
                c.wbc.reset("right")
                c.collision.allow(c, "right", None)
            c.p = c.tcp.copy()

    def mechanism(self, a):
        c = self.c
        key = self.key
        yield from dock(c, key)
        m = c.mechanisms
        state = m.state()[key]
        part = MECHANISMS[key]
        origin = c.d.geom(part).xpos * 1000
        limit = a.get("limit_n", 20.0)
        closing = a.get("action") == "close" or a.get("distance_mm", 0) < 0
        distance = a.get("distance_mm", None)
        axis = np.array([1.0, 0, 0])
        if key == DRAWER:
            travel = state["position_mm"]
            if closing:
                distance = -travel
                start = origin + [65, -42, 35]
                delta = np.array([-travel - 19.0, 0, 0])
                axis = -axis
            else:
                distance = min(distance or 275, 285 - travel)
                start = origin + [3, -42, 35]
                delta = np.array([distance + 12, 0, 0])
            n = max(350, int(abs(distance) * 5))
            path = lambda u: start + u * delta
        elif key == CART:
            start = origin + [30.3, -108, 34]
            distance = distance or 150
            axis = np.array([0.0, 1, 0])
            n = 650
            path = lambda u: start + axis * (distance + 15) * u
        elif key == "button":
            axis = np.array([0.0, 0, -1])
            start = origin + [30, -42, 62.8]
            n = 180
            path = lambda u: start + axis * 20 * u
        elif key == DOOR:
            angle = np.radians(a.get("angle_deg", 20.0))
            if closing:
                angle = -np.radians(state["angle_deg"])
            if angle < 0:
                axis = -axis
            # Enter behind the actual pull for opening, in front for closing.
            contact = c.m.geom(part).pos * 1000 + (
                [-29.0, 0.0, 0.0] if angle >= 0 else [39.0, 0.0, 0.0]
            )
            n = max(600, int(2700 * abs(angle)))
            hinge = c.position(key)
            initial = np.radians(state["angle_deg"])
            path = lambda u: hinge + rz(initial + angle * u) @ contact + [30.3, -40.0, 34.0]
        else:
            angle = np.radians(a.get("angle_deg", 78.0))
            n = 650
            sign = 1 if angle >= 0 else -1
            axis = np.array([0.0, sign, 0])
            origin = c.position(key) + [30.3, -39.4, 62.0]
            path = lambda u: (
                origin
                + rz(np.radians(state["angle_deg"]) - sign * 1.08 + (angle + sign * 0.5) * u)
                @ [22.0, 0, 0]
            )
        if key == CART and (distance <= 0 or closing):
            raise ValueError("转运车仅允许向前推")
        self.enter("Approach")
        first = path(0) + self.offset
        above = first + [0, 0, 80]
        if key == DRAWER and closing and c.tcp[0] < -2450:
            via = np.array([-2390.0, -107.0, 153.0])
            yield from blend(c, self.solve(via), pose=finger(), minimum=500)
            yield from self.go(via, above, 450)
        elif key == DOOR and angle > 0:
            via = above + [120, 0, 0]
            yield from blend(c, self.solve(via), pose=finger())
            yield from self.go(via, above, 300)
        else:
            yield from blend(c, self.solve(above), pose=finger())
        yield from c._wait(0.12)
        self.enter("EstablishContact")
        adm = Admittance(axis, c.m.opt.timestep, limit)

        if a.get("speed_mm_s"):
            n = max(n, int(np.linalg.norm(path(1) - path(0)) * 1.875 / (0.002 * a["speed_mm_s"])))
        if "direction" in a:
            direction = np.asarray(a["direction"], float)
            if direction @ axis / np.linalg.norm(direction) < 0.95:
                raise ValueError("接触方向与机构不符")
        if key in (DRAWER, "button", DOOR):
            c.collision.authorize(
                c,
                ContactPermission(
                    "right",
                    ("right_index_DP", "right_index_elastomer"),
                    key,
                    part,
                    tuple(axis),
                    limit,
                    c.seq + n + 1000,
                ),
            )
        peak = 0.0
        pressure = 0.0
        lost = 0
        for i in range(301 + n + 80):
            u = _smooth(np.clip((i - 300) / n, 0, 1))
            self.offset += np.clip(self.correction - self.offset, -0.1, 0.1)
            p = path(u) + self.offset + [0, 0, 80 * (1 - _smooth(min(1, (i + 1) / 300)))]
            force, hit = load(c, key, "right", part)
            if hit:
                if key in ("dial", DOOR):
                    self.last["torque_nm"] = sum(
                        float(
                            np.cross((np.asarray(e.point_mm) - c.position(key)) * 0.001, e.force_n)[
                                2
                            ]
                            + e.torque_nm[2]
                        )
                        for g, h in c.contacts.hand_links(key, "right")
                        for e in [c.contacts._edge(g, h)]
                        if e.geom_b == part
                    )
                self.last["force_n"] = force.tolist()
                self.last["part"] = part
                self.last["peak_n"] = max(peak, float(np.linalg.norm(force)))
                if not peak:
                    self.enter("Execute")
                peak = max(peak, float(np.linalg.norm(force)))
                lost = 0
            elif peak:
                lost += 1
            if (
                lost > 50
                and u < 0.9
                and not (key == DOOR and m.door.qpos[0] - initial >= angle - 0.09)
            ):
                raise ValueError("LostContact · 接触中断")
            if self.op == "apply_wrench" and key in (DOOR, "dial"):
                r = (
                    (path(u) - origin) * 0.001
                    if key == "dial"
                    else c.d.geom(part).xpos - c.position(key) * 0.001
                )
                axis = np.cross([0.0, 0.0, 1.0], r)
                axis *= np.sign(angle) / max(1e-9, np.linalg.norm(axis))
            target = axis * a.get("force_n", 0.0)
            adm.step(np.zeros(3), force, target)
            if self.op == "apply_wrench" and hit:
                desired = a.get("force_n", 3.6)
                if "torque_nm" in a:
                    desired = force @ axis + (
                        abs(a["torque_nm"]) - np.sign(angle) * self.last["torque_nm"]
                    ) / (0.022 if key == "dial" else 0.555)
                pressure = np.clip(pressure + 0.002 * (desired - force @ axis), -3.0, 3.0)
            p = p + adm.delta * 1000 + pressure * axis
            if key == "button" and self.op in (
                "apply_wrench",
                "compliant_move",
                "approach_contact",
            ):
                c.wbc.step(c, {"right": np.array([*p, 0, 0, -90.0])}, c.body_axes)
            else:
                servo(c, self.solve(p))
            self.pose = p
            yield None
            if self.op == "approach_contact" and peak >= a.get("force_n", 0.1):
                break
        c.wbc.reset("right")
        self.enter("Verify")
        self.last["peak_n"] = peak
        actual = m.state()[key]
        self.last["observed"] = actual
        self.enter("Retreat")
        yield from self.go(p, p + [0, 0, 105], 320)
        yield from c._wait(0.22)
        if not peak or self.op == "approach_contact" and peak < a.get("force_n", 0.1):
            raise ValueError("LostContact · 无接触证据")
        if self.op == "approach_contact":
            return
        if key == "button":
            if m.activations != state["activations"] + 1 or m.pressed:
                raise ValueError("Blocked · 按钮未完成按压")
        elif key in (DRAWER, CART):
            shift = m.state()[key]["position_mm"] - state["position_mm"]
            if (
                abs(shift - distance) > max(12.0, abs(distance) * 0.2)
                or closing
                and abs(shift + travel) > 1
            ):
                raise ValueError(f"Blocked · 行程 {shift:.2f}")
        elif abs(actual["angle_deg"] - state["angle_deg"] - np.degrees(angle)) > 12:
            raise ValueError("Blocked · 旋转不足")

    def pick(self, key, perceived_mm=None):
        from perception_mode import PerceptionMode

        c = self.c
        vision_only = getattr(c, "perception_mode", PerceptionMode.SIM_TRUTH) == PerceptionMode.SIM_VISION
        if c.support is not None and key != "marker":
            raise ValueError("请先撤销左手支撑再切换工位")
        if c.held or c.world.carried:
            raise ValueError("先放下持物")
        if vision_only and perceived_mm is None:
            raise ValueError("SIM_VISION: 禁止读取真值坐标，请提供视觉估计位姿")
        if (
            key == "marker"
            and c.mechanisms.state()[DRAWER]["position_mm"] < 240
            and (perceived_mm[2] if perceived_mm is not None else c.position(key)[2]) < 0
        ):
            raise ValueError("Reobserve · 抽屉开度不足")
        if c.support is None:
            yield from dock(c, key)
        gap, z, yaw = CONFIG["dry"][key if key in CONFIG["dry"] else key.split("_")[0]]
        g = c.gripper
        g.side = "right"
        g.strategy = "wrap" if key == "dish_10" else "tripod"
        g.profile = CONFIG["profiles"][g.strategy] | {"gap": gap, "reserve": 0.015}
        g.cooldown = 0
        g.boost = 0.0
        g.normal = None
        c.releasing = False
        hand = c.hands["right"]
        opened, closed = synergy(g.profile)
        self.enter("Approach")
        origin = np.asarray(perceived_mm, float) if perceived_mm is not None else c.position(key)
        self.home[key] = origin.copy()
        self.tool_entry = None
        floor = -158.5 if key == "marker" and origin[2] < 0 else 127.5
        goal = np.array([*origin[:2], floor + z])
        top = goal.copy()
        top[2] = 210 if key == "marker" else 230
        if key.startswith("cylinder"):
            top[2] = 265
        self.yaw = yaw
        c.collision.allow(c, "right", key)
        qtop = self.solve(top, yaw)
        lift = float(c.body_axes[3])
        if key != "marker":
            yield {"op": "body", "lift": 550.0}
        yield from blend(c, qtop, pose=opened, minimum=430)
        if key != "marker":
            yield {"op": "body", "lift": lift}
        yield from c._wait(0.10)
        self.enter("EstablishContact")
        yield from self.go(top, goal, 550 if key == "marker" else 360, yaw)
        yield from c._wait(0.06)
        for i in range(210):
            hand.ctrl = opened + _smooth((i + 1) / 210) * (closed - opened)
            yield None
        yield from c._wait(0.12)
        t = c.touch["right"]
        if t.key != key or not t.opposed:
            raise ValueError("LostContact · 未形成对握")
        c.held = key
        hand.gap_mm = 2 * gap
        c.jaw = gap / 1000
        g.nominal = hand.ctrl
        g.normal = np.clip(
            t.torque / c.m.actuator_gainprm[c.jmap.side("right").hand.ctrl, 0], -0.085, 0.085
        )
        g.enter("Maintain")
        self.enter("Execute")
        end = goal + [0, 0, 75]
        if key == "marker":
            end = top
        yield from self.go(goal, end, 860 if key == "marker" else 400, yaw)
        yield from c._wait(0.2)
        self.enter("Verify")
        force, hit = load(c, key, "right")
        self.last["support_n"] = float(force[2])
        if (
            not hit
            or not t.opposed
            or force[2] < 0.65 * weight(c, key)
            or (not vision_only and c.position(key)[2] - origin[2] < 40)
        ):
            raise ValueError("LostContact · 未确认指尖承重")
        self.enter("Retreat")

    def place(self, a):
        c = self.c
        key = self.key
        if not c.held or c.held != key:
            raise ValueError("未持有请求物体")
        yaw = getattr(self, "yaw", 0)
        if c.gripper.side != "right":
            raise ValueError("需要右手持物")
        if key in c.bodies:
            yaw = float(c.wbc.pose(c, "right")[5])
            origin = c.homes[key] + [0, 0, 127.5]
        else:
            origin = self.home[key]
        base = a.get("target", "counter")
        if base in CONTAINERS and base != DRAWER:
            wall = c.m.geom(base + "_wall0")
            radius = np.linalg.norm(wall.pos[:2]) - wall.size[0]
            body = c.m.geom(c.physical.entities[key].geom_ids[0])
            half_width = (
                np.linalg.norm(body.size[:2])
                if body.type[0] == mj.mjtGeom.mjGEOM_BOX
                else body.size[0]
            )
            if half_width >= radius:
                raise ValueError("Blocked · 容器开口过小")
        if base in CONTAINERS and contents(c, base):
            raise ValueError("Blocked · 容器已占用，保持夹持")
        if base == DRAWER and c.mechanisms.state()[DRAWER]["position_mm"] < 240:
            raise ValueError("Blocked · 抽屉开度不足")
        if base not in (*CONTAINERS, "counter"):
            raise ValueError("未知承托面")
        if self.tool_entry and self.tool_entry[0] == key:
            _, q, axes, rest = self.tool_entry
            yield from blend(c, q, minimum=720)
            if np.max(abs(c.body_axes[3:5] - axes)) > 0.01:
                yield {"op": "body", "lift": float(axes[0]), "waist": float(axes[1])}
            yield from c._wait(0.15)
            self.pose = rest
            self.tool_entry = None
        xy = np.array([a.get("x", origin[0]), a.get("y", origin[1])])
        if key == "marker" and "x" not in a:
            xy = np.array([-2590.0, -115.0])
        if base in CONTAINERS:
            xy = c.position(base)[:2]
            if base == DRAWER:
                xy = xy - [110, 0]
        if "target_mm" in a:
            xy = np.array(a["target_mm"][:2], float)
        self.enter("Approach")
        p = c.tcp.copy() if key in c.bodies or self.pose is None else self.pose.copy()
        if np.linalg.norm(p - c.tcp) > 5 or abs(c.wbc.pose(c, "right")[3]) > 2:
            p = c.tcp.copy()
            yield from blend(c, self.solve(p, yaw), minimum=480)
        target = np.array([*(xy + c.tcp[:2] - c.position(key)[:2]), p[2]])
        if key == "fork_15" and base == "counter" and "x" not in a and "target_mm" not in a:
            target = p.copy()
        # Certify reach before moving away from a stable grasp.
        self.solve(target, yaw)
        if np.linalg.norm(target - p) > 1:
            yield from self.go(p, target, max(400, int(np.linalg.norm(target - p) * 2.5)), yaw)
        height = origin[2] + (286 if key == "marker" and origin[2] < 0 else 0)
        if base == DRAWER:
            height -= 286
        if base in CONTAINERS and base != DRAWER:
            height += 6
        final = target.copy()
        final[2] = height + c.tcp[2] - c.position(key)[2] + 6
        self.enter("EstablishContact")
        yield from self.go(target, final, max(360, int(abs(target[2] - final[2]) * 2)), yaw)
        self.enter("Execute")
        stable = 0
        for i in range(550):
            f = support_force(c, base, key)
            if f >= 0.95 * weight(c, key):
                stable += 1
                if stable >= 4:
                    break
            else:
                stable = 0
                final[2] -= 0.04
            servo(c, self.solve(final, yaw))
            yield None
        else:
            raise ValueError("Blocked · 承托不足")
        c.guard.release.check_insertion(c, key, base)
        self.last["support_n"] = float(f)
        self.enter("Verify")
        g = c.gripper
        hand = c.hands["right"]
        c.releasing = True
        g.enter("Unload")
        q = hand.ctrl
        opened = synergy(g.profile)[0]
        for i in range(300):
            hand.ctrl = q + _smooth((i + 1) / 300) * (opened - q)
            yield None
        if c.held:
            raise ValueError("Blocked · 未脱离")
        c.releasing = False
        hand.gap_mm = 72
        c.jaw = 0.036
        self.enter("Retreat")
        yield from self.go(final, target, 450, yaw)
        yield from c._wait(0.2)
        if base in CONTAINERS and key not in contents(c, base):
            raise ValueError("LostContact · 未进入容器")
        if support_force(c, base, key) < 0.9 * weight(c, key):
            raise ValueError("LostContact · 放置不稳")

    def support(self, a):
        c = self.c
        if a.get("action") == "release":
            if c.support is None:
                raise ValueError("没有支撑租约")
            p = c.support
            c.support = None
            c.collision.allow(c, "left", None)
            yield from self.go(p, p + [0, 0, 90], 300, side="left")
            return
        if c.mechanisms.state()[DRAWER]["position_mm"] < 240:
            raise ValueError("先开抽屉")
        yield from dock(c, "marker")
        self.enter("Approach")
        p = c.d.geom("side0").xpos * 1000 + [100, 39, 285]
        yield from blend(c, self.solve(p, side="left"), "left", finger(), 400)
        self.enter("EstablishContact")
        for i in range(500):
            q = p - [0, 0, 145 * _smooth((i + 1) / 500)]
            servo(c, self.solve(q, side="left"), "left")
            yield None
            force, hit = load(c, DRAWER, "left", "side0")
            if hit and -force[2] > 0.6:
                self.last["peak_n"] = float(-force[2])
                self.enter("Execute")
                self.enter("Verify")
                c.support = q
                self.lost_support = 0
                return
        raise ValueError("LostContact · 未扶住抽屉")

    def monitor_support(self):
        c = self.c
        if c.support is None:
            return
        f, hit = load(c, DRAWER, "left", "side0")
        self.lost_support = 0 if hit and f[2] < -0.05 else self.lost_support + 1
        if self.lost_support >= 10 or -f[2] > 40:
            c.support = None
            c.skills.arbiter.release("support")
            raise ValueError("LostContact · 左手支撑失效")

    def surface(self, a):
        """Probe a named surface with the distal pad. Velocity is limited in SI."""
        c = self.c
        key = self.key
        yield from dock(c, key)
        entity = c.physical.entities[key]
        axis = np.array(a.get("direction", [0.0, 0.0, -1.0]), dtype=float)
        axis /= np.linalg.norm(axis)

        def incident(index):
            geom = c.d.geom(index)
            centre, extent = c.m.geom_aabb[index].reshape(2, 3)
            rot = geom.xmat.reshape(3, 3)
            return (geom.xpos + rot @ centre) @ axis - abs(rot.T @ axis) @ extent

        try:
            gid = c.m.geom(a["part"]).id if a.get("part") else min(entity.geom_ids, key=incident)
        except KeyError as exc:
            raise ValueError("未知接触部件") from exc
        if gid not in entity.geom_ids:
            raise ValueError("接触部件与目标不符")
        part = c.m.geom(gid).name
        geom = c.d.geom(gid)
        centre, extent = c.m.geom_aabb[gid].reshape(2, 3)
        rot = geom.xmat.reshape(3, 3)
        surface = geom.xpos + rot @ centre - axis * (abs(rot.T @ axis) @ extent)
        target = np.array(a.get("target_mm", surface * 1000)) + self.offset
        force = a.get("force_n", 1.0)
        limit = a.get("limit_n", 10.0)
        speed = a.get("speed_mm_s", 50.0) * 0.001
        start = target + [30, -39, 44] - axis * 40
        self.enter("Approach")
        approach = self.solve(start)
        lift = float(c.body_axes[3])
        yield {"op": "body", "lift": 550.0}
        yield from blend(c, approach, pose=finger(), minimum=480)
        yield {"op": "body", "lift": lift}
        yield from c._wait(0.12)
        c.collision.authorize(
            c,
            ContactPermission(
                "right",
                ("right_index_DP", "right_index_elastomer"),
                key,
                part,
                tuple(axis),
                limit,
                c.seq + 8000,
            ),
        )
        self.enter("EstablishContact")
        p = start.copy()
        dt = c.m.opt.timestep
        direction = np.array(a.get("tangent", [1.0, 0.0, 0.0]), float)
        direction -= axis * (direction @ axis)
        length = np.linalg.norm(direction)
        if self.op == "compliant_move" and length < 1e-8:
            raise ValueError("切向方向无效")
        direction /= max(length, 1e-8)
        adm = Admittance(direction if length else [1.0, 0.0, 0.0], dt, limit)
        peak = 0.0
        established = False
        stable = 0
        travel = 0.0
        distance = a.get("distance_mm", 12)
        for i in range(7200):
            measured, hit = load(c, key, "right", part)
            axial = float(measured @ axis)
            if np.linalg.norm(measured) > limit:
                raise ValueError("Blocked · 接触超力")
            if hit:
                peak = max(peak, axial)
            if axial >= force:
                if self.op == "approach_contact":
                    break
                if not established:
                    self.enter("Execute")
                established = True
            if not established:
                if (p - start) @ axis > 55:
                    raise ValueError("LostContact · 探测距离耗尽")
                v = axis * min(speed, 0.006 if (p - start) @ axis > 36 else 0.05)
            else:
                if not hit:
                    raise ValueError("LostContact · 接触丢失")
                stable = stable + 1 if abs(axial - force) < max(0.25, 0.3 * force) else 0
                if self.op == "apply_wrench" and stable >= 20:
                    break
                if self.op == "compliant_move" and travel >= abs(distance):
                    break
                vm = (
                    direction * np.sign(distance) * speed
                    if self.op == "compliant_move"
                    else np.zeros(3)
                )
                v = adm.step(vm, measured, axis * force)
                travel += dt * 1000 * np.linalg.norm(vm)
            p += dt * 1000 * v
            c.wbc.step(c, {"right": np.array([*p, 0.0, 0.0, -90.0])}, c.body_axes)
            yield None
        else:
            raise ValueError("Blocked · 接触控制超时")
        self.enter("Verify")
        self.last.update(peak_n=peak, travel_mm=float(travel))
        self.enter("Retreat")
        for j in range(650):
            goal = p - axis * 40 * _smooth((j + 1) / 650)
            c.wbc.step(c, {"right": np.array([*goal, 0.0, 0.0, -90.0])}, c.body_axes)
            yield None
