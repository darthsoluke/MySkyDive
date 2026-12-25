"""Control-side simulation envelope. No hardware limits are inferred here."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from free_motion import NEUTRAL, _orientation
from g1 import WORLD
from mobility import BASE, _Floor, _forward
from tracking_tray import HALF, TOP, TRAY

LIMITS = json.loads(Path(__file__).with_name("simulation_limits.json").read_text(encoding="utf8"))


def vector(value, n):
    arr = np.asarray(value)
    if arr.shape != (n,) or arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
        raise ValueError("向量维度或数值无效")
    return arr.astype(float)


def min_duration(distance, limits):
    v, a, j = limits
    return max(1.875 * distance / v, (5.774 * distance / a) ** 0.5, (60 * distance / j) ** (1 / 3))


@dataclass(frozen=True, slots=True)
class TargetObservation:
    target_id: str
    revision: int
    frame_seq: int
    capture_ns: int
    position_mm: tuple
    velocity_mm_s: tuple
    valid: bool = True
    support: bool = True
    occupied: bool = False
    rotation: tuple = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    confidence: float = 1.0
    covariance: tuple = ()
    valid_frames: int = 0


class ReleaseGuard:
    def __init__(self):
        self.observation = None
        self.frames = 0
        self.required = False

    def observe(self, obs):
        now = time.monotonic_ns()
        prev = self.observation
        if prev and obs.frame_seq <= prev.frame_seq:
            return False
        vector(obs.position_mm, 3)
        vector(obs.velocity_mm_s, 3)
        rot = vector(obs.rotation, 9).reshape(3, 3)
        if not np.allclose(rot.T @ rot, np.eye(3)) or np.linalg.det(rot) < 0:
            raise ValueError("观测旋转无效")
        fresh = 0 <= now - obs.capture_ns <= 100_000_000
        consecutive = (
            prev
            and obs.frame_seq == prev.frame_seq + 1
            and prev.target_id == obs.target_id
            and prev.revision == obs.revision
            and 0 < obs.capture_ns - prev.capture_ns <= 100_000_000
        )
        self.frames = (
            ((self.frames if consecutive else 0) + 1)
            if fresh
            and obs.valid
            and obs.support
            and not obs.occupied
            and np.linalg.norm(obs.velocity_mm_s) <= 15
            else 0
        )
        self.observation = obs
        return fresh and obs.valid

    def target(self, target_id):
        o = self.observation
        if (
            not o
            or not o.valid
            or o.target_id != target_id
            or not 0 <= time.monotonic_ns() - o.capture_ns <= 100_000_000
        ):
            raise ValueError("需要重新观察目标")
        return np.array(o.position_mm, float)

    def check(self, c):
        self.check_support(c)

    def check_support(self, c):
        p = self.target(TRAY)
        o = self.observation
        tray = c.tray
        if (
            self.frames < 3
            or o.revision != tray.revision
            or not o.support
            or o.occupied
            or tray.target is not None
            or np.linalg.norm(tray.velocity) > 15
            or np.linalg.norm(o.velocity_mm_s) > 15
            or abs(p[2] - TOP) > 2
            or np.linalg.norm(p[:2] - tray.xy) > 8
            or not c.held
            or not c.touch[c.gripper.side].opposed
            or c.touch[c.gripper.side].key != c.held
            or c._lost
            or c.held not in c.bodies
        ):
            raise ValueError("托盘移动、观测不足或持物不稳定")
        obj = c.position(c.held)[:2]
        if max(np.linalg.norm(p[:2] - obj), np.linalg.norm(tray.xy - obj)) > 8 or tray.supports(
            c
        ) != {c.held}:
            raise ValueError("未确认物体与空托盘的承托接触")
        for key in c.bodies:
            if key != c.held and np.all(abs(c.position(key)[:2] - tray.xy) < np.array(HALF) + 24):
                raise ValueError("托盘已被占用")

    def check_handoff(self, c, key, source, receiver, revision):
        """Check the actual load-bearing contacts again at the release edge."""
        skill = c.handoff
        if (
            not skill
            or (skill.key, skill.source, skill.receiver) != (key, source, receiver)
            or (source, receiver) not in (("left", "right"), ("right", "left"))
            or skill.phase != "LoadTransfer"
            or set(skill.owners) != {source, receiver}
            or c.held != key
            or key not in c.bodies
            or c.gripper.side != source
            or revision != c.gripper.revision
            or skill.revision != revision
        ):
            raise ValueError("交接对象、持物方或授权版本已改变")
        hand = c.touch[receiver]
        weight = c.m.body_mass[c.bodies[key].id] * np.linalg.norm(c.m.opt.gravity)
        if (
            hand.key != key
            or not hand.opposed
            or not hand.risk < 0.6
            or not hand.support >= 0.95 * weight
            or not skill.support_ratio >= 0.95
            or not skill.stable_ticks * c.m.opt.timestep >= 0.05
            or not skill.load_ticks * c.m.opt.timestep >= 0.1
            or not 0 <= skill.tilt_deg <= 5.0
        ):
            raise ValueError("接收手承重、对向接触或姿态尚未稳定")

    def check_insertion(self, c, key, base):
        from mechanism_observer import support_force, weight

        if (
            c.held != key
            or not c.grasp().stable
            or support_force(c, base, key) < 0.95 * weight(c, key)
        ):
            raise ValueError("承托力未确认，保持夹持")

    def before_open(self, c):
        if c.handoff is not None:
            raise ValueError("交接中只允许通过承重确认卸载")
        if not c.held:
            return
        opp = "left" if c.gripper.side == "right" else "right"
        _, palm_fz = c.collision.hand_support_force(c, opp, c.held)
        if palm_fz >= 0.35:
            # Peer hand palm is actively supporting the object -> allow gentle open!
            return
        if c.held not in c.bodies:
            raise ValueError("请先用 place 或 insert 确认承托再释放")
        if self.required or (
            c.position(c.held)[2] < 90.0
            and np.all(abs(c.position(c.held)[:2] - c.tray.xy) <= HALF)
        ):
            self.required = True
            try:
                self.check_support(c)
            except ValueError as exc:
                c.emit("release_denied", reason=str(exc), reobserve=True)
                raise


class ActionConstraints:
    def __init__(self, c):
        self.c = c
        self.release = ReleaseGuard()
        self.arm = np.radians(LIMITS["arm_abs_deg"])

    def check(self, step, internal=False):
        c = self.c
        if not isinstance(step, dict):
            raise TypeError("动作格式无效")
        op = step.get("op")
        if (
            c.support is not None
            and not internal
            and (
                op in ("navigate", "body", "drive", "home")
                or step.get("arm") == "left"
                and op not in ("support", "cancel", "hold", "stop")
            )
        ):
            raise ValueError("左手支撑期间禁止移动支座或抢占支撑臂")
        if c.handoff and op not in ("handoff", "hold", "cancel", "stop", "gaze"):
            raise ValueError("交接保持中，请先继续交接")
        from primitives import handles, validate

        if handles(c, step):
            validate(c, step)
            return
        if op == "handoff":
            if (
                set(step) != {"op", "from", "to", "object"}
                or (step["from"], step["to"]) not in (("right", "left"), ("left", "right"))
                or step["object"] not in ("bottle", "jar", "cube")
            ):
                raise ValueError("请指定左右手交接方向及瓶、罐或校准块")
            if c.handoff and (step["object"], step["from"], step["to"]) != (
                c.handoff.key,
                c.handoff.source,
                c.handoff.receiver,
            ):
                raise ValueError("恢复操作必须匹配已暂停的交接")
            return
        if op == "request_release" and c.held and step.get("arm", "right") != c.gripper.side:
            raise ValueError("请求释放的手未持物")
        if op in (
            "pick",
            "transfer",
            "return",
            "weigh",
            "optical",
            "navigate",
            "interact",
            "place",
            "fold",
            "unfold",
        ) and not step.get("object"):
            raise ValueError("缺少物体")
        if op == "transfer" and not step.get("target"):
            raise ValueError("缺少放置目标")
        if op == "place" and not step.get("target"):
            vector([step.get("x"), step.get("y"), step.get("z", 0)], 3)
        if op == "interact" and not step.get("action"):
            raise ValueError("缺少操作")
        if op == "twist" and (
            step.get("face") not in list("UDFBLR") or step.get("turns") not in (-2, -1, 1, 2)
        ):
            raise ValueError("魔方转角无效")
        if op == "scramble" and (
            type(step.get("count", 3)) is not int or not 1 <= step.get("count", 3) <= 20
        ):
            raise ValueError("打乱次数无效")
        if op == "spin" and "degrees" not in step:
            raise ValueError("缺少滚转角度")
        if op == "drive" and (
            any(k in step for k in ("x", "y", "yaw"))
            == any(k in step for k in ("forward", "right", "turn"))
        ):
            raise ValueError("底盘坐标系无效")
        if op == "body" and not any(
            k in step for k in ("x", "y", "yaw", "lift", "waist", "head_yaw", "head_pitch")
        ):
            raise ValueError("缺少机身目标")
        if "strategy" in step and (
            op not in ("pick", "grip")
            or step["strategy"] not in ("wrap", "power", "tripod", "precision")
        ):
            raise ValueError("无效的五指抓取策略")
        if "arm" in step and op not in (
            "slow",
            "amend",
            "hold",
            "cancel",
            "stop",
            "pick",
            "joints",
            "move",
            "hand",
            "hand_posture",
            "open",
            "close",
            "grip",
            "reach",
            "track",
            "maintain_grasp",
            "request_release",
        ):
            raise ValueError("动作不接受手臂字段")
        if op not in (
            "wait",
            "drive",
            "navigate",
            "body",
            "move",
            "reach",
            "track",
            "joints",
            "hand",
            "hand_posture",
            "open",
            "close",
            "grip",
            "pick",
            "place",
            "transfer",
            "return",
            "weigh",
            "optical",
            "throw",
            "drop",
            "home",
            "twist",
            "spin",
            "scramble",
            "fold",
            "unfold",
            "interact",
            "gaze",
            "external_target",
            "slow",
            "amend",
            "hold",
            "cancel",
            "maintain_grasp",
            "request_release",
            "stop",
        ) and not (internal and op == "_cast"):
            raise ValueError("未知动作")
        if step.get("arm", "right") not in ("left", "right"):
            raise ValueError("手臂无效")
        if "allow_contact" in step and (
            op not in ("move", "reach") or not isinstance(step["allow_contact"], bool)
        ):
            raise ValueError("allow_contact 参数无效")
        if "limit_n" in step and (
            op not in ("move", "reach")
            or type(step["limit_n"]) not in (int, float, np.float64, np.float32)
            or not np.isfinite(step["limit_n"])
            or not 0 < step["limit_n"] <= 40
        ):
            raise ValueError("接触力上限无效")
        for k, v in step.items():
            if k in (
                "op",
                "object",
                "target",
                "action",
                "face",
                "arm",
                "part",
                "target_id",
                "reference_frame",
                "strategy",
                "posture",
            ):
                if not isinstance(v, str):
                    raise ValueError("标识无效")
            elif k == "allow_contact":
                continue
            elif k in ("delta_position_mm", "target_mm", "perceived_mm", "angles", "direction"):
                vector(v, (22 if op == "hand" else 7) if k == "angles" else 3)
            elif (
                type(v) not in (int, float, np.float64, np.float32)
                or not np.isfinite(v)
                or abs(v) > 1e6
            ):
                raise ValueError("非法数值或参数")
        if "object" in step and step["object"] not in c.world.objects:
            raise ValueError("未知物体")
        if step.get("object") == TRAY and op not in ("external_target", "navigate"):
            raise ValueError("托盘只能受限拖动")
        if (
            step.get("target")
            and step["target"] not in c.world.objects
            and step["target"] not in ("left_palm", "right_palm")
        ):
            raise ValueError("未知目标")
        if op == "hand" and not step.get("arm"):
            raise ValueError("未指定手")
        if op == "hand_posture":
            from hand_postures import posture_angles_deg

            posture_angles_deg(step.get("posture"), step.get("strength", 1.0))
        if op in ("move", "reach") and not internal:
            xyz = vector([step.get(k) for k in "xyz"], 3)
            if -485 < xyz[0] < 595 and -400 < xyz[1] < 90 and xyz[2] < 0:
                raise ValueError("目标在台面以下")
        if not 0.05 <= step.get("speed_scale", 1) <= 1:
            raise ValueError("速度比例越界")
        if "duration" in step and not 0.002 <= step["duration"] <= LIMITS["max_duration_s"]:
            raise ValueError("时长越界")
        duration = step.get("duration", float("inf"))
        if op == "wait" and not 0 <= step.get("seconds", -1) <= 120:
            raise ValueError("等待时长越界")
        if op == "external_target":
            if c.fabric or c.dex.mode:
                raise ValueError("请切换至实验台")
            x, y, z = vector(step.get("target_mm"), 3)
            if step.get("object") != TRAY or abs(x) > 120 or not -210 <= y <= -60 or z != TOP:
                raise ValueError("托盘超出台面导轨")
        if op in ("joints", "hand"):
            side = step.get("arm", "right")
            if op == "joints":
                q = np.radians(vector(step.get("angles"), 7))
                self.joints(q)
                start = c.d.ctrl[c.jmap.side(side).arm.ctrl]
                dist = np.degrees(abs(q - start)).max()
                if internal:
                    self.sweep_joints(start, q, side)
                    c.collision.check(c, side, q)
            else:
                h = c.hands[side]
                q = np.radians(vector(step.get("angles"), 22))
                if (q < h.low - 1e-6).any() or (q > h.high + 1e-6).any():
                    raise ValueError("指关节越界")
                dist = np.degrees(abs(q - h.ctrl)).max()
            if duration < min_duration(dist, LIMITS["arm_derivatives_deg"]):
                raise ValueError("关节运动过快")
        if op in ("move", "reach", "track", "_cast"):
            side = step.get("arm", "right")
            if op == "track":
                self.release.target(step.get("target_id"))
                if self.release.observation.revision != step.get("target_revision"):
                    raise ValueError("跟踪目标版本过期")
                if "arm" in step:
                    target = self.release.target(step["target_id"]) + vector(
                        step.get("delta_position_mm", (0, 0, 0)), 3
                    )
                    self.cartesian(side, np.r_[target, c.wbc.pose(c, side)[3:]])
                return
            goal = vector([step.get(k) for k in "xyz"], 3)
            initial = (
                c.wbc.pose(c, side)[3:] if c.received and side == c.gripper.side else np.zeros(3)
            )
            angles = np.array([step.get(k, x) for k, x in zip(("roll", "pitch", "yaw"), initial)])
            if np.max(abs(angles)) > 3600:
                raise ValueError("腕部旋转越界")
            allow_contact = bool(step.get("allow_contact", False))
            if "arm" in step or not internal:
                self.cartesian(side, np.r_[goal, angles], allow_contact=allow_contact)
            else:
                self.joints(
                    c._solve(goal, WORLD @ c.shoulder_rotation.T @ _orientation(angles) @ NEUTRAL)
                )
            if (
                op != "_cast"
                and not internal
                and duration
                < max(
                    min_duration(
                        np.linalg.norm(goal - c.wbc.pose(c, side)[:3]), LIMITS["tcp_derivatives_mm"]
                    ),
                    min_duration(
                        max(abs(angles - c.wbc.pose(c, side)[3:])),
                        LIMITS["arm_derivatives_deg"],
                    ),
                )
            ):
                raise ValueError("末端运动过快")
        if op == "grip" and not 0 <= step.get("gap", -1) <= 94:
            raise ValueError("夹持开度越界")
        if op == "throw" and not 0 < step.get("speed", 1200) <= 1800:
            raise ValueError("投掷速度越界")
        if op in ("body", "drive", "gaze"):
            x, y, yaw = c.body_axes[:3]
            end = np.array([step.get("x", x), step.get("y", y)], float)
            if op == "drive":
                f = _forward(yaw)
                end += step.get("forward", 0) * f + step.get("right", 0) * np.array([f[1], -f[0]])
            if np.any(end != [x, y]):
                floor = _Floor(c.obstacles, BASE + [x, y])
                if not floor.clear(BASE + end) or (
                    op == "body" and floor._limit(floor.start, BASE + end) <= 1
                ):
                    raise ValueError("底盘目标或路径与障碍物相交")
                if duration + 1e-6 < min_duration(
                    np.linalg.norm(end - [x, y]), LIMITS["base_derivatives_mm"]
                ):
                    raise ValueError("底盘移动过快")
            axes = np.array(
                [
                    step.get(k, c.body_axes[3 + i])
                    for i, k in enumerate(("lift", "waist", "head_yaw", "head_pitch"))
                ]
            )
            if (axes < LIMITS["axis_min"]).any() or (axes > LIMITS["axis_max"]).any():
                raise ValueError("机身关节越界")
            if not internal:
                dh = max(
                    abs(step.get("yaw", yaw) - yaw),
                    abs(step.get("turn", 0)),
                    max(abs(axes[1:] - c.body_axes[4:])),
                )
                if duration < max(
                    min_duration(dh, LIMITS["rotation_derivatives_deg"]),
                    min_duration(abs(axes[0] - c.body_axes[3]), LIMITS["lift_derivatives_mm"]),
                ):
                    raise ValueError("机身移动过快")
            if abs(step.get("yaw", yaw) - yaw) + abs(step.get("turn", 0)) > 3600:
                raise ValueError("转向越界")
        if (
            "delta_position_mm" in step
            and np.linalg.norm(step["delta_position_mm"]) > LIMITS["max_delta_mm"]
        ):
            raise ValueError("单次微调过大")

    def cartesian(self, side, target, *, allow_contact=False):
        c = self.c
        if not np.isfinite(target).all() or abs(target[3:]).max() > 3600:
            raise ValueError("末端目标无效")
        q = c.wbc.solve(c, side, target)
        self.joints(q)
        try:
            c.collision.check(c, side, q, allow_distal=allow_contact)
        except ValueError as exc:
            if "扫掠净空" not in str(exc):
                raise
            # Large wrist reorientations (e.g., palm supination) follow a 6D Cartesian line
            # in front of the torso under WBC, whereas a naive joint-space chord can cut inward.
            # Certify the actual 6D Cartesian path before rejecting.
            import mujoco as mj
            from collision_guard import MIN_DISTANCE

            start = c.wbc.pose(c, side)
            lin = float(np.linalg.norm(target[:3] - start[:3]))
            ang = float(np.max(np.abs(target[3:] - start[3:])))
            samples = max(6, int(np.ceil(max(lin / 22.0, ang / 10.0))))
            d = c.collision.probe
            ids = c.jmap.side(side).arm.qpos
            wrist = c.jmap.side(side).wrist_body
            for u in np.linspace(0.0, 1.0, samples + 1)[1:]:
                p_u = start + (target - start) * u
                q_u = c.wbc.solve(c, side, p_u)
                self.joints(q_u)
                d.qpos[:] = c.d.qpos
                d.mocap_pos[:] = c.d.mocap_pos
                d.mocap_quat[:] = c.d.mocap_quat
                d.qpos[ids] = q_u
                mj.mj_kinematics(c.m, d)
                rot = d.xmat.reshape(-1, 3, 3)[c.m.geom_bodyid]
                d.geom_xpos[:] = d.xpos[c.m.geom_bodyid] + np.einsum(
                    "ijk,ik->ij", rot, c.m.geom_pos
                )
                d.geom_xmat[:] = (rot @ c.collision.orientation).reshape(-1, 9)
                if c.collision._groups == (c.held, side):
                    R = d.xmat[wrist].reshape(3, 3) @ c.d.xmat[wrist].reshape(3, 3).T
                    d.geom_xpos[c.collision.cargo] = (
                        c.d.geom_xpos[c.collision.cargo] - c.d.xpos[wrist]
                    ) @ R.T + d.xpos[wrist]
                    d.geom_xmat[c.collision.cargo] = (
                        R @ c.d.geom_xmat[c.collision.cargo].reshape(-1, 3, 3)
                    ).reshape(-1, 9)
                if (
                    next(
                        c.collision._near(d, side, MIN_DISTANCE, allow_distal=allow_contact),
                        None,
                    )
                    is not None
                ):
                    raise exc

    def sweep_joints(self, start, end, side):
        # FK queries on an isolated scratch state, never on the simulated robot.
        from copy import copy

        import mujoco as mj

        c = self.c
        probe = copy(c.d)
        indices = c.jmap.side(side).arm.qpos
        site = c.m.site("tcp" if side == "right" else "aux_tcp")
        wrist = site.bodyid[0]
        size = c.m.geom("table").size
        origin = c.m.geom("table").pos
        count = max(1, int(np.ceil(np.degrees(abs(end - start)).max() / 4)))
        for u in np.linspace(0.0, 1.0, count + 1):
            probe.qpos[indices] = start + (end - start) * u
            mj.mj_kinematics(c.m, probe)
            tcp = probe.xpos[wrist] + probe.xmat[wrist].reshape(3, 3) @ site.pos
            if np.all(abs(tcp[:2] - origin[:2]) < size[:2] + 0.01) and tcp[2] < 0.012:
                raise ValueError("关节轨迹穿过台面")

    def joint_duration(self, start, end, duration, minimum):
        distance = float(np.degrees(abs(end - start)).max())
        lower = min_duration(distance, LIMITS["arm_derivatives_deg"])
        return max(lower, duration or minimum)

    def joints(self, q):
        if not np.isfinite(q).all() or (np.abs(q) > self.arm).any():
            raise ValueError("仿真机械臂关节越界")
