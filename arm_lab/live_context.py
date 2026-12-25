"""Bind each model call to the last explicitly advertised robot and planner context."""

import json
import math
import time
from collections import deque
from uuid import uuid4

from coordinator import HumanIntent
from intent_arbiter import ActionEnvelope, CommandSource, resources
from observation import thaw
from physical_context import hidden_ids, redact, summary

FIELDS = {
    "observe": set(),
    "report": {"text"},
    "request_plan": {"text"},
    "gaze": {"head_yaw", "head_pitch"},
    "reach": {"x", "y", "z", "allow_contact", "limit_n"},
    "track": {"target_id", "delta_position_mm"},
    "request_release": {"target_id"},
    "slow": {"speed_scale"},
    "hold": set(),
    "cancel_action": set(),
    "amend": {"delta_position_mm", "speed_scale", "reference_frame"},
}
PHYSICAL_FIELDS = {
    "approach_contact": {
        "part",
        "direction",
        "target_mm",
        "speed_mm_s",
        "force_n",
        "limit_n",
        "offset_mm",
        "max_distance_mm",
    },
    "compliant_move": {
        "part",
        "direction",
        "tangent",
        "target_mm",
        "distance_mm",
        "speed_mm_s",
        "force_n",
        "limit_n",
        "offset_mm",
        "stiffness",
        "mobile_follow",
    },
    "apply_wrench": {
        "part",
        "direction",
        "target_mm",
        "force_n",
        "torque_nm",
        "speed_mm_s",
        "limit_n",
        "offset_mm",
        "duration_s",
        "max_travel_mm",
    },
    "slide": {"action", "part", "distance_mm", "speed_mm_s", "limit_n", "offset_mm"},
    "rotate": {"action", "part", "angle_deg", "speed_mm_s", "limit_n", "offset_mm"},
    "insert": {"target", "target_mm"},
    "support": {"action"},
    "tool_use": {"target", "offset_mm", "limit_n"},
}
OBJECT_OPTIONAL_OPS = frozenset(("approach_contact", "compliant_move", "apply_wrench"))
POSE = {"arm", "x", "y", "z", "roll", "pitch", "yaw", "duration", "allow_contact", "limit_n"}
BIMANUAL_FIELDS = (
    FIELDS
    | {
        name: FIELDS[name] | {"arm"}
        for name in ("track", "request_release", "slow", "hold", "cancel_action", "amend")
    }
    | {"move": POSE, "reach": POSE, "handoff": {"object", "from", "to"}}
)


class LiveContext:
    def __init__(self, backend, coordinator, plan, corrected, *, world_model=None, mode=None):
        from perception_mode import PerceptionMode

        self.backend = backend
        self.coordinator = coordinator
        self.plan = plan
        self.corrected = corrected
        self.world_model = world_model
        self.perception_mode = mode or PerceptionMode.SIM_TRUTH
        self.live_id = uuid4().hex
        self.generation = 0
        self.context_version = 0
        self.key = None
        self.connected = False
        self.bimanual = False
        self.physical_ops=False
        self.seen = deque(maxlen=2048)
        self.owned = None
        self.arm_revisions = {}

    def connect(self, generation, capabilities=()):
        if generation <= self.generation:
            return False
        self.generation = generation
        self.bimanual = "bimanual" in capabilities
        self.physical_ops="physical_ops" in capabilities
        self.connected = True
        self.key = None
        self.seen.clear()
        return True

    def disconnect(self):
        self.connected = False
        self.key = None
        # An online arm can stay active after the foreground trajectory ends.
        # Cancel only references still owned by this Live generation.
        for side, revision in self.arm_revisions.items():
            f = self.backend.latest()
            if f.revisions.get(side + "_arm") == revision and side in f.robot["arm_channels"]:
                self.backend.steer(self.envelope(f, {"op": "cancel", "arm": side}))
        self.arm_revisions.clear()
        if self.owned:
            f = self.backend.latest()
            if self.owned == (f.epoch, f.execution.action_id) and (f.robot["busy"] or f.robot.get("support")):
                self.backend.steer(self.envelope(f, {"op": "hold"}))
            self.owned = None

    def signature(self, f):
        return (
            f.session_id,
            f.epoch,
            f.execution.action_id,
            f.revisions.get("motion", 0),
            f.revisions.get("head", 0),
            f.tray_revision,
            self.coordinator.epoch,
            f.robot["busy"],
            f.execution.paused,
            f.grasp.object_id,
            f.revisions.get("grasp", 0),
            f.revisions.get("left_arm", 0),
            f.revisions.get("right_arm", 0),
            (f.robot.get("primitive"),f.robot.get("mechanism_revision"),f.robot.get("drawer_inspected"), f.robot.get("support")) if self.physical_ops else None,
            f.grasp.revision if self.bimanual else f.robot.get("handoff", {}).get("revision", 0),
        )

    def header(self):
        return {
            "live_id": self.live_id,
            "generation": self.generation,
            "epoch": self.key[1],
            "action_id": self.key[2],
            "revision": self.key[3],
            "context_version": self.context_version,
        }

    def publish(self, f):
        key = self.signature(f)
        if not self.connected or self.key == key:
            return None
        self.key = key
        self.context_version += 1
        return dict(
            op="live_event",
            **self.header(),
            text=json.dumps(
                self.describe(f) | {"context_version": self.context_version}, ensure_ascii=False
            ),
        )

    def describe(self, f):
        info = {
            "tcp_mm": f.robot["tcp_mm"],
            "held": f.grasp.object_id,
            "action": (f.execution.active_action or {}).get("op"),
            "state": f.execution.state.value,
            "head_pitch": f.robot["body"]["head_pitch"],
        }
        if self.bimanual:
            info.update(
                left_tcp_mm=f.robot["left_tcp_mm"],
                handoff=thaw(f.robot["handoff"]),
                grasp_revision=f.grasp.revision,
            )
        from perception_mode import PerceptionMode

        if self.physical_ops:
            info.update(summary(f.robot, f.objects))
            hidden = hidden_ids(f.robot, f.objects)
            for field in ("active_contacts", "nearby_geometry"):
                if field in f.robot:
                    if (
                        field == "nearby_geometry"
                        and self.perception_mode == PerceptionMode.SIM_VISION
                    ):
                        continue
                    val = thaw(f.robot[field])
                    if hidden:
                        val = redact(val, hidden)
                        if isinstance(val, list):
                            val = [item for item in val if item != {} and item is not None]
                    info[field] = val
            info["error"] = f.execution.error

        if self.perception_mode == PerceptionMode.SIM_VISION:
            info["perception_mode"] = "SIM_VISION"
            if self.world_model is not None:
                info["world_model"] = self.world_model.export_context()
        return info

    @staticmethod
    def envelope(f, action):
        op = action["op"]
        locks = (
            resources(f.execution.active_action or {"op": "wait"})
            if "arm" not in action and op in ("slow", "hold", "cancel", "amend")
            else resources(action)
        )
        from skill_runtime import SkillRuntime

        if op in ("hold","cancel","amend","slow") and (f.execution.active_action or {}).get("op") in PHYSICAL_FIELDS:
            active=f.execution.active_action
            if active["op"]=="support":locks=()
            elif active["op"] not in ("insert","tool_use"):
                locks=("right_arm","right_hand") if f.robot.get("support") else ("base","torso","right_arm","right_hand","left_arm","left_hand")
        return ActionEnvelope.create(
            action,
            f.session_id,
            f.epoch,
            f.execution.action_id,
            f.revisions.get(SkillRuntime.group(action), 0),
            f.seq,
            source=CommandSource.SKILL,
            locks=locks,
            grasp_revision=f.grasp.revision,
        )

    def dispatch(self, msg, observation=None):
        if (
            not self.connected
            or not self.key
            or any(msg.get(k) != v for k, v in self.header().items())
        ):
            raise ValueError("实时上下文过期")
        if "received_ns" in msg and time.monotonic_ns() - msg["received_ns"] > 200_000_000:
            raise ValueError("实时工具到达超时")
        cid = msg["call_id"]
        if not cid or cid in self.seen:
            raise ValueError("工具调用重复或已撤销")
        self.seen.append(cid)
        f = self.backend.latest()
        if self.signature(f) != self.key:
            raise ValueError("机器人状态已变化")
        name, args = msg["name"], msg["arguments"]
        fields = BIMANUAL_FIELDS if self.bimanual else FIELDS
        if self.physical_ops and name in PHYSICAL_FIELDS:
            if not isinstance(args, dict) or not args.keys() <= PHYSICAL_FIELDS[name] | {
                "object",
                "arm",
            }:
                raise ValueError("物理工具参数无效")
            if "arm" in args and args["arm"] not in ("left", "right"):
                raise ValueError("手臂无效")
            obj = args.get("object")
            if obj is not None and (not isinstance(obj, str) or not obj):
                raise ValueError("物理工具参数无效")
            if obj is None:
                direction = args.get("direction")
                if (
                    name not in OBJECT_OPTIONAL_OPS
                    or not isinstance(direction, (list, tuple))
                    or len(direction) != 3
                    or not all(
                        isinstance(v, (int, float))
                        and not isinstance(v, bool)
                        and math.isfinite(float(v))
                        for v in direction
                    )
                    or not any(abs(float(v)) > 1e-8 for v in direction)
                ):
                    raise ValueError("物理工具参数无效")
            for key, lo, hi, inclusive_lo in (
                ("max_distance_mm", 0.0, 500.0, False),
                ("duration_s", 0.0, 10.0, False),
                ("max_travel_mm", 0.0, 200.0, False),
                ("stiffness", 50.0, 4000.0, True),
                ("limit_n", 0.0, 40.0, False),
            ):
                if key in args:
                    val = args[key]
                    if (
                        isinstance(val, bool)
                        or not isinstance(val, (int, float))
                        or not math.isfinite(float(val))
                        or not ((lo <= float(val) <= hi) if inclusive_lo else (lo < float(val) <= hi))
                    ):
                        raise ValueError("物理工具参数无效")
            hidden = hidden_ids(f.robot, f.objects)
            if (obj is not None and obj in hidden) or args.get("target") in hidden:
                raise ValueError("需要打开并观察抽屉")
            clean_args = {
                k: v for k, v in args.items() if not (k == "object" and v is None)
            }
            epoch = self.coordinator.live_primitive(f, dict(clean_args, op=name), self.live_id)
            self.corrected(epoch)
            now = self.backend.latest()
            self.owned = (now.epoch, now.execution.action_id)
            return {"accepted": True, "phase": now.robot["primitive"]}
        if name not in fields or not isinstance(args, dict) or not args.keys() <= fields[name]:
            raise ValueError("工具参数无效")
        if "arm" in args and args["arm"] not in ("left", "right"):
            raise ValueError("手臂无效")
        if "allow_contact" in args and not isinstance(args["allow_contact"], bool):
            raise ValueError("工具参数无效")
        if "limit_n" in args and (
            isinstance(args["limit_n"], bool)
            or not isinstance(args["limit_n"], (int, float))
            or not math.isfinite(float(args["limit_n"]))
            or not (0.0 < float(args["limit_n"]) <= 40.0)
        ):
            raise ValueError("工具参数无效")
        if name == "handoff" and (
            args.get("object") not in self.backend.bodies
            or (args.get("from"), args.get("to")) not in (("right", "left"), ("left", "right"))
        ):
            raise ValueError("交接需要可抓取物体和不同的源手、接收手")
        if name == "observe":
            info = self.describe(f)
            if (
                observation
                and observation.valid
                and 0 <= time.monotonic_ns() - observation.capture_ns <= 100_000_000
            ):
                info["tracking_tray_mm"] = observation.position_mm
            return info
        if name in ("request_plan", "report"):
            text = args["text"]
            if not isinstance(text, str) or not text.strip() or len(text) > 1200:
                raise ValueError("文本无效")
            if name == "request_plan":
                self.plan(HumanIntent(text, source="voice"))
            return {"text": text}
        if f.execution.paused:
            raise ValueError("已暂停")
        action = dict(args, op="cancel" if name == "cancel_action" else name)
        if name in ("track", "request_release"):
            if args.get("target_id", "tracking_tray") != "tracking_tray":
                raise ValueError("仅允许跟踪空托盘")
            action["target_id"] = "tracking_tray"
            if name == "track":
                if (
                    not observation
                    or not observation.valid
                    or observation.valid_frames < 3
                    or observation.revision != f.tray_revision
                ):
                    raise ValueError("请低头观察托盘")
                action["target_revision"] = observation.revision
                action.setdefault("delta_position_mm", [0, 0, 110])
        result = self.backend.steer(self.envelope(f, action))
        if not result.accepted:
            raise ValueError(result.reason)
        if name != "gaze":
            epoch = self.coordinator.live_correction()
            self.corrected(epoch)
            now = self.backend.latest()
            if "arm" in action and name != "request_release":
                side = action["arm"]
                if side in now.robot["arm_channels"]:
                    self.arm_revisions[side] = now.revisions[side + "_arm"]
                else:
                    self.arm_revisions.pop(side, None)
            else:
                self.owned = (now.epoch, now.execution.action_id)
        return {"accepted": True}
