"""SkyDive continuous visual-motor full-duplex controller for vision models (DeepSeek Flash, GPT-6.1 Terra, etc.).

Streams compact visual frames + 3D/tactile telemetry continuously while G1 is in motion,
executes each streamed NDJSON action line the millisecond it arrives (TTFT), and supports
instant mid-flight human barge-in without stop-and-wait pauses.
"""

from __future__ import annotations

import base64
import time
from collections import deque
from io import BytesIO
from uuid import uuid4

from observation import thaw
from perception_mode import PerceptionMode
from physical_context import hidden_ids, model_state, redact
from PIL import Image

STEER_OPS = frozenset(
    ("reach", "move", "amend", "grip", "hand_posture", "open", "close", "hold", "cancel")
)


class SkyDiveStream:
    """Non-blocking continuous visual-motor streaming loop driven by `op="stream_step"`."""

    def __init__(
        self,
        cell,
        coordinator,
        planner,
        *,
        get_view,
        get_provider_model,
        on_trace,
        on_status,
        on_track,
        on_signal,
        on_select,
    ):
        self.cell = cell
        self.coordinator = coordinator
        self.planner = planner
        self.get_view = get_view
        self.get_provider_model = get_provider_model
        self.on_trace = on_trace
        self.on_status = on_status
        self.on_track = on_track
        self.on_signal = on_signal
        self.on_select = on_select

        self.active = False
        self.session_id = ""
        self.epoch = 0
        self.observation_seq = 0
        self.goal = ""
        self.selected: str | None = None
        self.interjection: dict | None = None
        self.step = 0
        self.max_steps = 40
        self.in_flight_id: int | None = None
        self.last_sent_t = 0.0
        self.turn_emitted_primitive = False
        self.queued_primitives: deque[dict] = deque()
        self.recent: deque[dict] = deque(maxlen=6)
        self.busy_cadence_s = 0.45
        self.idle_cadence_s = 0.12
        self._no_action_idle_streak = 0

    def submit(self, text: str, *, append: bool = False, selected: str | None = None) -> None:
        """Start a new continuous SkyDive visual-motor stream, or barge in instantaneously."""
        if self.active:
            if self.in_flight_id is not None:
                self.planner.cancel(self.in_flight_id)
                self.in_flight_id = None
            self.queued_primitives.clear()
            self.epoch = max(self.epoch, self.cell.epoch, self.coordinator.epoch) + 1
            self.coordinator.epoch = self.epoch
            if append:
                self.goal = f"{self.goal}\n随后：{text}"
            else:
                self.goal = text
            if selected is not None:
                self.selected = selected
            self.interjection = {"mode": "append" if append else "replace", "text": text}
            self.last_sent_t = 0.0
            self._no_action_idle_streak = 0
            self.on_trace("流控插话" if not append else "流控追加", text)
            self.on_signal(text)
            self._dispatch_frame()
            return

        self.active = True
        self.session_id = "sd_" + uuid4().hex[:12]
        self.epoch = max(self.epoch, self.cell.epoch, self.coordinator.epoch) + 1
        self.coordinator.epoch = self.epoch
        self.observation_seq = 0
        self.goal = text
        self.selected = selected
        self.interjection = None
        self.step = 0
        self.in_flight_id = None
        self.last_sent_t = 0.0
        self.queued_primitives.clear()
        self.recent.clear()
        self._no_action_idle_streak = 0
        self.on_trace("SkyDive 流控", text)
        self.on_signal(text)
        self._dispatch_frame()

    def stop(self, reason: str | None = None) -> None:
        if self.in_flight_id is not None:
            self.planner.cancel(self.in_flight_id)
            self.in_flight_id = None
        self.queued_primitives.clear()
        was_active = self.active
        self.active = False
        if was_active:
            self.on_track("待命", False)
            if reason:
                self.on_status(reason, False)

    def build_payload(self, view, provider: str, model: str) -> dict:
        """Build a compact 512x320 JPEG + lean 3D/tactile payload for sub-second streaming."""
        buf = BytesIO()
        image = Image.fromarray(view.rgba).convert("RGB").resize((512, 320))
        image.save(buf, "JPEG", quality=72)
        raw_state = view.cell.state()
        catalog = view.catalog()
        hidden = hidden_ids(raw_state, catalog.values())
        perception_mode = getattr(view.cell, "perception_mode", PerceptionMode.SIM_TRUTH)

        # Compact ID catalog for Rust validation (all non-hidden objects) + rich bench_objects for model.
        objects = []
        bench = {}
        relevant = {self.selected, raw_state.get("held"), "station_a", "station_b", "station_c"}
        for key, o in catalog.items():
            if key in hidden:
                continue
            row = {"id": key, "name": o["name"], "role": o["role"]}
            if o.get("kind"):
                row["kind"] = o["kind"]
            objects.append(row)
            if (
                key in relevant
                or o["role"] in ("movable", "target", "cloth")
                or o.get("physical")
                or o["name"] in self.goal
                or key in ("scale", "spectrometer", "bin")
            ):
                entry = {"name": o["name"], "role": o["role"]}
                if o.get("state") and o["state"] != "就绪":
                    entry["state"] = o["state"]
                if perception_mode != PerceptionMode.SIM_VISION and "position_mm" in o:
                    entry["pos_mm"] = [round(float(v), 1) for v in o["position_mm"]]
                bench[key] = entry

        safe_state = model_state(raw_state, hidden)
        frame = getattr(view.cell, "frame", None)
        robot_frame = getattr(frame, "robot", None) or {}
        nearby = thaw(raw_state.get("nearby_geometry") or robot_frame.get("nearby_geometry") or [])
        contacts = thaw(raw_state.get("active_contacts") or robot_frame.get("active_contacts") or [])
        if hidden:
            nearby = [
                item
                for item in (redact(nearby, hidden) or [])
                if item and item != {}
            ]
            contacts = [
                item
                for item in (redact(contacts, hidden) or [])
                if item and item != {}
            ]

        compact_state = {
            "tcp_mm": [round(float(v), 1) for v in raw_state.get("tcp_mm", (0, 0, 0))],
            "left_tcp_mm": [round(float(v), 1) for v in raw_state.get("left_tcp_mm", (0, 0, 0))],
            "held": raw_state.get("held"),
            "busy": bool(raw_state.get("busy")),
            "arm_channels": list(robot_frame.get("arm_channels") or ()),
            "status": raw_state.get("status"),
            "error": raw_state.get("error"),
            "body": raw_state.get("body"),
            "results": raw_state.get("results", [])[-4:],
            "bench_objects": bench,
            "active_contacts": contacts[:4],
        }
        if "mechanisms" in safe_state:
            compact_state["mechanisms"] = safe_state["mechanisms"]
        if perception_mode != PerceptionMode.SIM_VISION:
            compact_state["nearby_geometry"] = nearby[:8]
        else:
            compact_state["perception_mode"] = "SIM_VISION"

        self.observation_seq += 1
        self.step += 1
        payload = {
            "op": "stream_step",
            "kind": "foreground",
            "events": True,
            "session_id": self.session_id,
            "epoch": self.epoch,
            "observation_seq": self.observation_seq,
            "provider": provider,
            "model": model,
            "effort": "none",
            "goal": self.goal,
            "step": self.step,
            "selected": self.selected,
            "objects": objects,
            "state": compact_state,
            "interjection": self.interjection,
            "recent": list(self.recent),
            "width": image.width,
            "height": image.height,
            "jpeg": base64.b64encode(buf.getvalue()).decode("ascii"),
        }
        self.interjection = None
        return payload

    def _dispatch_frame(self) -> None:
        if not self.active or self.in_flight_id is not None:
            return
        if self.step >= self.max_steps:
            self.stop("SkyDive 流控已达本轮步数上限")
            return
        provider, model = self.get_provider_model()
        if not provider or not model:
            self.stop("请先选择模型")
            return
        view = self.get_view()
        view.render_frame()
        payload = self.build_payload(view, provider, model)
        self.turn_emitted_primitive = False
        self.last_sent_t = time.monotonic()
        self.in_flight_id = self.planner.submit(payload, timeout_ms=22000)
        self.on_track(f"流控 #{self.step}", True)
        self.on_status(f"SkyDive 流控 · {model} · 第 {self.step} 帧…", False)

    def on_action_delta(self, ctx: dict, msg: dict) -> None:
        """Execute a streamed NDJSON action line IMMEDIATELY upon arrival (TTFT)."""
        if (
            not self.active
            or ctx.get("op") != "stream_step"
            or ctx.get("session_id") != self.session_id
            or ctx.get("epoch") != self.epoch
        ):
            return
        action = msg.get("action")
        if not isinstance(action, dict) or not action.get("op"):
            return
        ms = msg.get("ms")
        idx = msg.get("index", 0)
        ok, detail = self.execute_action(action)
        tag = "流控首动" if idx == 0 else "流控并发"
        label = f"{action['op']}"
        if action.get("arm"):
            label += f"({action['arm']})"
        if action.get("object"):
            label += f" {action['object']}"
        if action.get("target"):
            label += f"→{action['target']}"
        suffix = f" · +{ms} ms" if isinstance(ms, int) else ""
        if ok:
            self.on_trace(tag, f"{label}{suffix}")
            self.on_status(f"SkyDive 执行 · {label}{suffix}", False)
            if action.get("object"):
                self.on_select(action["object"])
        else:
            self.on_trace("流控拒绝", f"{label} · {detail}")
        self.recent.append({"action": action, "ok": ok, "detail": detail})

    def execute_action(self, action: dict) -> tuple[bool, str]:
        """Route fast arm/hand ops to non-blocking 500 Hz steer(), primitives to preemptive live_primitive()."""
        f = self.cell.latest()
        if f.execution.paused:
            return False, "已暂停"
        hidden = hidden_ids(f.robot, f.objects)
        obj = action.get("object")
        target = action.get("target")
        if (isinstance(obj, str) and obj in hidden) or (isinstance(target, str) and target in hidden):
            return False, "需要打开并观察抽屉"

        act = dict(action)
        op = act["op"]
        # Normalize place + target -> transfer.
        if op == "place" and isinstance(target, str) and target and "x" not in act and "y" not in act:
            op = "transfer"
            act = {"op": "transfer", "object": obj, "target": target}

        # Non-blocking concurrent arm/hand/head steering!
        if op in STEER_OPS or (
            op == "body"
            and set(act.keys()) <= {"op", "head_yaw", "head_pitch", "duration"}
        ):
            if op == "body":
                act = {"op": "gaze", **{k: v for k, v in act.items() if k in ("head_yaw", "head_pitch")}}
            elif op in ("open", "close"):
                side = act.get("arm", "right")
                act = {"op": "grip", "arm": side, "gap": 88.0 if op == "open" else 0.0}
            elif op in ("reach", "move"):
                act.setdefault("arm", "right")
            elif op == "amend" and isinstance(act.get("delta_position_mm"), (list, tuple)) and len(act["delta_position_mm"]) == 3:
                side = act.get("arm", "right")
                channels = set(f.robot.get("arm_channels") or ())
                if side not in channels and not f.robot.get("busy"):
                    base_tcp = f.robot.get("left_tcp_mm" if side == "left" else "tcp_mm")
                    if base_tcp is not None:
                        dx, dy, dz = (float(v) for v in act["delta_position_mm"])
                        act = {
                            "op": "reach",
                            "arm": side,
                            "x": float(base_tcp[0]) + dx,
                            "y": float(base_tcp[1]) + dy,
                            "z": float(base_tcp[2]) + dz,
                        }
            try:
                res = self.cell.steer(act)
                return bool(res.accepted), res.reason or "ok"
            except (ValueError, KeyError, TypeError) as exc:
                return False, str(exc)

        # Whole-body / dual-arm / bench / physical primitive.
        if self.turn_emitted_primitive and f.robot.get("busy"):
            self.queued_primitives.append(act)
            return True, "queued"
        try:
            self.turn_emitted_primitive = True
            new_epoch = self.coordinator.live_primitive(f, act, self.session_id, preempt=True)
            self.epoch = new_epoch
            return True, "executing"
        except (ValueError, KeyError, TypeError) as exc:
            return False, str(exc)

    def on_turn_done(self, ctx: dict, result: dict) -> None:
        if (
            not self.active
            or ctx.get("op") != "stream_step"
            or ctx.get("session_id") != self.session_id
            or ctx.get("epoch") != self.epoch
        ):
            return
        self.in_flight_id = None
        if result.get("type") != "result":
            err = result.get("error", "流控中断")
            self.on_trace("流控错误", err)
            self.stop()
            self.on_status(err, True)
            return
        status = result.get("status", "continue")
        msg = result.get("message", "")
        actions = result.get("actions") or []
        ms = result.get("ms")
        first_ms = result.get("first_action_ms")
        model = result.get("model") or ctx.get("model", "")
        if first_ms is not None:
            self.on_track(f"{model} · {first_ms}ms", True)
        elif ms is not None:
            self.on_track(f"{model} · {ms}ms", True)
        if msg:
            self.on_trace("流控反馈", f"{model} ({ms} ms) · {msg}")
        if status == "done":
            self.stop(msg or "SkyDive 流控已完成")
            return
        if status == "blocked":
            self.stop()
            self.on_status(msg or "SkyDive 流控阻塞", True)
            return
        if not actions and not self.cell.busy and not self.queued_primitives:
            self._no_action_idle_streak += 1
            if self._no_action_idle_streak >= 3:
                self.stop(msg or "SkyDive 流控已结束（无新动作）")
                return
        else:
            self._no_action_idle_streak = 0

    def tick(self) -> None:
        """Called every 16 ms from Lab.tick(); drives queued primitives and non-blocking vision stream."""
        if not self.active:
            return
        if self.queued_primitives and not self.cell.busy:
            nxt = self.queued_primitives.popleft()
            ok, detail = self.execute_action(nxt)
            self.recent.append({"action": nxt, "ok": ok, "detail": detail})
            return
        if self.in_flight_id is not None or self.queued_primitives:
            return
        cadence = self.busy_cadence_s if self.cell.busy else self.idle_cadence_s
        if time.monotonic() - self.last_sent_t >= cadence:
            self._dispatch_frame()
