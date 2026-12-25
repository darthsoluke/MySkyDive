"""SkyDive continuous visual-motor full-duplex controller v2 (M16 & M19).

Event-driven + graded-cadence visual-motor streaming for vision models
(DeepSeek Flash, ChatGPT GPT-6.1 Terra, etc.) with:
- Token-by-token NDJSON TTFT action execution
- Idempotent anti-thrashing gate (zero self-preemption of in-flight primitives)
- Post-done motion settlement verification
- Full flight-recorder run logging to `MSD Wet Lab/runs/<timestamp_ns>.json`
"""

from __future__ import annotations

import base64
import json
import time
from collections import deque
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from observation import thaw
from perception_mode import PerceptionMode
from physical_context import hidden_ids, model_state, redact
from PIL import Image

STEER_OPS = frozenset(
    ("reach", "move", "amend", "grip", "hand_posture", "open", "close", "hold", "cancel")
)


def _default_runs_dir() -> Path | None:
    try:
        from PyQt6.QtCore import QStandardPaths

        loc = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.AppLocalDataLocation
        )
        if loc:
            return Path(loc) / "runs"
    except Exception:  # noqa: BLE001
        return None
    return None


def _same_primitive(act: dict, active: dict) -> bool:
    if not active or not act:
        return False
    op1 = act.get("op")
    op2 = active.get("op")
    obj1 = act.get("object")
    obj2 = active.get("object")
    if op1 == op2 and obj1 == obj2 and act.get("target") == active.get("target"):
        return True
    # weigh / optical / transfer / place / return already include picking obj2 internally.
    if (
        op1 == "pick"
        and obj1
        and obj1 == obj2
        and op2 in ("pick", "transfer", "place", "return", "weigh", "optical", "throw")
    ):
        return True
    return False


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
        runs_dir: Path | None = None,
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
        self.runs_dir = runs_dir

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

        # Graded cadences (M16.3):
        self.event_cadence_s = 0.04
        self.idle_cadence_s = 0.12
        self.servo_cadence_s = 0.35
        self.primitive_monitor_cadence_s = 1.60

        self._wake_immediate = False
        self._human_barge_pending = False
        self._pending_done: str | None = None
        self._no_action_idle_streak = 0
        self._run_log: dict | None = None
        self._active_turn_log: dict | None = None

    def _start_run_log(self, text: str) -> None:
        provider, model = self.get_provider_model()
        self._run_log = {
            "mode": "skydive_stream",
            "goal": text,
            "manual": None,
            "provider": provider,
            "model": model,
            "model_ms": 0,
            "started_monotonic": time.monotonic(),
            "start_reading": len(getattr(self.cell, "results", ()) or ()),
            "plan": [],
            "turns": [],
            "events": [],
            "initial": self.cell.objects(),
        }
        self._active_turn_log = None

    def _flush_run_log(self, stop_reason: str | None = None) -> None:
        run = self._run_log
        self._run_log = None
        self._active_turn_log = None
        if run is None:
            return
        started = run.pop("started_monotonic", time.monotonic())
        elapsed_ms = round((time.monotonic() - started) * 1000)
        turn_ms = [t["ms"] for t in run["turns"] if isinstance(t.get("ms"), int)]
        first_ms = [
            t["first_action_ms"]
            for t in run["turns"]
            if isinstance(t.get("first_action_ms"), int)
        ]
        run.update(
            elapsed_ms=elapsed_ms,
            model_ms=turn_ms[0] if len(turn_ms) == 1 else (round(sum(turn_ms) / len(turn_ms)) if turn_ms else 0),
            first_action_ms=first_ms[0] if first_ms else None,
            stop_reason=stop_reason,
            final=self.cell.objects(),
            state=self.cell.state(),
            error=getattr(self.cell, "error", None),
        )
        folder = self.runs_dir or _default_runs_dir()
        if folder is None:
            return
        try:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{time.time_ns()}.json").write_text(
                json.dumps(run, ensure_ascii=False, indent=2), encoding="utf8"
            )
        except OSError:
            pass

    def submit(self, text: str, *, append: bool = False, selected: str | None = None) -> None:
        """Start a new continuous SkyDive visual-motor stream, or barge in instantaneously."""
        if self.active:
            if self.in_flight_id is not None:
                self.planner.cancel(self.in_flight_id)
                self.in_flight_id = None
            self.queued_primitives.clear()
            self._pending_done = None
            self._human_barge_pending = True
            self._wake_immediate = True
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
            if self._run_log is not None:
                self._run_log["goal"] = self.goal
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
        self._wake_immediate = False
        self._human_barge_pending = False
        self._pending_done = None
        self._no_action_idle_streak = 0
        self._start_run_log(text)
        self.on_trace("SkyDive 流控", text)
        self.on_signal(text)
        self._dispatch_frame()

    def stop(self, reason: str | None = None) -> None:
        if self.in_flight_id is not None:
            self.planner.cancel(self.in_flight_id)
            self.in_flight_id = None
        self.queued_primitives.clear()
        self._pending_done = None
        self._wake_immediate = False
        self._human_barge_pending = False
        was_active = self.active
        self.active = False
        self._flush_run_log(reason)
        if was_active:
            self.on_track("待命", False)
            if reason:
                self.on_status(reason, False)

    def on_execution_event(self, event) -> None:
        """React immediately to physical state transitions instead of polling blindly."""
        if not self.active:
            return
        if self._run_log is not None:
            try:
                self._run_log["events"].append(asdict(event))
            except TypeError:
                pass
        if event.kind in (
            "action_finished",
            "action_failed",
            "fault",
            "grasp_lost",
            "release_denied",
            "tracking_lost",
            "handoff",
        ):
            self._wake_immediate = True
            if event.kind in ("action_failed", "fault", "grasp_lost") and self._pending_done is not None:
                # Motion failed after model prematurely predicted done -> re-wake for recovery!
                self._pending_done = None
        elif event.kind == "scene_contact":
            detail = event.detail or {}
            force = detail.get("peak_n", detail.get("force_n", 0.0))
            if isinstance(force, (int, float)) and force >= 6.0:
                self._wake_immediate = True

    def build_payload(self, view, provider: str, model: str) -> dict:
        """Build a compact 512x320 JPEG + lean 3D/tactile/active-action payload."""
        buf = BytesIO()
        image = Image.fromarray(view.rgba).convert("RGB").resize((512, 320))
        image.save(buf, "JPEG", quality=72)
        raw_state = view.cell.state()
        catalog = view.catalog()
        hidden = hidden_ids(raw_state, catalog.values())
        perception_mode = getattr(view.cell, "perception_mode", PerceptionMode.SIM_TRUTH)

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
        execution = getattr(frame, "execution", None)
        active_action = thaw(getattr(execution, "active_action", None) or {})
        progress = round(float(getattr(execution, "progress", 0.0) or 0.0), 3)
        nearby = thaw(raw_state.get("nearby_geometry") or robot_frame.get("nearby_geometry") or [])
        contacts = thaw(raw_state.get("active_contacts") or robot_frame.get("active_contacts") or [])
        if hidden:
            active_action = redact(active_action, hidden) or {}
            nearby = [item for item in (redact(nearby, hidden) or []) if item and item != {}]
            contacts = [item for item in (redact(contacts, hidden) or []) if item and item != {}]

        held_obj = raw_state.get("held")
        held_arm = raw_state.get("grasp_arm") or ("right" if held_obj else None)

        compact_state = {
            "tcp_mm": [round(float(v), 1) for v in raw_state.get("tcp_mm", (0, 0, 0))],
            "left_tcp_mm": [round(float(v), 1) for v in raw_state.get("left_tcp_mm", (0, 0, 0))],
            "arm_workspace": {
                "right": "x<=220 (cube/jar/bottle/vial_*/station_a|b|c)",
                "left": "x>220 (measuring_set/measure_*/left_palm)",
            },
            "held": held_obj,
            "held_arm": held_arm,
            "palm_hold": raw_state.get("palm_hold"),
            "busy": bool(raw_state.get("busy")),
            "active_action": active_action,
            "progress": progress,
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
        self._wake_immediate = False
        view = self.get_view()
        view.render_frame()
        payload = self.build_payload(view, provider, model)
        self.turn_emitted_primitive = False
        self.last_sent_t = time.monotonic()
        self._active_turn_log = {
            "step": self.step,
            "provider": provider,
            "model": model,
            "busy_at_send": payload["state"]["busy"],
            "active_at_send": payload["state"]["active_action"],
            "dispatched": [],
        }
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
        if self._active_turn_log is not None:
            self._active_turn_log["dispatched"].append(
                {"index": idx, "ms": ms, "action": action, "ok": ok, "detail": detail}
            )
        if ok and detail not in ("already_executing", "already_holding") and self._run_log is not None:
            self._run_log["plan"].append(action)
        if detail in ("already_executing", "already_holding"):
            self.recent.append({"action": action, "ok": True, "detail": detail})
            return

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
        """Route fast arm/hand ops to 500 Hz steer(), primitives to idempotent/preemptive live_primitive()."""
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
        if op == "place" and isinstance(target, str) and target and "x" not in act and "y" not in act:
            op = "transfer"
            act = {"op": "transfer", "object": obj, "target": target}

        held_item = f.grasp.object_id or f.robot.get("held")
        held_side = f.robot.get("grasp_arm") or ("right" if held_item else None)
        side = act.get("arm", "right")

        # M16.2 / M17.4: Protect active stable grasp against redundant close/pick or illegal finger-mode switch.
        if held_item and side == held_side:
            if op == "pick" and obj == held_item and not self._human_barge_pending:
                return True, "already_holding"
            if op == "close" or (
                op == "grip"
                and "posture" not in act
                and float(act.get("gap", 0.0)) <= float(f.robot.get("gap_mm", 44.0)) + 2.0
            ):
                return True, "already_holding"
            if op in ("hand", "hand_posture"):
                return (
                    False,
                    f"当前{side}手正稳定持有{held_item}；旋转请用 move(yaw=...)，换手请用 handoff，放下请用 place/transfer",
                )

        # M16.2: Idempotent anti-thrashing gate — never self-preempt an in-flight primitive matching the same goal!
        cur_active = thaw(f.execution.active_action or {})
        if f.robot.get("busy") and not self._human_barge_pending and _same_primitive(act, cur_active):
            return True, "already_executing"

        # Non-blocking concurrent arm/hand/head steering!
        if op in STEER_OPS or (
            op == "body"
            and set(act.keys()) <= {"op", "head_yaw", "head_pitch", "duration"}
        ):
            # Do not steal arm lock mid-primitive unless user explicitly barged in.
            if (
                op in ("reach", "move", "amend")
                and f.robot.get("busy")
                and cur_active
                and cur_active.get("op") not in STEER_OPS
                and not self._human_barge_pending
            ):
                return True, "already_executing"
            if op == "body":
                act = {"op": "gaze", **{k: v for k, v in act.items() if k in ("head_yaw", "head_pitch")}}
            elif op in ("open", "close"):
                act = {"op": "grip", "arm": side, "gap": 88.0 if op == "open" else 0.0}
            elif op in ("reach", "move"):
                act.setdefault("arm", "right")
            elif (
                op == "amend"
                and isinstance(act.get("delta_position_mm"), (list, tuple))
                and len(act["delta_position_mm"]) == 3
            ):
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
                if res.accepted:
                    self._human_barge_pending = False
                return bool(res.accepted), res.reason or "ok"
            except (ValueError, KeyError, TypeError) as exc:
                return False, str(exc)

        # Whole-body / dual-arm / bench / physical primitive.
        if self.turn_emitted_primitive and f.robot.get("busy"):
            self.queued_primitives.append(act)
            return True, "queued"
        try:
            self.turn_emitted_primitive = True
            self._human_barge_pending = False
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
        turn_log = self._active_turn_log
        self._active_turn_log = None
        if turn_log is not None and self._run_log is not None:
            turn_log.update(
                type=result.get("type"),
                status=result.get("status"),
                message=result.get("message"),
                rejected=result.get("rejected") or [],
                first_action_ms=result.get("first_action_ms"),
                ms=result.get("ms"),
                error=result.get("error"),
            )
            self._run_log["turns"].append(turn_log)

        if result.get("type") != "result":
            err = result.get("error", "流控中断")
            self.on_trace("流控错误", err)
            self.stop(err)
            self.on_status(err, True)
            return
        status = result.get("status", "continue")
        msg = result.get("message", "")
        actions = result.get("actions") or []
        rejected = result.get("rejected") or []
        for item in rejected:
            if isinstance(item, dict) and isinstance(item.get("action"), dict):
                bad_act = item["action"]
                bad_err = str(item.get("error") or "动作格式或对象无效")
                self.on_trace("流控校验拒绝", f"{bad_act.get('op', '?')} · {bad_err}")
                self.recent.append({"action": bad_act, "ok": False, "detail": bad_err})
        ms = result.get("ms")
        first_ms = result.get("first_action_ms")
        model = result.get("model") or ctx.get("model", "")
        if first_ms is not None:
            self.on_track(f"{model} · {first_ms}ms", True)
        elif ms is not None:
            self.on_track(f"{model} · {ms}ms", True)
        if msg:
            self.on_trace("流控反馈", f"{model} ({ms} ms) · {msg}")

        if rejected and not actions:
            # Never declare done or silently idle out on the first rejected turn; wake immediately with `recent` error feedback!
            if status == "done":
                status = "continue"
            self._wake_immediate = True

        if status == "done":
            # M16.4: Defer completion until in-flight/queued physical motion settles & check error!
            if self.cell.busy or self.queued_primitives:
                self._pending_done = msg or "SkyDive 流控已完成"
                return
            if getattr(self.cell, "error", None):
                self._wake_immediate = True
                return
            self.stop(msg or "SkyDive 流控已完成")
            return
        if status == "blocked":
            reason = msg or "SkyDive 流控阻塞"
            self.stop(reason)
            self.on_status(reason, True)
            return
        if not actions and not self.cell.busy and not self.queued_primitives:
            self._no_action_idle_streak += 1
            if self._no_action_idle_streak >= 3:
                self.stop(msg or "SkyDive 流控已结束（无新动作）")
                return
        else:
            self._no_action_idle_streak = 0

    def tick(self) -> None:
        """Called every 16 ms from Lab.tick(); drives queued primitives, post-done verification, and graded vision stream."""
        if not self.active:
            return
        if self.queued_primitives and not self.cell.busy:
            nxt = self.queued_primitives.popleft()
            self.turn_emitted_primitive = False
            ok, detail = self.execute_action(nxt)
            if ok and detail not in ("already_executing", "already_holding") and self._run_log is not None:
                self._run_log["plan"].append(nxt)
            self.recent.append({"action": nxt, "ok": ok, "detail": detail})
            return

        # M16.4: Post-done settlement check.
        if self._pending_done is not None:
            if self.cell.busy or self.queued_primitives:
                return
            done_msg = self._pending_done
            self._pending_done = None
            if getattr(self.cell, "error", None):
                # Tail of motion failed -> wake model for recovery instead of false completion!
                self._wake_immediate = True
            else:
                self.stop(done_msg)
                return

        if self.in_flight_id is not None or self.queued_primitives:
            return

        # M16.3: Event-driven + graded cadence.
        if self._wake_immediate:
            cadence = self.event_cadence_s
        elif self.cell.busy:
            cadence = self.primitive_monitor_cadence_s
        elif (getattr(getattr(self.cell, "frame", None), "robot", None) or {}).get("arm_channels"):
            cadence = self.servo_cadence_s
        else:
            cadence = self.idle_cadence_s

        if time.monotonic() - self.last_sent_t >= cadence:
            self._dispatch_frame()
