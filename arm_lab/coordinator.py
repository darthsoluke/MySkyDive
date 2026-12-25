"""Intent fences and speculative planning. Physics owns the commit decision."""

import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from typing import Literal

from execution import ActionCandidate, ExecutionCommand, HaltReason, HaltRequest
from lookahead import Lookahead


@dataclass(frozen=True, slots=True)
class HumanIntent:
    text: str
    mode: Literal["replace", "append", "stop"] = "replace"
    source: Literal["text", "voice"] = "text"
    selected: str | None = None
    timestamp_ns: int = field(default_factory=time.monotonic_ns)


class Coordinator:
    def __init__(self, backend, planner, trace, track):
        self.backend = backend
        self.planner = planner
        self.trace = trace
        self.track = track
        self.epoch = 0
        self.latency = defaultdict(lambda: deque(maxlen=16))
        self.enabled = False
        self.spec = None
        self.staged = False
        self.attempted = None
        self.deferred = None
        self.appended = False
        self.metrics = defaultdict(int)
        self.requests = {}

    def submit_intent(self, intent):
        if intent.mode == "stop":
            return self.stop()
        if intent.mode == "append" and self.backend.busy:
            old_epoch = self.epoch
            self.backend.request_halt(HaltRequest(self.backend.epoch, HaltReason.APPEND))
            self.epoch = max(self.backend.epoch, self.epoch) + 1
            self.planner.cancel_epoch(old_epoch)
            self.invalidate("追加意图")
            self.appended = True
            self.trace("追加", intent.text)
            return self.epoch
        old = self.epoch
        self.epoch = max(old, self.backend.epoch) + 2
        moving = self.backend.busy
        if moving:
            self.backend.request_halt(HaltRequest(self.epoch - 1, HaltReason.PREEMPT))
        self.planner.cancel_epoch(old)
        if moving or self.requests:
            self.trace("插话", intent.text)
            self.trace("撤销", f"旧计划 {old} 已失效")
        if moving:
            self.trace("制动", "保持当前夹持，撤销剩余动作")
        self.invalidate("任务替换")
        self.track("重新规划" if moving else "待命", False)
        self.requests.clear()
        self.appended = False
        self.deferred = None
        return self.epoch

    def invalidate(self, reason, revoke=False):
        if revoke and self.staged:
            self.backend.request_halt(HaltRequest(self.backend.epoch, HaltReason.INVALIDATE))
        if self.spec:
            rid, _, _ = self.spec
            self.planner.cancel(rid)
            self.requests.pop(rid, None)
            self.metrics["cancelled"] += 1
        if self.spec or self.staged:
            self.trace("预取废弃", reason)
            self.track("待命", False)
        self.spec = None
        self.staged = False

    def live_primitive(self, frame, action, live_id, *, preempt=False):
        if frame.execution.paused:
            raise ValueError("请先暂停当前动作并重新观察")
        if preempt and frame.robot.get("arm_channels"):
            for side in list(frame.robot.get("arm_channels") or ()):
                try:
                    self.backend.steer({"op": "cancel", "arm": side})
                except ValueError:
                    pass
            frame = self.backend.latest()
        if frame.robot["busy"]:
            if not preempt:
                raise ValueError("请先暂停当前动作并重新观察")
            halt_epoch = max(frame.epoch, self.epoch) + 1
            self.backend.request_halt(HaltRequest(halt_epoch, HaltReason.PREEMPT))
            deadline = time.monotonic() + 0.35
            while time.monotonic() < deadline:
                frame = self.backend.latest()
                if not frame.robot["busy"]:
                    break
                time.sleep(0.005)
            frame = self.backend.latest()
            if frame.robot["busy"]:
                raise ValueError("正在制动旧动作，请稍候")
        epoch = max(frame.epoch, self.epoch) + 1
        guard = (
            frame.session_id,
            frame.epoch,
            frame.execution.action_id,
            frame.grasp.revision,
            frame.robot["mechanism_revision"],
            frame.robot["drawer_inspected"],
        )
        cmd = ExecutionCommand(
            (action,), epoch, live_id, frame.execution.action_id + 1, live_guard=guard
        )
        result = self.backend.submit(cmd)
        if not result.accepted:
            raise ValueError(result.reason)
        return self.live_correction(epoch)

    def live_correction(self,epoch=None):
        self.invalidate("实时纠偏", True)
        self.planner.cancel_epoch(self.epoch)
        self.requests.clear()
        self.deferred = None
        self.appended = False
        self.epoch = epoch if epoch is not None else max(self.backend.epoch, self.epoch) + 1
        self.track("实时纠偏", False)
        return self.epoch

    def switch_model(self):
        old = self.epoch
        self.epoch = max(old, self.backend.epoch) + 1
        self.invalidate("切换模型", True)
        self.planner.cancel_epoch(old)
        self.requests.clear()
        self.deferred = None
        self.track("模型已切换", False)
        return self.epoch

    def stop(self):
        old = self.epoch
        self.epoch = max(old, self.backend.epoch) + 1
        self.backend.request_halt(HaltRequest(self.epoch, HaltReason.STOP))
        self.planner.cancel_epoch(old)
        self.invalidate("停止")
        self.requests.clear()
        self.appended = False
        self.deferred = None
        self.track("已停止", False)
        return self.epoch

    def request(self, payload):
        rid = self.planner.submit(payload)
        self.requests[rid] = (payload["kind"], payload["model"], time.monotonic())
        self.metrics["calls"] += 1
        self.track("预取" if payload["kind"] == "speculative" else "推理", True)
        return rid

    def on_plan_progress(self, msg):
        request = self.requests.get(msg["id"])
        if request and msg.get("epoch") == self.epoch:
            label = {"accepted": "已接收", "waiting_model": "推理中", "streaming": "接收中"}[
                msg["type"]
            ]
            self.track(("预取 · " if request[0] == "speculative" else "") + label, True)

    def on_observation(self, snapshot, session, make_request):
        if self.spec and self.spec[1].grasp_revision != snapshot.grasp.revision:
            self.invalidate("持物状态已改变")
        if (
            not self.enabled
            or not session
            or not session.closed
            or self.appended
            or self.spec
            or self.staged
        ):
            return
        if session.session_id != snapshot.session_id or session.epoch != snapshot.epoch:
            return
        key = (snapshot.session_id, snapshot.epoch, snapshot.execution.action_id)
        if self.attempted == key or key[-1] >= 16:
            return
        pred = Lookahead.predict(snapshot)
        if pred is None or not Lookahead.schedule(pred, self.latency[session.model]):
            return
        self.attempted = key
        payload = make_request()
        payload.update(
            kind="speculative", predicted=asdict(pred), action_id=pred.parent_action_id + 1
        )
        self.spec = (self.request(payload), pred, session.model)
        self.metrics["sent"] += 1
        self.trace("预取开始", f"动作 {key[-1]} · 预计剩余 {pred.remaining_s:.2f} s")

    def on_plan_result(self, ctx, result):
        rid = result.get("id")
        request = self.requests.pop(rid, None)
        if not request or ctx.get("epoch") != self.epoch:
            return False
        if result["type"] == "result":
            self.latency[request[1]].append(time.monotonic() - request[2])
        if result.get("model", request[1]) != request[1]:
            return False
        if request[0] == "foreground":
            self.track("计划就绪" if result["type"] == "result" else "中断", False)
            if self.backend.busy:
                self.deferred = (ctx, result)
                self.trace("规划", "等待制动完成")
                return False
            return True
        if not self.spec or self.spec[0] != rid:
            return False
        _, pred, model = self.spec
        self.spec = None
        plan = result.get("plan", [])
        if (
            result["type"] == "result"
            and result.get("model") == model
            and Lookahead.safe(plan, pred.held)
        ):
            cmd = ExecutionCommand(
                tuple(plan), pred.epoch, pred.session_id, pred.parent_action_id + 1
            )
            accepted = self.backend.commit_candidate(
                ActionCandidate(cmd, pred.parent_action_id, pred.scene_revision, pred)
            )
            if accepted.accepted:
                self.staged = True
                self.track("候选就绪", False)
                return False
        self.trace("预取废弃", "需按实际终态重算")
        self.track("待复核", False)
        return False

    def on_execution_event(self, e):
        if e.kind == "handoff":
            self.invalidate("交接阶段已改变", True)
        if e.kind == "prefetch_hit":
            self.staged = False
            self.metrics["hits"] += 1
            self.trace("预取命中", f"控制步 {e.seq} · 动作 {e.action_id}")
            self.track("预取命中", False)
        elif e.kind == "prefetch_discarded":
            self.staged = False
            self.trace("预取废弃", e.detail["reason"])
            self.track("待复核", False)
        elif e.kind == "action_started":
            self.trace("动作开始", f"{e.action_id} · {e.detail['action']['op']}")
        elif e.kind == "halted":
            self.trace(
                "持物稳定" if self.backend.frame.grasp.stable else "已停止",
                f"保持 {e.detail['held']}" if e.detail["held"] else "底盘已停止",
            )
        elif e.kind in ("fault", "grasp_lost"):
            self.invalidate("执行故障")
            self.deferred = None
