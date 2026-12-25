"""MSD wet lab. The model proposes a task. Only WetCell can move the simulated arm."""

import itertools
import json
import math
import os
import sys
import time
import traceback

if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    if "--sensor-worker" in sys.argv:
        from sensor_runtime import main

        main()
        sys.exit(0)
    if "--runtime-worker" in sys.argv:
        from robot_runtime import main

        main()
        sys.exit(0)

from dataclasses import asdict
from functools import wraps
from pathlib import Path

from agent_session import Session
from astro import Signal, SpeedScope
from coordinator import Coordinator, HumanIntent
from dex_ui import ContactDisplay, task_menu
from execution import ExecutionCommand
from flow import Flow, Mark
from lab_world import VERBS
from live_client import MODELS, LiveClient
from live_context import LiveContext
from physical_world import CATALOG
from planner_client import PlannerClient
from planning_track import PlanningTrack
from skydive_stream import SkyDiveStream
from PyQt6.QtCore import QSettings, QSignalBlocker, QStandardPaths, Qt, QTimer
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from robot_backend import SimulationBackend
from trace_panel import TracePanel
from viewport import Viewport

BASE = Path(__file__).parent
BIN = (
    Path(sys.executable).parent
    if getattr(sys, "frozen", False)
    else Path(os.environ.get("CARGO_TARGET_DIR", BASE.parent / "target")) / "release"
)
VENDORS = {
    "deepseek": "DeepSeek",
    "chatgpt": "ChatGPT 账号",
    "openai": "OpenAI API",
    "gemini": "Gemini API",
}


def guarded(slot):
    """Keep exceptions inside Python instead of crossing a Qt signal boundary."""

    @wraps(slot)
    def invoke(self, *args):
        try:
            return slot(self, *args)
        except Exception:  # noqa: BLE001 - final Qt boundary, report and halt the operation
            self.callback_error(*sys.exc_info())

    return invoke


def log_callback(kind, tb):
    # Store locations only. Exception messages, paths and locals may contain credentials.
    folder = Path(
        QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
    )
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "callbacks.log").open("a", encoding="utf8") as log:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), kind.__name__, file=log)
            for frame, line in traceback.walk_tb(tb):
                code = frame.f_code
                print(f"  {Path(code.co_filename).name}:{line} in {code.co_name}", file=log)
    except OSError:
        return "本地日志写入失败"
    return "详情见 callbacks.log"


def row(parent):
    items = QHBoxLayout()
    items.setSpacing(10)
    parent.addLayout(items)
    return items


def label(parent, text="", style="", stretch=0):
    w = QLabel(text)
    w.setObjectName(style)
    w.setTextFormat(Qt.TextFormat.PlainText)
    parent.addWidget(w, stretch)
    return w


def button(parent, text, slot, style=""):
    w = QPushButton(text)
    w.setObjectName(style)
    w.setCursor(Qt.CursorShape.PointingHandCursor)
    w.clicked.connect(slot)
    parent.addWidget(w)
    return w


class Lab(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MSD  /  G1 化学实验室")
        self.setStyleSheet((BASE / "lab_style.qss").read_text(encoding="utf8"))
        area = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1400, area.width() - 36), min(1000, area.height() - 60))
        self.cell = SimulationBackend()
        self.planner = PlannerClient(
            BIN / ("myskydive.exe" if sys.platform == "win32" else "myskydive"), parent=self
        )
        self.planner.finished.connect(self.dispatch_result)
        self.metadata_pending = False
        self.interrupted = None
        self.paused = False
        self.pending = False
        self.run = None
        self.epoch = 0
        self.profiles = {}
        self.session = None
        self.history = []
        self.results_seen = 0
        self.live = None
        self._pending_live_text = None
        self._live_run = None
        self.build_ui()
        self.coordinator = Coordinator(
            self.cell, self.planner, self.trace.add, self.tracks.set_plan
        )
        self.coordinator.enabled = self.look.isChecked()
        self.skydive_ctrl = SkyDiveStream(
            self.cell,
            self.coordinator,
            self.planner,
            get_view=lambda: self.view,
            get_provider_model=lambda: (
                self.provider.currentData(),
                self.model.currentText().strip(),
            ),
            on_trace=self.trace.add,
            on_status=self.status,
            on_track=self.tracks.set_plan,
            on_signal=self.signal.push,
            on_select=lambda key: self.select(key) if key in self.view.catalog() else None,
        )
        self.planner.progress.connect(self.coordinator.on_plan_progress)
        self.planner.action_delta.connect(self.skydive_ctrl.on_action_delta)
        self.tick_timer = QTimer(self)
        self.tick_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.tick_timer.timeout.connect(self.tick)
        self.last = time.perf_counter()
        self.tick_timer.start(16)
        self.refresh()
        self.request({"op": "providers"})
        QShortcut(QKeySequence("Escape"), self, activated=self.stop)
        if "--demo" in sys.argv:
            QTimer.singleShot(800, self.demo)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "scope"):
            self.scope.setVisible(event.size().width() >= 1190 and not self.cell.mode)
            self.hand_display.setVisible(event.size().width() >= 1190 and bool(self.cell.mode))
            self.speed.setVisible(event.size().width() >= 1020)

    def build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(14, 7, 14, 10)
        layout.setSpacing(5)
        head = row(layout)
        head.addWidget(Mark())
        label(head, "M Y S K Y D I V E", "title")
        label(head, "  /  G1", "sub")
        head.addStretch()
        self.scope = SpeedScope()
        head.addWidget(self.scope)
        self.hand_display = ContactDisplay()
        head.addWidget(self.hand_display)
        head.addStretch()
        self.meter = label(head, "●  SIM", "meta")
        self.view = Viewport(self.cell)
        self.view.picked.connect(self.select)
        self.view.contextRequested.connect(self.context_menu)
        self.view.driveRequested.connect(self.drive)
        self.base_menu = button(head, "底盘 ▾", self.base_controls, "flat")
        self.base_menu.setToolTip("方向键平移 G1，[ ] 转向，Shift + 左键指定底盘目的地")
        self.action_menu = button(head, "操作 ▾", self.object_menu, "flat")
        self.view.hud.timer.timeout.connect(self.selection_hint)
        self.speed = label(head, "CAM  0.84", "meta")
        self.view.speedChanged.connect(lambda value: self.speed.setText(f"CAM  {value / 100:.2f}"))
        self.trace = TracePanel(self.view)
        self.last_action = None
        button(head, "执行记录", self.trace.toggle, "flat")
        self.hud_btn = button(
            head,
            "力矢量",
            lambda checked: (
                setattr(self.view, "show_physics_hud", bool(checked)),
                self.view.update(),
            ),
            "flat",
        )
        self.hud_btn.setCheckable(True)
        self.hud_btn.setChecked(True)
        self.hud_btn.setToolTip("在 3D 视口叠加显示实时接触力矢量箭头与选中物体拉手运动轴")
        self.views = QComboBox()
        self.views.setObjectName("flat")
        self.views.addItems(
            [
                "主视角",
                "灵巧手",
                "台面俯视",
                "实验室全景",
                "仪器区",
                "转笔近景",
                "魔方近景",
                "干燥台物理区",
            ]
        )
        self.views.currentIndexChanged.connect(self.view.preset)
        head.addWidget(self.views)
        self.fabric_btn = button(head, "任务台 ▾", self.workstations, "flat")
        self.demo_btn = button(head, "▷  演示", self.demo, "flat")
        button(head, "↺  重置", self.reset, "flat")
        layout.addWidget(self.view, 1)
        self.inspector = self.view.hud.card
        info = QVBoxLayout(self.inspector)
        info.setContentsMargins(16, 39, 16, 18)
        info.setSpacing(9)
        title = row(info)
        self.item_name = label(title, "", "selected", 1)
        button(title, "×", lambda: self.select(None), "flat")
        self.description = label(info, "", "body")
        self.description.setWordWrap(True)
        self.position = label(info, "", "meta")
        self.suggest = button(info, "", lambda: self.prefill())
        actions = row(info)
        self.shortcuts = {}
        for key, title in [
            ("pick", "夹起"),
            ("weigh", "称重"),
            ("optical", "透光"),
            ("throw", "扔掉"),
        ]:
            self.shortcuts[key] = button(
                actions,
                title,
                lambda checked, k=key: self.experiment(
                    "return"
                    if k == "pick" and self.cell.state()["held"] == self.view.selected
                    else k
                ),
                "small",
            )
        self.readings = label(info, "", "result")
        self.readings.hide()
        self.readings.setWordWrap(True)
        state = row(layout)
        self.signal = Signal(self.cell)
        state.addWidget(self.signal, 3)
        self.flow = Flow()
        state.addWidget(self.flow, 3)
        self.tracks = PlanningTrack()
        state.addWidget(self.tracks)
        self.message = label(state, "方向键移动 G1  ·  右键操作物体", "status", 2)
        self.message.setWordWrap(True)
        self.message.setFixedHeight(40)
        self.readout = label(state, "", "meta")
        self.resume_btn = button(state, "继续规划", self.resume_plan)
        self.resume_btn.setToolTip("保留已完成动作，从当前画面和反馈继续")
        self.pause_btn = button(state, "暂停", self.pause)
        self.stop_btn = button(state, "停止", self.stop, "stop")
        self.stop_btn.setToolTip("Esc")
        composer = QFrame()
        composer.setObjectName("composer")
        line = QHBoxLayout(composer)
        line.setContentsMargins(10, 8, 9, 8)
        line.setSpacing(10)
        label(line, "❯", "chevron")
        self.prompt = QLineEdit()
        self.prompt.setPlaceholderText("选中物体，告诉 G1 要做什么…")
        self.prompt.setMaxLength(1200)
        self.prompt.returnPressed.connect(self.submit)
        line.addWidget(self.prompt, 1)
        self.voice = button(line, "语音 Live", self.toggle_voice, "voice")
        self.voice.setCheckable(True)
        self.voice.setToolTip(
            "开启 Gemini Live / OpenAI Realtime 语音对话直控通道（边说边干活；若要使用 DeepSeek Flash / ChatGPT GPT-6.1 Terra 视觉全双工，请用右侧「SkyDive 流控」）"
        )
        self.live_model = QComboBox()
        self.live_model.setAccessibleName("实时模型")
        self.live_model.setFixedWidth(168)
        for title, model in MODELS.items():
            self.live_model.addItem(title, model)
        self.live_model.activated.connect(
            lambda _: self.voice.isChecked() and self.toggle_voice(True)
        )
        line.addWidget(self.live_model)
        self.live_model.hide()
        self.preferences = QSettings()
        self.skydive = button(line, "SkyDive 流控", self.toggle_skydive, "lookahead")
        self.skydive.setCheckable(True)
        self.skydive.setChecked(self.preferences.value("skydive_stream", True, type=bool))
        self.skydive.setToolTip(
            "SkyDive 视觉-运动全双工：使用所选主力视觉模型（DeepSeek Flash / ChatGPT GPT-6.1 Terra 等）行级流式边吐边动，运动中持续看帧平滑改道、随时打字插话"
        )
        self.loop = button(line, "闭环", self.loop_mode, "flat")
        self.loop.setCheckable(True)
        self.loop.setChecked(True)
        self.loop.setToolTip(
            "闭环模式会逐步回传仿真画面和结果，每轮决策都调用模型。点击切换为单次规划。"
        )
        self.provider = QComboBox()
        self.provider.setObjectName("flat")
        for vendor, name in VENDORS.items():
            self.provider.addItem(name, vendor)
        self.look = button(line, "预取", self.toggle_lookahead, "lookahead")
        self.look.setCheckable(True)
        self.look.setChecked(self.preferences.value("lookahead", False, type=bool))
        self.look.setToolTip("Lookahead · 提前请求下一步，可能增加模型用量")
        self.provider.setCurrentIndex(
            self.provider.findData(self.preferences.value("planner", "deepseek"))
        )
        self.provider.setMinimumWidth(158)
        self.provider.currentIndexChanged.connect(self.provider_hint)
        self.provider.setAccessibleName("模型服务")
        line.addWidget(self.provider)
        self.model = QComboBox()
        self.model.setObjectName("plannerModel")
        self.model.setAccessibleName("规划模型")
        self.model.setFixedWidth(208)
        self.model.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.model.setMaxVisibleItems(12)
        self.model.view().setMinimumWidth(290)
        self.model.activated.connect(self.choose_model)
        line.addWidget(self.model)
        self.reload_models = button(line, "↻", self.refresh_models, "flat")
        self.reload_models.setAccessibleName("刷新模型列表")
        self.reload_models.setToolTip("读取本机 ChatGPT 目录或请求当前 API 的模型列表")
        self.go = button(line, "↑", self.submit, "go")
        self.go.setToolTip("Enter 改道  ·  Shift+Enter 追加  ·  Esc 停止")
        layout.addWidget(composer)

    def live_correction(self, epoch):
        self.epoch = epoch
        self.pending = False
        self.interrupted = None
        self.end_session()
        self.run = None
        self.flow.clear()
        self.signal.busy = False

    def detach_live(self, live):
        live.context.disconnect()
        if self.session and self.session.voice:
            if self.cell.busy:
                self.cell.steer(live.context.envelope(self.cell.latest(), {"op": "hold"}))
            self.live_correction(self.coordinator.live_correction())

    def _flush_live_run(self):
        run, self._live_run = self._live_run, None
        if not run or not run["plan"]:
            return
        started = run.pop("started_monotonic", time.monotonic())
        run.update(
            elapsed_ms=round((time.monotonic() - started) * 1000),
            final=self.cell.objects(),
            state=self.cell.state(),
            error=self.cell.error,
        )
        try:
            folder = (
                Path(
                    QStandardPaths.writableLocation(
                        QStandardPaths.StandardLocation.AppLocalDataLocation
                    )
                )
                / "runs"
            )
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{time.time_ns()}.json").write_text(
                json.dumps(run, ensure_ascii=False, indent=2), encoding="utf8"
            )
        except OSError:
            pass

    def close_live(self):
        self._pending_live_text = None
        live, self.live = self.live, None
        if live:
            live.done.set()
            try:
                self.detach_live(live)
            finally:
                live.close()
        self._flush_live_run()
        self.voice.setChecked(False)
        self.tracks.set_live("")

    @guarded
    def toggle_voice(self, on):
        self.close_live()
        self.live_model.setVisible(on)
        if not on:
            return
        context = LiveContext(self.cell, self.coordinator, self.submit_intent, self.live_correction)
        try:
            self.live = LiveClient(
                BIN / ("myskydive.exe" if sys.platform == "win32" else "myskydive"),
                context,
                self.live_model.currentData(),
            )
        except OSError:
            self.status("无法启动实时服务", True)
            return
        self.voice.setChecked(True)
        self._live_run = {
            "mode": "voice_live",
            "provider": "openai" if self.live.model == "gpt-realtime-2.1" else "gemini",
            "model": self.live.model,
            "model_ms": 0,
            "manual": None,
            "started_monotonic": time.monotonic(),
            "start_reading": len(self.cell.results),
            "plan": [],
            "events": [],
            "initial": self.cell.objects(),
        }
        self.live.event.connect(self.live_event)
        self.live.start()
        self.tracks.set_live("连接中")

    def publish_live(self):
        if self.live:
            msg = self.live.context.publish(self.cell.frame)
            if msg:
                self.live.send(msg)

    @guarded
    def live_event(self, msg):
        live = self.live
        if not live or self.sender() is not live:
            return
        kind = msg["type"]
        ctx = live.context
        if kind == "local_stop":
            self.trace.add("本地急停", "撤销全部运动权限")
            self.stop()
        elif kind in ("error", "closed"):
            message = msg.get("message", "实时连接关闭")
            self.close_live()
            self.trace.add("实时", message)
            self.status(message, True)
        elif kind == "audio_status":
            has_mic = bool(msg.get("mic"))
            self.trace.add("全双工", "语音+文字双通道就绪" if has_mic else "无麦克风，已启用纯文字+视觉全双工")
            if self.live and self.live.online.is_set():
                self.tracks.set_live("全双工·语音" if has_mic else "全双工·文本")
        elif kind == "connected":
            if ctx.connect(msg["generation"], msg["capabilities"]):
                self.tracks.set_live("全双工在线")
                self.trace.add(
                    "实时",
                    self.live_model.currentText()
                    + (" · 双臂全双工" if ctx.duplex_control else (" · 双臂" if ctx.bimanual else "")),
                )
                self.publish_live()
                if self._pending_live_text:
                    queued, self._pending_live_text = self._pending_live_text, None
                    if live.send_text(queued):
                        self.trace.add("全双工直发", queued)
                        self.signal.push(queued)
                        self.status("全双工直控中（秒级响应）…")
                else:
                    self.status("全双工已就绪（直接说话或打字，秒级直控）")
        elif kind == "context_rejected":
            self.trace.add("拒绝", "上下文已过期")
        elif kind == "reconnecting":
            self.detach_live(live)
            self.tracks.set_live("重连")
            self.trace.add("实时", "断线，旧工具失效")
        elif kind == "transcript":
            self.trace.add("字幕", msg["text"])
            self.tracks.set_live(msg["text"][:12])
        elif kind == "interrupted" and msg.get("scope") in ("action", "task"):
            if ctx.generation == msg["generation"] == live.generation:
                if self.cell.busy:
                    self.cell.steer(ctx.envelope(self.cell.latest(), {"op": "hold"}))
                self.live_correction(self.coordinator.live_correction())
                self.publish_live()
        elif kind == "tool_cancelled":
            if ctx.generation == msg["generation"]:
                ctx.seen.append(msg["call_id"])
        elif kind == "tool_call" and live.online.is_set() and not live.stopped.is_set():
            if (
                msg["generation"] != live.generation
                or msg["barrier"] != live.barrier
                or (msg["generation"], msg["call_id"]) in live.cancelled
            ):
                return
            try:
                result = ctx.dispatch(msg, live.sensor.observation if live.sensor else None)
                if self._live_run is not None:
                    self._live_run["plan"].append(
                        {"op": msg["name"], **(msg.get("arguments") or {})}
                    )
                if msg["name"] == "request_plan":
                    self.trace.add("深度规划", result.get("text", ""))
                else:
                    detail = result.get("text") or (
                        f"{result.get('op', '')} {result.get('object', '')}".strip()
                    )
                    self.trace.add("全双工直控", (msg["name"] + "  " + detail).strip())
                    self.status(f"全双工直控 · {msg['name']}" + (f" ({detail})" if detail else ""))
            except (KeyError, ValueError, TypeError, OverflowError) as exc:
                result = {"accepted": False, "reason": str(exc)}
                self.trace.add("拒绝", msg["name"] + "  " + str(exc))
            fields = {
                k: msg[k]
                for k in (
                    "live_id",
                    "generation",
                    "epoch",
                    "context_version",
                    "action_id",
                    "revision",
                    "name",
                    "call_id",
                )
            }
            live.send(dict(op="live_tool_result", **fields, result=result))
            self.publish_live()

    def toggle_skydive(self, on):
        self.preferences.setValue("skydive_stream", on)
        if not on:
            self.skydive_ctrl.stop("已切回传统规划模式")
        else:
            self.status("SkyDive 视觉-运动流控已开启（支持 DeepSeek Flash / ChatGPT GPT-6.1 Terra）")

    def toggle_lookahead(self, on):
        self.preferences.setValue("lookahead", on)
        self.coordinator.enabled = on
        if not on:
            self.coordinator.invalidate("关闭预取", True)

    def status(self, text, error=False):
        if self.message.text() == text:
            return
        self.message.setObjectName("error" if error else "status")
        self.message.style().unpolish(self.message)
        self.message.style().polish(self.message)
        self.message.setText(text)
        self.message.setToolTip(text)

    def loop_mode(self, on):
        self.loop.setText("闭环" if on else "单次")

    def load_models(self):
        vendor = self.provider.currentData()
        profile = self.profiles[vendor]
        ids = [*profile["models"], *self.preferences.value(f"catalog/{vendor}", [], type=list)]
        selected = self.preferences.value(f"model/{vendor}", profile["model"])
        editable = vendor != "chatgpt"
        if editable:
            ids.append(selected)
        new_editor = editable and not self.model.isEditable()
        with QSignalBlocker(self.model):
            self.model.clear()
            self.model.setEditable(editable)
            self.model.addItems(list(dict.fromkeys(ids)))
            if selected in ids:
                self.model.setCurrentText(selected)
            if new_editor:
                editor = self.model.lineEdit()
                editor.setMaxLength(200)
                editor.editingFinished.connect(self.choose_model)
        self.model.setToolTip(self.model.currentText() + ("  ·  可输入模型 ID" if editable else ""))
        self.provider.setToolTip(profile["hint"] if not profile["ready"] else VENDORS[vendor])

    def provider_hint(self):
        vendor = self.provider.currentData()
        self.preferences.setValue("planner", vendor)
        self.history.clear()
        if vendor in self.profiles:
            self.load_models()
            self.choose_model()
            self.refresh()

    def choose_model(self):
        vendor = self.provider.currentData()
        model = self.model.currentText().strip()
        if not model or vendor not in self.profiles:
            return
        key = f"model/{vendor}"
        if self.preferences.value(key) != model:
            self.history.clear()
            self.preferences.setValue(key, model)
        self.model.setToolTip(model)
        task = self.session
        if task and (task.model, task.provider) != (model, vendor):
            self.epoch = self.coordinator.switch_model()
            task.model, task.provider, task.epoch = model, vendor, self.epoch
            self.trace.add("模型切换", model)
            if self.pending:
                self.decide()
                return
        p = self.profiles[vendor]
        self.status(f"{VENDORS[vendor]}  ·  {model}" if p["ready"] else p["hint"], not p["ready"])

    def refresh_models(self):
        self.status("正在读取模型列表…")
        if self.profiles:
            self.request({"op": "models", "provider": self.provider.currentData()})
        else:
            self.request({"op": "providers"})
        self.refresh()

    def selection_hint(self):
        if self.message.text().startswith("已选中  ") and self.view.selected:
            key = self.view.selected
            title = self.view.renderer.scene.objects[key]["name"]
            self.status(
                "已选中  " + title + ("   ·   F 靠近查看" if self.view.hud.reveal is None else "")
            )

    def select(self, key):
        prev = self.view.selected
        catalog = self.view.catalog()
        if (
            not self.pending
            and prev
            and key
            and catalog[prev]["role"] == "movable"
            and catalog[key]["role"] == "target"
        ):
            self.prompt.setText(f"把{catalog[prev]['name']}移到{catalog[key]['name']}")
            self.prompt.setFocus()
        self.view.selected = key
        if key:
            obj = catalog[key]
            self.item_name.setText(obj["name"])
            self.description.setText(obj["description"])
            self.suggest.setVisible(obj["role"] != "movable")
            self.suggest.setText(
                {"target": "查看占用情况", "cloth": "叠好衣服"}.get(obj["role"], "询问这个物体")
            )
            for w in self.shortcuts.values():
                w.setVisible(obj["role"] == "movable")
        self.refresh()
        self.show_results(key)
        self.view.hud.select(key)
        if not self.cell.busy and not self.pending:
            self.status(
                "已选中  " + catalog[key]["name"] + "   ·   F 靠近查看"
                if key
                else "右键操作物体  ·  Shift + 左键移动 G1"
            )

    def experiment(self, op):
        name = self.view.catalog()[self.view.selected]["name"]
        tasks = {
            "pick": f"夹起{name}，保持夹持，等我下一条指令",
            "return": f"把{name}放回最初的位置",
            "weigh": f"给{name}称重，测完留在天平上",
            "optical": f"测量{name}的透光率",
            "throw": f"把{name}扔进回收箱",
        }
        self.prompt.setText(tasks[op])
        self.prompt.setFocus()

    def prefill(self):
        obj = self.view.catalog()[self.view.selected]
        key = self.view.selected
        name = obj["name"]
        if "repair" in obj["actions"]:
            self.manual(
                "修复" + name, {"op": "interact", "object": self.view.selected, "action": "repair"}
            )
            return
        if key == "dry_bench_4_top":
            self.prompt.setText(
                "打开干燥台 4 号上抽屉，拿出里面的记号笔，用笔尾按一下按钮，把笔放桌面再关上抽屉"
            )
        elif key == "oven_2_door":
            self.prompt.setText("用真实接触拉开 2 号烘箱门，再重新关上")
        elif key == "button":
            self.prompt.setText("用力控按一下干燥台弹簧按钮")
        elif key == "dial":
            self.prompt.setText("物理顺时针拧转旋钮 78 度")
        elif key == "trolley":
            self.prompt.setText("向前推动四轮物理转运车 150 毫米")
        else:
            self.prompt.setText(
                "帮我把这件 T 恤叠好"
                if obj["role"] == "cloth"
                else f"{name}现在放了什么？"
                if obj["role"] == "target"
                else f"介绍一下{name}在这个仿真场景中的作用"
            )
        self.prompt.setFocus()

    def show_results(self, key):
        measurements = {m["op"]: m for m in self.cell.results if m["object"] == key}
        parts = [f"{m['value']:.2f} {m['unit']}" for m in measurements.values()]
        self.readings.setText("   /   ".join(parts))
        self.readings.setToolTip("称重 · 接触力换算     透光率 · 模拟 525 nm 光源")
        self.readings.setVisible(bool(parts))
        self.inspector.layout().activate()
        self.inspector.adjustSize()
        self.view.hud.animate()

    def refresh(self):
        busy = self.cell.busy
        idle = not (busy or self.pending)
        self.loop.setEnabled(idle)
        self.fabric_btn.setText(
            {"pen": "转笔", "puzzle": "魔方"}.get(
                self.cell.mode, "衣物" if self.cell.fabric else "任务台"
            )
            + " ▾"
        )
        self.fabric_btn.setEnabled(idle or bool(busy and self.cell.mode == "pen"))
        self.base_menu.setEnabled(idle)
        self.action_menu.setEnabled(idle and bool(self.view.selected))
        self.prompt.setPlaceholderText(
            "输入转笔目标角度或要求还原魔方…"
            if self.cell.mode
            else "说说下一步…"
            if self.cell.held
            else "例如「夹起它，称重、测透光率，再放回原位」"
            if self.view.selected in self.cell.bodies
            else "选中物体，告诉 G1 要做什么…"
        )
        self.resume_btn.setVisible(idle and self.interrupted is not None)
        self.resume_btn.setEnabled(bool(self.profiles))
        self.pause_btn.setVisible(busy)
        self.pause_btn.setText("继续" if self.paused else "暂停")
        self.stop_btn.setVisible(not idle or self.skydive_ctrl.active)
        self.reload_models.setEnabled(
            idle
            and not self.metadata_pending
            and (not self.profiles or self.profiles[self.provider.currentData()]["ready"])
        )
        self.model.setEnabled(bool(self.profiles))
        self.demo_btn.setEnabled(idle)
        self.go.setEnabled(bool(self.profiles))
        self.tracks.update_motion(self.cell.frame)
        self.provider.setEnabled(bool(self.profiles))
        s = self.cell.state()
        self.scope.setVisible(self.width() >= 1190 and not self.cell.mode)
        self.hand_display.setVisible(self.width() >= 1190 and bool(self.cell.mode))
        if self.cell.mode:
            self.hand_display.refresh(s)
        x, y, z = map(round, s["tcp_mm"])
        body = s["body"]
        self.readout.setText(f"G1   {body['x']:+.0f}   {body['y']:+.0f} mm    {body['yaw']:.0f}°")
        self.readout.setToolTip(
            f"底盘位移 / 朝向      手指 {x:+} {y:+} {z} mm   开度 {s['gap_mm']:.1f} mm"
        )
        if self.cell.mode == "pen":
            self.readout.setText(
                f"ROLL  {s['dex']['accumulated_deg']:+.1f}°    {s['dex']['mass_g']:.1f} g"
            )
        if self.cell.mode == "puzzle":
            self.readout.setText(
                "SOLVED" if s["dex"]["is_solved"] else f"{len(s['dex']['history'])} MOVES"
            )
        self.readout.setVisible(not self.flow.isVisible())
        for w in self.shortcuts.values():
            w.setEnabled(idle)
        self.suggest.setEnabled(idle)
        if self.view.selected:
            obj = self.cell.objects(only=self.view.selected)[0]
            pos = obj.get("position_mm")
            details = obj["description"] + (
                "   ·   " + obj["state"] if obj["state"] != "就绪" else ""
            )
            if self.description.text() != details:
                self.description.setText(details)
                self.inspector.adjustSize()
            if obj["role"] == "movable":
                for op, w in self.shortcuts.items():
                    w.setVisible(op in obj["actions"] or op == "pick" and obj["held"])
                self.suggest.setVisible("repair" in obj["actions"])
                if "repair" in obj["actions"]:
                    self.suggest.setText("修复")
            self.position.setVisible(pos is not None)
            if pos is not None:
                x, y, z = map(round, pos)
                details = f"XYZ   {x:+.0f}   {y:+.0f}   {z:.0f} mm"
                if obj["role"] == "movable":
                    self.shortcuts["pick"].setText("放回" if obj["held"] else "夹起")
                    if obj["held"]:
                        details += "    夹持中"
                elif obj["role"] == "target":
                    other = obj.get("occupied_by")
                    details += "\n" + (
                        self.view.renderer.scene.objects[other]["name"] if other else "空闲"
                    )
                self.position.setText(details)

    def cancel_request(self):
        old = self.epoch
        self.epoch += 1
        self.coordinator.epoch = self.epoch
        self.coordinator.invalidate("取消", not self.cell.closed)
        self.coordinator.requests.clear()
        self.coordinator.deferred = None
        self.pending = False
        self.planner.cancel_epoch(old)

    def suspend_plan(self, text):
        if self.session is not None:
            self.interrupted, self.session = self.session, None
            self.trace.add("中断", f"已保留 {len(self.interrupted.steps)} 步执行结果")
        self.report_error(text)
        self.refresh()

    @guarded
    def resume_plan(self, checked=False):
        if self.interrupted is None or self.pending or self.cell.busy:
            return
        if not self.model.currentText().strip():
            self.status("请选择模型再继续。", True)
            return
        self.session, self.interrupted = self.interrupted, None
        self.epoch = max(self.epoch, self.cell.epoch) + 1
        self.coordinator.epoch = self.epoch
        self.session.epoch = self.epoch
        self.session.provider = self.provider.currentData()
        self.session.model = self.model.currentText().strip()
        self.trace.add("继续", self.session.prompt)
        self.signal.push(self.session.prompt)
        self.decide()

    def report_error(self, text):
        self.end_session()
        self.trace.add("错误", text)
        self.status(text, True)

    def callback_error(self, kind, exc, tb):
        detail = log_callback(kind, tb)
        self.tick_timer.stop()
        self.view.refinement.stop()
        self.view.hud.timer.stop()
        self.cancel_request()
        self.end_session()
        self.paused = self.view.paused = self.signal.busy = False
        if not self.cell.closed:
            self.cell.stop()
        self.run = None
        self.flow.clear()
        self.meter.setText("●  SIM")
        self.report_error(f"操作已停止，{kind.__name__} · {detail}")
        try:
            self.refresh()
        except Exception as error:  # noqa: BLE001 - never recurse from the exception hook
            # A failing renderer/state snapshot must not trigger a callback loop.
            log_callback(type(error), error.__traceback__)
            self.status("场景状态异常，请重置仿真。", True)

    @guarded
    def request(self, payload):
        if payload.get("op") in ("providers", "models"):
            self.metadata_pending = True
            payload["kind"] = "metadata"
        self.planner.submit(payload)

    @guarded
    def submit(self, checked=False):
        text = self.prompt.text().strip()
        if text.strip(" .,!。！，").casefold() in (
            "停止",
            "停下",
            "紧急停止",
            "stop",
            "emergency stop",
        ):
            self.prompt.clear()
            self.stop()
            return
        if not text:
            return
        if self.voice.isChecked() and self.live:
            if self.live.model == "gemini-live-duplex-1":
                self.status(
                    "Duplex 1 仅支持语音+视觉直控；打字秒级全双工请切到「Gemini Live 1」",
                    True,
                )
                return
            if self.live.online.is_set() and self.live.context.connected:
                self.publish_live()
                if self.live.send_text(text):
                    self.prompt.clear()
                    self.trace.add("全双工直发", text)
                    self.signal.push(text)
                    self.status("全双工直控中（秒级响应）…")
                    return
            self._pending_live_text = text
            self.prompt.clear()
            self.trace.add("全双工排队", text)
            self.status("全双工正在握手（约 1 秒），就绪后立即直发…")
            return
        if not self.profiles:
            self.status("正在读取模型配置，请稍候。")
            return
        model = self.model.currentText().strip()
        if not model:
            self.status("请选择或输入模型 ID。", True)
            return
        self.choose_model()
        catalog = self.view.catalog()
        if self.view.selected and self.view.selected not in catalog:
            self.select(None)
            self.status("选中的物体已不在场景中，请重新选择。", True)
            return
        self.prompt.clear()
        append = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)
        if self.skydive.isChecked() and not self.cell.mode:
            self.end_session()
            self.interrupted = None
            self.run = None
            self.flow.clear()
            self.skydive_ctrl.submit(text, append=append, selected=self.view.selected)
            return
        self.submit_intent(
            HumanIntent(text, "append" if append else "replace", selected=self.view.selected)
        )

    def submit_intent(self, intent):
        if intent.mode == "stop":
            self.stop()
            return
        if self.paused and intent.mode == "append":
            self.pause()
        old = self.session
        active = bool(old or self.cell.busy or self.pending)
        before = dict(self.cell.frame.execution.active_action or {})
        self.epoch = self.coordinator.submit_intent(intent)
        if self.paused:
            self.pause()
        if intent.mode == "append" and old:
            old.prompt += "\n随后：" + intent.text
            old.selected = intent.selected or old.selected
            old.interjection = asdict(intent)
            old.closed = True
            old.epoch = self.epoch
            if self.cell.busy:
                return
            self.decide()
            return
        if self.run is not None and intent.mode == "replace":
            self.collect_events()
            self.run = None
            self.flow.clear()
        self.end_session()
        self.interrupted = None
        self.scope.reset()
        self.signal.push(intent.text)
        self.trace.add("指令", intent.text)
        self.view.render_frame()
        self.session = Session(
            intent.text,
            self.provider.currentData(),
            self.view,
            self.loop.isChecked(),
            self.model.currentText().strip(),
            epoch=self.epoch,
        )
        self.session.voice = intent.source == "voice"
        self.session.selected = intent.selected
        if intent.mode == "append":
            self.session.closed = True
        if active:
            self.session.interjection = {**asdict(intent), "previous_action": before}
        if intent.mode == "append" and self.cell.busy:
            return
        self.decide()

    def collect_events(self):
        for event in self.cell.poll_events():
            if event.kind == "handoff":
                self.trace.handoff(event.detail["phase"], self.cell.frame)
            if event.kind == "contact_verified":
                self.trace.contact_evidence(event.detail)
            if event.kind == "scene_contact":
                d = event.detail or {}
                parts = [
                    d.get("arm"),
                    d.get("object") or d.get("target") or d.get("body") or d.get("geom"),
                    d.get("part") or d.get("stage"),
                ]
                force = d.get("force_n", d.get("peak_n"))
                if isinstance(force, (int, float)):
                    parts.append(f"接触力 {force:.2f} N")
                disp = d.get("displacement_mm", d.get("travel_mm", d.get("delta_mm")))
                if isinstance(disp, (int, float)):
                    parts.append(f"位移 {disp:.1f} mm")
                if isinstance(d.get("angle_deg"), (int, float)):
                    parts.append(f"角度 {d['angle_deg']:.1f}°")
                if d.get("reason") or d.get("message"):
                    parts.append(str(d.get("reason") or d.get("message")))
                self.trace.add(
                    "物理接触",
                    " · ".join(str(x) for x in parts if x) or "检测到场景接触",
                )
            if event.kind == "primitive" and event.detail.get("stage") in (
                "Blocked",
                "LostContact",
                "Reobserve",
                "Fault",
            ):
                self.trace.add(
                    "原语",
                    f"{event.detail.get('object', '')} · {event.detail['stage']}",
                )
            if event.kind in ("release_denied", "tracking_lost"):
                self.trace.add("拒绝", event.detail.get("reason", "目标丢失，制动并重新观察"))
            self.coordinator.on_execution_event(event)
            self.skydive_ctrl.on_execution_event(event)
            if self._live_run is not None:
                self._live_run["events"].append(asdict(event))
            if self.run is not None:
                row = asdict(event)
                self.run["events"].append(row)
                if (
                    self.session
                    and event.session_id == self.session.session_id
                    and event.kind == "action_finished"
                ):
                    self.session.record(self.cell, {"state": self.cell.state(), "events": [row]})
                if event.kind == "prefetch_hit":
                    self.run["plan"].append(dict(self.cell.frame.execution.active_action or {}))
                    if self.cell.frame.execution.active_action:
                        self.run["plan"][-1] = dict(self.cell.frame.execution.active_action)
                        self.flow.begin([self.run["plan"][-1]], self.cell.held)
            if event.kind == "fault" and self.run is None:
                self.cancel_request()
                self.signal.busy = False
                self.flow.clear()
                self.report_error(event.detail["reason"])
                self.refresh()

    def end_session(self):
        if self.session and self.session.steps:
            self.history.append(self.session.history())
        self.session = None

    @guarded
    def decide(self):
        task = self.session
        if not task:
            return
        self.pending = True
        self.signal.busy = True
        self.flow.waiting()
        self.refresh()
        seq = len(task.steps) + 1
        self.trace.add("观察", f"第 {seq} 次观察  ·  {self.cell.status}")
        self.status(f"{task.model}  /  第 {seq} 次决策…")
        self.view.render_frame()
        try:
            self.coordinator.request(self.plan_payload())
        except ValueError as exc:
            self.pending = False
            self.suspend_plan(str(exc))

    def plan_payload(self):
        if self.session.voice:
            sensor = self.live.sensor if self.live else None
            frame = sensor.last if sensor else None
            if not frame or frame.age_ms > 100:
                raise ValueError("实时相机未就绪")
            return self.session.request(self.view, self.history, frame.rgba["head"])
        return self.session.request(self.view, self.history)

    @guarded
    def dispatch_result(self, ctx, result):
        if ctx.get("op") in ("models", "providers"):
            self.receive(ctx, result)
            return
        if ctx.get("op") == "stream_step":
            self.skydive_ctrl.on_turn_done(ctx, result)
            return
        if self.live and (
            self.live.stopped.is_set()
            or (self.session and self.session.voice and not self.live.online.is_set())
        ):
            return
        if self.coordinator.on_plan_result(ctx, result):
            self.receive(ctx, result)

    @guarded
    def receive(self, ctx, result):
        vendor = ctx.get("provider")
        op = ctx.get("op")
        if op in ("providers", "models"):
            self.metadata_pending = False
            self.refresh()
            if vendor and vendor != self.provider.currentData():
                return
            if result["type"] != "result":
                reason = result.get("error", "目录请求已取消")
                self.trace.add("错误", reason)
                if not self.pending and not self.cell.busy:
                    self.status(reason, True)
                return
        else:
            task = self.session
            if (
                not self.pending
                or not task
                or ctx.get("kind") != "foreground"
                or ctx.get("session_id") != task.session_id
                or ctx.get("epoch") != self.epoch
                or ctx.get("observation_seq") != task.observation_seq
                or vendor != task.provider
                or (ctx.get("model") and ctx["model"] != task.model)
            ):
                return
            self.pending = False
            self.signal.busy = False
            self.flow.clear()
            self.refresh()
            if result["type"] != "result":
                self.suspend_plan(result.get("error", "规划已取消"))
                return
        if op == "models":
            ids = result["models"]
            if vendor == "chatgpt":
                self.profiles[vendor]["models"] = ids
            else:
                self.preferences.setValue(f"catalog/{vendor}", ids)
            self.load_models()
            if not self.pending and not self.cell.busy:
                self.status(f"已读取 {len(ids)} 个模型  ·  {self.model.currentText()}")
            return
        if op == "providers":
            for p in result["providers"]:
                i = self.provider.findData(p["id"])
                if i == -1:
                    continue
                self.provider.setItemData(
                    i, p["model"] if p["ready"] else p["hint"], Qt.ItemDataRole.ToolTipRole
                )
                suffix = "" if p["ready"] else " · 未配置"
                self.provider.setItemText(i, VENDORS[p["id"]] + suffix)
                self.profiles[p["id"]] = p
            self.load_models()
            self.refresh()
            return
        plan = result.get("plan")
        if (
            not isinstance(plan, list)
            or not isinstance(result.get("message"), str)
            or not isinstance(result.get("ms"), int)
        ):
            self.report_error("模型计划格式无效，请重试。")
            return
        catalog = self.view.catalog()
        for step in plan:
            if not isinstance(step, dict) or not isinstance(step.get("op"), str):
                self.report_error("模型动作格式无效，请重试。")
                return
            if any(
                step[key] not in catalog for key in ("object", "target") if step.get(key) is not None
            ):
                self.report_error("计划引用的物体已不在场景中，请重新选择。")
                return
        self.trace.add(
            "模型",
            VENDORS[vendor] + f" · {result['model']} · {result['ms']} ms\n" + result["message"],
        )
        if (
            ctx.get("selected") == "measuring_set"
            and self.cell.held
            and "托盘" in self.session.prompt
            and plan
        ):
            self.end_session()
            self.status("量器托盘已满，继续保持夹持。", True)
            self.trace.add("保护", "托盘不可承托，禁止替代放置")
            return
        self.trace.add("规划", "新计划已就绪")
        tasks = []
        for action in plan:
            if action["op"] == "inspect":
                self.select(action["object"])
                if action["object"] in ("dry_bench_4_top", "oven_2_door", "trolley", "button", "dial"):
                    tasks.append(action)
            else:
                tasks.append(action)
        if (
            tasks
            and tasks[0].get("object")
            and (self.view.selected is None or tasks[0]["object"] == "shirt")
        ):
            self.select(tasks[0]["object"])
        if tasks:
            self.execute(tasks, vendor, result["ms"])
        else:
            if self.session and self.session.steps:
                self.signal.elapsed = time.monotonic() - self.session.start
                self.trace.add(
                    "完成" if self.session.steps[-1]["outcome"]["ok"] else "停止",
                    f"累计 {self.signal.elapsed:.2f} s  ·  {len(self.session.steps)} 次执行",
                )
            self.end_session()
            self.status(result["message"])

    @guarded
    def manual(self, title, step):
        if self.cell.busy or self.pending:
            return
        self.trace.add("手动", title)
        self.execute([step], "local", 0, title)

    def drive(self, params):
        if "object" in params:
            self.manual("驶向物体", dict(op="navigate", **params))
        else:
            self.manual("移动底盘", dict(op="drive", **params))

    def base_controls(self):
        menu = QMenu(self)
        menu.addAction("Shift + 左键指定目的地").setEnabled(False)
        for text, params in [
            ("前进 25 cm   ↑", {"forward": 250}),
            ("后退 50 cm   ↓", {"forward": -500}),
            ("左移 35 cm   ←", {"right": -350}),
            ("右移 35 cm   →", {"right": 350}),
            ("左转 45°", {"turn": 45}),
            ("右转 45°", {"turn": -45}),
        ]:
            menu.addAction(
                text, lambda checked=False, t=text, p=params: self.manual(t, dict(op="drive", **p))
            )
        menu.addSeparator()
        menu.addAction("绕台移动演示", self.route_demo)
        menu.addAction("返回中央台", lambda: self.manual("返回中央台", {"op": "home"}))
        if self.view.selected:
            key = self.view.selected
            menu.addAction(
                "驶向选中物体",
                lambda: self.manual("驶向选中物体", {"op": "navigate", "object": key}),
            )
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(self.base_menu.mapToGlobal(self.base_menu.rect().bottomLeft()))

    @guarded
    def route_demo(self, checked=False):
        if self.pending or self.cell.busy:
            return
        self.execute(
            [{"op": "drive", "x": 0, "y": -2000}, {"op": "drive", "turn": 180}, {"op": "home"}],
            "local",
            0,
            "G1 绕过实验台，转向并回到起点",
        )

    def object_menu(self):
        self.context_menu(
            self.view.selected, self.action_menu.mapToGlobal(self.action_menu.rect().bottomLeft())
        )

    def context_menu(self, key, point):
        if not key or self.pending or self.cell.busy:
            return
        if self.view.selected != key:
            self.select(key)
        obj = self.view.catalog()[key]
        menu = QMenu(self)
        menu.addAction(obj["name"]).setEnabled(False)
        menu.addSeparator()

        def add(title, step):
            menu.addAction(
                title, lambda checked=False: self.manual(title + " · " + obj["name"], step)
            )

        def interact(op):
            add(VERBS[op], {"op": "interact", "object": key, "action": op})

        if obj["role"] == "dex":
            if key == "pen":
                add("正向滚转 120°", {"op": "spin", "degrees": 120})
            else:
                add("打乱魔方", {"op": "scramble", "count": 3})
        elif obj.get("physical"):
            add("驶向这里", {"op": "navigate", "object": key})
            if key == "dry_bench_4_top":
                add("物理拉开抽屉（真实接触）", {"op": "slide", "object": key, "distance_mm": 275})
                add("物理关上抽屉（真实接触）", {"op": "slide", "object": key, "action": "close"})
                add("核验抽屉内容", {"op": "inspect", "object": key})
                add(
                    "左手持续扶持抽屉",
                    {"op": "support", "object": key, "arm": "left", "action": "hold"},
                )
                add(
                    "松开左手扶持",
                    {"op": "support", "object": key, "arm": "left", "action": "release"},
                )
            elif key == "oven_2_door":
                add("物理拉开烘箱门（真实接触）", {"op": "rotate", "object": key, "angle_deg": 24})
                add("物理关上烘箱门（真实接触）", {"op": "rotate", "object": key, "action": "close"})
            elif key == "button":
                add("真实力控按压按钮", {"op": "apply_wrench", "object": key, "force_n": 3.6})
            elif key == "dial":
                add("物理顺时针拧转 78°", {"op": "rotate", "object": key, "angle_deg": 78})
                add("物理逆时针拧转 -60°", {"op": "rotate", "object": key, "angle_deg": -60})
            elif key == "trolley":
                add("物理向前推车 150 mm", {"op": "slide", "object": key, "distance_mm": 150})
            elif obj.get("kind") == "free":
                add("五指真实抓起", {"op": "pick", "object": key})
                add("承托放回台面", {"op": "place", "object": key})
                if key == "marker":
                    add(
                        "用笔尾按物理按钮（工具传力）",
                        {"op": "tool_use", "object": "marker", "target": "button"},
                    )
                    add(
                        "柔顺放回抽屉",
                        {"op": "insert", "object": "marker", "target": "dry_bench_4_top"},
                    )
                elif key == "rod_14":
                    add(
                        "用推杆推动独立盖子",
                        {"op": "tool_use", "object": "rod_14", "target": "cap_13"},
                    )
                elif key.startswith("vial"):
                    add("柔顺放入开口培养皿", {"op": "insert", "object": key, "target": "dish_10"})
        elif "repair" not in obj["actions"]:
            if key.startswith("g1"):
                add("转身 45°", {"op": "drive", "turn": 45})
                add("张开手指", {"op": "open", "arm": "left" if key == "g1_left" else "right"})
                add("闭合手指", {"op": "close", "arm": "left" if key == "g1_left" else "right"})
                add("转动头部", {"op": "body", "head_yaw": 45})
            else:
                add("驶向这里", {"op": "navigate", "object": key})
                if key not in CATALOG and obj["role"] in ("fixture", "movable"):
                    menu.addAction(
                        "让模型自己想办法物理操作",
                        lambda checked=False, name=obj["name"]: (
                            self.prompt.setText(
                                f"请走过去，自己规划站位、伸手真实接触并操作{name}（严禁隔空动画，用双手真实接触完成）"
                            ),
                            self.prompt.setFocus(),
                        ),
                    )
            for op in obj["actions"]:
                if op in VERBS and op not in ("break", "repair", "restore"):
                    interact(op)
            names = {
                "pick": "夹起",
                "drop": "松手",
                "throw": "扔入回收箱",
                "return": "归还原位",
                "weigh": "称重",
                "optical": "测透光率",
                "fold": "折叠",
                "unfold": "铺平",
            }
            for op, text in names.items():
                if op in obj["actions"]:
                    add(text, {"op": op, "object": key})
            if key in self.cell.bodies:
                add(
                    "右手交给左手（真实五指交接）",
                    {"op": "handoff", "object": key, "from": "right", "to": "left"},
                )
            if obj["role"] == "movable":
                for letter in "ABC":
                    add(
                        "放到 " + letter,
                        {"op": "transfer", "object": key, "target": "station_" + letter.lower()},
                    )
        if obj["role"] != "dex" and not obj.get("physical"):
            menu.addSeparator()
            interact("repair" if "repair" in obj["actions"] else "break")
            interact("restore")
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(point)

    def demo_dry_station(self):
        if self.cell.busy or self.pending:
            return
        self.reset()
        plan = [
            {"op": "navigate", "object": "dry_bench_4_top"},
            {"op": "slide", "object": "dry_bench_4_top", "distance_mm": 275},
            {"op": "inspect", "object": "dry_bench_4_top"},
            {"op": "pick", "object": "marker"},
            {"op": "tool_use", "object": "marker", "target": "button"},
            {"op": "place", "object": "marker"},
            {"op": "slide", "object": "dry_bench_4_top", "action": "close"},
        ]
        self.select("dry_bench_4_top")
        self.execute(plan, "local", 0, "干燥台真物理：开抽屉→取笔→笔尾按键→放桌→关屉")
        self.status("正在执行干燥台真物理接触任务（可在右上视角切至「干燥台物理区」观看）")

    def demo_handoff(self):
        if self.cell.busy or self.pending:
            return
        self.reset()
        plan = [
            {"op": "pick", "object": "bottle", "arm": "right"},
            {"op": "handoff", "object": "bottle", "from": "right", "to": "left"},
            {"op": "transfer", "object": "bottle", "target": "station_c"},
        ]
        self.select("bottle")
        self.execute(plan, "local", 0, "双手真五指交接：琥珀瓶 右→左→C区")

    def demo_bimanual_choreography(self):
        if self.cell.busy or self.pending:
            return
        self.reset()
        plan = [
            {
                "op": "dual_reach",
                "left_x": 380.0,
                "left_y": -110.0,
                "left_z": 165.0,
                "right_x": -110.0,
                "right_y": -110.0,
                "right_z": 165.0,
                "duration": 0.75,
                "allow_contact": True,
                "limit_n": 20.0,
            },
            {"op": "hand_posture", "arm": "left", "posture": "power_wrap", "duration": 0.28},
            {"op": "hand_posture", "arm": "right", "posture": "hook", "duration": 0.28},
            {
                "op": "bimanual_move",
                "direction": [0.0, 0.0, 1.0],
                "distance_mm": 85.0,
                "speed_mm_s": 85.0,
                "squeeze_n": 3.0,
                "limit_n": 22.0,
            },
            {
                "op": "bimanual_move",
                "left_direction": [-1.0, 0.0, 0.0],
                "left_distance_mm": 65.0,
                "right_direction": [1.0, 0.0, 0.0],
                "right_distance_mm": 65.0,
                "speed_mm_s": 85.0,
                "limit_n": 22.0,
            },
            {"op": "hand_posture", "arm": "left", "posture": "open", "duration": 0.25},
            {"op": "hand_posture", "arm": "right", "posture": "open", "duration": 0.25},
        ]
        self.execute(plan, "local", 0, "双手 500 Hz 同步协同：双臂对位 → 22-DoF 手型 → 同步夹升与配合")
        self.status("正在演示双手 500 Hz 同步协同操作（工具栏「力矢量」可查看实时接触力）")

    def demo_dual_drawer_interact(self):
        if self.cell.busy or self.pending:
            return
        self.reset()
        self.select("case_1_top")
        plan = [
            {"op": "navigate", "object": "case_1_top"},
            {"op": "hand_posture", "arm": "right", "posture": "hook", "duration": 0.25},
            {
                "op": "reach",
                "arm": "right",
                "x": 3075.0,
                "y": 2474.0,
                "z": 95.0,
                "allow_contact": True,
                "limit_n": 24.0,
                "duration": 0.8,
            },
            {
                "op": "reach",
                "arm": "right",
                "x": 3075.0,
                "y": 2519.0,
                "z": 0.0,
                "allow_contact": True,
                "limit_n": 25.0,
                "duration": 0.55,
            },
            {
                "op": "compliant_move",
                "arm": "right",
                "direction": [0.0, -1.0, 0.0],
                "distance_mm": 210.0,
                "speed_mm_s": 120.0,
                "limit_n": 30.0,
                "mobile_follow": True,
            },
        ]
        self.execute(plan, "local", 0, "全屋任意抽屉真物理拉出（无宏指令 + 钩手 + 全身柔顺退让）")
        self.status("正在用通用接触原语真实拉开 1 号柜上抽屉（看 3D 粉色接触力矢量）")

    def workstations(self):
        task_menu(self)

    @guarded
    def prepare(self, mode):
        if self.cell.busy or self.pending:
            return
        self.reset()
        if mode == "cloth":
            self.swap()
            return
        if mode == "wet":
            return
        self.cell.prepare(mode)
        if mode == "pen":
            prompt = "请让右手沿笔杆轴正向滚转一圈，误差 5 度以内停下。"
            note = "随机笔杆已就位，建议手动选择「转笔近景」。"
        else:
            prompt = "自主还原当前魔方，根据每一步的色块预测和实际结果继续。"
            note = "三阶魔方已随机打乱，建议手动选择「魔方近景」。"
        self.view.render_frame()
        self.select(mode)
        self.prompt.setText(prompt)
        self.status(note)

    def disturb(self):
        pen = self.cell.mode == "pen"
        if pen and self.cell.busy:
            self.cell.disturb()
            self.trace.add("扰动", "对笔杆施加反向力矩，检查接触与滚转误差")

    def swap(self):
        try:
            self.cell.prepare("wet" if self.cell.fabric else "cloth")
        except ValueError as e:
            self.status(str(e), True)
            return
        self.prompt.clear()
        self.flow.clear()
        self.view.render_frame()
        self.select("shirt" if self.cell.fabric else None)
        self.status("已切换台面")

    def demo(self):
        if self.cell.mode == "pen":
            self.manual("闭环滚转 120°", {"op": "spin", "degrees": 120})
            return
        if self.cell.mode == "puzzle":
            self.manual("转动魔方 U 面", {"op": "twist", "face": "U", "turns": 1})
            return
        cloth = self.cell.fabric
        self.reset()
        if cloth:
            self.swap()
            self.execute([{"op": "fold", "object": "shirt", "part": "all"}], "local", 0)
            return
        self.select("jar")
        self.execute(
            [{"op": action, "object": "jar"} for action in ("pick", "weigh", "optical", "return")],
            "local",
            0,
        )

    def execute(self, tasks, provider, ms, manual_title=None):
        self.interrupted = None
        self.scope.reset()
        self.run = {
            "manual": manual_title,
            "decision": 1 + len(self.session.steps) if self.session else 0,
            "provider": provider,
            "model_ms": ms,
            "model": self.session.model if self.session and provider != "local" else None,
            "start_reading": len(self.cell.results),
            "plan": tasks,
            "initial": self.cell.objects(),
        }
        if provider == "local":
            self.signal.push(
                manual_title
                if manual_title
                else "叠好 T 恤  /  左袖  /  右袖  /  下摆"
                if self.cell.fabric
                else "夹起样品罐  /  称重  /  透光检测  /  归位"
            )
        self.run["base_start"] = self.cell.body_axes.tolist()
        self.run["plan_ready_ms"] = round((time.monotonic() - self.signal.started) * 1000)
        self.run["motion_start_ms"] = None
        self.signal.busy = True
        self.flow.begin(tasks, self.cell.state()["held"])
        self.trace.add("计划", " → ".join(self.flow.steps))
        self.last_action = None
        if not self.prompt.hasFocus():
            self.view.setFocus()
        if self.session:
            result = self.cell.submit(
                ExecutionCommand(
                    tuple(tasks), self.session.epoch, self.session.session_id, self.run["decision"]
                )
            )
            if not result.accepted:
                self.run = None
                self.suspend_plan(result.reason)
                return
        else:
            self.cell.start(tasks)

        self.run["events"] = []
        self.flow.track(self.cell, False)
        self.last = self.window_start = time.perf_counter()
        self.frames = self.residual = 0
        self.refresh()
        if self.cell.busy:
            self.tick_timer.start(16)
        else:
            self.finish()

    @guarded
    def tick(self):
        now = time.perf_counter()
        dt = min(now - self.last, 0.08)
        self.last = now
        if not self.cell.sync():
            return
        self.collect_events()
        self.publish_live()
        self.skydive_ctrl.tick()
        if self.run is None:
            self.view.render_frame(dt)
            self.refresh()
            if not self.cell.busy and self.coordinator.deferred:
                ctx, result = self.coordinator.deferred
                self.coordinator.deferred = None
                self.receive(ctx, result)
            return
        if self.cell.route_points and self.run.get("route_mm") != self.cell.route_points:
            route = self.run["route_mm"] = self.cell.route_points
            length = sum(math.dist(a, b) for a, b in itertools.pairwise(route))
            self.trace.add("路线", f"{len(route) - 1} 段  ·  {length / 1000:.2f} m")
        self.scope.sample(self.cell.tcp_speed)
        if self.run["motion_start_ms"] is None and (
            (self.cell.mode == "pen" and abs(self.cell.state()["dex"]["angular_speed_deg_s"]) > 5)
            or self.scope.last > 0.004
            or any(abs(a - b) > 0.1 for a, b in zip(self.cell.body_axes, self.run["base_start"]))
            or self.cell.state()["joint_motion"]
        ):
            self.run["motion_start_ms"] = round((time.monotonic() - self.signal.started) * 1000)
            self.trace.add("响应", f"首次检测到运动  +{self.run['motion_start_ms']} ms")
        if self.cell.busy:
            if self.cell.status != self.last_action and (
                self.cell.mode != "pen" or self.last_action is None
            ):
                self.last_action = self.cell.status
                self.trace.add("执行", self.last_action)
            self.flow.track(self.cell, False)
        if len(self.cell.results) != self.results_seen:
            self.results_seen = len(self.cell.results)
            m = self.cell.results[-1]
            proof = (
                f"{m['force_n']:.4f} N" if m["op"] == "weigh" else f"525 nm · {m['path_mm']:.2f} mm"
            )
            self.trace.add(
                "读数", f"{m['value']:.2f} {m['unit']}   ·   {proof}   ·   {m['samples']} 次采样"
            )
            self.show_results(self.view.selected)
        self.view.render_frame(dt)
        if self.cell.busy and not (self.session and self.session.voice):
            self.coordinator.on_observation(
                self.cell.frame, self.session, lambda: self.session.request(self.view, self.history)
            )
        self.refresh()
        self.frames += 1
        if now - self.window_start >= 1:
            self.meter.setText(f"SIM   {self.frames / (now - self.window_start):.0f} FPS  ")
            self.frames = 0
            self.window_start = now
        if not self.cell.busy:
            self.finish()
        else:
            if self.cell.status in ("底盘移动", "底盘转向"):
                x, y, yaw = self.cell.body_axes[:3]
                self.status(f"{self.cell.status}   {x:+.0f}  {y:+.0f} mm  /  {yaw:.0f}°")
            else:
                self.status(self.cell.status + "   ·   " + self.origin())

    def origin(self):
        if self.run["provider"] == "local":
            return "手动控制" if self.run["manual"] else "本地演示"
        return VENDORS[self.run["provider"]] + f"   {self.run['model_ms']} ms"

    def finish(self):

        self.collect_events()
        self.coordinator.invalidate("动作已结束")
        self.signal.busy = False
        self.signal.elapsed = time.monotonic() - self.signal.started
        self.scope.finished = True
        self.scope.update()
        self.run.update(
            elapsed_ms=round(self.signal.elapsed * 1000), peak_tcp_m_s=round(self.scope.peak, 3)
        )
        self.trace.add(
            "计时", f"总用时 {self.signal.elapsed:.2f} s  ·  手指峰值 {self.scope.peak:.2f} m/s"
        )
        self.meter.setText("●  SIM")
        failed = self.cell.error or self.cell.status == "已停止"
        self.flow.set_phase(
            self.flow.index if failed else len(self.flow.steps), "halt" if failed else "done"
        )
        result = self.cell.status
        if not failed and len(self.cell.results) > self.run["start_reading"]:
            rows = self.cell.results[self.run["start_reading"] :]
            result += "   ·   " + "  /  ".join(f"{m['value']:.2f} {m['unit']}" for m in rows)
        self.trace.add("错误" if self.cell.error else ("停止" if failed else "完成"), result)
        if (
            not failed
            and self.cell.last_throw
            and any(a["op"] == "throw" for a in self.run["plan"])
        ):
            impact = self.cell.last_throw
            result = "已落入回收箱" if impact["in_bin"] else f"落点 {impact['position_mm']} mm"
        if self.cell.mode == "pen" and not failed:
            info = self.cell.state()["dex"]
            result = f"累计 {info['accumulated_deg']:+.2f}°   ·   {sum(v > 0 for v in info['contacts'].values())} 指接触"
            self.trace.add("反馈", result)
        elif self.cell.mode == "puzzle" and not failed:
            result = "六面已还原" if self.cell.state()["dex"]["is_solved"] else "已更新 54 个色块"
            self.trace.add("反馈", result)
        self.status(result, bool(self.cell.error))
        self.inspector.adjustSize()
        self.message.setToolTip(self.origin())
        self.run.update(final=self.cell.objects(), state=self.cell.state(), error=self.cell.error)
        folder = (
            Path(
                QStandardPaths.writableLocation(
                    QStandardPaths.StandardLocation.AppLocalDataLocation
                )
            )
            / "runs"
        )
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{time.time_ns()}.json").write_text(
            json.dumps(self.run, ensure_ascii=False, indent=2), encoding="utf8"
        )
        self.refresh()
        task = self.session
        self.run = None
        self.coordinator.appended = False
        if task:
            if self.cell.error:
                self.suspend_plan(self.cell.error)
            elif task.closed and self.cell.status != "已停止" and len(task.steps) < 16:
                self.trace.add("反馈", self.cell.status)
                self.decide()
            else:
                self.end_session()

    def pause(self):
        self.coordinator.invalidate("暂停", True)
        self.paused = not self.paused
        self.cell.pause(self.paused)
        self.view.paused = self.paused
        self.view.render_frame()
        self.flow.track(self.cell, self.paused)
        if self.paused:
            self.tick_timer.stop()
            self.meter.setText("PAUSED")
            self.status("已暂停")
        else:
            self.last = self.window_start = time.perf_counter()
            self.frames = 0
            self.tick_timer.start(16)
        self.refresh()

    @guarded
    def stop(self, checked=False):
        self.interrupted = None
        self.skydive_ctrl.stop()
        if self.pending:
            self.flow.clear()
        self.epoch = self.coordinator.stop()
        self.toggle_voice(False)
        self.signal.busy = False
        self.pending = self.paused = self.view.paused = False
        if self.run is not None:
            self.finish()
        self.end_session()
        self.tick_timer.start(16)
        self.status("已停止")
        self.refresh()

    def reset(self):
        self.stop()
        self.cell.reset()
        self.cell.poll_events()
        self.scope.reset()
        self.signal.elapsed = None
        self.trace.clear()
        self.history.clear()
        self.results_seen = 0
        self.flow.clear()
        self.prompt.clear()
        self.view.render_frame()
        self.select(None)
        self.status("已重置，点选物体或直接输入指令。")

    def closeEvent(self, event):
        self.tick_timer.stop()
        self.skydive_ctrl.stop()
        self.close_live()
        self.cancel_request()
        self.cell.close()
        self.planner.close()
        self.view.close_renderer()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setOrganizationName("MySkyDive")
    app.setApplicationName("MSD Wet Lab")
    if any(arg.split("=", 1)[0] in ("--driver", "--camera") for arg in sys.argv[1:]):
        from device_monitor import monitor_args

        monitor = monitor_args(sys.argv[1:])
        monitor.show()
        sys.exit(app.exec())
    window = Lab()
    sys.excepthook = window.callback_error
    if "--self-test" in sys.argv:
        from self_check import check

        check(window, BIN)
        sys.exit(0)
    window.show()
    sys.exit(app.exec())
