"""MSD wet lab. The model proposes a task. Only WetCell can move the simulated arm."""

import itertools
import json
import math
import os
import sys
import time
import traceback
from functools import wraps
from pathlib import Path

from agent_session import Session
from astro import Signal, SpeedScope
from dex_ui import ContactDisplay, task_menu
from flow import Flow, Mark
from lab_world import VERBS
from plant import DT
from PyQt6.QtCore import QProcess, QSettings, QSignalBlocker, QStandardPaths, Qt, QTimer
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
from trace_panel import TracePanel
from viewport import Viewport
from wet_cell import WetCell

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
        self.cell = WetCell()
        self.port = self.worker = None
        self.interrupted = None
        self.paused = False
        self.pending = False
        self.run = None
        self.seq = 0
        self.profiles = {}
        self.session = None
        self.history = []
        self.results_seen = 0
        self.build_ui()
        self.tick_timer = QTimer(self)
        self.tick_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.tick_timer.timeout.connect(self.tick)
        self.refresh()
        self.request({"op": "providers"})
        QShortcut(QKeySequence("Escape"), self, activated=self.stop)
        if "--demo" in sys.argv:
            QTimer.singleShot(800, self.demo)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "scope"):
            self.scope.setVisible(event.size().width() >= 1190 and not self.cell.dex.mode)
            self.hand_display.setVisible(event.size().width() >= 1190 and bool(self.cell.dex.mode))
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
        self.views = QComboBox()
        self.views.setObjectName("flat")
        self.views.addItems(
            ["主视角", "灵巧手", "台面俯视", "实验室全景", "仪器区", "转笔近景", "魔方近景"]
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
        state.addWidget(self.flow, 4)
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
        self.preferences = QSettings()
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
        self.go.setToolTip("执行  ·  Enter")
        layout.addWidget(composer)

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
        p = self.profiles[vendor]
        self.status(f"{VENDORS[vendor]}  ·  {model}" if p["ready"] else p["hint"], not p["ready"])

    def refresh_models(self):
        self.status("正在读取模型列表…")
        self.request({"op": "models", "provider": self.provider.currentData()})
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
        name = obj["name"]
        if "repair" in obj["actions"]:
            self.manual(
                "修复" + name, {"op": "interact", "object": self.view.selected, "action": "repair"}
            )
            return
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
                self.cell.dex.mode, "衣物" if self.cell.fabric else "任务台"
            )
            + " ▾"
        )
        self.fabric_btn.setEnabled(idle or bool(busy and self.cell.dex.pen))
        self.base_menu.setEnabled(idle)
        self.action_menu.setEnabled(idle and bool(self.view.selected))
        self.prompt.setReadOnly(self.pending)
        self.prompt.setPlaceholderText(
            "输入转笔目标角度或要求还原魔方…"
            if self.cell.dex.mode
            else "说说下一步…"
            if self.cell.held or self.cell.world.carried
            else "例如「夹起它，称重、测透光率，再放回原位」"
            if self.view.selected in self.cell.bodies
            else "选中物体，告诉 G1 要做什么…"
        )
        self.resume_btn.setVisible(idle and self.interrupted is not None)
        self.resume_btn.setEnabled(self.port is None)
        self.pause_btn.setVisible(busy)
        self.pause_btn.setText("继续" if self.paused else "暂停")
        self.stop_btn.setVisible(not idle)
        self.reload_models.setEnabled(
            idle
            and not self.port
            and self.profiles.get(self.provider.currentData(), {}).get("ready", False)
        )
        self.model.setEnabled(idle and not self.port and bool(self.profiles))
        self.demo_btn.setEnabled(idle)
        self.go.setEnabled(idle and not self.port and bool(self.profiles))
        self.provider.setEnabled(idle and not self.port)
        s = self.cell.state()
        self.scope.setVisible(self.width() >= 1190 and not self.cell.dex.mode)
        self.hand_display.setVisible(self.width() >= 1190 and bool(self.cell.dex.mode))
        if self.cell.dex.mode:
            self.hand_display.refresh(s)
        x, y, z = map(round, s["tcp_mm"])
        body = s["body"]
        self.readout.setText(f"G1   {body['x']:+.0f}   {body['y']:+.0f} mm    {body['yaw']:.0f}°")
        self.readout.setToolTip(
            f"底盘位移 / 朝向      手指 {x:+} {y:+} {z} mm   开度 {s['gap_mm']:.1f} mm"
        )
        if self.cell.dex.pen:
            self.readout.setText(
                f"ROLL  {s['dex']['accumulated_deg']:+.1f}°    {s['dex']['mass_g']:.1f} g"
            )
        if self.cell.dex.cube.active:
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
                    details += "\n" + (self.cell.scene.objects[other]["name"] if other else "空闲")
                self.position.setText(details)

    def cancel_request(self):
        proc, self.worker = self.worker, None
        self.port = None
        self.pending = False
        if proc is not None:
            proc.deadline.stop()
            if proc.state() != QProcess.ProcessState.NotRunning:
                proc.kill()
                proc.waitForFinished(150)
            else:
                proc.deleteLater()

    def worker_stopped(self, proc):
        if self.worker is not proc:
            return
        if self.port is proc:
            self.receive(proc, -1)
        else:
            self.cancel_request()

    def suspend_plan(self, text):
        if self.session is not None:
            self.interrupted, self.session = self.session, None
            self.trace.add("中断", f"已保留 {len(self.interrupted.steps)} 步执行结果")
        self.report_error(text)
        self.refresh()

    @guarded
    def resume_plan(self, checked=False):
        if self.interrupted is None or self.port or self.cell.busy:
            return
        if not self.model.currentText().strip():
            self.status("请选择模型再继续。", True)
            return
        self.session, self.interrupted = self.interrupted, None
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
        self.seq += 1
        data = json.dumps(dict(payload, id=self.seq), ensure_ascii=False, allow_nan=False)
        if self.worker is None:
            proc = self.worker = QProcess(self)
            proc.setStandardErrorFile(QProcess.nullDevice())
            proc.readyReadStandardOutput.connect(lambda: self.receive(proc, 0))
            proc.finished.connect(lambda *_: self.worker_stopped(proc))
            proc.finished.connect(proc.deleteLater)
            proc.errorOccurred.connect(lambda _: self.worker_stopped(proc))
            proc.deadline = QTimer(proc)
            proc.deadline.setSingleShot(True)
            proc.deadline.timeout.connect(lambda: self.receive(proc, -2))
        proc = self.port = self.worker
        proc.vendor = payload.get("provider")
        proc.op = payload.get("op")
        proc.deadline.start(40000)
        if proc.state() == QProcess.ProcessState.NotRunning:
            proc.start(
                str(BIN / ("myskydive.exe" if sys.platform == "win32" else "myskydive")), ["lab"]
            )
        if self.port is proc:
            packet = (data + "\n").encode()
            if proc.write(packet) != len(packet):
                self.receive(proc, -1)

    @guarded
    def submit(self, checked=False):
        text = self.prompt.text().strip()
        if self.pending or self.cell.busy or not text:
            return
        if self.port:
            self.status("正在读取模型配置，请稍候。")
            return
        provider = self.provider.currentData()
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
        self.interrupted = None
        self.scope.reset()
        self.signal.push(text)
        self.trace.add("指令", text)
        self.session = Session(text, provider, self.view, self.loop.isChecked(), model)
        self.decide()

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
        self.request(task.request(self.view, self.history))

    @guarded
    def receive(self, proc, code):
        if self.port is not proc:
            return
        if code:
            self.cancel_request()
        else:
            if not proc.canReadLine():
                return
            data = bytes(proc.readLine())
            proc.deadline.stop()
            self.port = None
            self.pending = False
        if proc.op == "models":
            self.refresh()
            if proc.vendor != self.provider.currentData():
                return
        elif proc.vendor is not None:
            self.signal.busy = False
            self.flow.clear()
            self.refresh()
            if proc.vendor != self.provider.currentData():
                return
        if code:
            text = {
                -2: "模型响应超时，已取消请求。",
                -1: "MSD 控制服务启动或通信失败，请检查安装目录。",
            }.get(code, f"MSD 控制服务异常退出（{code}）。")
            self.suspend_plan(text)
            return
        try:
            result = json.loads(data)
        except ValueError:
            result = None
        if not isinstance(result, dict) or result.get("id") != self.seq:
            self.report_error("MSD 响应无效或请求编号不匹配。")
            return
        if "error" in result:
            self.suspend_plan(str(result["error"]))
            return
        if proc.op == "models":
            ids = result["models"]
            if proc.vendor == "chatgpt":
                self.profiles[proc.vendor]["models"] = ids
            else:
                self.preferences.setValue(f"catalog/{proc.vendor}", ids)
            self.load_models()
            self.status(f"已读取 {len(ids)} 个模型  ·  {self.model.currentText()}")
            return
        if proc.vendor is None:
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
            if any(step[key] not in catalog for key in ("object", "target") if key in step):
                self.report_error("计划引用的物体已不在场景中，请重新选择。")
                return
        self.trace.add(
            "模型",
            VENDORS[proc.vendor]
            + f" · {result['model']} · {result['ms']} ms\n"
            + result["message"],
        )
        tasks = []
        for action in plan:
            if action["op"] == "inspect":
                self.select(action["object"])
            else:
                tasks.append(action)
        if (
            tasks
            and tasks[0].get("object")
            and (self.view.selected is None or tasks[0]["object"] == "shirt")
        ):
            self.select(tasks[0]["object"])
        if tasks:
            self.execute(tasks, proc.vendor, result["ms"])
        else:
            if self.session and self.session.steps:
                self.signal.elapsed = time.monotonic() - self.session.start
                self.trace.add(
                    "完成" if self.session.steps[-1]["outcome"]["ok"] else "停止",
                    f"累计 {self.signal.elapsed:.2f} s  ·  {len(self.session.steps)} 次执行",
                )
            self.end_session()
            self.status(result["message"])
        self.prompt.clear()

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
        elif "repair" not in obj["actions"]:
            if key.startswith("g1"):
                add("转身 45°", {"op": "drive", "turn": 45})
                add("张开手指", {"op": "open", "arm": "left" if key == "g1_left" else "right"})
                add("闭合手指", {"op": "close", "arm": "left" if key == "g1_left" else "right"})
                add("转动头部", {"op": "body", "head_yaw": 45})
            else:
                add("驶向这里", {"op": "navigate", "object": key})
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
            if obj["role"] == "movable":
                for letter in "ABC":
                    add(
                        "放到 " + letter,
                        {"op": "transfer", "object": key, "target": "station_" + letter.lower()},
                    )
        if obj["role"] != "dex":
            menu.addSeparator()
            interact("repair" if "repair" in obj["actions"] else "break")
            interact("restore")
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(point)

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
        self.cell.precision(mode)
        if mode == "pen":
            prompt = "请让右手沿笔杆轴正向滚转一圈，误差 5 度以内停下。"
            note = "随机笔杆已就位，建议手动选择「转笔近景」。"
        else:
            self.cell.dex.cube.scramble(3)
            prompt = "自主还原当前魔方，根据每一步的色块预测和实际结果继续。"
            note = "三阶魔方已随机打乱，建议手动选择「魔方近景」。"
        self.view.render_frame()
        self.select(mode)
        self.prompt.setText(prompt)
        self.status(note)

    def disturb(self):
        pen = self.cell.dex.pen
        if pen and self.cell.busy:
            pen.disturb()
            self.trace.add("扰动", "对笔杆施加反向力矩，检查接触与滚转误差")

    def swap(self):
        try:
            self.cell.workspace(not self.cell.fabric)
        except ValueError as e:
            self.status(str(e), True)
            return
        self.prompt.clear()
        self.flow.clear()
        self.view.render_frame()
        self.select("shirt" if self.cell.fabric else None)
        self.status("已切换台面")

    def demo(self):
        if self.cell.dex.pen:
            self.manual("闭环滚转 120°", {"op": "spin", "degrees": 120})
            return
        if self.cell.dex.cube.active:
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
        self.view.setFocus()
        self.cell.start(tasks)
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
        self.residual += dt
        ticks = int(self.residual / DT)
        self.residual -= ticks * DT
        self.cell.advance(ticks)
        if self.cell.route_points and self.run.get("route_mm") != self.cell.route_points:
            route = self.run["route_mm"] = self.cell.route_points
            length = sum(math.dist(a, b) for a, b in itertools.pairwise(route))
            self.trace.add("路线", f"{len(route) - 1} 段  ·  {length / 1000:.2f} m")
        self.scope.sample(self.cell.tcp_speed)
        if self.run["motion_start_ms"] is None and (
            (self.cell.dex.pen and abs(self.cell.dex.pen.d.qvel[-2]) > 0.1)
            or self.scope.last > 0.004
            or any(abs(a - b) > 0.1 for a, b in zip(self.cell.body_axes, self.run["base_start"]))
            or max(abs(self.cell.d.qvel[:9])) > 0.1
            or max(abs(self.cell.d.qvel[27:])) > 0.1
        ):
            self.run["motion_start_ms"] = round((time.monotonic() - self.signal.started) * 1000)
            self.trace.add("响应", f"首次检测到运动  +{self.run['motion_start_ms']} ms")
        if self.cell.busy:
            if self.cell.status != self.last_action and (
                not self.cell.dex.pen or self.last_action is None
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
        self.tick_timer.stop()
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
        if self.cell.dex.pen and not failed:
            info = self.cell.dex.pen.state()
            result = f"累计 {info['accumulated_deg']:+.2f}°   ·   {sum(v > 0 for v in info['contacts'].values())} 指接触"
            self.trace.add("反馈", result)
        elif self.cell.dex.cube.active and not failed:
            result = "六面已还原" if self.cell.dex.cube.state()["is_solved"] else "已更新 54 个色块"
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
        if self.session and self.run["provider"] != "local":
            task = self.session
            outcome = task.record(self.cell, self.run)
            if task.closed and self.cell.status != "已停止" and len(task.steps) < 16:
                if len(task.steps) >= 2 and not outcome["ok"] and task.steps[-1] == task.steps[-2]:
                    self.report_error("同一动作连续失败，已停止。请查看执行记录。")
                else:
                    self.trace.add("反馈", str(outcome["status"]))
                    self.decide()
            else:
                self.end_session()

    def pause(self):
        self.paused = not self.paused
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
        self.end_session()
        if self.port:
            self.flow.clear()
            self.cancel_request()
        self.signal.busy = False
        self.pending = self.paused = self.view.paused = False
        if self.cell.busy:
            self.cell.stop()
            self.finish()
        self.status("已停止")
        self.refresh()

    def reset(self):
        self.stop()
        self.cell.reset()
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
        self.stop()
        self.cancel_request()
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
