"""MSD Arm Lab: simulated workcell with a local, line-delimited MSD control channel."""

import json
import os
import random
import sys
import time
from pathlib import Path

from plant import DEFAULT, DT, Cell, mj, np
from PyQt6.QtCore import QProcess, QStandardPaths, Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

BASE = Path(__file__).resolve().parent
BIN = (
    Path(sys.executable).parent
    if getattr(sys, "frozen", False)
    else Path(os.environ.get("CARGO_TARGET_DIR", BASE.parent / "target")) / "release"
)
STYLE = """
QWidget {font-family:'Microsoft YaHei UI'; font-size:14px; color:#e4eaf2; background:#101620}
QFrame#card {background:#192332; border:1px solid #2d3b4c; border-radius:14px}
QLabel {background:transparent}
QLabel#small {color:#90a5bc;font-size:12px}
QLabel#mono {font-family:'Cascadia Mono','Consolas'; font-size:15px; color:#dce9f4}
QLabel#title {font-size:21px; font-weight:700}
QPushButton {border:1px solid #3b4c63; border-radius:8px; background:#222f42; min-height:35px; padding:0 14px}
QPushButton:hover {border-color:#59d4c0; background:#2b4254}
QPushButton:disabled {color:#617387;background:#17212e;border-color:#253243}
QPushButton#main {font-weight:bold;background:#56e1c5;color:#0c292b;border:0; min-height:42px}
QPushButton#main:hover {background:#80f6d8}
QPushButton#main:disabled {background:#27464d;color:#73999a}
QSpinBox {font:15px 'Consolas';min-height:30px;border:1px solid #384b5d;background:#101a27;border-radius:6px;padding-left:6px}
QSpinBox:disabled {color:#738499}
QListWidget {background:#111b27;border:0;border-radius:8px;font:13px 'Consolas'; padding:6px}
QListWidget::item {height:24px;padding-left:4px}
QScrollBar:vertical {width:8px;background:#182432}
QScrollBar::handle:vertical {background:#3f5369;min-height:20px;border-radius:4px}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0}
"""


def row(parent, gap=10):
    layout = QHBoxLayout()
    layout.setSpacing(gap)
    parent.addLayout(layout)
    return layout


def card(parent, stretch=0):
    widget = QFrame()
    widget.setObjectName("card")
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(10)
    parent.addWidget(widget, stretch)
    return layout


def label(parent, text, name="", stretch=0):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setObjectName(name)
    parent.addWidget(widget, stretch)
    return widget


def button(parent, text, fn, stretch=0, main=False):
    widget = QPushButton(text)
    if main:
        widget.setObjectName("main")
    widget.clicked.connect(fn)
    parent.addWidget(widget, stretch)
    return widget


class Lab(QMainWindow):
    title = "Arm Lab"
    tick_ms = 20
    draw_period = 0.033
    idle_period = 0.3

    def make_backend(self):
        self.cell = Cell()
        self.renderer = mj.Renderer(self.cell.m, height=624, width=960)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"MSD {self.title}   /   Pick & Place")
        self.resize(1310, 822)
        self.setMinimumSize(1080, 750)
        self.setStyleSheet(STYLE)
        self.make_backend()
        self.replay = json.loads((BASE / "sample.json").read_text())
        self.camera = "main"
        self.bridge = None
        self.trace_dir = (
            Path(
                QStandardPaths.writableLocation(
                    QStandardPaths.StandardLocation.AppLocalDataLocation
                )
            )
            / "runs"
        )
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.make_ui()
        self.reset()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.start(self.tick_ms)

    def make_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(14)
        head = row(layout, 15)
        logo = label(head, "MSD")
        logo.setStyleSheet(
            "background:#54e0c3;color:#0b2529;font:bold 17px 'Consolas';padding:9px;border-radius:8px"
        )
        label(head, self.title + "    /    抓取与放置", "title")
        head.addStretch()
        self.badge = badge = label(head, "●  SIM ONLY     /     MuJoCo  •  500 Hz", "small")
        badge.setStyleSheet("color:#61d9c2;font:13px 'Consolas'")
        button(head, "更换布局", self.shuffle)
        button(head, "重置", lambda: self.reset(self.layout_xy))
        middle = row(layout, 15)
        left = QVBoxLayout()
        left.setSpacing(12)
        middle.addLayout(left, 1)
        stage = card(left, 1)
        top = row(stage)
        label(top, "01   /   机械臂工作台", "small")
        top.addStretch()
        self.phase = label(top, "")
        self.phase.setStyleSheet("color:#65ead2;font-weight:600")
        top.addSpacing(8)
        self.top = top
        self.view_button = button(top, "切换俯视", self.switch)
        self.view = label(stage, "", "", 1)
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view.setMinimumSize(1, 1)
        self.view.setStyleSheet("background:#1b2638;")
        self.view.setSizePolicy(
            self.view.sizePolicy().Policy.Ignored, self.view.sizePolicy().Policy.Ignored
        )
        legend = row(stage)
        label(legend, "■  46 mm 方块").setStyleSheet("color:#ffa25d")
        label(legend, "  □  放置区").setStyleSheet("color:#62e3ca")
        legend.addStretch()
        self.xyz = label(legend, "", "mono")
        controls = card(left)
        actions = row(controls)
        self.auto = button(actions, "▶   DeepSeek 自动执行", lambda: self.start("auto"), 3, True)
        self.step = button(actions, "DS 单步", lambda: self.start("step"), 1)
        self.demo = button(actions, "回放实测", lambda: self.start("replay"), 1)
        self.pause = button(actions, "暂停", self.toggle, 1)
        self.stop = button(actions, "停止", self.abort, 1)
        self.info = label(controls, "", "small")
        self.info.setWordWrap(True)
        self.info.setMinimumHeight(23)
        side = QWidget()
        side.setFixedWidth(350)
        middle.addWidget(side)
        right = QVBoxLayout(side)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(12)
        sensor = card(right)
        label(sensor, "02   /   传感器     ·     mm", "small")
        self.metrics = []
        for title in ("方块中心", "目标中心", "夹爪开度", "双侧接触", "最大抬升", "稳定时间"):
            line = row(sensor)
            label(line, title, "small")
            line.addStretch()
            self.metrics.append(label(line, "", "mono"))
        manual = card(right)
        label(manual, "03   /   手动控制     ·     绝对坐标", "small")
        fields = row(manual)
        self.spin = []
        for axis, bounds in zip("XYZ", [(-230, 230), (-168, 48), (22, 190)]):
            entry = QSpinBox()
            entry.setRange(*bounds)
            entry.setPrefix(axis + " ")
            fields.addWidget(entry)
            self.spin.append(entry)
        buttons = row(manual)
        self.manual = [
            button(buttons, "移动", self.move_arm, 1),
            button(buttons, "闭合", lambda: self.manual_op({"op": "close"}), 1),
            button(buttons, "张开", lambda: self.manual_op({"op": "open"}), 1),
        ]
        label(manual, "低于 95 mm 只允许垂直移动，抓取高度 23 mm。", "small").setWordWrap(True)
        events = card(right, 1)
        line = row(events)
        label(line, "04   /   动作记录", "small")
        line.addStretch()
        self.count = label(line, "", "mono")
        self.log = QListWidget()
        events.addWidget(self.log)
        self.mode_label = label(events, "", "small")
        label(
            layout,
            "模型仅接收仿真图像与位姿读数   ·   不采集桌面，不接入真实硬件     |     达标条件：双侧夹持抬升 ≥ 70 mm，放入目标并稳定 0.5 秒，夹爪撤离。",
            "small",
        )

    def switch(self):
        self.camera = "plan" if self.camera == "main" else "main"
        self.view_button.setText("切换三维" if self.camera == "plan" else "切换俯视")
        self.draw()

    def shutdown(self):
        proc, self.bridge = self.bridge, None
        if proc:
            proc.kill()
            proc.waitForFinished(1000)
            proc.deleteLater()
        self.pending = False

    def reset(self, layout=DEFAULT):
        self.shutdown()
        self.layout_xy = layout
        self.cell.reset(layout)
        self.log.clear()
        self.log.addItem("等待动作  ·  可选自动、单步或手动")
        self.records = []
        self.mode = None
        self.paused = False
        self.freeze = False
        self.queued = None
        self.deadline = None
        self.last = time.monotonic()
        self.residual = 0.0
        self.last_draw = 0
        self.run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1000000:06}"
        self.sync_fields()
        self.set_status(
            "准备就绪",
            "点击「DeepSeek 自动执行」开始闭环实验。回放使用已保存的真实决策，不调用模型。",
        )
        self.draw()

    def shuffle(self):
        side = random.choice([-1, 1])

        def pos(sign):
            return (sign * random.randint(100, 210), random.randint(-150, 5))

        self.reset((pos(side), pos(-side)))

    def set_status(self, phase, message):
        self.phase.setText(phase)
        self.info.setText(message)
        self.info.setToolTip(message)
        self.update_buttons()

    def update_buttons(self):
        ready = self.mode is None and not self.cell.success and not self.freeze
        for w in self.spin + self.manual + [self.auto, self.step]:
            w.setEnabled(ready)
        self.demo.setEnabled(self.mode is None)
        self.pause.setEnabled(self.mode is not None)
        self.pause.setText("继续" if self.paused else "暂停")
        self.stop.setEnabled(self.mode is not None)
        self.count.setText(f"{len(self.records):02d}  STEPS")
        self.mode_label.setText(
            {
                "auto": "DeepSeek Flash  /  MSD",
                "step": "DeepSeek Flash  /  单步",
                "manual": "手动控制",
                "replay": "本地回放  /  实测轨迹",
                None: "MSD  /  SIMULATION",
            }[self.mode]
        )

    def abort(self):
        self.shutdown()
        self.mode = None
        self.paused = False
        self.freeze = True
        self.set_status("已停止", "仿真已冻结。点击重置或更换布局开始新一轮。")

    def toggle(self):
        self.paused = not self.paused
        self.last = time.monotonic()
        if self.paused:
            self.set_status("已暂停", "状态已冻结。点击继续可恢复本轮实验。")
        elif self.queued:
            msg, self.queued = self.queued, None
            self.apply(msg)
        else:
            self.set_status("继续", "正在恢复仿真…")

    def sync_fields(self):
        for widget, v in zip(self.spin, self.cell.tcp):
            widget.setValue(round(float(v)))

    def move_arm(self):
        self.manual_op(dict(op="move", **dict(zip("xyz", [v.value() for v in self.spin]))))

    def manual_op(self, action):
        self.mode = "manual"
        self.begin(action, 0)

    def start(self, mode):
        if mode == "replay":
            self.reset()
        self.mode = mode
        self.next_action()

    def next_action(self):
        if self.mode == "replay":
            if len(self.records) >= len(self.replay):
                self.abort()
                return
            rec = self.replay[len(self.records)]
            self.begin(rec["cmd"], rec["ms"])
            return
        if len(self.records) >= 18:
            self.abort()
            self.set_status("步数上限", "18 步内未达标。请检查物块位置或重置。")
            return
        if not self.bridge:
            proc = QProcess(self)
            self.bridge = proc
            proc.readyReadStandardOutput.connect(lambda: self.receive(proc))
            proc.errorOccurred.connect(lambda: self.bridge_error(proc))
            proc.finished.connect(lambda: self.bridge_error(proc))
            proc.start(
                str(BIN / ("myskydive.exe" if sys.platform == "win32" else "myskydive")), ["arm"]
            )
        self.pending = True
        image = self.picture("main")
        snapshot = self.cell.observation(image, [r["cmd"] for r in self.records])
        self.set_status(
            "模型决策中",
            f"第 {len(self.records) + 1} 步   ·   已发送最新仿真画面和夹爪读数，等待 DeepSeek…",
        )
        self.bridge.write((json.dumps(snapshot) + "\n").encode())

    def bridge_error(self, proc):
        if proc is self.bridge:
            message = bytes(proc.readAllStandardError()).decode(errors="replace").strip()
            self.abort()
            self.set_status("连接中断", message[:150] or "无法启动同目录的 myskydive.exe")

    def receive(self, proc):
        if proc is not self.bridge or not proc.canReadLine():
            return
        self.pending = False
        msg = json.loads(bytes(proc.readLine()))
        if self.paused:
            self.queued = msg
        else:
            self.apply(msg)

    def apply(self, msg):
        if msg.get("error"):
            self.abort()
            self.set_status("指令未执行", msg["error"][:160])
        elif msg["id"] == len(self.records) + 1:
            self.begin(msg["action"], msg["ms"])

    def begin(self, cmd, ms):
        try:
            self.cell.command(cmd)
        except ValueError as e:
            self.mode = None
            self.set_status("动作受限", str(e))
            return
        op = cmd["op"]
        desc = ("MOVE  " + " ".join(f"{cmd[k]:.0f}" for k in "xyz")) if op == "move" else op.upper()
        origin = self.mode
        if not self.records:
            self.log.clear()
        self.records.append({"cmd": cmd, "ms": ms, "source": origin})
        self.deadline = None
        self.log.addItem(f"{len(self.records):02d}  {desc:<20} {str(ms) + 'ms' if ms else 'MAN'}")
        self.log.scrollToBottom()
        self.set_status(
            "执行中",
            f"{desc}     ·     "
            + (f"模型响应 {ms} ms" if origin in ("auto", "step") else "MuJoCo 物理步进"),
        )

    def finish_action(self):
        self.sync_fields()
        self.records[-1]["after"] = self.cell.state()
        self.deadline = None
        self.save()
        if self.cell.success:
            self.shutdown()
            self.mode = None
            err = np.linalg.norm(self.cell.block[:2] - self.cell.goal)
            self.set_status(
                "✓  放置成功",
                f"完成 {len(self.records)} 步   ·   落点误差 {err:.2f} mm   ·   最大抬升 {self.cell.peak:.1f} mm   ·   稳定时间 ≥ 0.5 s",
            )
        elif self.mode in ("manual", "step"):
            self.mode = None
            self.set_status("单步完成", "已更新现场读数。可继续执行下一步或切换自动模式。")
        else:
            self.next_action()

    def save(self):
        record = {
            "layout": self.layout_xy,
            "success": self.cell.success,
            "peak_mm": self.cell.peak,
            "steps": self.records,
        }
        (self.trace_dir / (self.run_id + ".json")).write_text(
            json.dumps(record, indent=2), encoding="utf8"
        )

    def picture(self, camera):
        self.renderer.update_scene(self.cell.d, camera=camera)
        return self.renderer.render()

    def draw(self):
        self.present()
        self.readings()

    def present(self):
        img = self.picture(self.camera)
        q = QImage(
            img.data, img.shape[1], img.shape[0], img.strides[0], QImage.Format.Format_RGB888
        )
        self.show_frame(q)

    def show_frame(self, q):
        ratio = self.devicePixelRatioF()
        pix = QPixmap.fromImage(q).scaled(
            self.view.size() * ratio,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        pix.setDevicePixelRatio(ratio)
        self.view.setPixmap(pix)

    def readings(self):
        c = self.cell
        self.xyz.setText("TCP   X {:+.0f}    Y {:+.0f}    Z {:.0f} mm".format(*c.tcp))
        values = [
            "  ".join(f"{v:4.0f}" for v in c.block),
            "  ".join(f"{v:4.0f}" for v in c.goal),
            f"{c.gap:.1f}",
            f"{c.contact_count} / 2",
            f"{c.peak:.1f}",
            f"{c.stable:.2f} s",
        ]
        for l, v in zip(self.metrics, values):
            l.setText(v)

    def tick(self):
        now = time.monotonic()
        dt = min(now - self.last, 0.08)
        self.last = now
        if self.paused or self.freeze:
            return
        cell = self.cell
        if self.mode and not self.pending:
            self.residual += dt
            count = int(self.residual / DT)
            self.residual -= count * DT
            cell.advance(count)
            if not cell.active:
                if self.deadline is None:
                    self.deadline = cell.d.time + 0.28
                elif cell.d.time >= self.deadline:
                    self.finish_action()
        if now - self.last_draw > (
            self.draw_period if self.mode and not self.pending else self.idle_period
        ):
            self.draw()
            self.last_draw = now

    def closeEvent(self, event):
        self.timer.stop()
        self.shutdown()
        self.renderer.close()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("MSD Arm Lab")
    app.setOrganizationName("MySkyDive")
    window = Lab()
    window.show()
    if "--auto" in sys.argv:
        QTimer.singleShot(350, lambda: window.start("auto"))
    if "--replay" in sys.argv:
        QTimer.singleShot(350, lambda: window.start("replay"))
    sys.exit(app.exec())
