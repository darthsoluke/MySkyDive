"""Compact execution timeline. Completion is driven only by simulator events."""

import time

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QWidget

ACCENT = QColor("#ff5dbb")
DONE = QColor("#76f2ed")
MUTED = QColor("#8b7996")
OP = {
    "handoff": "交接",
    "reach": "到达",
    "spin": "指间滚转",
    "twist": "转动魔方",
    "hand": "独立控指",
    "scramble": "随机打乱",
    "interact": "操作",
    "navigate": "自主导航",
    "drive": "移动底盘",
    "pick": "夹起",
    "weigh": "称重",
    "optical": "透光检测",
    "return": "放回原位",
    "home": "回位",
    "open": "张开",
    "close": "夹紧",
    "move": "移动",
    "body": "机身",
    "joints": "关节",
    "throw": "抛出",
    "drop": "松手",
    "place": "放置",
    "wait": "等待",
    "grip": "开度",
    "fold": "折叠",
    "unfold": "铺开",
    "inspect": "核验内容",
    "approach_contact": "接触探测",
    "compliant_move": "柔顺移动",
    "apply_wrench": "力控施压",
    "slide": "滑轨推拉",
    "rotate": "旋转机构",
    "insert": "柔顺放入",
    "support": "单手扶持",
    "tool_use": "工具操作",
    "hand_posture": "切换手型",
    "dual_reach": "双臂同达",
    "bimanual_move": "双手协同",
    "locomote": "全身移动",
    "manipulate": "直接操作",
}


class Mark(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(32, 32)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(ACCENT)
        # Pixel-art gripper around a small sample.
        for y, line in enumerate(
            (
                "   ####   ",
                "    ##    ",
                " ######## ",
                " ##    ## ",
                " ## ## ## ",
                " ## ## ## ",
                "  # ## #  ",
                "    ##    ",
            )
        ):
            for x, c in enumerate(line):
                if c == "#":
                    p.drawRect(1 + x * 3, 4 + y * 3, 3, 3)


class Flow(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(40)
        self.setMinimumWidth(240)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update)
        self.clear()

    def clear(self):
        self.steps = []
        self.set_phase(0)
        self.hide()

    def waiting(self):
        self.steps = ["观察", "规划", "执行"]
        self.set_phase(1)
        self.show()

    def begin(self, plan, held):
        self.steps = []
        self.ranges = []
        for step in plan:
            op = step["op"]
            if op == "transfer":
                tgt = step.get("target", "")
                end = {
                    "left_palm": "放入左手掌",
                    "g1_left": "放入左手掌",
                    "right_palm": "放入右手掌",
                    "g1_right": "放入右手掌",
                }.get(tgt, "放到 " + (tgt[-1].upper() if tgt else "?"))
            else:
                end = OP.get(op, op)
            if op == "interact":
                from lab_world import VERBS

                end = VERBS[step["action"]]
            sections = ["回收箱" if step.get("target") == "bin" else end]
            if op == "handoff":
                sections = ["靠近", "共持", "换手", "撤离"]
            if op == "throw" or step.get("target") == "bin":
                sections = ["挥臂", "释放", "落点"]
            if op == "fold" and (step.get("part") or "all") == "all":
                sections = ["左袖", "右袖", "下摆"]
            if (
                op in ("pick", "transfer", "weigh", "optical", "return")
                and step.get("target") != "bin"
            ):
                destination = {
                    "weigh": "B 天平",
                    "optical": "C 光路",
                    "return": "移回",
                    "transfer": "转移",
                }
                if len(plan) == 1 and not held:
                    sections = ["对准", "夹取", "抬升"]
                    if op != "pick":
                        sections += [destination[op], end]
                elif op in ("weigh", "optical"):
                    sections = [destination[op], end]
            self.ranges.append((len(self.steps), len(sections)))
            self.steps.extend(sections)
        self.set_phase(0)
        self.show()

    def track(self, cell, paused):
        if cell.step_index >= len(self.ranges):
            return
        start, n = self.ranges[cell.step_index]
        phase = 0
        if n == 2:
            phase = int(
                bool(cell.measuring)
                or (
                    self.steps[start + 1] == "放回原位" and cell.status.startswith(("放置", "撤离"))
                )
            )
        if n >= 3:
            phase = next(
                (
                    i
                    for i, prefix in enumerate(("对准", "夹取", "抬升", "搬运"))
                    if cell.status.startswith(prefix)
                ),
                n - 1,
            )
            phase = min(phase, n - 1)
            if n == 5 and self.steps[start + 4] in ("称重", "透光检测") and not cell.measuring:
                phase = min(phase, 3)
        if self.steps[start] == "挥臂":
            phase = {"挥臂释放": 1, "观察落点": 2}.get(cell.status, 0)
        if self.steps[start] == "靠近" and n == 4:
            phase = {
                "DualSupport": 1,
                "LoadTransfer": 2,
                "SourceUnload": 2,
                "SourceRetreat": 3,
                "ReceiverStable": 3,
            }.get(cell.frame.grasp.transfer_phase, 0)
        if self.steps[start] == "左袖":
            phase = next(
                (i for i, part in enumerate(("左袖", "右袖", "下摆")) if part in cell.status), 0
            )
        self.set_phase(start + phase, "paused" if paused else "running")

    def set_phase(self, index, mode="running"):
        self.index = index
        self.mode = mode
        if mode == "running" and self.steps:
            if not self.timer.isActive():
                self.timer.start(32)
        else:
            self.timer.stop()
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        t = time.monotonic()
        n = len(self.steps)
        count = max(1, min(n, self.width() // 106))
        start = max(0, min(self.index - count // 2, n - count))
        width = min(self.width() / count, 146)
        for k in range(count):
            x = width * k + 11
            i = start + k
            active = i == self.index
            done = i < self.index
            text = self.steps[i]
            color = DONE if done else ACCENT if active else MUTED
            if active and self.mode == "halt":
                color = QColor("#f47772")
            p.setPen(QPen(color, 1.5))
            p.drawRect(QRectF(x - 6, 14, 12, 12))
            if done:
                p.drawLine(QPointF(x - 3, 20), QPointF(x - 1, 22.5))
                p.drawLine(QPointF(x - 1, 22.5), QPointF(x + 3.5, 17.5))
            if active:
                p.setBrush(color)
                p.drawEllipse(QPointF(x, 20), 2.1, 2.1)
                p.setBrush(Qt.BrushStyle.NoBrush)
                if self.mode == "running":
                    p.drawArc(QRectF(x - 10, 10, 20, 20), int(-t * 310 * 16) % 5760, 1650)
            p.setPen(QColor("#fff3fc") if active else color)
            p.drawText(QRectF(x + 15, 0, width - 16, 40), Qt.AlignmentFlag.AlignVCenter, text)
            if k + 1 < count:
                x0 = x + 23 + p.fontMetrics().horizontalAdvance(text)
                x1 = x + width - 17
                if x1 - x0 < 9:
                    continue
                p.setPen(QPen(QColor("#584667"), 1))
                p.drawLine(QPointF(x0, 20), QPointF(x1, 20))
                for dy in (-3, 3):
                    p.drawLine(QPointF(x1 - 4, 20 + dy), QPointF(x1, 20))
                if self.mode == "running" and i + 1 == self.index:
                    p.setPen(QPen(ACCENT, 3.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    p.drawPoint(QPointF(x0 + (x1 - x0) * (t % 1), 20))
