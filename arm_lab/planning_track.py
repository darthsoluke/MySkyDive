"""Independent execution telemetry and planning latency."""

import time

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

HANDOFF_PHASES = {
    "SourceStable": "源手握稳",
    "PlanSharedPose": "规划交接位",
    "MoveToExchange": "移至交接位",
    "ReceiverApproach": "接收手靠近",
    "ReceiverContact": "接收手接触",
    "DualSupport": "双手共持",
    "LoadTransfer": "转移载荷",
    "SourceUnload": "源手卸载",
    "SourceRetreat": "源手撤离",
    "ReceiverStable": "接收手握稳",
}


def owner_label(owners):
    if len(owners) == 2:
        return "双手"
    if owners:
        return "左手" if owners[0] == "left" else "右手"
    return ""


class PlanningTrack(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumWidth(170)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.motion = QLabel()
        self.motion.setObjectName("executionTrack")
        self.planning = QLabel()
        self.planning.setObjectName("planningTrack")
        for line in (self.motion, self.planning):
            line.setTextFormat(Qt.TextFormat.PlainText)
            layout.addWidget(line)
        self.started = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.draw_time)
        self.live = ""
        self.set_plan("待命", False)

    def set_live(self, text):
        self.live = " · " + text if text else ""
        self.draw_time()

    def set_plan(self, text, running):
        self.text = text
        if running and self.started is None:
            self.started = time.monotonic()
            self.timer.start(100)
        self.draw_time()
        if not running:
            self.timer.stop()
            self.started = None

    def draw_time(self):
        suffix = f"  {time.monotonic() - self.started:.1f}s" if self.started else ""
        self.planning.setText("◇  " + self.text + suffix + self.live)

    def update_motion(self, frame):
        e = frame.execution
        phase = "暂停" if e.paused else e.state.value
        op = (e.active_action or {}).get("op", "")
        g = frame.grasp
        owner = owner_label(g.owners)
        if g.transfer_phase:
            title = HANDOFF_PHASES.get(g.transfer_phase, g.transfer_phase)
            text = ("暂停  " if e.paused else "") + title
        else:
            text = f"{phase}  {op}" + (f"  {e.progress:.0%}" if op else "")
        self.motion.setText("›  " + text + (" · " + owner if owner else ""))
