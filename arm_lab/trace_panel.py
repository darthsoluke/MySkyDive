"""Read-only event log for the G1 simulation viewport."""

from planning_track import HANDOFF_PHASES, owner_label
from PyQt6.QtCore import QEvent, Qt, QTime
from PyQt6.QtGui import QColor, QTextBlockFormat, QTextCharFormat, QTextCursor
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)

COLORS = {
    "交接": "#83f5ef",
    "物理接触": "#83f5ef",
    "原语": "#c6a2ff",
    "本地急停": "#ff9082",
    "拒绝": "#ffb874",
    "字幕": "#83f5ef",
    "实时纠偏": "#fc5fbe",
    "预取命中": "#83f5ef",
    "预取开始": "#c6a2ff",
    "预取废弃": "#ffb874",
    "插话": "#fc5fbe",
    "制动": "#ffb874",
    "持物稳定": "#83f5ef",
    "指令": "#fc5fbe",
    "计划": "#fc5fbe",
    "执行": "#c6a2ff",
    "读数": "#9fcfc2",
    "完成": "#a5d59f",
    "停止": "#c6a2ff",
    "错误": "#ff9082",
}


class TracePanel(QFrame):
    def __init__(self, parent):
        super().__init__(parent)
        self.hide()
        self.setAttribute(Qt.WidgetAttribute.WA_NoMousePropagation)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setObjectName("trace")
        self.setStyleSheet("""
            QFrame#trace { background:rgba(8,6,11,249); border:1px solid #50335e;
                           border-top:2px solid #f961bd; border-radius:2px }
            QLabel { background:transparent; color:#f1e5d7; font:600 14px "Microsoft YaHei UI" }
            QPushButton { background:transparent; padding:0; border:none; border-radius:6px;
                          color:#bfb4aa; font-size:19px }
            QPushButton:hover { background:#48362f; color:#ffd7bc }
            QTextEdit { background:transparent; border:none; color:#e9e4ec; font-size:13px;
                        selection-background-color:#81236a; selection-color:#fff6ed }
            QScrollBar:vertical { width:5px; background:transparent }
            QScrollBar::handle:vertical { background:#65584e; min-height:20px; border-radius:2px }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0 }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background:none }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 9, 10, 12)
        layout.setSpacing(6)
        header = QHBoxLayout()
        header.addWidget(QLabel("执行日志"), 1)
        close = QPushButton("×")
        close.setAccessibleName("关闭执行日志")
        close.setFixedSize(25, 25)
        close.setCursor(Qt.CursorShape.PointingHandCursor)
        close.clicked.connect(self.hide)
        header.addWidget(close)
        layout.addLayout(header)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("等待指令…")
        self.log.document().setMaximumBlockCount(600)
        self.log.document().setDocumentMargin(1)
        self.log.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout.addWidget(self.log)
        parent.installEventFilter(self)
        self._anchor()

    def _anchor(self):
        view = self.parentWidget()
        width = min(355, view.width() - 28)
        self.setGeometry(view.width() - width - 14, 14, width, min(450, view.height() - 28))

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Resize:
            self._anchor()
        return super().eventFilter(obj, event)

    def toggle(self):
        if self.isHidden():
            self.show()
            self.raise_()
            self._scroll()
        else:
            self.hide()

    def _scroll(self):
        bar = self.log.verticalScrollBar()
        bar.setValue(bar.maximum())

    def clear(self):
        self.log.clear()

    def handoff(self, phase, frame):
        title = HANDOFF_PHASES.get(phase, phase)
        owner = owner_label(frame.grasp.owners)
        self.add("交接", " · ".join(filter(None, (title, owner, frame.grasp.object_id))))

    def contact_evidence(self, detail):
        parts = [detail.get("op"), detail.get("object")]
        if detail.get("part"):
            parts.append(detail["part"])
        if detail.get("peak_n"):
            parts.append(f"峰值力 {detail['peak_n']:.2f} N")
        if detail.get("support_n"):
            parts.append(f"承托 {detail['support_n']:.2f} N")
        obs = detail.get("observed") or {}
        if "position_mm" in obs:
            parts.append(f"行程 {obs['position_mm']:.1f} mm")
        if "angle_deg" in obs:
            parts.append(f"角度 {obs['angle_deg']:.1f}°")
        self.add("物理接触", " · ".join(str(x) for x in parts if x))

    def add(self, kind: str, text: str):
        # A separate cursor preserves the user's selection. insertText never parses model HTML.
        cursor = QTextCursor(self.log.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not cursor.atStart():
            gap = QTextBlockFormat()
            gap.setTopMargin(10)
            cursor.insertBlock(gap)
        tag = QTextCharFormat()
        tag.setForeground(QColor(COLORS.get(kind, "#af9fd1")))
        tag.setFontWeight(600)
        cursor.insertText(kind, tag)
        clock = QTextCharFormat()
        clock.setFontFamilies(["Cascadia Mono", "Consolas"])
        clock.setFontPointSize(8.5)
        clock.setForeground(QColor("#a29588"))
        cursor.insertText("   " + QTime.currentTime().toString("HH:mm:ss"), clock)
        cursor.insertBlock(QTextBlockFormat())
        cursor.insertText(text, QTextCharFormat())
        self._scroll()

    def wheelEvent(self, event):
        event.accept()
