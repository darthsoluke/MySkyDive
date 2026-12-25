"""Non-blocking lab task selector and hand telemetry."""

from PyQt6.QtGui import QColor, QFont, QPainter
from PyQt6.QtWidgets import QMenu, QWidget
from twist_cube import COLORS


class ContactDisplay(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(232, 43)
        self.data = None
        self.setToolTip("从左到右：拇指、食指、中指、无名指、小指。柱高表示当前模拟接触力。")

    def refresh(self, state):
        self.data = state
        self.update()

    def paintEvent(self, event):
        if not self.data:
            return
        p = QPainter(self)
        p.setFont(QFont("Consolas", 10))
        d = self.data["dex"]
        forces = self.data["hands"]["right"]["force_n"]
        p.setPen(QColor("#82f5eb"))
        if d["mode"] == "puzzle":
            for i, face in enumerate(d["facelets"].values()):
                for j, c in enumerate(face):
                    p.fillRect(2 + 18 * i + 5 * (j % 3), 3 + 5 * (j // 3), 4, 4, QColor(COLORS[c]))
            p.drawText(3, 35, "SOLVED" if d["is_solved"] else f"LAYER {d['layer_angle_deg']:+.1f}°")
        else:
            p.drawText(3, 17, f"{d['accumulated_deg']:+.1f}°")
            p.setPen(QColor("#bcb2cc"))
            p.drawText(3, 36, f"{d['angular_speed_deg_s']:+.0f} °/s")
        for i, k in enumerate(("thumb", "index", "middle", "ring", "pinky")):
            n = forces.get(k, 0.0)
            x = 123 + i * 20
            p.fillRect(x, 5, 12, 22, QColor("#292136"))
            h = min(22, int(n * 3))
            p.fillRect(x, 27 - h, 12, h, QColor("#ff68c8" if n > 0.1 else "#47425d"))
            p.setPen(QColor("#aba1bb"))
            p.drawText(x + 2, 40, "TIMRP"[i])


def task_menu(lab):
    menu = QMenu(lab)
    pen = lab.cell.mode == "pen"
    if pen and lab.cell.busy:
        menu.addAction("对笔杆施加反向力矩", lab.disturb)
    else:
        menu.addAction("实验室 · 自由操作", lambda: lab.prepare("wet"))
        menu.addAction("物理演示 · 干燥台开抽屉+取笔+按键+关屉", lab.demo_dry_station)
        menu.addAction("物理演示 · 双手五指交接（琥珀瓶）", lab.demo_handoff)
        menu.addAction("物理演示 · 双手 500Hz 同步协同+22DoF 手型", lab.demo_bimanual_choreography)
        menu.addAction("物理演示 · 任意抽屉钩手拉出+全身柔顺退让", lab.demo_dual_drawer_interact)
        menu.addAction("柔性衣物", lambda: lab.prepare("cloth"))
        menu.addSeparator()
        menu.addAction("五指滚转 · 随机笔杆", lambda: lab.prepare("pen"))
        menu.addAction("三阶魔方 · 随机打乱 3 步", lambda: lab.prepare("puzzle"))
        menu.addAction(
            "独立手指 · 张开右手",
            lambda: lab.manual("控制 22 关节", {"op": "hand", "arm": "right", "angles": [0] * 22}),
        )
        if pen:
            menu.addAction(
                "本地正向滚转 120°", lambda: lab.manual("滚转 120°", {"op": "spin", "degrees": 120})
            )
        if lab.cell.mode == "puzzle":
            for face in "URFDLB":
                menu.addAction(
                    "转动 " + face + " 面 90°",
                    lambda checked=False, f=face: lab.manual(
                        "转动 " + f, {"op": "twist", "face": f, "turns": 1}
                    ),
                )
    menu.aboutToHide.connect(menu.deleteLater)
    menu.popup(lab.fabric_btn.mapToGlobal(lab.fabric_btn.rect().bottomLeft()))
