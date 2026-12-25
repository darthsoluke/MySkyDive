"""Structured per-task physical attempt ledger and self-reflection hints (M12)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

_PHYSICAL_OPS = frozenset(
    (
        "approach_contact",
        "compliant_move",
        "apply_wrench",
        "bimanual_move",
        "reach",
        "move",
        "slide",
        "rotate",
        "pick",
        "insert",
        "tool_use",
    )
)


@dataclass(frozen=True, slots=True)
class AttemptEntry:
    step: int
    op: str
    arm: str | None
    target: str | None
    ok: bool
    status: str
    peak_n: float
    travel_mm: float
    contacted: str | None
    error_class: str

    def as_dict(self) -> dict:
        row: dict = {
            "step": self.step,
            "op": self.op,
            "ok": self.ok,
            "peak_n": round(self.peak_n, 2),
            "travel_mm": round(self.travel_mm, 1),
        }
        if self.arm:
            row["arm"] = self.arm
        if self.target:
            row["target"] = self.target
        if self.contacted:
            row["contacted"] = self.contacted
        if not self.ok or self.error_class != "ok":
            row["status"] = self.status
            row["error_class"] = self.error_class
        return row


def _classify_error(ok: bool, status: str, peak_n: float, travel_mm: float, op: str) -> str:
    low = (status or "").lower()
    if not ok:
        if "超力" in status or "blocked" in low:
            return "overforce_or_blocked"
        if "lostcontact" in low or "未检测到接触" in status or "接触丢失" in status:
            return "no_contact"
        if "无法到达" in status or "净空" in status or "control kernel" in low or "奇异" in status:
            return "workspace_or_clearance"
        if "禁止" in status or "拒绝" in status:
            return "disallowed_action"
        return "failed"
    if (
        op in ("approach_contact", "compliant_move", "apply_wrench", "bimanual_move")
        and peak_n < 0.2
    ):
        return "zero_contact_force"
    return "ok"


class AttemptLedger:
    """Tracks recent physical attempts per session and emits actionable adaptation hints."""

    def __init__(self, maxlen: int = 10) -> None:
        self._entries: deque[AttemptEntry] = deque(maxlen=maxlen)
        self._step = 0
        self.stagnation_streak = 0

    def record(self, action: dict, outcome: dict, *, active_contacts: list | None = None) -> AttemptEntry:
        self._step += 1
        op = str(action.get("op") or "")
        arm = action.get("arm")
        if op == "bimanual_move":
            arm = "both"
        target = action.get("object") or action.get("target")
        ok = bool(outcome.get("ok", False))
        status = str(outcome.get("status") or "")
        cr = outcome.get("contact_result") or {}
        peak_n = float(cr.get("peak_n") or 0.0)
        travel_mm = float(
            cr.get("travel_mm")
            or max(float(cr.get("left_travel_mm") or 0.0), float(cr.get("right_travel_mm") or 0.0))
        )
        contacted = cr.get("contacted")
        if not contacted and active_contacts:
            for item in active_contacts:
                if isinstance(item, dict) and item.get("object_id"):
                    contacted = item["object_id"]
                    break
        err_cls = _classify_error(ok, status, peak_n, travel_mm, op)

        if op in _PHYSICAL_OPS:
            if not ok or err_cls in ("no_contact", "zero_contact_force"):
                self.stagnation_streak += 1
            else:
                self.stagnation_streak = 0

        entry = AttemptEntry(
            step=self._step,
            op=op,
            arm=str(arm) if arm else None,
            target=str(target) if target else None,
            ok=ok,
            status=status[:80],
            peak_n=peak_n,
            travel_mm=travel_mm,
            contacted=str(contacted) if contacted else None,
            error_class=err_cls,
        )
        self._entries.append(entry)
        return entry

    def hint(self) -> str | None:
        if not self._entries:
            return None
        last = self._entries[-1]
        if last.error_class == "overforce_or_blocked":
            return (
                "上次接触超力/受阻：请降低速度或力限，先退回几厘米调整手腕姿态(roll/pitch/yaw)、"
                "改用 hand_posture('hook'|'pinch') 或沿物体运动轴施力，勿原样重试。"
            )
        if last.error_class == "workspace_or_clearance":
            return (
                "上次超出工作空间或净空受限：请先用 drive/navigate/body 调整站位与躯干高度、"
                "换另一条手臂(left/right)，或在拉大抽屉时开启 mobile_follow=true。"
            )
        if last.error_class == "disallowed_action":
            return "该物体禁止隔空动画指令，请改用 reach(allow_contact=true) + hand_posture + compliant_move 物理接触操作。"
        if self.stagnation_streak >= 2 or last.error_class in ("no_contact", "zero_contact_force"):
            return (
                f"连续 {max(1, self.stagnation_streak)} 次未检测到有效接触力："
                "请核对 handle_mm 与包围盒，先用 approach_contact 轻触定位表面，再调整高度/站位或换手。"
            )
        return None

    def summary(self) -> dict:
        out: dict = {
            "attempts": [e.as_dict() for e in self._entries],
            "stagnation_streak": self.stagnation_streak,
        }
        advice = self.hint()
        if advice:
            out["hint"] = advice
        return out
